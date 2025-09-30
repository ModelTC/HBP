import time
import json
import math

import torch
import deepspeed
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn import CrossEntropyLoss
import torch.distributed as dist

from llm.utils.general.yaml_loader import load_yaml
from llm.utils.general.parser_helper import parse_args
from llm.utils.model.optimizer_helper import build_optimizer
from llm.utils.model.lr_helper import build_learning_rate_scheduler
from llm.utils.general.hook_helper import build_hooks
from llm.utils.general.log_helper import default_logger as logger
from llm.data.tokenizer import build_tokenizer
from llm.utils.env.hf_dist_helper import (
    setup_distributed,
    get_world_size
)
from llm.utils.general.hf_build_utils import (
    build_batch_collator,
    build_dataloader,
    build_dataset,
    build_model,
    hack_model,
    build_augmentation
)
from llm.utils.general.hf_utils import (
    hf_inference,
    hf_inference_multimodal,
    load_from_ds,
    load_from_hf,
    save_hf_checkpoint,
    save_ds_checkpoints,
    print_train_info
)
from datetime import datetime
from llm.models.hf_models.sequence import (init_sequence_parallel,
                                           get_sequence_parallel_group,
                                           get_sequence_parallel_world_size,
                                           get_sequence_parallel_rank,
                                           get_data_parallel_rank,
                                           get_data_parallel_world_size,
                                           split_for_sequence_parallel,
                                           init_multi_level_sequence_parallel_group,
                                           get_specific_level_sequence_parallel_group,
                                           set_sequence_parallel_rank,
                                           set_sequence_parallel_group,
                                           set_sequence_parallel_world_size)
try:
    from pynvml import *
except:
    logger.info("If you want to profile ckpt, please install pynvml")
    pynvml = None

class HFRunner(object):
    def __init__(self, args, cfg=None, training=True):
        self.args = args
        self.config = cfg
        self.training = training
        self.deepspeed = False
        self.dtype = torch.float16
        self.ckpt_cfg = self.config['runtime'].get('ckpt_cfg', None)
        if self.ckpt_cfg is not None:
            self.ckpt_profile = self.ckpt_cfg.get('ckpt_profile', True)
            self.ckpt_profile_iter = self.ckpt_cfg.get('profile_iter', 10)
            self.ckpt_warmup_iter = self.ckpt_cfg.get('warmup_iter', 10)
            self.no_ckpt_layer = self.ckpt_cfg.get('no_ckpt_layer', 0)
            self.ckpt_min_free_mem = self.ckpt_cfg.get('min_free_mem', 2) * 1024 # 2048 MB
            self.layer_memory_estimate = self.ckpt_cfg.get('layer_memory_estimate', 1) * 1024
            self.layer_memory = []
        else:
            self.no_ckpt_layer = 0
        if 'deepspeed' in self.config:
            self.deepspeed = self.config['deepspeed'].get('enabled', False)
            self.dtype = self.get_dtype_from_ds(self.config['deepspeed']['config'])
        if 'runtime' not in self.config:
            self.config['runtime'] = {}
        self.global_sp_size = self.config['runtime'].get('sp', 1)
        self.cur_sp_size = self.global_sp_size
        self.global_gas = self.config['runtime'].get('gradient_accumulation_steps', 1)
        self.gradient_accumulation_steps = self.global_gas
        self.mirco_train_batch_size = self.config['runtime'].get('train_micro_batch_size', 1)
        self.global_train_batch_size = (
            get_world_size() // self.global_sp_size * 
            self.mirco_train_batch_size * 
            self.gradient_accumulation_steps
        )
        if self.config['data']['train']['batch_collector']['kwargs'].get('max_seq_length', None) is not None:
            self.max_seq_length = self.config['data']['train']['batch_collector']['kwargs']['max_seq_length']
        else:
            self.max_seq_length = self.config['data']['train']['batch_collector']['kwargs']['alignment']
        self.start_iter = 0
        self.build()
        if not self.deepspeed:
            from llm.utils.general.grad_scaler import ShardedGradScaler
            self.scaler = ShardedGradScaler(enabled=True)
        if self.training:
            logger.info(f"Start_iter: {self.start_iter}")
            logger.info(f"Train_iters: {self.train_iters}")
            logger.info(f"Train_epoch_size: {self.train_epoch_size}")
            logger.info(f"Total epoch: {self.get_max_train_epoch()}")
            logger.info(f"Gradient_accumulation_steps: {self.gradient_accumulation_steps}")
            logger.info(f"Global_train_batch_size: {self.global_train_batch_size}")

        self.start_time = datetime.now()

    def get_dtype_from_ds(self, ds_confg):
        bf16 = False
        fp16 = False
        if 'bf16' in ds_confg:
            bf16 = ds_confg['bf16'].get('enabled', False)
        if 'fp16' in ds_confg:
            fp16 = ds_confg['fp16'].get('enabled', False)
        assert bf16 != fp16
        if bf16:
            return torch.bfloat16
        if fp16:
            return torch.float16

    def build_env(self):
        from llm.utils.general.hf_utils import set_random_seed
        set_random_seed(self.config['runtime'].get('seed', 42))

        if self.config['deepspeed']['config']["zero_optimization"]["stage"] == 3:
            deepspeed.init_distributed(dist_backend='nccl')
            ds_config = self.config['deepspeed']['config']
            ds_config['gradient_accumulation_steps'] = self.gradient_accumulation_steps
            # Note: multi sp_size to pass ds check
            ds_config['train_batch_size'] = self.global_train_batch_size * self.global_sp_size
            ds_config['train_micro_batch_size_per_gpu'] = self.mirco_train_batch_size

            from transformers.integrations.deepspeed import HfTrainerDeepSpeedConfig
            self.hf_deepspeed_config = HfTrainerDeepSpeedConfig(self.config['deepspeed']['config'])

        init_sequence_parallel(self.global_sp_size)
        self.global_sp_group = get_sequence_parallel_group()
        self.global_sp_rank = get_sequence_parallel_rank()
        init_multi_level_sequence_parallel_group(self.global_sp_size)
        self.cur_sp_group = self.global_sp_group
        self.cur_sp_rank = self.global_sp_rank

    def build(self):
        self.build_env()
        self.build_tokenizer()
        self.build_model()
        self.build_hooks()
        self.build_data()
        self.build_trainer()
        if self.deepspeed and self.training:
            self.deepspeed_init()
        self.load_checkpoints(self.config['loader'])

    def get_cur_train_epoch(self):
        epoch = (self.cur_iter // self.train_epoch_size) + 1
        return epoch

    def get_max_train_epoch(self):
        epoch = self.config['trainer'].get('epoch', -1)
        if epoch == -1:
            epoch = (max(self.train_iters - 1, 1)) // self.train_epoch_size + 1
        return epoch

    def build_optimzer(self):
        optimizer_cfg = self.config['trainer']['optimizer']
        self.model.to(torch.cuda.current_device())
        self.optimizer = build_optimizer(optimizer_cfg, self.model)

    def build_lr_scheduler(self):
        lr_scheduler_cfg = self.config['trainer']['lr_scheduler']
        lr_scheduler_cfg['kwargs']['training_steps'] = self.train_iters
        self.lr_scheduler = build_learning_rate_scheduler(lr_scheduler_cfg, self.optimizer)

    def build_tokenizer(self):
        self.tokenizer = build_tokenizer(self.config['tokenizer'])

    def build_model(self):
        self.model = build_model(self.config['model'])
        if self.config['runtime'].get('gradient_checkpointing', True):
            if hasattr(self.model, "gradient_checkpointing_disable"):
                self.model.gradient_checkpointing_enable()
            if hasattr(self.model, "base_model"):
                self.model.base_model.gradient_checkpointing_enable()
            if self.config['model'].get('peft_model_cfg', None) is not None:
                modules_to_save = self.config['model']['peft_model_cfg'].get('modules_to_save', [])
                if len(modules_to_save) == 0:
                    hack_model(self.model)
        if not self.deepspeed:
            self.mdoel = self.model.cuda()
            if self.training:
                self.model = DDP(self.model,
                                 broadcast_buffers=False,
                                 find_unused_parameters=False)

    def build_trainer(self):
        if self.training:
            self.save_interval = self.config['saver'].get('save_interval', 100)
            self.build_optimzer()
            self.build_lr_scheduler()
            self.loss_granularity = self.config['trainer'].get('loss_granularity', 'naive')


    def build_hooks(self):
        cfg_hooks = self.config.get('hooks', [])
        self._hooks = build_hooks(self, cfg_hooks, is_train=self.training, add_log_if_not_exists=True)
        logger.info('build hooks done')

    def deepspeed_init(self):
        ds_config = self.config['deepspeed']['config']
        ds_config['gradient_accumulation_steps'] = self.gradient_accumulation_steps
        # Note: multi sp_size to pass ds check
        ds_config['train_batch_size'] = self.global_train_batch_size * self.global_sp_size
        ds_config['train_micro_batch_size_per_gpu'] = self.mirco_train_batch_size
        model, optimizer, _, lr_scheduler = deepspeed.initialize(
            model=self.model,
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
            config=self.config['deepspeed']['config'],
            args=None,
        )
        self.model = model
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

    def load_checkpoints(self, load_cfg):
        if load_cfg.get('enabled', False):
            load_dir = load_cfg.get("load_path", None)
            mode = load_cfg.get('load_mode', 'hf')
            if not load_dir:
                logger.info("No weights need to be loaded.")
                return
            logger.info(f"Loading model from {load_dir}")
            if mode == 'huggingface':
                try:
                    if self.config['model'].get('mode', "from_pretrained") == "from_config":
                        load_from_hf(self, load_cfg)
                except:  # noqa
                    logger.warning("Loading failed by huggingface")
            elif mode == 'deepspeed':
                try:
                    load_from_ds(self, load_cfg)
                except:  # noqa
                    logger.warning("Loading failed by deepspeed")
            else:
                raise NotImplementedError

    def build_data(self):
        self.data_loaders = {}
        world_size = get_world_size()
        extra_kwargs = {
            'global_batch_size': self.global_train_batch_size,
            'dp_rank': get_data_parallel_rank(),
            'dp_size': get_data_parallel_world_size(),
            'sp_num': get_sequence_parallel_world_size(),
        }
        for data_type in self.config['data'].get('data_types', []):
            dataset_cfg = self.config['data'][data_type]['dataset']
            dataset = build_dataset(dataset_cfg, self.tokenizer, extra_kwargs)
            batch_collector_cfg = self.config['data'][data_type]['batch_collector']
            batch_collector = build_batch_collator(batch_collector_cfg, self.tokenizer)
            if data_type == 'val' or data_type == 'test':
                self.config['data'][data_type]['batch_sampler']['infinite'] = False
                self.config['data'][data_type]['batch_sampler']['kwargs']['sampler']['type'] = 'dist_test'
            data_loader = build_dataloader(self.config['data'][data_type], dataset, batch_collector, extra_kwargs)
            self.data_loaders[data_type] = data_loader
        if self.training:
            self.train_epoch_size = self.data_loaders['train'].get_num_batches()
            epoch = self.config['trainer'].get('epoch', -1)
            if epoch > 0:
                train_iters = int(self.train_epoch_size * epoch)
            else:
                train_iters = self.config['trainer'].get('train_iters', 100)
            self.train_iters = train_iters
        else:
            if 'test' in self.data_loaders:
                self.mirco_test_batch_size = self.data_loaders['test'].batch_sampler.batch_size
                self.test_epoch_size = self.data_loaders['test'].get_epoch_size()
            else:
                self.mirco_test_batch_size = 1
                self.test_epoch_size = 1
            self.global_test_batch_size = self.mirco_test_batch_size * world_size
            self.global_train_batch_size = 1

    def batch2device(self, batch):
        batch['input_ids'] = batch['input_ids'].to(device=torch.device('cuda'))
        batch['labels'] = batch['labels'].to(device=torch.device('cuda'))
        batch['attention_mask'] = batch['attention_mask'].to(device=torch.device('cuda'))
        if "loss_weights" in batch:
            batch['loss_weights'] = batch['loss_weights'].to(device=torch.device('cuda'))
        return batch

    def get_batch(self, batch_type='train', first_batch=False):
        assert batch_type in self.data_loaders
        if not hasattr(self, 'data_iterators'):
            self.data_iterators = {}
        if batch_type not in self.data_iterators:
            iterator = self.data_iterators[batch_type] = iter(self.data_loaders[batch_type])
        else:
            iterator = self.data_iterators[batch_type]
        try:
            batch = next(iterator)
        except StopIteration as e:  # noqa
            iterator = self.data_iterators[batch_type] = iter(self.data_loaders[batch_type])
            batch = next(iterator)

        # data-dependent sp
        if isinstance(batch, list):
            inner_dp_size = len(batch)
            self.cur_sp_size = self.global_sp_size // inner_dp_size
            self.cur_sp_rank = self.global_sp_rank % self.cur_sp_size
            self.cur_sp_group = get_specific_level_sequence_parallel_group(self.cur_sp_size)
            set_sequence_parallel_group(self.cur_sp_group)
            set_sequence_parallel_rank(self.cur_sp_rank)
            set_sequence_parallel_world_size(self.cur_sp_size)
            inner_dp_idx = self.global_sp_rank // self.cur_sp_size
            batch = batch[inner_dp_idx]
            if first_batch and ("packed_length" in batch):
                packed_length = batch['packed_length']
                scale = self.max_seq_length // (packed_length * inner_dp_size)
                self.gradient_accumulation_steps = self.global_gas * scale


        batch = self.batch2device(batch)
        if "position_ids" not in batch:
            batch["position_ids"] = None
        if "cu_seqlens" not in batch:
            batch["cu_seqlens"] = None
        if "pack_group" not in batch:
            batch["pack_group"] = False

        if self.cur_sp_size > 1:
            # TODO: in order to use flash_var_len api
            if batch["cu_seqlens"].sum() == -1:
                batch["cu_seqlens"] = torch.tensor(
                                        [0, batch['input_ids'].shape[1]], 
                                        dtype=torch.int32, 
                                        device=torch.device('cuda'))

            # if not batch['pack_group']:
            sp_group = get_sequence_parallel_group()
            for key in batch.keys():
                if key in ('input_ids', 'labels', 'position_ids', 'loss_weights') and batch[key] is not None:
                    batch[key] = split_for_sequence_parallel(batch[key], dim=1, sp_group=sp_group)
        return batch

    def _save(self, iteration):
        if (iteration + 1) % self.save_interval == 0:
            self.save_checkpoint(self.config.get('saver', {}), iteration + 1)

    def _compute_loss(self, logits, batch):
        labels = batch['labels']
        pack_group = batch.get('pack_group', False)
        loss_weights = batch.get('loss_weights', None)
        global_batch_stats = batch.get('global_batch_stats', None)

        # if torch.distributed.get_rank() == 0:
        #     print(f"{pack_group=}")

        # Flatten the tokens
        logits = logits.view(-1, logits.shape[-1])
        labels = labels.view(-1)

        loss_fct = CrossEntropyLoss(reduction='none')
        loss = loss_fct(logits, labels)

        if 'batch' in self.loss_granularity:
            assert global_batch_stats is not None

        if self.loss_granularity == "naive":
            num_tokens = (labels != -100).sum()
            if self.global_sp_size > 1:
                torch.distributed.all_reduce(num_tokens, op=torch.distributed.ReduceOp.SUM, group=self.global_sp_group)
            loss /= max(num_tokens, 1)

        elif self.loss_granularity == "batch_rsp_tokens":
            num_tokens = global_batch_stats['avg_rsp_tokens']
            loss /= max(num_tokens, 1)

        elif self.loss_granularity == "batch_samples":
            num_samples = global_batch_stats['avg_samples']
            assert loss_weights is not None
            loss_weights = loss_weights.view(-1)
            loss *= loss_weights
            loss /= num_samples

        elif self.loss_granularity == "sqrt_norm":
            assert loss_weights is not None
            loss_weights = loss_weights.view(-1)
            loss *= loss_weights

        elif self.loss_granularity == "sum":
            pass

        elif self.loss_granularity == "token_rsqrt_norm":
            assert loss_weights is not None
            loss_weights = loss_weights.view(-1)
            loss *= loss_weights
            num_tokens = (labels != -100).sum()
            if self.global_sp_size > 1:
                torch.distributed.all_reduce(num_tokens, op=torch.distributed.ReduceOp.SUM, group=self.global_sp_group)
            loss /= max(num_tokens, 1)

        else:
            raise NotImplementedError(f"loss granularity({self.loss_granularity}) not implement")

        loss = loss.sum()
        if self.global_sp_size > 1:
            torch.distributed.all_reduce(loss, op=torch.distributed.ReduceOp.SUM, group=self.global_sp_group)
            loss = loss * self.global_sp_size

        return {'loss': loss}

    def forward_step(self, batch):
        with torch.cuda.amp.autocast(enabled=True, dtype=self.dtype):
            if batch["cu_seqlens"] is not None and batch["cu_seqlens"].sum() != -1:
                output = self.model(batch['input_ids'],
                                    batch['attention_mask'],
                                    labels=None,
                                    return_dict=True,
                                    use_cache=False,
                                    position_ids=batch["position_ids"],
                                    cu_seqlens=batch["cu_seqlens"],
                                    pack_group=batch['pack_group'],
                                    no_ckpt_layer=self.no_ckpt_layer)
            else:
                output = self.model(batch['input_ids'],
                                    batch['attention_mask'],
                                    labels=None,
                                    position_ids=batch.get("position_ids", None),
                                    return_dict=True,
                                    use_cache=False,
                                    no_ckpt_layer=self.no_ckpt_layer)
            output = self._compute_loss(output['logits'], batch)
        losses = [val for name, val in output.items() if name.find('loss') >= 0]
        loss = sum(losses)
        return loss, output

    def train(self):
        self.model.train()
        self._hooks('before_train')
        consumed_train_tokens = 0
        if self.ckpt_cfg is not None:
            nvmlInit()
            global_rank = torch.distributed.get_rank()
            handle = nvmlDeviceGetHandleByIndex(global_rank % 8)
            mem_info = nvmlDeviceGetMemoryInfo(handle)
            free_mem = mem_info.free // (1024**2)
            self.full_ckpt_free_memory = free_mem

        for iteration in range(
            self.start_iter,
            self.train_iters,
        ):
            self.cur_iter = iteration

            # Note: self.gradient_accumulation_steps may change in get_batch, we need get_batch before loop
            batch = self.get_batch(first_batch=True)
            self._hooks('before_train_iter', self.cur_iter, batch)

            self.model.set_gradient_accumulation_boundary(False)
            for _ in range(self.gradient_accumulation_steps - 1):
                loss, output = self.forward_step(batch)
                self.model.backward(loss)
                consumed_train_tokens += len(batch['input_ids'].view(-1))
                batch = self.get_batch()
            self.model.set_gradient_accumulation_boundary(True)

            loss, output = self.forward_step(batch)
            self.model.backward(loss)
            consumed_train_tokens += len(batch['input_ids'].view(-1))
            self._hooks('after_backward', self.cur_iter)
            self.model.step()
            if self.ckpt_cfg is not None:
                self.profile_ckpt_iter(handle)

            self._hooks('after_train_iter', self.cur_iter, output)
            self._save(self.cur_iter)

        if self.config['deepspeed']['config']["zero_optimization"]["stage"] == 3:
            state_dict = self.model._zero3_consolidated_16bit_state_dict()
            save_hf_checkpoint(self, self.config['saver'], self.train_iters, state_dict=state_dict)
        else:
            save_hf_checkpoint(self, self.config['saver'], self.train_iters)
        print_train_info(self.model, consumed_train_tokens, get_world_size(), self.start_time)
        self._hooks('after_train')

    def infer(self):
        self.model.eval()
        self.model.cuda()
        device = self.model.device

        assert 'infer_tokenization' in self.config, "infer_tokenization does not exist."
        self.config['infer_tokenization']['kwargs'].update({'tokenizer': self.tokenizer})
        sense_tokenization = build_augmentation(self.config["infer_tokenization"])
        sense_tokenization.parser.inference_mode = True
        model_type = self.config["infer_cfg"].get("model_type", "llm")
        if model_type == "llm":
            hf_inference(self.config["infer_cfg"],
                         self.model,
                         sense_tokenization,
                         device,
                         args=self.args)
        elif model_type == "multimodal":
            hf_inference_multimodal(self.config["infer_cfg"],
                                    self.model,
                                    sense_tokenization,
                                    device,
                                    args=self.args)
        else:
            raise NotImplementedError

    def save_checkpoint(self, save_cfg, global_step, state_dict=None):
        if save_cfg.get('enabled', True):
            ds_config = self.config['deepspeed']['config']
            if ds_config["zero_optimization"]["stage"] == 3:
                state_dict = self.model._zero3_consolidated_16bit_state_dict()
            save_path = save_cfg.get('save_path', "checkpoints")
            assert save_path is not None, "Save path must be provided!!!"
            save_mode = save_cfg.get('save_mode', 'deepspeed')
            if save_mode == 'huggingface':
                save_hf_checkpoint(self, save_cfg, global_step, state_dict=state_dict)
            elif save_mode == 'deepspeed':
                save_ds_checkpoints(self, save_cfg, global_step)
            else:
                raise NotImplementedError

    def adjust_ckpt_layer_num(self, nv_handle):
        # memory_stats = torch.cuda.memory_stats()
        # torch.cuda.empty_cache()
        torch.cuda.memory.reset_peak_memory_stats()
        mem_info = nvmlDeviceGetMemoryInfo(nv_handle)
        free_mem = mem_info.free // (1024**2)
        use_mem = mem_info.used // (1024**2)

        free_mem = torch.FloatTensor([free_mem]).cuda()
        use_mem = torch.FloatTensor([use_mem]).cuda()

        dist.all_reduce(free_mem, op=dist.ReduceOp.MIN)
        dist.all_reduce(use_mem, op=dist.ReduceOp.MAX)
        
        self.free_mem, self.use_mem = free_mem, use_mem
        # if self.layer_memory_estimate * self.no_ckpt_layer > self.full_ckpt_free_memory - self.ckpt_min_free_mem:
        if self.free_mem - self.ckpt_min_free_mem < 0:
            self.ckpt_cfg = None
            ckpt_info = {}

            if self.no_ckpt_layer > 0:
                # self.no_ckpt_layer = math.ceil((self.full_ckpt_free_memory - self.ckpt_min_free_mem) / self.layer_memory_estimate)
                ckpt_layer = math.ceil((self.ckpt_min_free_mem - self.free_mem.item()) / self.layer_memory_estimate)
                self.no_ckpt_layer -= ckpt_layer
                self.no_ckpt_layer = int(self.no_ckpt_layer)
                if self.no_ckpt_layer < 0:
                    self.no_ckpt_layer = 0
            else:
                ckpt_layer = 0
                self.no_ckpt_layer = 0

            # free_mem = self.full_ckpt_free_memory - self.layer_memory_estimate * self.no_ckpt_layer
            free_mem = self.free_mem.item() + ckpt_layer * self.layer_memory_estimate
            ckpt_info["No CKPT Layers"] = self.no_ckpt_layer
            ckpt_info["Min Free Memory"] = free_mem
            logger.info("CKPT Profile Results:")
            logger.info(json.dumps(ckpt_info, indent=4))
        else:
            self.layer_memory.append(self.free_mem.item())
            if len(self.layer_memory) > 1:
                sum_per_layer_memory = sum(self.layer_memory[:-1]) - sum(self.layer_memory[1:])
                self.layer_memory_estimate = sum_per_layer_memory / (len(self.layer_memory) - 1)
            temp_info = {}
            # free_mem = self.full_ckpt_free_memory - self.layer_memory_estimate * self.no_ckpt_layer
            free_mem = self.free_mem.item()
            temp_info["No CKPT Layers"] = self.no_ckpt_layer
            temp_info["Min Free Memory"] = free_mem
            logger.info("CKPT Profile Stage Results:")
            logger.info(json.dumps(temp_info, indent=4))
            if free_mem - self.layer_memory_estimate < 0:
                self.ckpt_cfg = None
                temp_info["No CKPT Layers"] = self.no_ckpt_layer
                temp_info["Min Free Memory"] = free_mem
                logger.info("CKPT Profile Results:")
                logger.info(json.dumps(temp_info, indent=4))
            else:
                self.no_ckpt_layer += 1
        dist.barrier()
        torch.cuda.empty_cache()

    def set_ckpt_layer_num(self, nv_handle):
        mem_info = nvmlDeviceGetMemoryInfo(nv_handle)
        free_mem = mem_info.free // (1024**2)
        free_mem = torch.FloatTensor([free_mem]).cuda()
        dist.all_reduce(free_mem, op=dist.ReduceOp.MIN)

        self.ckpt_cfg = None
        # self.no_ckpt_layer = (self.full_ckpt_free_memory - self.ckpt_min_free_mem) // self.layer_memory_estimate

        # free_mem = self.full_ckpt_free_memory - self.layer_memory_estimate * self.no_ckpt_layer

        free_mem = free_mem.item()
        self.no_ckpt_layer += (free_mem - self.ckpt_min_free_mem) // self.layer_memory_estimate
        free_mem -=  (free_mem - self.ckpt_min_free_mem) // self.layer_memory_estimate * self.layer_memory_estimate

        ckpt_info = {}
        ckpt_info["No CKPT Layers"] = self.no_ckpt_layer
        ckpt_info["Min Free Memory"] = free_mem
        logger.info("CKPT Profile Results:")
        logger.info(json.dumps(ckpt_info, indent=4))
        torch.cuda.empty_cache()

    def update_full_ckpt_free_memory(self, nv_handle):
        torch.cuda.memory.reset_peak_memory_stats()
        time.sleep(0.1)
        mem_info = nvmlDeviceGetMemoryInfo(nv_handle)
        free_mem = mem_info.free // (1024**2)
        free_mem = torch.FloatTensor([free_mem]).cuda()

        dist.all_reduce(free_mem, op=dist.ReduceOp.MIN)
        self.full_ckpt_free_memory = min(self.full_ckpt_free_memory, free_mem.item())

    def profile_ckpt_iter(self, handle):
        if self.ckpt_cfg is not None and self.cur_iter > self.ckpt_warmup_iter:
            if self.cur_iter > 0:
                if self.no_ckpt_layer > 0 and not self.ckpt_profile:
                    self.ckpt_cfg = None
                else:
                    if self.cur_iter < self.ckpt_profile_iter + self.ckpt_warmup_iter:
                        self.adjust_ckpt_layer_num(handle)
                    else:
                        self.set_ckpt_layer_num(handle)
        else:
            if self.ckpt_cfg is not None:
                self.update_full_ckpt_free_memory(handle)

def main(args):
    cfg = load_yaml(args.config)
    cfg['runtime'] = cfg.setdefault('runtime', {})
    if not args.inference:
        runner = HFRunner(args, cfg, training=True)
        runner.train()
    else:
        runner = HFRunner(args, cfg, training=False)
        runner.infer()


if __name__ == "__main__":
    args = parse_args()
    setup_distributed(launcher=args.launcher, backend=args.distributed_backend, port=args.port)
    main(args)
