import gc
import sys
import copy
import time
import weakref
import torch
import datetime
from llm.utils.general.log_helper import default_logger as logger
from llm.utils.general.registry_factory import HOOK_REGISTRY
from llm.utils.model.ckpt_helper import save_checkpoint
from .utils import Timers, report_memory
from deepspeed.utils import safe_get_full_grad
from llm.utils.env.hf_dist_helper import get_rank

class Hook(object):
    """ A mechanism that decouples functions like log, time and visualization
    from training code.
    """

    def __init__(self, runner):
        """
        Arguments:
            - runner (:obj:`Runner`): used as to accecss other variables
        """
        self.runner_ref = weakref.ref(runner)

    def before_train(self):
        pass

    def after_train(self):
        pass

    def before_train_iter(self, cur_iter, input={}):
        pass

    def after_train_iter(self, cur_iter, output={}):
        pass

    def after_backward(self, cur_iter, output={}):
        pass

    def __call__(self, hook_type, *args, **kwargs):
        fn = getattr(self, hook_type)
        return fn(*args, **kwargs)


@HOOK_REGISTRY.register('early_exit')
class EarlyExitHook(Hook):
    def __init__(self, runner, exit_duration_in_mins=None, exit_interval=None):
        super(EarlyExitHook, self).__init__(runner)
        self.exit_duration_in_mins = exit_duration_in_mins
        self.exit_interval = exit_interval

    def after_train_iter(self, cur_iter, output={}):
        runner = self.runner_ref()
        # Exiting based on duration
        if self.exit_duration_in_mins is not None:
            train_time = (time.time() - runner.start_time) / 60.0
            done_cuda = torch.cuda.IntTensor([train_time > self.exit_duration_in_mins])
            torch.distributed.all_reduce(done_cuda, op=torch.distributed.ReduceOp.MAX)
            done = done_cuda.item()
            if done:
                save_checkpoint((cur_iter + 1), runner.consumed_train_samples, runner.consumed_train_tokens,
                                runner.model, runner.config['saver'], runner.lora_mode, runner.cfg_lora)
                logger.info('Exiting program after {} minutes'.format(train_time))
                sys.exit()

        # Exiting based on iterations
        if self.exit_interval and (cur_iter + 1) % self.exit_interval == 0:
            save_checkpoint((cur_iter + 1), runner.consumed_train_samples, runner.consumed_train_tokens,
                            runner.model, runner.config['saver'], runner.lora_mode, runner.cfg_lora)
            logger.info('Exiting program at iteration {}'.format(cur_iter + 1))
            sys.exit()


@HOOK_REGISTRY.register('empty_cache')
class EmptyCacheHook(Hook):
    def __init__(self, runner, freq=1):
        super(EmptyCacheHook, self).__init__(runner)
        self.freq = freq

    def after_train_iter(self, cur_iter, output={}):
        if cur_iter % self.freq == 0 and cur_iter > 0:
            torch.cuda.empty_cache()
            torch.cuda.memory.reset_peak_memory_stats()


@HOOK_REGISTRY.register('gc_collect')
class GcCollectHook(Hook):
    def __init__(self, runner, freq=1, enable=True):
        super(GcCollectHook, self).__init__(runner)
        self.freq = freq
        self.enable = enable

    def after_train_iter(self, cur_iter, output={}):
        if cur_iter % self.freq == 0 and cur_iter >= 0:
            if self.enable:
                gc.collect()
                if torch.distributed.get_rank() == 0:
                    print(f"iter: {cur_iter} gc collect")


@HOOK_REGISTRY.register('grad_norm')
class GradNormHook(Hook):
    def __init__(self, runner, tensorboard=True, log_dir="./tensorboard"):
        super(GradNormHook, self).__init__(runner)
        if tensorboard:
            self.tensorboard_writer = None
            if get_rank() == 0:
                from tensorboardX import SummaryWriter
                self.tensorboard_writer = SummaryWriter(log_dir=log_dir)
        else:
            self.tensorboard_writer = None

    def writer_scalar(self, cur_iter, output):
        if get_rank() == 0 and self.tensorboard_writer is not None:
            for k, v in output.items():
                self.tensorboard_writer.add_scalar('train/' + k, v, cur_iter)

    def after_backward(self, cur_iter, output={}):
        runner = self.runner_ref()
        total_norm = 0.0
        for param in runner.model.parameters():
            grad = safe_get_full_grad(param)
            param_norm = grad.data.norm(2)  # L2 norm
            total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        self.writer_scalar(cur_iter, {'grad_norm': total_norm})

class ComposeHook(object):
    """A interface that compose several hooks into one
    """

    def __init__(self, hooks):
        self.hooks = hooks

    def __call__(self, *args, **kwargs):
        results = [hook(*args, **kwargs) for hook in self.hooks]
        return results


def build_hooks(runner, cfg_list, is_train=True, add_log_if_not_exists=True):

    def add_log_hook(cfg_hooks):
        exists = any(['train_val_logger' in cfg['type'] for cfg in cfg_hooks])
        if not exists:
            cfg_hooks.insert(0, {
                'type': 'train_val_logger',
                'kwargs': {}
            })
        return cfg_hooks

    def build_single_hook(cfg):
        cfg = copy.deepcopy(cfg)
        kwargs = cfg.setdefault('kwargs', {})
        kwargs['runner'] = runner
        return HOOK_REGISTRY.build(cfg)

    if add_log_if_not_exists:
        cfg_list = add_log_hook(cfg_list)
    if not is_train:
        # TODO: add remove hooks
        pass

    hooks = [build_single_hook(cfg) for cfg in cfg_list]
    return ComposeHook(hooks)
