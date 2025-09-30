from torch.utils.data import Dataset
import copy
import os
import numpy as np
import torch
import math
from llm.utils.general.registry_factory import DATASET_REGISTRY
from llm.data.nlp_dataset import build_dataset
from llm.utils.general.log_helper import default_logger as logger

import pickle
from llm.utils.general.registry_factory import BATCH_SAMPLER_REGISTRY, PACK_STRATEGY_REGISTRY

from llm.data.utils import (
    DEFAULT_SEED,
    convert2list,
    get_packed_group_token_sum,
    get_packed_group_token_sqrt_sum,
    get_packed_group_token_rsqrt_sum,
    get_packed_group_token_square_sum,
    get_packed_group_rsp_token_sum,
    get_packed_group_sample_sum,
    display_packed_groups_info,
)


def get_token_sum(g):
    sum = 0
    for i in g:
        sum += i[2]
    return sum


def get_sp_groups(pack_group, sp_num, balance_data=False):

    # padding to sp_num
    align_length = int(math.ceil(len(pack_group) * 1.0 / sp_num)) * sp_num
    padding_size = align_length - len(pack_group)
    if padding_size <= len(pack_group):
        pack_group += pack_group[:padding_size]
    else:
        pack_group += (pack_group * math.ceil(padding_size / len(pack_group)))[:padding_size]

    lengths = []
    if not balance_data:
        for idx, g in enumerate(pack_group):
            temp = 0
            for item in g:
                temp += item['token_num']
            lengths.append((temp, idx))
        lengths = sorted(lengths)
    else:
        # sort by sum of squares
        for idx, g in enumerate(pack_group):
            temp = 0
            for item in g:
                temp += item['token_num'] ** 2
            lengths.append((temp, idx))
        lengths = sorted(lengths, key=lambda x: x[0])

    sp_groups = []
    target_len = align_length // sp_num
    for i in range(target_len):
        temp = []
        for j in range(sp_num):
            g_idx = lengths[i * sp_num + j][1]
            temp.append(pack_group[g_idx])
        sp_groups.append(temp)
    return sp_groups


@DATASET_REGISTRY.register("packed")
class PackedDataset(Dataset):
    def __init__(self,
                 dataset={},
                 tokenizer=None,
                 sample_info_path=None,
                 packed_length=4096,
                 worker=8,
                 cache_dir='./cache',
                 ignore_idx=-100,
                 packed_length_thresh=4050,
                 display_bin_size=128,
                 sp_sizes=1,
                 balance_data=False,
                 greedy=False,
                 pack_strategy={}):
        self.dataset = build_dataset(dataset, copy.deepcopy(tokenizer))
        self.dataset_cfg = dataset
        self.tokenizer = tokenizer
        self.cache_dir = cache_dir
        self.sample_info_path = (
            os.path.join(cache_dir, "info.pkl") if sample_info_path is None else sample_info_path
        )
        self.worker = worker
        self.ignore_idx = ignore_idx

        self.packed_lengths = convert2list(packed_length)
        self.sp_sizes = convert2list(sp_sizes)
        self.max_sp_sizes = max(self.sp_sizes)
        
        self.max_packed_length = max(self.packed_lengths)
        self.num_group = len(self.packed_lengths)
        self.packed_length_threshs = convert2list(packed_length_thresh)
        self.num_samples = []
        self.balance_data = balance_data
        os.makedirs(cache_dir, exist_ok=True)
        logger.info("Begin preprocess dataset")
        self.preprocess()
        logger.info("Preprocess dataset successed")
        self.seed = DEFAULT_SEED
        self.display_bin_size = display_bin_size

        self.pack_fn = PACK_STRATEGY_REGISTRY.build(pack_strategy)
        if greedy:
            self.packed_groups = self.get_packed_groups_greedy()
        else:
            self.packed_groups = self.get_packed_groups()

        self.lengths = [get_packed_group_token_sum(group) for group in self.packed_groups]
        self.lengths_squares = [get_packed_group_token_square_sum(group) for group in self.packed_groups]

    def _group_samples_by_length(self, samples_info, thresholds):
        """
        将样本根据长度阈值分为多组。
        """
        grouped_samples = [[] for _ in range(self.num_group)]

        for sample in samples_info:
            sample_idx, length = sample['out_idx'], sample['token_num']
            assigned = False
            for g_id in range(self.num_group):
                if length <= thresholds[g_id]:
                    sample['group_id'] = g_id
                    grouped_samples[g_id].append(sample)
                    assigned = True
                    break
            if not assigned:
                print(f"Sample {sample_idx} (length {length}) not assigned to any group.")
        return grouped_samples

    def get_packed_groups(self):
        # 将样本分配到不同的长度组中
        grouped_samples = self._group_samples_by_length(
            self.samples_info, 
            self.packed_lengths
        )

        all_packed_groups = []
        for g_id in range(self.num_group):
            # 对当前分组进行随机打包（random grouping）
            samples = grouped_samples[g_id]
            packed_length = self.packed_lengths[g_id]
            packed_thresh = self.packed_length_threshs[g_id]
            packed_samples = self.pack_fn(
                samples,
                packed_length,
                packed_thresh,
            )
            if len(packed_samples) == 0:
                print(f"group {g_id} get zero samples")
                continue

            # 多个packed_sample组装成一个packed_group
            inner_dp_size = self.max_sp_sizes // self.sp_sizes[g_id]
            if inner_dp_size > 1:
                packed_groups = get_sp_groups(packed_samples, inner_dp_size, self.balance_data)
            else:
                packed_groups = [[ps] for ps in packed_samples]

            display_packed_groups_info(self.display_bin_size, packed_groups)

            self.num_samples.append(len(packed_groups))
            all_packed_groups.extend(packed_groups)

        return all_packed_groups

    def get_packed_groups_greedy(self):

        def token_sum(g):
            sum = 0
            for item in g:
                sum += item['token_num']
            return sum

        # 将样本分配到不同的长度组中
        grouped_samples = self._group_samples_by_length(
            self.samples_info, 
            self.packed_lengths
        )

        all_packed_groups = []
        self.num_samples = [0] * self.num_group
        for g_id in reversed(range(self.num_group)):
            # 对当前分组进行随机打包（random grouping）
            samples = grouped_samples[g_id]
            packed_length = self.packed_lengths[g_id]
            packed_thresh = self.packed_length_threshs[g_id]

            samples = [s for s in samples if s['group_id'] == g_id]
            packed_samples = self.pack_fn(
                samples,
                packed_length,
                packed_thresh,
            )
            if len(packed_samples) == 0:
                print(f"group {g_id} get zero samples")
                continue

            # outer loop large innner loop small 
            shuffle_id = []
            for sub_g_id in reversed(range(g_id)):
                rng = np.random.RandomState(131)
                index = list(range(len(grouped_samples[sub_g_id])))
                rng.shuffle(index)
                shuffle_id.append(index)
                
            shuffle_id.reverse()
            
            for sample_id_l, sample_l in enumerate(packed_samples):
                llm_num = token_sum(sample_l)
                if llm_num > packed_thresh:
                    continue
                for sub_g_id in range(g_id-1, -1, -1):
                    for sample_id_s in shuffle_id[sub_g_id]:
                        sample_s = grouped_samples[sub_g_id][sample_id_s]
                        if llm_num > packed_thresh:
                            break
                        if sample_s['group_id'] == sub_g_id and llm_num + sample_s['token_num'] < packed_length:
                            sample_s['group_id'] = g_id
                            packed_samples[sample_id_l].append(sample_s)
                            llm_num += sample_s['token_num']

            # 多个packed_sample组装成一个packed_group
            inner_dp_size = self.max_sp_sizes // self.sp_sizes[g_id]
            if inner_dp_size > 1:
                packed_groups = get_sp_groups(packed_samples, inner_dp_size, self.balance_data)
            else:
                packed_groups = [[ps] for ps in packed_samples]

            display_packed_groups_info(self.display_bin_size, packed_groups)

            self.num_samples[g_id] = len(packed_groups)
            all_packed_groups.extend(packed_groups)
        all_packed_groups.reverse()
        return all_packed_groups
            
    def preprocess(self):
        if os.path.exists(self.sample_info_path):
            logger.info("Load from cache")
            with open(self.sample_info_path, 'rb') as f:
                self.samples_info = pickle.load(f)
        else:
            logger.info("Generate sample_info.pkl")
            #TODO
            raise NotImplementedError

    def __getitem__(self, item: int):
        while True:
            try:
                packed_group = self.packed_groups[item]
                sample_list = []
                for packed_sample in packed_group:
                    input_ids, labels, position_ids, cu_seqlens = [], [], [], [0]
                    # for (index, length, g_id) in packed_sample:
                    for sample in packed_sample:
                        index, length, g_id = sample['out_idx'], sample['token_num'], sample['group_id']
                        meta = self.dataset.__getitem__(index)
                        assert len(meta["input_ids"]) == length, \
                            f"current length {len(meta['input_ids'])} != cache {length}"

                        input_ids.append(meta['input_ids'])
                        labels.append(meta['labels'])
                        cu_seqlens.append(len(meta['input_ids']))
                        position_ids.extend(list(range(len(meta['input_ids']))))

                    packed_length = self.packed_lengths[g_id]
                    input_ids = torch.cat(input_ids)[:packed_length]
                    labels = torch.cat(labels)[:packed_length]
                    cu_seqlens = np.cumsum(np.array(cu_seqlens)).tolist()
                    cu_seqlens = torch.clamp(torch.LongTensor(cu_seqlens), max=packed_length)
                    position_ids = torch.LongTensor(position_ids)[:packed_length]

                    sample_list.append({
                        "input_ids": input_ids,
                        "labels": labels,
                        "cu_seqlens": cu_seqlens,
                        "position_ids": position_ids,
                        "group_id": g_id
                    })
                return sample_list

            except Exception as e:
                print(f"{e}", flush=True)
                item = (item + 100) % len(self.packed_groups)

    def __len__(self):
        return len(self.packed_groups)


@DATASET_REGISTRY.register("packed_with_group_sampler")
class PackedWithGroupSamplerDataset(PackedDataset):
    def __init__(self,
             dataset={},
             tokenizer=None,
             sample_info_path=None,
             packed_length=4096,
             worker=8,
             cache_dir='./cache',
             ignore_idx=-100,
             packed_length_thresh=4050,
             display_bin_size=128,
             sp_sizes=1,
             balance_data=False,
             greedy=False,
             pack_strategy={},
             global_batch_size=None,
             micro_batch_size=None,
             epoch=1,
             loss_granularity=None,
             cl_iter=-1,
             dp_rank=0,
             dp_size=1):
        super().__init__(
            dataset=dataset,
            tokenizer=tokenizer,
            sample_info_path=sample_info_path,
            packed_length=packed_length,
            worker=worker,
            cache_dir=cache_dir,
            ignore_idx=ignore_idx,
            packed_length_thresh=packed_length_thresh,
            display_bin_size=display_bin_size,
            sp_sizes=sp_sizes,
            balance_data=balance_data,
            greedy=greedy,
            pack_strategy=pack_strategy,
        )

        global_bs_list = []
        for packed_len, sp_size in zip(self.packed_lengths, self.sp_sizes):
            inner_dp_size = self.max_sp_sizes // sp_size
            scale = self.max_packed_length // (packed_len * inner_dp_size)
            global_bs_list.append(global_batch_size * scale)

        # self.global_batch_size = global_batch_size
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.loss_granularity = loss_granularity
        self.num_batches = 0

        cfg_batch_sampler = {}
        cfg_batch_sampler['kwargs'] = {}
        cfg_batch_sampler["type"] = "group_random"
        cfg_batch_sampler['kwargs']['total_samples'] = self.num_samples
        cfg_batch_sampler['kwargs']['micro_batch_size'] = micro_batch_size
        cfg_batch_sampler['kwargs']['global_batch_size'] = global_bs_list
        cfg_batch_sampler['kwargs']['data_parallel_rank'] = self.dp_rank
        cfg_batch_sampler['kwargs']['data_parallel_size'] = self.dp_size
        cfg_batch_sampler['kwargs']['lengths'] = self.lengths
        cfg_batch_sampler['kwargs']['lengths_squares'] = self.lengths_squares
        cfg_batch_sampler['kwargs']['balance_data'] = self.balance_data
        self.sampler = BATCH_SAMPLER_REGISTRY.build(cfg_batch_sampler)

        self.indices = []
        self.avg_samples, self.avg_tokens, self.avg_rsp_tokens = [], [], []
        for i in range(epoch):
            self.sampler.epoch = i
            self.sampler.generate_indices()

            batch_avg_samples, batch_avg_tokens, batch_avg_rsp_tokens = self.get_batch_stats()
            self.num_batches += len(self.sampler.indices_group)

            if cl_iter > 0 and i == 0:
                g = torch.Generator()
                g.manual_seed(i + 100)
                if self.num_group > 1:
                    warmup_indices_group = self.sampler.indices_group[:cl_iter]
                    normal_indices_group = self.sampler.indices_group[cl_iter:]
                else:
                    warmup_indices_group, normal_indices_group = self.get_custom_warmup_indices(cl_iter)
                warmup_random_idx = torch.randperm(len(warmup_indices_group), generator=g).tolist()
                for idx in warmup_random_idx:
                    self.indices.extend(warmup_indices_group[idx])
                    self.avg_samples.extend(batch_avg_samples[idx])
                    self.avg_tokens.extend(batch_avg_tokens[idx])
                    self.avg_rsp_tokens.extend(batch_avg_rsp_tokens[idx])
                    
                g = torch.Generator()
                g.manual_seed(i + 10)  
                random_idx = torch.randperm(len(normal_indices_group), generator=g).tolist()
                for idx in random_idx:
                    self.indices.extend(normal_indices_group[idx])
                    self.avg_samples.extend(batch_avg_samples[idx])
                    self.avg_tokens.extend(batch_avg_tokens[idx])
                    self.avg_rsp_tokens.extend(batch_avg_rsp_tokens[idx])
            else:
                g = torch.Generator()
                g.manual_seed(i + 10)
                random_idx = torch.randperm(len(self.sampler.indices_group), generator=g).tolist()
                for idx in random_idx:
                    self.indices.extend(self.sampler.indices_group[idx])
                    self.avg_samples.extend(batch_avg_samples[idx])
                    self.avg_tokens.extend(batch_avg_tokens[idx])
                    self.avg_rsp_tokens.extend(batch_avg_rsp_tokens[idx])

        # reset num_samples
        self.num_samples = len(self.indices)

    def get_custom_warmup_indices(self, cl_iter=-1):
        warmup_group = []
        normal_group = []
        count = 0
        for idx in self.sampler.indices_group:
            group = self.packed_groups[idx[0]]
            flag = True
            for g in group:
                for item in g:
                    if item['out_idx'] >= 939343: # hardcode for tulu3 dataset
                        flag = False
            if flag == True and count <= cl_iter:
                warmup_group.append(idx)
            else:
                normal_group.append(idx)
            count += 1
        return warmup_group, normal_group

    def get_batch_stats(self):
        batch_avg_samples, batch_avg_tokens, batch_avg_rsp_tokens = [], [], []
        for indices_group in self.sampler.indices_group:
            global_bs = len(indices_group)
            samples, tokens, rsp_tokens = 0, 0, 0
            for idx in indices_group:
                samples += get_packed_group_sample_sum(self.packed_groups[idx])
                tokens += get_packed_group_token_sum(self.packed_groups[idx])
                rsp_tokens += get_packed_group_rsp_token_sum(self.packed_groups[idx])
            avg_samples = samples / global_bs
            avg_tokens = tokens / global_bs
            avg_rsp_tokens = rsp_tokens / global_bs

            batch_avg_samples.append([avg_samples] * global_bs)
            batch_avg_tokens.append([avg_tokens] * global_bs)
            batch_avg_rsp_tokens.append([avg_rsp_tokens] * global_bs)
        return batch_avg_samples, batch_avg_tokens, batch_avg_rsp_tokens
            
    def __getitem__(self, item: int):
        while True:
            try:
                target_idx = self.indices[item]
                avg_samples = self.avg_samples[item]
                avg_tokens = self.avg_tokens[item]
                avg_rsp_tokens = self.avg_rsp_tokens[item]

                packed_group = self.packed_groups[target_idx]
                token_sqrt_sum = get_packed_group_token_sqrt_sum(packed_group)
                token_rsqrt_sum = get_packed_group_token_rsqrt_sum(packed_group)
                sample_sum = get_packed_group_sample_sum(packed_group)
                sample_list = []
                for packed_sample in packed_group:
                    input_ids, labels, position_ids, loss_weights, cu_seqlens = [], [], [], [], [0]
                    for sample in packed_sample:
                        index, length, g_id = sample['out_idx'], sample['token_num'], sample['group_id']
                        meta = self.dataset.__getitem__(index)
                        assert len(meta["input_ids"]) == length, \
                            f"current length {len(meta['input_ids'])} != cache {length}"
                        assert (meta['labels'] != self.ignore_idx).sum() == sample['rsp_token_num'], \
                            f"current length {(meta['labels'] != self.ignore_idx).sum()} != cache {sample['rsp_token_num']}"

                        loss_w = torch.ones_like(meta['input_ids'], dtype=torch.float)
                        if self.loss_granularity == "batch_samples":
                            loss_w /= (meta['labels'] != self.ignore_idx).sum()
                        elif self.loss_granularity == "sqrt_norm":
                            loss_w /= (meta['labels'] != self.ignore_idx).sum()
                            loss_w *= length**0.5 / token_sqrt_sum
                        elif self.loss_granularity == "token_rsqrt_norm":
                            loss_w *= (1./length**0.5) / token_rsqrt_sum * sample_sum

                        input_ids.append(meta['input_ids'])
                        labels.append(meta['labels'])
                        cu_seqlens.append(len(meta['input_ids']))
                        position_ids.extend(list(range(len(meta['input_ids']))))
                        loss_weights.append(loss_w)

                    packed_length = self.packed_lengths[g_id]
                    input_ids = torch.cat(input_ids)[:packed_length]
                    labels = torch.cat(labels)[:packed_length]
                    cu_seqlens = np.cumsum(np.array(cu_seqlens)).tolist()
                    cu_seqlens = torch.clamp(torch.LongTensor(cu_seqlens), max=packed_length)
                    position_ids = torch.LongTensor(position_ids)[:packed_length]
                    loss_weights = torch.cat(loss_weights)[:packed_length]

                    global_batch_stats = {
                        "avg_samples": torch.tensor(avg_samples, dtype=torch.int64),
                        "avg_tokens": torch.tensor(avg_tokens, dtype=torch.int64),
                        "avg_rsp_tokens": torch.tensor(avg_rsp_tokens, dtype=torch.int64)
                    }

                    sample_list.append({
                        "input_ids": input_ids,
                        "labels": labels,
                        "cu_seqlens": cu_seqlens,
                        "position_ids": position_ids,
                        "loss_weights": loss_weights,
                        "global_batch_stats": global_batch_stats,
                        "group_id": g_id,
                        "packed_length": packed_length,
                    })
                return sample_list

            except Exception as e:
                print(f"{e}", flush=True)
                item = (item + 100) % len(self.packed_groups)

    def __len__(self):
        return len(self.indices)


@DATASET_REGISTRY.register("packed_sampler_raw")
class PackedSamplerRawDataset(PackedWithGroupSamplerDataset):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def __getitem__(self, item: int):
        target_idx = self.indices[item]
        packed_group = self.packed_groups[target_idx]
        return packed_group
