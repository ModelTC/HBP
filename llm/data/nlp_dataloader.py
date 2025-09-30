import os
import math
import time
import itertools
from typing import Dict, Sequence
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader
from torch.utils.data import _utils, IterDataPipe
from torch.utils.data.dataloader import _SingleProcessDataLoaderIter, _MultiProcessingDataLoaderIter, _share_dist_seed

from llm.utils.general.registry_factory import BATCH_COLLECTOR_REGISTRY, DATALOADER_REGISTRY
from .nlp_sampler import InfiniteBatchSampler
from .utils import  pad_tensor, offset_tensor_left, convert2list


@dataclass
@BATCH_COLLECTOR_REGISTRY.register('batch')
class BatchCollector(object):
    def __init__(self,
                 tokenizer,
                 ignore_idx=-100,
                 max_seq_length=2048,
                 offset_label=False):
        self.tokenizer = tokenizer
        self.ignore_idx = ignore_idx
        self.max_seq_length = max_seq_length
        self.pad_token_id = len(self.tokenizer) - 1
        self.offset_label = offset_label

    def _pad_func(self, input_ids, labels):
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=self.ignore_idx)
        if self.offset_label:
            input_ids = input_ids[:, :-1]
            labels = input_ids[:, 1:]

        input_ids = input_ids[:, :self.max_seq_length]
        labels = labels[:, :self.max_seq_length]

        return input_ids, labels

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels"))
        input_ids, labels = self._pad_func(input_ids, labels)
        return dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.pad_token_id),
        )


@dataclass
@BATCH_COLLECTOR_REGISTRY.register('batch_align')
class BatchAlignCollector(BatchCollector):
    def __init__(self,
                 tokenizer,
                 alignment=1,
                 ignore_idx=-100,
                 max_seq_length=2048,
                 offset_label=True,
                 test_speed=False,
                 pretrain=False):
        super().__init__(tokenizer, ignore_idx)
        self.alignment = alignment
        self.max_seq_length = max_seq_length
        self.pad_token_id = len(self.tokenizer) - 1
        self.offset_label = offset_label
        self.test_speed = test_speed
        self.pretrain = pretrain
        self.data_keys = ["input_ids", "labels"]

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        if 'cu_seqlens' in instances[0]:
            self.pretrain = True
            self.data_keys = ["input_ids", "labels", "cu_seqlens", "position_ids"]
        else:
            self.pretrain = False
            if "position_ids" in instances[0]:
                self.data_keys.append("position_ids")
        item = tuple([instance[key] for instance in instances] for key in self.data_keys)  # noqa
        input_ids, labels = item[:2]
        if self.pretrain:
            cu_seqlens, position_ids = item[2:]
            input_ids, labels, cu_seqlens, position_ids = self._pad_func(input_ids, labels, cu_seqlens, position_ids)
        else:
            if "position_ids" in self.data_keys:
                position_ids = self._pad_with_alignment(item[2], padding_value=0)
            else:
                position_ids = [torch.LongTensor(list(range(len(_)))) for _ in input_ids]
                position_ids = self._pad_with_alignment(position_ids, padding_value=0)
            input_ids, labels = self._pad_func(input_ids, labels)
            cu_seqlens = torch.FloatTensor([-1]).long()
        if os.getenv("DIST_BACKEND", "easyllm") == "megatron":
            # Position ids.
            _, seq_length = input_ids.size()
            position_ids = torch.arange(seq_length, dtype=torch.long,
                                        device=input_ids.device)
            position_ids = position_ids.unsqueeze(0).expand_as(input_ids).clone()

        data = dict(input_ids=input_ids,
                    labels=labels,
                    attention_mask=input_ids.ne(self.pad_token_id),
                    loss_mask=input_ids.ne(self.pad_token_id).clone())
        data.update({"cu_seqlens": cu_seqlens, "position_ids": position_ids})
        return data

    def _pad_with_alignment(self, input, padding_value=0, is_label=False):
        if self.test_speed:  # no padding for speed test
            padding_value = 100
        sizes = [len(item) for item in input]
        max_size = max(sizes)
        new_size = math.ceil(max_size / float(self.alignment)) * self.alignment
        pad_inputs = []
        for item in input:
            # pad_input = torch.LongTensor([padding_value] * min(self.max_seq_length, new_size))
            pad_input = torch.tensor([padding_value] * min(self.max_seq_length, new_size), dtype=item.dtype)
            # o_size = item.size(0) - 1
            o_size = min(pad_input.size(0), item.size(0) - 1)
            if is_label:
                if self.offset_label:
                    # pad_input[:o_size] = item[1:]
                    pad_input[:o_size] = item[1:(o_size + 1)]
                else:
                    # pad_input[:o_size + 1] = item[:self.max_seq_length]
                    pad_input[:o_size + 1] = item[:o_size + 1]
            else:
                if self.offset_label:
                    # pad_input[:o_size] = item[:-1]
                    pad_input[:o_size] = item[:o_size]
                else:
                    # pad_input[:o_size + 1] = item[:self.max_seq_length]
                    pad_input[:o_size + 1] = item[:o_size + 1]
            pad_inputs.append(pad_input)
        return torch.stack(pad_inputs)

    def _pad_func(self, input_ids, labels, cu_seqlens=None, position_ids=None):
        input_ids = self._pad_with_alignment(input_ids, padding_value=self.pad_token_id)
        labels = self._pad_with_alignment(labels, padding_value=self.ignore_idx, is_label=True)
        if self.pretrain:
            position_ids = self._pad_with_alignment(position_ids, padding_value=0)
            flat_cu_seqlens = []
            for bidx in range(len(cu_seqlens)):
                ith_cu_seqlen = torch.clamp(cu_seqlens[bidx], max=self.max_seq_length)
                ith_cu_seqlen[-1] = position_ids[bidx].size(0)
                if bidx == 0:
                    flat_cu_seqlens.append(ith_cu_seqlen + bidx * self.max_seq_length)
                else:
                    flat_cu_seqlens.append((ith_cu_seqlen + bidx * self.max_seq_length)[1:])
            cu_seqlens = torch.cat(flat_cu_seqlens)
            return input_ids, labels, cu_seqlens, position_ids
        else:
            return input_ids, labels


@dataclass
@BATCH_COLLECTOR_REGISTRY.register('packed_align')
class PackedAlignCollector(BatchCollector):
    def __init__(self,
                 tokenizer,
                 alignments=[2048],
                 ignore_idx=-100,
                 max_seq_length=2048,
                 offset_label=True):
        super().__init__(tokenizer, ignore_idx)
        self.alignments = convert2list(alignments)
        self.max_seq_length = max_seq_length
        self.pad_token_id = len(self.tokenizer) - 1
        self.offset_label = offset_label

    def __call__(self, instances: Sequence[Dict]):
        assert len(instances) == 1, f"support micro_batch_size=1 only, but got {len(instances)}"
        instances = instances[0]

        batchs = []
        sp_num = len(instances)
        for instance in instances:
            g_id = instance['group_id']
            alignment = self.alignments[g_id]
            pack_group = False

            pad_length = len(instance['input_ids'])
            pad_length = math.ceil(pad_length / float(alignment)) * alignment
            pad_length = min(pad_length, self.max_seq_length // sp_num)
            device = instance['input_ids'].device

            batch = {}
            input_ids = pad_tensor(instance['input_ids'], pad_length, pad_value=self.pad_token_id)
            labels = pad_tensor(instance['labels'], pad_length, pad_value=self.ignore_idx)
            if self.offset_label:
                labels = offset_tensor_left(labels, pad_value=self.ignore_idx)
            position_ids = pad_tensor(instance['position_ids'], pad_length, pad_value=0)

            batch['input_ids'] = input_ids.unsqueeze(0)
            batch['labels'] = labels.unsqueeze(0)
            batch['position_ids'] = position_ids.unsqueeze(0)
            batch['attention_mask'] = batch['input_ids'].ne(self.pad_token_id)
            batch['loss_mask'] = batch['input_ids'].ne(self.pad_token_id).clone()
            batch['pack_group'] = torch.tensor([pack_group], dtype=torch.bool).to(device)

            if "cu_seqlens" in instance:
                cu_seqlens = instance["cu_seqlens"]
                cu_seqlens[-1] = position_ids.size(0)
                batch['cu_seqlens'] = cu_seqlens

            if "loss_weights" in instance:
                loss_weights = pad_tensor(instance['loss_weights'], pad_length, pad_value=1.)
                if self.offset_label:
                    loss_weights = offset_tensor_left(loss_weights, pad_value=1.)
                batch['loss_weights'] = loss_weights.unsqueeze(0)

            for key in ['global_batch_stats', 'packed_length']:
                if key in instance:
                    batch[key] = instance[key]

            batchs.append(batch)
        
        return batchs

@DATALOADER_REGISTRY.register('base')
class BaseDataLoader(DataLoader):
    def __init__(self,
                 dataset,
                 batch_sampler=None,
                 batch_collator=None,
                 num_workers=0,
                 pin_memory=True,
                 seed=None,
                 **kwargs):
        if seed is None:
            generator = None
        else:
            generator = torch.Generator().manual_seed(seed)
        self.global_batch_size = kwargs.pop('global_batch_size')
        super(BaseDataLoader, self).__init__(
            dataset=dataset, batch_sampler=batch_sampler,
            num_workers=num_workers, generator=generator,
            collate_fn=batch_collator, pin_memory=pin_memory, **kwargs)

    def get_num_batches(self):
        if isinstance(self.batch_sampler, InfiniteBatchSampler):
            batch_sampler = self.batch_sampler.batch_sampler
        else:
            batch_sampler = self.batch_sampler

        if hasattr(batch_sampler, 'num_batches'):
            return batch_sampler.num_batches
        else:
            return len(self.batch_sampler) // self.global_batch_size


def build_batch_collator(cfg_batch_collator, tokenizer):
    if 'kwargs' not in cfg_batch_collator:
        cfg_batch_collator['kwargs'] = {}
    cfg_batch_collator['kwargs']['tokenizer'] = tokenizer
    return BATCH_COLLECTOR_REGISTRY.build(cfg_batch_collator)
