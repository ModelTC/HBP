import torch
from torch.utils.data.sampler import Sampler, BatchSampler
import math
import json
import numpy as np

from llm.utils.general.registry_factory import BATCH_SAMPLER_REGISTRY, SAMPLER_REGISTRY


@SAMPLER_REGISTRY.register('dist_test')
class TestDistributedSampler(Sampler):
    """
    Sampler that restricts data loading to a subset of the dataset, but won't align the total data
    size to be divisible by world_size bacause this will lead to duplicate detecton results
    """

    def __init__(self, dataset_size, data_parallel_rank, data_parallel_size):
        """
        Arguments:
             - dataset (:obj:`dataset`): instance of dataset object
        """
        num_replicas = data_parallel_size
        rank = data_parallel_rank

        self.dataset_size = dataset_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.num_samples = len(range(rank, dataset_size, num_replicas))
        self.epoch = 0

    def __iter__(self):
        indices = torch.arange(self.dataset_size)
        indices = indices[self.rank::self.num_replicas]
        assert len(indices) == self.num_samples
        return iter(indices)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.num_samples


@SAMPLER_REGISTRY.register('dist')
class DistributedSampler(Sampler):
    def __init__(self, dataset_size, data_parallel_rank, data_parallel_size):
        num_replicas = data_parallel_size
        rank = data_parallel_rank
        self.dataset_size = dataset_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.num_samples = int(math.ceil(self.dataset_size * 1.0 / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas
        self.consumed_samples = 0

    def __iter__(self):
        # deterministically shuffle based on epoch
        self.epoch = self.consumed_samples // self.total_size
        start_samples = self.consumed_samples % self.total_size
        if start_samples % self.num_replicas != 0:
            self.consumed_samples -= start_samples % self.num_replicas
            start_samples = (start_samples // self.num_replicas) * self.num_replicas

        g = torch.Generator()
        g.manual_seed(self.epoch)
        indices = torch.randperm(self.dataset_size, generator=g).tolist()

        padding_size = self.total_size - len(indices)
        if padding_size <= len(indices):
            indices += indices[:padding_size]
        else:
            indices += (indices * math.ceil(padding_size / len(indices)))[:padding_size]
        assert len(indices) == self.total_size

        # subsample
        offset_start = self.num_samples * self.rank + start_samples // self.num_replicas
        offset_end = self.num_samples * (self.rank + 1)
        indices = indices[offset_start:offset_end]
        assert len(indices) + start_samples // self.num_replicas == self.num_samples

        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch

    def set_consumed_samples(self, consumed_samples):
        self.consumed_samples = consumed_samples


@BATCH_SAMPLER_REGISTRY.register('base')
class BaseBatchSampler(BatchSampler):
    def __init__(self, sampler, batch_size, drop_last=False):
        super(BaseBatchSampler, self).__init__(sampler, batch_size, drop_last)

    def set_consumed_samples(self, consumed_samples):
        self.sampler.set_consumed_samples(consumed_samples)


class InfiniteBatchSampler(object):
    """Wraps a BatchSampler, resampling a specified number of iterations"""

    def __init__(self, batch_sampler, start_iter=0):
        """
        Arguments:
             - batch_sampler (:obj:`sampler`): instance of sampler object
        """
        self.batch_sampler = batch_sampler
        self.batch_size = self.batch_sampler.batch_size
        self.data_parallel_size = self.batch_sampler.sampler.num_replicas
        self.consumed_samples = 0

    def __iter__(self):
        while True:
            if hasattr(self.batch_sampler.sampler, "set_consumed_samples"):
                self.batch_sampler.sampler.set_consumed_samples(self.consumed_samples)

            for batch in self.batch_sampler:
                self.consumed_samples += len(batch) * self.data_parallel_size
                yield batch

    def __len__(self):
        return len(self.batch_sampler)

    def set_consumed_samples(self, consumed_samples):
        self.batch_sampler.sampler.set_consumed_samples(consumed_samples)
        self.consumed_samples = consumed_samples


@SAMPLER_REGISTRY.register("dist_length_group")
class LengthGroupedSampler(Sampler):
    def __init__(self,
                 dataset,
                 dataset_size,
                 data_parallel_rank,
                 data_parallel_size,
                 batch_size=1,
                 seed=0,
                 drop_last=False,
                 lengths=None,
                 model_input_name="input_ids"):
        self.rank = data_parallel_rank
        self.num_replicas = data_parallel_size

        self.batch_size = batch_size
        self.epoch = 0
        self.drop_last = drop_last

        if isinstance(lengths, str):
            with open(lengths, "r") as f:
                lengths = json.load(f)

        if lengths is None:
            lengths = [len(feature[model_input_name]) for feature in dataset]
        elif isinstance(lengths, torch.Tensor):
            lengths = lengths.tolist()

        self.lengths = lengths
        if self.drop_last and len(self.lengths) % self.num_replicas != 0:
            self.num_samples = math.ceil((len(self.lengths) - self.num_replicas) / self.num_replicas)
        else:
            self.num_samples = math.ceil(len(self.lengths) / self.num_replicas)
        self.total_size = self.num_samples * self.num_replicas
        self.seed = seed

    def get_length_grouped_indices(self, lengths, batch_size, mega_batch_mult=None, generator=None):
        if mega_batch_mult is None:
            mega_batch_mult = min(len(lengths) // (batch_size * 4), 50)
            if mega_batch_mult == 0:
                mega_batch_mult = 1

        indices = torch.randperm(len(lengths), generator=generator)
        megabatch_size = mega_batch_mult * batch_size
        megabatches = [indices[i: i + megabatch_size].tolist() for i in range(0, len(lengths), megabatch_size)]
        megabatches = [sorted(megabatch, key=lambda i: lengths[i], reverse=True) for megabatch in megabatches]

        megabatch_maximums = [lengths[megabatch[0]] for megabatch in megabatches]
        max_idx = torch.argmax(torch.tensor(megabatch_maximums)).item()
        megabatches[0][0], megabatches[max_idx][0] = megabatches[max_idx][0], megabatches[0][0]

        return [i for megabatch in megabatches for i in megabatch]

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        indices = self.get_length_grouped_indices(self.lengths, self.batch_size, generator=g)

        if not self.drop_last:
            indices += indices[: (self.total_size - len(indices))]
        else:
            indices = indices[: self.total_size]
        assert len(indices) == self.total_size

        indices = indices[self.rank: self.total_size: self.num_replicas]
        assert len(indices) == self.num_samples

        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch


@BATCH_SAMPLER_REGISTRY.register('group_random')
class GroupRandomBatchSamper:
    def __init__(self,
                 total_samples,
                 micro_batch_size,
                 global_batch_size,
                 data_parallel_rank,
                 data_parallel_size,
                 consumed_samples=0,
                 lengths=None,
                 bin_size=512,
                 lengths_squares=None,
                 balance_data=False):
        if isinstance(total_samples, list):
            self.total_samples_list = total_samples
            self.total_samples = sum(self.total_samples_list)
        else:
            self.total_samples_list = [total_samples]
            self.total_samples = total_samples
        self.consumed_samples = consumed_samples
        self.micro_batch_size = micro_batch_size
        self.data_parallel_rank = data_parallel_rank
        self.data_parallel_size = data_parallel_size
        self.micro_batch_times_data_parallel_size = self.micro_batch_size * data_parallel_size
        self.last_batch_size = self.total_samples % self.micro_batch_times_data_parallel_size
        self.consumed_iter = self.consumed_samples // self.micro_batch_times_data_parallel_size
        self.epoch = 0
        self.text_lengths = lengths
        self.bin_size = bin_size
        self.batch_size = micro_batch_size
        if not isinstance(global_batch_size, list):
            global_batch_size = [global_batch_size] * len(self.total_samples_list)
        self.global_bs = global_batch_size
        self.lengths_squares = lengths_squares
        self.balance_data = balance_data

        assert self.micro_batch_size > 0
        assert data_parallel_size > 0
        assert self.data_parallel_rank < data_parallel_size, \
            'data_parallel_rank should be smaller than data size: {}, ' \
            '{}'.format(self.data_parallel_rank, data_parallel_size)
        self.generate_indices()
        self.indices = self.indices[self.consumed_samples:]
        # self.indices = self.build_balanced_indices()
        self.total_length = len(self.indices)

    def build_balanced_indices(self):
        bin_size_group = self.build_bin_size_group()
        sorted_keys = sorted(list(bin_size_group.keys()), reverse=True)
        new_indices = []
        for k in sorted_keys:
            new_indices.extend(bin_size_group[k])
        return new_indices

    def build_bin_size_group(self):
        bin_size_group = {}
        bin_size = self.bin_size
        for idx in self.indices:
            length = self.text_lengths[idx]
            if (length // bin_size) not in bin_size_group:
                bin_size_group[(length // bin_size)] = []
            bin_size_group[(length // bin_size)].append(idx)

        return bin_size_group

    def __len__(self):
        # return self.total_length // self.data_parallel_size
        return self.total_length

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.generate_indices()

    def _generate_indices(self, samples, accu_length, global_bs):
        g = torch.Generator()
        g.manual_seed(self.epoch)
        random_idx = torch.randperm(samples, generator=g).tolist()
        # random_idx = list(range(samples))
        random_idx = [item + accu_length for item in random_idx]

        align_length = int(math.ceil(samples * 1.0 / (global_bs))) * global_bs
        padding_size = align_length - samples
        if padding_size <= len(random_idx):
            random_idx += random_idx[:padding_size]
        else:
            random_idx += (random_idx * math.ceil(padding_size / len(random_idx)))[:padding_size]
        assert len(random_idx) == align_length
        t_size = len(random_idx) // (global_bs)
        indices_group = []

        if not self.balance_data:
            for i in range(t_size):
                indices_group.append(random_idx[i * global_bs:(i + 1) * global_bs])
        else:
            lengths_squares = []
            for idx in random_idx:
                lengths_squares.append((self.lengths_squares[idx], idx))
            lengths_squares = sorted(lengths_squares, key=lambda x: x[0])
            temp = []
            for item in lengths_squares:
                temp.append(item[1])
                if len(temp) == global_bs:
                    indices_group.append(temp)
                    temp = []

        return indices_group

    def generate_indices(self):
        self.indices_group = []
        accu_length = [0]
        self.indices = []
        for i, num_samples in enumerate(self.total_samples_list):
            accu_length.append(num_samples+accu_length[i])
        for idx, (samples, global_bs) in enumerate(zip(self.total_samples_list, self.global_bs)):
            self.indices_group.extend(self._generate_indices(samples, accu_length[idx], global_bs))

        g = torch.Generator()
        g.manual_seed(self.epoch + 10)
        random_idx = torch.randperm(len(self.indices_group), generator=g).tolist()

        for idx in random_idx:
            self.indices.extend(self.indices_group[idx])

    def __iter__(self):
        batch = []
        self.epoch = self.consumed_samples // self.total_length
        if self.consumed_samples % self.total_length == 0 and self.consumed_samples > 0:
            self.generate_indices()

        for idx in self.indices[self.data_parallel_rank::self.data_parallel_size]:
            batch.append(idx)
            if len(batch) == self.micro_batch_size:
                self.consumed_samples += self.micro_batch_times_data_parallel_size
                yield batch
                batch = []


@BATCH_SAMPLER_REGISTRY.register('dist_sequential')
class DistributedSequentialBatchSampler:
    def __init__(self,
                 total_samples,
                 micro_batch_size,
                 global_batch_size,
                 data_parallel_rank,
                 data_parallel_size,
                 num_batches,
                 consumed_samples=0,
                 lengths=None):
        self.dataset_size = total_samples 
        self.dp_rank = data_parallel_rank
        self.dp_size = data_parallel_size
        self.micro_batch_size = micro_batch_size
        self.global_batch_size = global_batch_size
        if isinstance(self.dataset_size, list):
            self.num_samples = sum(self.dataset_size)
        else:
            self.num_samples = self.dataset_size

        # TODO: add padding
        self.num_samples = (self.num_samples // self.dp_size) * self.dp_size
        self.num_batches = num_batches

    def __len__(self):
        # return self.num_samples // self.dp_size
        return self.num_samples

    def __iter__(self):
        batch = []
        for idx in range(self.dp_rank, self.num_samples, self.dp_size):
            batch.append(idx)
            if len(batch) == self.micro_batch_size:
                yield batch
                batch = []


@BATCH_SAMPLER_REGISTRY.register('sort_batch')
class SortBatchSampler:
    def __init__(self,
                 total_samples,
                 consumed_samples,
                 micro_batch_size,
                 global_batch_size,
                 data_parallel_rank,
                 data_parallel_size,
                 lengths=None):
        self.total_samples = total_samples
        assert len(lengths) == total_samples
        self.consumed_samples = consumed_samples
        self.micro_batch_size = micro_batch_size
        self.global_batch_size = global_batch_size
        self.data_parallel_rank = data_parallel_rank
        self.data_parallel_size = data_parallel_size
        self.micro_batch_times_data_parallel_size = \
            self.micro_batch_size * data_parallel_size
        self.last_batch_size = \
            self.total_samples % self.micro_batch_times_data_parallel_size
        self.epoch = 0
        lengths_ind = []
        for idx, length in enumerate(lengths):
            lengths_ind.append((idx, length))

        align_length = int(math.ceil(total_samples * 1.0 / (self.global_batch_size))) * self.global_batch_size
        padding_size = align_length - total_samples
        if padding_size <= len(lengths_ind):
            lengths_ind += lengths_ind[:padding_size]
        else:
            lengths_ind += (lengths_ind * math.ceil(padding_size / len(lengths_ind)))[:padding_size]

        lengths_ind = sorted(lengths_ind, key=lambda x: x[1])
        global_ind = []
        global_bs = []
        for len_ind in lengths_ind:
            if len(global_bs) == self.global_batch_size:
                global_ind.append(global_bs)
                global_bs = []
            global_bs.append(len_ind[0])
        self.global_ind = global_ind
        self.generate_indices()
        self.total_samples = len(self.indices)

        # Sanity checks.
        assert self.total_samples > 0, \
            'no sample to consume: {}'.format(self.total_samples)
        assert self.micro_batch_size > 0
        assert data_parallel_size > 0
        assert self.data_parallel_rank < data_parallel_size, \
            'data_parallel_rank should be smaller than data size: {}, ' \
            '{}'.format(self.data_parallel_rank, data_parallel_size)

    def __len__(self):
        return self.total_samples
        
    def generate_indices(self):
        g = torch.Generator()
        g.manual_seed(self.epoch)
        random_idx = torch.randperm(len(self.global_ind), generator=g).tolist()
        indices = []
        for idx in random_idx:
            for indice in self.global_ind[idx]:
                indices.append(indice)
                
        self.indices = indices

    def __iter__(self):
        self.epoch = self.consumed_samples // self.total_samples
        current_epoch_samples = self.consumed_samples % self.total_samples
        assert current_epoch_samples % self.micro_batch_times_data_parallel_size == 0
        
        if self.epoch > 0 and current_epoch_samples == 0:
            self.generate_indices()

        batch = []
        # Last batch if not complete will be dropped.
        for idx in self.indices[self.data_parallel_rank::self.data_parallel_size]:
            batch.append(idx)
            if len(batch) == self.micro_batch_size:
                self.consumed_samples += self.micro_batch_times_data_parallel_size
                yield batch
                batch = []
