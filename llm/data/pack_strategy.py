import time
import torch
import numpy as np

from collections import defaultdict, deque
from llm.utils.general.log_helper import default_logger as logger
from llm.utils.general.registry_factory import PACK_STRATEGY_REGISTRY
from .utils import DEFAULT_SEED, get_packed_sample_token_sum, print_rank_0


def random_group(samples, seed=None, llm_packed_length=4096):
    rng = np.random.RandomState(seed)
    index = list(range(len(samples)))
    rng.shuffle(index)

    pack_group = []
    llm_token_length_sum = 0
    each_group = []
    for idx, sample_id in enumerate(index):
        llm_sample_length = samples[sample_id]['token_num']
        if llm_sample_length > llm_packed_length:
            continue
        llm_token_length_sum += llm_sample_length
        if llm_token_length_sum > llm_packed_length:
            pack_group.append(each_group)
            llm_token_length_sum = llm_sample_length
            each_group = [samples[sample_id]]
        else:
            each_group.append(samples[sample_id])
        if idx == len(samples) - 1:
            if len(each_group) > 0:
                pack_group.append(each_group)
    return pack_group


def process_random_groups(samples, llm_max, llm_thresh=4050, iter_time=10, seed=DEFAULT_SEED):
    groups = random_group(samples, seed, llm_max)
    if iter_time == 1:
        return groups
    output = []
    need_process_groups = []
    for i in range(iter_time - 1):
        need_process_groups = []
        for g in groups:
            # llm_num =self.get_token_sum(g)
            llm_num = get_packed_sample_token_sum(g)
            if llm_num >= llm_thresh:
                output.append(g)
            else:
                need_process_groups.extend(g)
        if len(need_process_groups) >= 0:
            groups = random_group(need_process_groups, seed + i, llm_max)
        else:
            break
        print_rank_0(f"{i + 1}, {len(output)}, {len(need_process_groups)}")
    if len(need_process_groups) > 0:
        output.extend(random_group(need_process_groups, seed + i, llm_max))
    return output


def find_first_bin_that_fits(bins_sum, s_size, bin_size):
    fits = bins_sum + s_size <= bin_size  # 标记哪些bin可以放下
    indices = np.where(fits)[0]  # 找到符合条件的索引
    return indices[0] if indices.size > 0 else -1

def first_fit(samples, pack_size):
    res = []
    res_sum = np.array([])
    for i, s in enumerate(samples):
        first_bin = find_first_bin_that_fits(res_sum, s['token_num'], pack_size)
        if first_bin == -1:  # open a new bin
            res.append([s])
            res_sum = np.append(res_sum, s['token_num'])
        else:
            res[first_bin].append(s)
            res_sum[first_bin] += s['token_num']

        if (i+1) % 5000 == 0:
            logger.info(f'pack processs {i+1} items')
    return res

def find_best_bin_that_fits(bin_sums, s_size, bin_size):
    # remain_spaces = bin_size - np.array(bin_sums)  # 计算每个 bin 的剩余空间
    remain_spaces = bin_size - bin_sums  # 计算每个 bin 的剩余空间
    valid_bins = remain_spaces >= s_size  # 筛选能放得下的 bin
    if not np.any(valid_bins):  # 如果没有有效 bin，返回 -1
        return -1
    # 找到剩余空间最小的 bin
    best_bin = np.where(valid_bins, remain_spaces, bin_size + 1).argmin()
    return best_bin

def best_fit(samples, pack_size):
    res = []  # 存储每个 bin 的样本
    bin_sums = np.array([])  # 实时存储每个 bin 的 token 总和
    for i, s in enumerate(samples):
        # 找到最佳 bin
        best_bin = find_best_bin_that_fits(bin_sums, s['token_num'], pack_size)
        if best_bin == -1:  # 如果没有合适的 bin，开一个新的 bin
            res.append([s])
            # bin_sums.append(s['token_num'])
            bin_sums = np.append(bin_sums, s['token_num'])
        else:
            res[best_bin].append(s)
            bin_sums[best_bin] += s['token_num']  # 更新该 bin 的总和
        
        if (i + 1) % 5000 == 0:
            logger.info(f'Pack processed {i + 1} items')
    
    return res


@PACK_STRATEGY_REGISTRY.register("isf")
class IterativeSampleFilter:
    def __init__(self, iter_time=10, seed=DEFAULT_SEED):
        self.seed = seed
        self.iter_time = iter_time

    def __call__(self, samples, pack_length, thresh):
        return process_random_groups(
            samples,
            pack_length,
            thresh,
            iter_time=self.iter_time,
            seed=self.seed
        )


@PACK_STRATEGY_REGISTRY.register("ffd")
class FirstFitDecrease:
    def __init__(self):
        pass

    def __call__(self, samples, pack_length, thresh):
        sorted_samples = sorted(samples, key=lambda s:s['token_num'], reverse=True)
        return first_fit(sorted_samples, pack_length)


@PACK_STRATEGY_REGISTRY.register("ffs")
class FirstFitShuffle:
    def __init__(self, seed=DEFAULT_SEED):
        self.seed = seed

    def __call__(self, samples, pack_length, thresh):
        rng = np.random.RandomState(self.seed)
        shuffle_samples = rng.permutation(samples)
        return first_fit(shuffle_samples, pack_length)


@PACK_STRATEGY_REGISTRY.register("bfs")
class BestFitShuffle:
    def __init__(self, seed=DEFAULT_SEED):
        self.seed = seed

    def __call__(self, samples, pack_length, thresh):
        rng = np.random.RandomState(self.seed)
        shuffle_samples = rng.permutation(samples)
        return best_fit(shuffle_samples, pack_length)


def get_histogram(seqlens): 
    max_seq = max(seqlens) 
    histogram = [0] * max_seq 
    for item in seqlens: 
        histogram[item - 1] += 1 
    return histogram


def add_pack(pack, count, tmp, final, limit, offset):
    """Filter out packs that reached maximum length or number of sequences."""
    if len(pack) == limit or offset == 0:
        final[offset].append((count, pack))
    else:
        tmp[offset].append((count, pack))


def pack_using_spfhp(histogram, max_sequence_length, max_sequences_per_pack):
    """Shortest-pack-first histogram-packing."""
    start = time.time()
    reversed_histogram = np.flip(histogram)
    # Initialize main strategy data dictionary.
    # The key indicates how many tokens are left for full length.
    # The value is a list of tuples, consisting of counts and respective packs.
    # A pack is a (sorted) list of sequence length values that get concatenated.
    tmp_strategies_per_length = defaultdict(list)
    strategies_per_length = defaultdict(list)
    # Index i indicates here, how much space is left, due to reversed histogram
    for i in range(max_sequence_length):
        n_sequences_to_bin = reversed_histogram[i]
        length_to_bin = max_sequence_length - i
        offset = i + 1  # largest possible offset
        while n_sequences_to_bin > 0:
            if (length_to_bin + offset) in tmp_strategies_per_length:
                # extract shortest pack that will get modified
                n_sequences_to_pack, pack = tmp_strategies_per_length[length_to_bin + offset].pop()
                new_pack = pack + [length_to_bin]
                count = min(n_sequences_to_pack, n_sequences_to_bin)
                if n_sequences_to_pack > n_sequences_to_bin:
                    # old pack gets reduced
                    n_sequences_to_pack -= n_sequences_to_bin
                    tmp_strategies_per_length[length_to_bin + offset].append((n_sequences_to_pack, pack))
                    n_sequences_to_bin = 0
                else:
                    n_sequences_to_bin -= n_sequences_to_pack
                add_pack(
                    new_pack,
                    count,
                    tmp_strategies_per_length,
                    strategies_per_length,
                    max_sequences_per_pack,
                    offset,
                )
                # clean up to speed up main key search
                if not tmp_strategies_per_length[length_to_bin + offset]:
                    tmp_strategies_per_length.pop(length_to_bin + offset)
            else:
                offset -= 1
            # Does not fit anywhere. Create new pack.
            if offset < 0:
                add_pack(
                    [length_to_bin],
                    n_sequences_to_bin,
                    tmp_strategies_per_length,
                    strategies_per_length,
                    max_sequences_per_pack,
                    i,
                )
                n_sequences_to_bin = 0
    # merge all strategies
    for key in tmp_strategies_per_length:
        strategies_per_length[key].extend(tmp_strategies_per_length[key])
    # flatten strategies dictionary
    strategy_set = []
    strategy_repeat_count = []
    for key in strategies_per_length:
        for count, pack in strategies_per_length[key]:
            pack.reverse()
            strategy_set.append(pack)
            strategy_repeat_count.append(count)

    # Summarize efficiency of solution
    # duration = time.time() - start
    # sequence_lengths = np.arange(1, max_sequence_length + 1)
    # strategy_repeat_count = np.array(strategy_repeat_count)
    # n_strategies = len(strategy_set)
    # old_number_of_samples = histogram.sum()
    # new_number_of_samples = strategy_repeat_count.sum()
    # sequences = sum([count * len(pack) for count, pack in zip(strategy_repeat_count, strategy_set)])
    # total_tokens = max_sequence_length * new_number_of_samples
    # empty_tokens = sum(
    #     [count * (max_sequence_length - sum(pack)) for count, pack in zip(strategy_repeat_count, strategy_set)]
    # )
    # efficiency = 100 - empty_tokens / total_tokens * 100
    # speedup_upper_bound = 1.0 / (
    #     1 - (histogram * (1 - sequence_lengths / max_sequence_length)).sum() / old_number_of_samples
    # )

    # print(
    #     f"Packing efficiency (fraction of real tokens): {efficiency:3.4f}\n",
    #     f"Speed-up theoretical limit: {speedup_upper_bound:3.4f}\n",
    #     f"Achieved speed-up over un-packed dataset: {old_number_of_samples/new_number_of_samples:3.5f}\n",
    #     f"Runtime: Packed {old_number_of_samples} sequences in {duration:3.3f} seconds.",
    # )

    return strategy_set, np.array(strategy_repeat_count)

@PACK_STRATEGY_REGISTRY.register("spfhp")
class NonNegativeLeastSquare:
    def __init__(self, seed=DEFAULT_SEED):
        self.seed = seed

    def __call__(self, samples, pack_length, thresh):
        length_dict = defaultdict(deque)
        rng = np.random.RandomState(self.seed)
        shuffle_samples = rng.permutation(samples)
        for s in shuffle_samples:
            length_dict[s['token_num']].append(s)

        seqlens = [s['token_num'] for s in samples]
        max_sequences_per_pack = pack_length
        histogram = get_histogram(seqlens)
        if len(histogram) < pack_length:
            histogram.extend([0] * (pack_length - len(histogram)))
        strategy_set, strategy_repeat_count = pack_using_spfhp(np.array(histogram), len(histogram), max_sequences_per_pack)

        packs = []
        for idx in range(len(strategy_set)):
            for _ in range(strategy_repeat_count[idx]):
                # packs.append(strategy_set[idx])
                packs.append([length_dict[p].popleft() for p in strategy_set[idx]])
       
        for _, q in length_dict.items():
            assert len(q) == 0

        return packs
