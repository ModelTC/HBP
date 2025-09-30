import json
import torch

IGNORE_INDEX = -100
DEFAULT_SEED = 1024


def print_rank_0(message):
    """If distributed is initialized, print only on rank 0."""
    if torch.distributed.is_initialized():
        if torch.distributed.get_rank() == 0:
            print(message, flush=True)
    else:
        print(message, flush=True)


def pad_tensor(tensor, pad_len, pad_value=0):
    cur_len = tensor.size(0)
    if cur_len >= pad_len:
        return tensor[:pad_len]
    output = torch.tensor([pad_value] * pad_len, dtype=tensor.dtype)
    output[:cur_len] = tensor
    return output


def offset_tensor_left(tensor, pad_value=0):
    output = torch.tensor([pad_value] * tensor.shape[0], dtype=tensor.dtype) 
    output[:-1] = tensor[1:]
    return output


def convert2list(item):
    if not isinstance(item, list):
        item = [item]
    return item


def get_packed_group_token_square_sum(group):
    square_sum = 0
    for packed_sample in group:
        for sample in packed_sample:
            square_sum += sample['token_num'] ** 2
    return square_sum


def get_packed_group_token_sqrt_sum(group):
    sqrt_sum = 0
    for packed_sample in group:
        for sample in packed_sample:
            sqrt_sum += sample['token_num'] ** 0.5
    return sqrt_sum


def get_packed_group_token_rsqrt_sum(group):
    rsqrt_sum = 0
    for packed_sample in group:
        for sample in packed_sample:
            rsqrt_sum += 1. / (sample['token_num'] ** 0.5)
    return rsqrt_sum


def get_packed_group_sample_sum(group):
    return sum([len(pack_sample) for pack_sample in group])


def get_packed_group_token_sum(group):
    token_sum = 0
    for packed_sample in group:
        for sample in packed_sample:
            token_sum += sample['token_num']
    return token_sum


def get_packed_group_rsp_token_sum(group):
    rsp_token_sum = 0
    for packed_sample in group:
        for sample in packed_sample:
            rsp_token_sum += sample['rsp_token_num']
    return rsp_token_sum


def get_packed_sample_token_sum(packed_sample):
    return sum([s['token_num'] for s in packed_sample])


def get_packed_sample_token_square_sum(packed_sample):
    square_sum = 0
    for sample in packed_sample:
        square_sum += sample['token_num'] ** 2
    return square_sum

def display_packed_groups_info(display_bin_size, packed_groups):
    info = {}
    info['length_info'] = {}
    sum_length = 0
    sum_sample = 0
    min_length = 100000000.
    max_length = 0
    for group in packed_groups:
        llm_num = float(get_packed_group_token_sum(group))
        sample_num = float(get_packed_group_sample_sum(group))
        sum_length += llm_num
        sum_sample += sample_num
        llm_num_bin = (llm_num // display_bin_size) * display_bin_size
        if llm_num_bin not in info['length_info']:
            info['length_info'][llm_num_bin] = 0
        info['length_info'][llm_num_bin] += 1
        min_length = min(llm_num, min_length)
        max_length = max(max_length, llm_num)
    info['min_length'] = min_length
    info['max_length'] = max_length
    info['ave_length'] = float(sum_length / (len(packed_groups)))
    info['group_num'] = len(packed_groups)
    info['sample_num'] = sum_sample
    print_rank_0(json.dumps(info, indent=4, sort_keys=True))
