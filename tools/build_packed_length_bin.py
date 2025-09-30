import os
import numpy as np
from multiprocessing import Pool
from llm.data.nlp_dataset import build_dataset
from llm.data.tokenizer import build_tokenizer
from llm.utils.general.yaml_loader import load_yaml
import argparse
import time
from tqdm import tqdm
from multiprocessing import Manager

import pickle

def process_sample_info(idx):
    meta, out_idx = dataset.get_meta(idx)
    dic[idx] = dict(
        out_idx=out_idx,
        token_num=len(meta['input_ids']),
        rsp_token_num=(meta['labels'] != -100).sum().item()
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        help="data root path",
    )
    parser.add_argument(
        "--worker",
        default=32, type=int,
        help="worker num",
    )
    parser.add_argument(
        "--sample_info_path",
        default=None, type=str,
        help="length_path",
    )
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    if args.sample_info_path is not None:
        length_path = args.sample_info_path
    else:
        length_path = cfg['data']['train']['dataset']['kwargs']['sample_info_path']
    directory = os.path.dirname(length_path)
    if not os.path.exists(directory):
        os.makedirs(directory)

    dataset_cfg = cfg['data']['train']['dataset']['kwargs']['dataset']
    start_time = time.time()

    if os.path.exists(length_path):
        print(f"{length_path} exists.")
    else:
        tokenizer_cfg = cfg['tokenizer']
        tokenizer = build_tokenizer(tokenizer_cfg)
        dataset = build_dataset(dataset_cfg, tokenizer)
        dataset_size = len(dataset)
        indexes = list(range(dataset_size))
        dic = Manager().dict()
        # with Pool(args.worker) as p:
        #     p.map(process, indexes[:])
        with Pool(args.worker) as p:
            r = list(tqdm(p.imap(process_sample_info, indexes), total=dataset_size, desc="Processing items"))
        lengths = [dic[idx] for idx in indexes[:]]
        # np.save(length_path, lengths)

        with open(length_path, 'wb') as f:
            pickle.dump(lengths, f)

        end_time = time.time()
        print(f"time: {end_time - start_time}")
