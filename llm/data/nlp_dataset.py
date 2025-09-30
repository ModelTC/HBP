import torch
from torch.utils.data import Dataset, ConcatDataset
import json
import random

from llm.utils.general.registry_factory import DATASET_REGISTRY
from llm.utils.tools.petrel_helper import PetrelHelper
from llm.utils.general.log_helper import default_logger as logger
from llm.models.hf_models.sequence import get_data_parallel_rank

from .nlp_transforms import build_transformer


IGNORE_INDEX = -100


@DATASET_REGISTRY.register('base_nlp_json')
class BaseNLPJsonDataset(Dataset):
    def __init__(self,
                 json_file,
                 tokenizer=None,
                 transformer=None,
                 json_type='all',
                 length=None):
        super(BaseNLPJsonDataset, self).__init__()
        if not isinstance(json_file, list):
            json_file = [json_file]
        if not isinstance(json_type, list):
            if isinstance(json_file, list):
                json_type = [json_type] * len(json_file)
            else:
                json_type = [json_type]
        self.metas = self.load_metas(json_file, json_type=json_type)
        if transformer is not None:
            # add datset handler in transform kwargs in need of mosaic/mixup etc.
            for trans in transformer:
                if 'kwargs' in trans and trans['kwargs'].get('with_tokenizer', False):
                    trans['kwargs']['tokenizer'] = tokenizer
                    trans['kwargs'].pop('with_tokenizer')
            self.transformer = build_transformer(transformer)
        else:
            self.transformer = None

        if length is not None:
            import pickle
            with open(length, 'rb') as f:
                samples_info = pickle.load(f)
                
                length_list = []
                for sample in samples_info:
                    length_list.append(sample['token_num'])
                    
                self.num_samples = len(length_list)
                self.lengths = length_list
        else:             
            self.num_samples = len(self.metas)
            self.lengths = None

    def set_seed(self, seed):
        try:
            seed = seed + 3 * get_data_parallel_rank()
        except Exception:
            logger.info(f"Failed to set seed for PretrainBinDataset")
            pass
        random.seed(seed)

    def load_metas(self, json_files, json_type=['all']):
        metas = []
        for idx, json_file in enumerate(json_files):
            if json_type[idx] == 'all':
                temp = PetrelHelper.load_json(json_file)
                metas.extend(temp)
            elif json_type[idx] == 'line':
                with PetrelHelper.open(json_file) as f:
                    for i, line in enumerate(f):
                        meta = json.loads(line)
                        metas.append(meta)
                        if ((i + 1) % 1000 == 0):
                            logger.info('{} items of data have been loaded'.format(i + 1))
        return metas

    def _get_meta(self, idx):
        meta = self.metas[idx]
        if self.transformer is not None:
            meta = self.transformer(meta)
        return meta

    def get_meta(self, idx):
        meta = self._get_meta(idx)
        while meta is None:
            idx = (idx + 100) % len(self.metas)
            meta = self._get_meta(idx)
        return meta, idx

    def __getitem__(self, idx):
        meta, _ = self.get_meta(idx)
        return meta

    def __len__(self):
        """
        Returns dataset length
        """
        return len(self.metas)


def build_dataset(cfg_dataset, tokenizer):
    if isinstance(cfg_dataset, list):
        # ConcatDataset
        datasets = [build_dataset(cfg, tokenizer) for cfg in cfg_dataset]
        return ConcatDataset(datasets)
    if 'kwargs' not in cfg_dataset:
        cfg_dataset['kwargs'] = {}
    cfg_dataset['kwargs']['tokenizer'] = tokenizer
    return DATASET_REGISTRY.build(cfg_dataset)
