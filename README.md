# Hierarchical Balance Packing: Towards Efficient Supervised Fine-tuning for Long-Context LLM

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![arXiv](https://img.shields.io/badge/HBP-2503.07680-b31b1b)](https://arxiv.org/abs/2503.07680)


[Yongqiang Yao*](https://github.com/yqyao), [Jingru Tan*](https://github.com/tztztztztz), [Kaihuan Liang*](), [Feizhao Zhang](), [Jiahao Hu](https://github.com/LitPrice), [Yazhe Niu](https://github.com/PaParaZz1), [Shuo Wu](), [Ruihao Gong📧](https://xhplus.github.io/), [Dahua Lin](https://scholar.google.com/citations?user=GMzzRRUAAAAJ&hl=en) , [Ningyi Xu📧](http://www.qingyuan.sjtu.edu.cn/a/xu-ning-yi-1.html)
(* denotes equal contribution, 📧 denotes corresponding author.)

This is the official implementation of our paper **[HBP](https://arxiv.org/abs/2503.07680)**.


## Overview

## ⚠️ Problem

![problem](./images/problem.png)

*Hybrid training with short + long sequences causes:*
- 🚨 **Workload imbalance** (padding waste, uneven device utilization)  
- 🚨 **Imbalanced attention computation** (short vs. long variance)  
- 🚨 **Wasted communication overhead** (short data forced into SP)  
- 🚨 **Training instability** (loss normalization bias)  


## 🛠️ HBP Framework

![framework](./images/framework.png)

*Key components of **Hierarchical Balance Packing (HBP):***
- 📦 **Hierarchical Packing Groups** (16K, 32K, 128K)  
- ⚖️ **Balanced Packing** (GreedyFill + attention-balanced batching)  
- 🔄 **Dynamic Training Pipeline** (adaptive SP + curriculum learning)  
- 📏 **Stable Loss Normalizer** (equal token contribution across batches)  



## ⚠️ Problem vs. 🛠️ Solution (HBP)

| Problem | HBP Solution |
|---------|--------------|
| **Workload imbalance**: Excessive padding in batches and uneven computation across devices | **Hierarchical Packing Groups**: Assigns data to multi-level groups (16K, 32K, 128K) with optimal configs |
| **Imbalanced attention computation**: Mixing short & long sequences causes high variance in attention cost | **Balanced Packing**: GreedyFill + attention-based batching to equalize computation load |
| **Wasted communication overhead**: Short data forced into costly sequence parallelism (SP) | **Optimized Grouping**: Short and long data trained in separate groups, reducing unnecessary SP communication |
| **Training instability**: Loss normalization biased by sequence length differences | **Stable Loss Normalizer + Curriculum Learning**: Equal token contribution and smooth transition from short to long sequences |

✨ **In short:** HBP combines **multi-level packing, balanced batching, adaptive SP, curriculum learning, and stable loss** to achieve up to **2.4× faster training** with no performance trade-off.



## Environment

```shell
pip install -r requirements.txt
```

## Train
Calculate sample info

```
# sample_info_path: ./cache/data_llama3_1_128k_info.pkl in config is the generate path
sh ./tools/cal_length.sh ./config/llama3_1_8b_128k_isf.yaml
```
Run ISF
```
sh ./scripts/train.sh ./config/llama3_1_8b_128k_isf.yaml 4
```
Run HBP
```
sh ./scripts/train.sh ./config/llama3_1_8b_128k_hbp.yaml 4
```
## Eval

We conducted a comprehensive evaluation
of the LLM’s performance using [OpenCompass](https://github.com/open-compass/opencompass/commit/0d26b348e419f691abc4fd66756db4182d0aecc0) for  general tasks and long-context tasks including MMLU, MMLU PRO, CMMLU, BBH, Math, GPQA Diamond, GSM8K, HellaSwag, MathBench, HumanEval, MBPP, IFEval, Drop, Ruler and NeedleBench.We use [LongBench-Cite](https://github.com/THUDM/LongCite) to measure the citation quality as well as response correctness in long-context QA scenarios and [LongBench-Write](https://github.com/THUDM/LongWriter) to measure the long output quality as well as the output length. 

### About opencompass
We use this [commit](https://github.com/open-compass/opencompass/commit/0d26b348e419f691abc4fd66756db4182d0aecc0) of opencompass for evaluation. First, you need to add the sglang API to opencompass/opencompass/models (in eval/sglang_api.py).

Then, use the evaluation scripts to start the service and perform the evaluation:
```
sh eval/run_auto.sh /path/to/model mode_name num_node
```
If you need to evaluate long texts, you will need to replace the config_filename in `run_request_sg.sh`.

## License

This repository is released under the [Apache-2.0](LICENSE) license.

## Acknowledgement

We learned a lot from the following projects when developing HBP.
- [DeepSpeed](https://github.com/microsoft/DeepSpeed.git)
- [Flash Attention 1&2](https://github.com/Dao-AILab/flash-attention)
- [Huggingface Transformers](https://github.com/huggingface/transformers.git)
- [EasyLLM](https://github.com/ModelTC/EasyLLM)
