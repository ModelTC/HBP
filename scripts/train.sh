#!/bin/bash
set -x -e 

T=`date +%m%d%H%M`
ROOT=./

export PYTHONPATH=$ROOT:$ROOT/llm/utils/tools:$PYTHONPATH


echo "START TIME: $(date)"
MASTER_ADDR=$(awk '/worker-0/{print $1}' /etc/hosts | uniq)
#MASTER_ADDR=127.0.0.1
MASTER_PORT=6000
mkdir -p logs

GPUS_PER_NODE=8
NNODES=$2
config=$1

export LAUNCHER="python -u -m torch.distributed.run \
    --nproc_per_node $GPUS_PER_NODE \
    --nnodes $NNODES \
    --rdzv_endpoint $MASTER_ADDR:$MASTER_PORT \
    --rdzv_backend c10d \
    --max_restarts 0 \
    "

export CMD=" \
    $ROOT/llm/runners/hf_runner.py \
    --config $config \
    --launcher torch" 

echo $CMD

bash -c "$LAUNCHER $CMD" 2>&1 | tee logs/hf_train_$(basename $config).$3.log

echo "END TIME: $(date)"
