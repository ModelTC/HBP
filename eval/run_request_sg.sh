# !/bin/bash
set -ex

ROOT=/path/to/opencompass
export PYTHONPATH=$ROOT:$PYTHONPATH
config_filename='eval_corebench_2409_chat_objective_sglang_m_auto'

node=$1
model_name=$2
time=$(date +"%Y%m%d_%H%M%S")
model_name="${model_name}_${time}"
mkdir -p results_logs

sed "s/<node>/${node}/g" ${config_filename}.py > $ROOT/configs/${config_filename}_${model_name}.py

cd $ROOT && python $ROOT/run.py $ROOT/configs/${config_filename}_${model_name}.py -r ${model_name}

python /path/to/summary_fix.py /path/to/opencompass/outputs/corebench_2409_objective/chat_objective/${model_name}/results/SglangmAPI 2>&1 | tee /path/to/results_logs/${config_filename}_${model_name}.log

rm $ROOT/configs/${config_filename}_${model_name}.py
