ROOT=/path/to/repo

export PYTHONPATH=$ROOT:$ROOT/llm/utils/tools:$DS:$PYTHONPATH


python $ROOT/tools/build_packed_length_bin.py \
    --config $1 
