MODEL_DIR=$1
mkdir -p server_logs
local_ip=$(hostname -I | awk '{print $1}')

nohup python -m sglang.launch_server \
    --model $MODEL_DIR \
    --disable-radix \
    --enable-mla \
    --tp 8 \
    --trust-remote-code \
    --host 0.0.0.0 \
    --port 8080 \
    --chunked-prefill-size 8192 \
    --mem-fraction-static 0.7 \
    --disable-cuda-graph > server_logs/server_$local_ip.log &
