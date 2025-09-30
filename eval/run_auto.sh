#!/bin/bash

MODEL_DIR=$1
MODEL_NAME=$2
NODE=$3

sh run_server_sg.sh $MODEL_DIR
sleep 2m

master_ip=$(awk '/master-0/{print $1}' /etc/hosts | uniq)
local_ip=$(hostname -I | awk '{print $1}')

if [ "$master_ip" = "$local_ip" ]; then
  echo "Master Node $master_ip, Start Eval!!!"
  sh run_request_sg.sh $NODE $MODEL_NAME
else
  echo "Worker Node $local_ip, Wait Request!!!"
fi