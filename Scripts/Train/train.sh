#!/bin/bash
# 脚本保存为 run_pipeline.sh
# 赋予执行权限: chmod +x run_pipeline.sh
# 执行: ./run_pipeline.sh --prompt [understanding | transcribe | classify] --device [ 0 | 1 | ...] 
#                       --normalize [standard | l2 | none] --hidden_type [mean_pooling | last_hidden]
#                       --random_sample

# 出错时立即退出
set -e

ARGS="$@"

# echo "preprocessing data..."

# python3 /mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/Scripts/Data/merge_submissions.py
# python3 /mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/dataset_preprocess.py

# echo "getting hidden states and concept scores for training..."
# python3 /mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/get_training_hiddens.py $ARGS
# python3 /mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/get_concept_scores.py $ARGS

echo "training..."
# python3 /mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/train_ODL.py $ARGS
python3 /mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/Scripts/Train/train_FL.py $ARGS

echo "evaluating..."
python3 /mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/Scripts/Evaluate/ours_hidden.py $ARGS

echo "all tasks completed"
