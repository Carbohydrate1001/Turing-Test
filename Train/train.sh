#!/bin/bash
# 脚本保存为 run_pipeline.sh
# 赋予执行权限: chmod +x run_pipeline.sh
# 执行: ./run_pipeline.sh

# 出错时立即退出
set -e

# 第一步：数据预处理
echo "运行 dataset_preprocess_train.py..."
python3 /mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/dataset_preprocess_test.py
python3 /mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/dataset_preprocess_train.py

echo "运行 get_qwen_outputs.py..."
python3 /mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/get_qwen_outputs.py

echo "运行 get_concept_scores.py..."
python3 /mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/get_concept_scores.py

echo "运行 train_ODL.py..."
python3 /mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/train_ODL.py

echo "全部任务完成 ✅"
