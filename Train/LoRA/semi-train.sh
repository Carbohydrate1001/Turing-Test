#!/bin/bash

# 如果第一阶段训练失败了，脚本就会立刻停止，不会继续执行第二阶段，能节省时间和资源
set -e

# --- 第一阶段 无标签数据训练---
echo "===== 开始第一阶段训练... ====="
CUDA_VISIBLE_DEVICES=1,2,3 DISABLE_VERSION_CHECK=1 llamafactory-cli train /mnt/data6t/ruiyu/jiabao/TuringTest/scripts/train/test.yaml
echo "===== 第一阶段训练完成... ====="
#echo "---训练完成，正在合并权重 ---"
#python /mnt/data6t/ruiyu/jiabao/TuringTest/scripts/train/qwen_omni_merge.py merge_lora

# --- 第二阶段 有标签数据训练---
#echo "===== 第二阶段训练...====="
# CUDA_VISIBLE_DEVICES=6,7 DISABLE_VERSION_CHECK=1 llamafactory-cli train /workspace/Voice/lsp/Speech/TuringTest/scripts/train/data_json/train_stage_2/llama3_lora_sft.yaml
#echo "===== 所有训练都完成... ====="

