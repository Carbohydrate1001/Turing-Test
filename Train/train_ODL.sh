#!/bin/bash

# 训练脚本路径
TRAIN_SCRIPT="/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/train_ODL.py"

# 基础参数
DATASET="Conversation"
TRAIN_SCORES="/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/concept_scores/train_concept_scores.npy"
VAL_SCORES="/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/concept_scores/val_concept_scores.npy"
SAVE_DIR="/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/ODL_checkpoints"
BATCH_SIZE=64
EPOCHS=500
LR=1e-4
DROPOUT=0.1
POOLING="mean"
NORMALIZE="standard"

# 生成1到30的scale值，步长0.5
for scale in $(seq 1 1 20 | tr ',' '.')
do
    echo "=============================================="
    echo "Running training with scale: $scale"
    echo "=============================================="
    
    # 运行训练命令
    python $TRAIN_SCRIPT \
        --dataset $DATASET \
        --train_scores $TRAIN_SCORES \
        --val_scores $VAL_SCORES \
        --save_dir "${SAVE_DIR}/scale_${scale}" \
        --batch_size $BATCH_SIZE \
        --epochs $EPOCHS \
        --lr $LR \
        --dropout $DROPOUT \
        --pooling $POOLING \
        --normalize $NORMALIZE \
        --scale $scale
    
    # 等待一段时间再运行下一个（可选）
    # sleep 2
    
    echo "Completed training with scale: $scale"
    echo ""
done

echo "All training experiments completed!"