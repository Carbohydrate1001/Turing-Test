#!/bin/bash

# 训练脚本路径
TRAIN_SCRIPT="/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/Scripts/Train/train_ODL.py"

# 基础参数
DATASET="Conversation"
PROMPT="understanding"
HIDDEN_TYPE="first_hidden"
DEVICE="2"
BATCH_SIZE=64
EPOCHS=2000
LR=1e-4
DROPOUT=0.1

# 生成1到30的scale值，步长0.5
for scale in $(seq 1 1 20 | tr ',' '.')
do
    echo "=============================================="
    echo "Running training with scale: $scale"
    echo "=============================================="
    
    # 运行训练命令
    python $TRAIN_SCRIPT \
        --dataset $DATASET \
        --odl_batch_size $BATCH_SIZE \
        --device $DEVICE \
        --prompt $PROMPT \
        --hidden_type $HIDDEN_TYPE \
        --epochs $EPOCHS \
        --lr $LR \
        --dropout $DROPOUT \
        --scale $scale
    
    # 等待一段时间再运行下一个（可选）
    # sleep 2
    
    echo "Completed training with scale: $scale"
    echo ""
done

echo "All training experiments completed!"