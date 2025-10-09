#!/bin/bash

# run ./pipeline.sh /YourLocalPath/STuring

set -e

ROOT_DIR=${1}

if [ -z "$ROOT_DIR" ]; then
  echo "Usage: $0 <root_dir>"
  exit 1
fi

echo "Using root directory: $ROOT_DIR"

echo "preprocessing data..."
python3 "$ROOT_DIR/Scripts/Process/dataset_preprocess.py"

echo "getting hidden states for training..."
python3 "$ROOT_DIR/Scripts/Process/get_hiddens.py"

echo "training..."
python3 "$ROOT_DIR/Scripts/Train/train_ODL.py"
python3 "$ROOT_DIR/Scripts/Train/train_FL.py"

echo "evaluating..."
python3 "$ROOT_DIR/Scripts/Evaluate/hidden_based.py"

echo "all tasks completed"
