import argparse
import json
import numpy as np
import os


def extract_concept_scores(input_json, output_dir):
    """从单个 *_dataset_complete.json 中提取 concept scores 并保存为 .npy"""
    base_name = os.path.basename(input_json).replace("_dataset_complete.json", "_concept_scores.npy")
    save_path = os.path.join(output_dir, base_name)

    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    all_scores = []

    for entry in data:
        if "conversations" not in entry:
            continue
        for item in entry["conversations"]:
            if item["from"] == "gpt":
                try:
                    gpt_value = json.loads(item["value"])
                except (json.JSONDecodeError, TypeError):
                    gpt_value = item["value"]

                if "evidence" not in gpt_value:
                    continue

                evidence = gpt_value["evidence"]
                scores = list(evidence.values())
                scores = np.array(scores, dtype=np.float32) - 1
                # scores = (scores - 1.0) / 4.0  # 线性映射到 [0,1]
                # 可以先不映射。序数回归需要映射到1, ...作为thresholds

                all_scores.append(scores)

    if len(all_scores) == 0:
        print(f"[警告] {input_json} 中未找到任何 scores")
        return

    all_scores = np.stack(all_scores, axis=0)
    np.save(save_path, all_scores)

    print(f"[完成] 保存 {input_json} → {save_path}, shape={all_scores.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json",
                        help="包含 train/val/test_dataset_complete.json 的目录")
    parser.add_argument("--output_dir", type=str, default="/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/concept_scores",
                        help="输出目录，保存 .npy 文件")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 要处理的文件
    target_files = [
        "train_dataset_complete.json",
        "val_dataset_complete.json",
        "test_dataset_complete.json",
    ]

    for fname in target_files:
        input_path = os.path.join(args.input_dir, fname)
        if not os.path.exists(input_path):
            print(f"[跳过] 未找到 {input_path}")
            continue
        extract_concept_scores(input_path, args.output_dir)
