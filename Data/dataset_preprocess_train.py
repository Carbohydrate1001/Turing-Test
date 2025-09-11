import json
import argparse
import numpy as np
import os

DIRECTORY = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json"

def process_file(input_path, output_path):
    """将完整的 JSON 转换成 JSONL (只保留 audio + label)"""
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []

    if isinstance(data, dict):
        data = [data]

    for item in data:
        audio_path = item.get("audios", [None])[0]

        # 找到 GPT 回复
        gpt_conv = next((c for c in item["conversations"] if c["from"] == "gpt"), None)
        if gpt_conv is None:
            continue

        try:
            gpt_value = json.loads(gpt_conv["value"])
        except json.JSONDecodeError:
            print(f"跳过无效 gpt.value: {gpt_conv['value']}")
            continue

        final_result = gpt_value.get("final_result", None)
        if final_result is None:
            continue

        # 转成数字标签
        if str(final_result).lower() == "true":
            label = 1
            label_text = "machine"
        else:
            label = 0
            label_text = "human"

        results.append({
            "audio": audio_path,
            "label": label,
            "label_text": label_text
        })

    # 保存为 JSONL
    with open(output_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[预处理完成] 输出 {len(results)} 条样本到 {output_path}")


def split_datasets(jsonl_path, json_path, output_dir="./", seed=42):
    """同时划分 jsonl + json 成 7:2:1 三个子集"""
    # 读取 jsonl
    with open(jsonl_path, "r", encoding="utf-8") as f:
        data1 = [json.loads(line) for line in f]

    # 读取 json
    with open(json_path, "r", encoding="utf-8") as f:
        data2 = json.load(f)

    assert len(data1) == len(data2), "两个文件的样本数量不一致"
    n = len(data1)

    # 随机划分
    np.random.seed(seed)
    indices = np.arange(n)
    np.random.shuffle(indices)

    train_end = int(0.7 * n)
    val_end = int(0.9 * n)

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    splits = {
        "train": (train_idx, "train_dataset.jsonl", "train_dataset_complete.json"),
        "val": (val_idx, "val_dataset.jsonl", "val_dataset_complete.json"),
        "test": (test_idx, "test_dataset.jsonl", "test_dataset_complete.json"),
    }

    for split, (idx, jsonl_file, json_file) in splits.items():
        # 保存 jsonl
        with open(os.path.join(output_dir, jsonl_file), "w", encoding="utf-8") as f:
            for i in idx:
                f.write(json.dumps(data1[i], ensure_ascii=False) + "\n")

        # 保存 json
        with open(os.path.join(output_dir, json_file), "w", encoding="utf-8") as f:
            json.dump([data2[i] for i in idx], f, ensure_ascii=False, indent=2)

    print(f"[划分完成] 数据已保存到目录：{output_dir}")
    print(f"训练集: {len(train_idx)}, 验证集: {len(val_idx)}, 测试集: {len(test_idx)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=DIRECTORY)
    parser.add_argument("--output_dir", type=str, default=DIRECTORY)
    args = parser.parse_args()

    input_json = os.path.join(args.input, "dataset_complete.json")
    base_dir = args.output_dir
    os.makedirs(base_dir, exist_ok=True)

    # 目标 jsonl 文件（和输入在同一目录下）
    output_jsonl = os.path.join(base_dir, "dataset.jsonl")

    # 第一步：生成 dataset.jsonl
    process_file(input_json, output_jsonl)

    # 第二步：划分数据集
    split_datasets(
        jsonl_path=output_jsonl,
        json_path=input_json,
        output_dir=base_dir
    )
