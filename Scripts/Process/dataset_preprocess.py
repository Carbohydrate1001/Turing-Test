import json
import os
import numpy as np

DIRECTORY = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/Data/json"
TEST_AUDIO_DIRECTORY = "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/test/audio"

"""
This script converts json files that contains train or evaluate dataset 
"""

def detect_language(filename: str) -> str:
    """根据文件名判断语言，返回 'en' 或 'cn'"""
    basename = os.path.basename(filename)
    if basename.startswith(("en", "dailytalk", "Ses")):
        return "en"
    return "cn"
 
def process_file(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []
    if isinstance(data, dict):
        data = [data]

    for item in data:
        audio_path = item.get("audios", [None])[0]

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
            "label_text": label_text,
            "language": detect_language(audio_path)
        })

    # 保存为 JSONL
    with open(output_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[预处理完成] 输出 {len(results)} 条样本到 {output_path}")

def split_datasets(jsonl_path, json_path, output_dir="./", seed=42):
    """同时划分 jsonl + json 成 8:2 两个子集"""
    # 读取 jsonl
    with open(jsonl_path, "r", encoding="utf-8") as f:
        data1 = [json.loads(line) for line in f]

    # 读取 json
    with open(json_path, "r", encoding="utf-8") as f:
        data2 = json.load(f)

    assert len(data1) == len(data2), "两个文件的样本数量不一致"
    n = len(data1)

    np.random.seed(seed)
    indices = np.arange(n)
    np.random.shuffle(indices)

    train_end = int(0.8 * n)
    train_idx = indices[:train_end]
    val_idx = indices[train_end:]

    splits = {
        "train": (train_idx, "train_dataset.jsonl", "train_dataset.json"),
        "val": (val_idx, "val_dataset.jsonl", "val_dataset.json"),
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
    print(f"训练集: {len(train_idx)}, 验证集: {len(val_idx)}")

if __name__ == "__main__":
    # ===== 处理训练数据 =====
    train_data_input_path = os.path.join(DIRECTORY, "template/train_dataset.json")
    train_data_output_path = os.path.join(DIRECTORY, "train_dataset.jsonl")
    
    process_file(train_data_input_path, train_data_output_path)
    
    split_datasets(
        jsonl_path=train_data_output_path,
        json_path=train_data_input_path,
        output_dir=DIRECTORY
    )
    
    # ===== 处理测试数据 =====
    test_data_input_path = os.path.join(DIRECTORY, "template/test_dataset.json")
    test_data_output_path = os.path.join(DIRECTORY, "test_dataset.jsonl")
    
    with open(test_data_input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    with open(test_data_output_path, 'w', encoding='utf-8') as out_f:
        for item in data:
            audio_path = os.path.join(TEST_AUDIO_DIRECTORY, item['name'])
            
            if item['type'] == 'HM':
                label = 1
                label_text = "machine"
            elif item['type'] == 'HH':
                label = 0
                label_text = "human"
            elif item['type'] == 'MM':
                label = 1
                label_text = "tts"
            else:
                continue
            
            output_obj = {
                "audio": audio_path,
                "label": label,
                "label_text": label_text,
                "language": detect_language(item['name'])
            }
            
            out_f.write(json.dumps(output_obj, ensure_ascii=False) + '\n')

    print(f"测试集处理完成。共处理 {len(data)} 条数据，输出到路径 {test_data_output_path}")
