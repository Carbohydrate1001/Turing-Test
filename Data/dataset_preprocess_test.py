import json

# 输入和输出文件路径
input_file = '/mnt/data6t/ruiyu/jiabao/TuringTest/Data/test/complete_hard.json'
output_file = '/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/eval_test_hard_dataset.jsonl'

# 读取原始JSON数据
with open(input_file, 'r', encoding='utf-8') as f:
    data = json.load(f)

# 处理数据并写入JSONL
with open(output_file, 'w', encoding='utf-8') as out_f:
    for item in data:
        # 构建audio路径
        audio_path = f"/mnt/data6t/ruiyu/jiabao/TuringTest/Data/test/audio/{item['name']}"
        
        # 根据type设置标签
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
            continue  # 跳过其他类型
        
        # 创建输出对象
        output_obj = {
            "audio": audio_path,
            "label": label,
            "label_text": label_text
        }
        
        # 写入JSONL文件
        out_f.write(json.dumps(output_obj, ensure_ascii=False) + '\n')

print(f"处理完成！共处理 {len(data)} 条数据，输出文件: {output_file}")