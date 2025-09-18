import os
import json

models = ["xunfei","gemini","gpt","qwen","tongyi","kimi","claude","hindi","glm","hunyuan","doubao"]
"""value_template = {
  "evidence": {
    "记忆一致性": None,
    "逻辑连贯性": None,
    "读音正确性": None,
    "多语言混杂": None,
    "语言不精确性": None,
    "填充词使用": None,
    "隐喻与语用用意": None,
    "节奏": None, 
    "语调": None, 
    "重读": None, 
    "辅助性发声": None, 
    "微生理杂音": None, 
    "发音不稳定性": None, 
    "口音": None, 
    "谄媚现象": None, 
    "书面化表达": None, 
    "语义层面": None, 
    "声学层面": None
  },
  "final_result": None
}"""

def is_accurate(audio_name,content):
    model_name = audio_name[:-4].split("_")[-1]
    if model_name not in models and (content =="👤 人类" or content=="👤 Human") or model_name in models and (content =="🤖 机器人" or content=="🤖 AI"):
        if content=="👤 人类" or content=="👤 Human":
            return True,"False"
        else:
            return True,"True"
    return False,None

def read_all_json_files(directory_path):
    """
    读取指定目录下所有JSON文件的内容，并以列表形式返回。
    """
    json_data_list = []
    # 遍历目录里的所有文件和文件夹
    for filename in os.listdir(directory_path):
        # 组成文件的完整路径
        file_path = os.path.join(directory_path, filename)
        
        # 判断是不是json
        if os.path.isfile(file_path) and filename.endswith('.json'):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    json_data_list.append((data, filename)) # 这里保留文件名哦！
            except json.JSONDecodeError:
                print(f"文件 '{filename}' 不是有效的JSON格式，跳过")
            except Exception as e:
                print(f"读取文件 '{filename}' 时发生了一些问题：{e}")
                
    return json_data_list

# --- 你的原始路径设置 ---
directory_path = "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/train/input/submissions"
audio_root_path = "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/train/input/audio"
json_template_path = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/template/submission_template.json"
output_directory = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/template"

json_list = read_all_json_files(directory_path)

os.makedirs(output_directory, exist_ok=True) # 如果目录不存在就创建它
processed_json_objects = [] # 用一个新名字来表示处理后的列表
for original_json_data, original_filename in json_list:
    for result in original_json_data["results"]: # 使用原始的 JSON 数据
        with open(json_template_path, 'r', encoding='utf-8') as f:
            single_json = json.load(f) # 复制模板
        audio_path = audio_root_path +"/"+ os.path.basename(result["audio_file"])
        single_json["audios"] = [audio_path]
        
        value ={"evidence":{}, "final_result":None}
        
        try:
            for feature_group, feature_content in result["selections"].items():
                if isinstance(feature_content, dict):
                    for k, v in feature_content.items():
                        if "：" in k:
                            dimension_name = k.split("：")[0]
                        else:
                            dimension_name = k.split(":")[0]
                        value["evidence"][dimension_name] = v
                
            content = result["selections"]
            flag, choice =is_accurate(os.path.basename(result["audio_file"]),content["final_choice"])
            if flag:
                value["final_result"] = choice
                single_json["conversations"][2]["value"] = json.dumps(value, indent=4, ensure_ascii=False)
                processed_json_objects.append(single_json)
        except:
            break
        
    
# --- 保存处理后的数据 ---
output_file_path = os.path.join(output_directory, "train_dataset.json") 

try:
    with open(output_file_path, "w", encoding="utf-8") as f:
        json.dump(processed_json_objects, f, indent=4, ensure_ascii=False)

    print(f"处理后的数据已经成功保存到 '{output_file_path}' 文件！")

except IOError as e:
    print(f"保存文件 '{output_file_path}' 的时候出错了呢：{e}")
except Exception as e:
    print(f"保存文件 '{output_file_path}' 时发生了一个意外的错误：{e}")

print("\n所有JSON文件都处理完成")

