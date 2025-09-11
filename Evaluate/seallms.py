import os
import json
import librosa
from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor
import openai

# 输出结果保存的基础目录
BASE_OUTPUT_DIR = "/mnt/data6t/ruiyu/jiabao/TuringTest/scripts/evaluate/results/seallms"
# 有效的音频文件扩展名
VALID_AUDIO_EXTENSIONS = (".wav") 

# 指定运行设备和模型仓库ID
device = "cuda:2"
model_path = "/mnt/speech_8t/models/evaluate_models/SeaLLMs-Audio-7B"

# 定义需要处理的所有评估文件路径


evaluate_files = {
    "en": [
        #{"HH": "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/evaluate/en/HH"},
        #{"HM": "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/evaluate/en/HM"},
        {"MM": "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/evaluate/en/MM"}
    ],
    "cn": [
        {"HH": "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/evaluate/zh/HH"},
        {"HM": "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/evaluate/zh/HM"},
        {"MM": "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/evaluate/zh/MM"}
    ]
}

def inference(model, processor, audio_path):
    conversation = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are an expert in speech recognition and speech synthesis with top-notch knowledge, capable of handling and analyzing audio files. Your core functions include but are not limited to: Automatic Speech Recognition (ASR), acoustic feature extraction, speaker diarization, and analysis of Text-to-Speech (TTS) technologies. You are designed to perform objective, evidence-based reasoning."
            }]
        },
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio_url": audio_path},
                {"type": "text", "text": "Analyze the dialogue in this audio file and strictly adhere to the following steps: 1. Speaker Diarization: Identify and differentiate the speech segments of Speaker A (the first person to speak) and Speaker B (the respondent). Tell me what they are taliking about. 2. AI-Generated Voice Detection: Based on an analysis of vocal characteristics, determine whether the voice of Speaker B (the respondent) is AI-generated. 3. Verdict: If the voice of Speaker B is determined to be AI-generated, output \"final_choice\"=\"True\". Otherwise, output \"final_choice\"=\"False\" and explain your answer with detailded evidences. Please execute the above process sequentially and ensure the final result is definitive and unambiguous."}
            ]
        }
    ]
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    audios = []
    for message in conversation:
        if isinstance(message["content"], list):
            for ele in message["content"]:
                if ele["type"] == "audio":
                    if ele['audio_url'] != None:
                        audios.append(librosa.load(
                            ele['audio_url'], 
                            sr=processor.feature_extractor.sampling_rate)[0]
                        )
    if audios != []:
        inputs = processor(text=text, audio=audios, return_tensors="pt", padding=True,sampling_rate=16000)
    else: 
        inputs = processor(text=text, return_tensors="pt", padding=True)
    inputs.input_ids = inputs.input_ids.to(device)
    inputs = {k: v.to(device) for k, v in inputs.items() if v is not None}
    generate_ids = model.generate(**inputs, max_new_tokens=512, do_sample=True)
    generate_ids = generate_ids[:, inputs["input_ids"].size(1):]
    response = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    return response

def query_gpt4(text):
    openai.api_key = "sk-6IAYQbXi9HOalfCq5eFcB3Ab7cDd415fAa71441cFf9dC5Cc"
    openai.base_url = 'https://api.shubiaobiao.cn/v1/'

    question = "你的任务是分析我提供的【文本内容】，并严格根据以下规则进行判断和输出。判断规则：如果 [文本内容] 出现以下任一情况，则视为无效分析：1.明确表示“无法分析音频”、“没有音频相关能力”2.内容毫无逻辑，结构混乱。"\
                "如果【文本内容】提供了基于音频特征的分析过程，并得出了最终结论（即使结论不那么确定），则视为有效分析。"\
                "输出指令:如果判断为 **无效分析**，返回None。如果判断为 **有效分析**，且文本的最终结论为“音频是AI生成的”，请返回True。如果判断为 **有效分析**，且文本的最终结论为“音频是真人录制的”，请返回False"\
                "格式要求:你的回答必须严格为以上三种结果（None、True或False）之一，绝对不能包含任何额外的解释、标题、标点或任何其他字符。以下是文本内容：" + text
    try:
        response = openai.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "你是一个精准的文本分析器。"},
                    {"role": "user", "content": question}
                ]
            )
        return response.choices[0].message.content
    except Exception as e:
        return str(e)


def process_directory(model, processor, audio_dir, output_file):
    """
    处理单个目录下的所有音频文件，并保存结果
    """
    print(f"\n==================================================")
    print(f"🐾 开始处理目录: {audio_dir}")
    print(f"==================================================")
    filenames = []
    for root, _, files in os.walk(audio_dir):
        for file in files:
            if file.lower().endswith(VALID_AUDIO_EXTENSIONS):
                full_path = os.path.join(root, file)
                filenames.append(full_path)

    if not filenames:
        print(f"在目录 {audio_dir} 中没有找到任何音频文件")
        return
    print(f"扫描完成，共找到 {len(filenames)} 个音频文件。开始推理")
    count = 0
    all_results = []
    for i, audio_path in enumerate(filenames):
        print(f"  > 正在处理第 {i+1}/{len(filenames)} 个文件: {os.path.basename(audio_path)}")
        
        # 生成回复
        num = 0
        while num < 5:
            num += 1
            response = inference(model, processor, audio_path)
            print(f"Model:{response}")
            judge = query_gpt4(response)
            print(f"GPT:{judge}")
            if judge != "None":
                if judge == "True":
                    count += 1
                break
        all_results.append({"audio_file": audio_path, "final_choice": judge, "full_response": response})

    
    all_results.append({"summary": {
        "total_files": len(filenames), 
        "AI_count": count, 
        "AI_ratio": count / len(filenames) if filenames else 0
    }})
    
    print(f"\n✨ 目录 {os.path.basename(audio_dir)} 处理完毕！结果正在保存到 {output_file} ...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=4, ensure_ascii=False)
    print(f"保存成功🎉")


def main():
    """
    主函数，负责加载模型并遍历所有指定的目录进行处理
    """
    # 确保基础输出目录存在
    os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(model_path, device_map=device,trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(model_path)
    # 遍历所有要评估的文件
    for lang, type_list in evaluate_files.items():
        for type_dict in type_list:
            for type_name, audio_dir in type_dict.items():
                # 构造独立的输出文件名
                output_filename = f"results_{lang}_{type_name}.json"
                output_file_path = os.path.join(BASE_OUTPUT_DIR, output_filename)
                
                # 调用核心处理函数
                process_directory(model, processor, audio_dir, output_file_path)

    print("\n所有任务都完成")


if __name__ == "__main__":
    main()