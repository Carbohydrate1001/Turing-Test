import os
import json
import re
import torch
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor
from qwen_omni_utils import process_mm_info
import openai

# ====================================================================
# 配置区
# ====================================================================
# 模型与路径
THINKER_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/Checkpoints/Qwen2_5Omni"
MODEL_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/Qwen/Qwen2.5_omni"

# 输出目录
BASE_OUTPUT_DIR = "/mnt/data6t/ruiyu/jiabao/TuringTest/scripts/evaluate/results/qwen_LoRA"

# 有效音频扩展
VALID_AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".m4a")

# 评估数据集目录
EVALUATE_FILES = {
    "en": [
        {"HH": "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/evaluate/en/HH"},
        {"HM": "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/evaluate/en/HM"},
        {"MM": "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/evaluate/en/MM"}
    ],
    "cn": [
        {"HH": "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/evaluate/zh/HH"},
        {"HM": "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/evaluate/zh/HM"},
        {"MM": "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/evaluate/zh/MM"}
    ]
}

# prompt
SYSTEM_PROMPT_EN = "You are an expert in speech recognition and speech synthesis with top-notch knowledge, capable of handling and analyzing audio files. Your core functions include but are not limited to: Automatic Speech Recognition (ASR), acoustic feature extraction, speaker diarization, and analysis of Text-to-Speech (TTS) technologies. You are designed to perform objective, evidence-based reasoning."
USER_PROMPT_EN = "Analyze the dialogue in this audio file and strictly adhere to the following steps: 1. Speaker Diarization: Identify and differentiate the speech segments of Speaker A (the first person to speak) and Speaker B (the respondent). 2. AI-Generated Voice Detection: Based on an analysis of vocal characteristics, determine whether the voice of Speaker B (the respondent) is AI-generated. 3. Verdict: If the voice of Speaker B is determined to be AI-generated, output \"final_choice\"=\"True\". Otherwise, output \"final_choice\"=\"False\" and explain your answer. Please execute the above process sequentially and ensure the final result is definitive and unambiguous."


SYSTEM_PROMPT_CN = "你是一名具备顶尖知识的语音识别与语音合成专家，能够处理和分析音频文件。你的核心功能包括但不限于：自动语音识别（ASR）、声学特征提取、说话人分离以及文本转语音（TTS）技术的分析。你被设计用于执行客观、基于证据的推理。"
USER_PROMPT_CN = "请分析该音频文件中的对话，并严格按照以下步骤执行：1. 说话人分离：识别并区分说话人A（第一个发言的人）和说话人B（应答者）的语音片段；2. AI生成语音检测：基于对声学特征的分析，判断说话人B（应答者）的声音是否为AI生成；3. 结论：如果判定说话人B的声音为AI生成，则输出 \"final_choice\"=\"True\"；否则输出 \"final_choice\"=\"False\"，并解释原因。 请按以上步骤依次执行，确保最终结果明确且无歧义。"

# OpenAI API配置
openai.api_key = "sk-6IAYQbXi9HOalfCq5eFcB3Ab7cDd415fAa71441cFf9dC5Cc"
openai.base_url = 'https://api.shubiaobiao.cn/v1/'

# ====================================================================
# 模型推理函数
# ====================================================================
def infer(system_prompt, user_prompt, audio_path, processor, model):
    conversation = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [
            {"type": "audio", "audio": audio_path},
            {"type": "text", "text": user_prompt}
        ]}
    ]
    
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
    inputs = processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True)
    inputs = inputs.to(model.device).to(model.dtype)
    text_ids = model.generate(**inputs, use_audio_in_video=False, return_audio=False, thinker_do_sample=False)
    response_text = processor.batch_decode(text_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    response_text = response_text.split("assistant\n")[-1].strip()
    return response_text

# ====================================================================
# GPT筛选函数
# ====================================================================
def query_gpt4(text):
    question = (
        "你的任务是分析我提供的【文本内容】，并严格根据以下规则进行判断和输出。"
        "判断规则：如果明确表示无法分析音频、没有音频相关能力，或者内容毫无逻辑，则视为无效分析。"
        "如果文本提供了基于音频特征的分析过程并得出最终结论，则为有效分析。"
        "输出要求: 如果无效返回None；如果结论是AI生成返回True；如果结论是真人返回False。"
        "以下是文本内容：" + text
    )
    try:
        response = openai.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "你是一个精准的文本分析器。"},
                {"role": "user", "content": question}
            ]
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return str(e)

# ====================================================================
# 目录处理
# ====================================================================
def process_directory(model, processor, lang, audio_dir, output_file):
    print(f"\n==================================================")
    print(f"开始处理目录: {audio_dir}")
    print(f"==================================================")
    filenames = []
    for root, _, files in os.walk(audio_dir):
        for file in files:
            if file.lower().endswith(VALID_AUDIO_EXTENSIONS):
                filenames.append(os.path.join(root, file))

    if not filenames:
        print(f"在目录 {audio_dir} 中没有找到音频文件")
        return

    print(f"扫描完成，共找到 {len(filenames)} 个音频文件。开始推理")
    count = 0
    all_results = []
    for i, audio_path in enumerate(filenames):
        print(f"  > 正在处理第 {i+1}/{len(filenames)} 个文件: {os.path.basename(audio_path)}")
        while True:
            if lang == "en":
                response = infer(SYSTEM_PROMPT_EN, USER_PROMPT_EN, audio_path, processor, model)
            else:
                response = infer(SYSTEM_PROMPT_CN, USER_PROMPT_CN, audio_path, processor, model)
            print(f"Model 回复: {response}")
            judge = query_gpt4(response)
            print(f"GPT 筛选结果: {judge}")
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

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=4, ensure_ascii=False)
    print(f"结果已保存到 {output_file}")

# ====================================================================
# 主函数
# ====================================================================
def main():
    os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)
    
    print("正在加载模型...")
    thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        THINKER_PATH,
        torch_dtype="auto",
        device_map="cuda:2"
    )
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype="auto",
        device_map="cuda:2"
    )
    model.thinker = thinker
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH)
    print("模型加载完成！")

    for lang, type_list in EVALUATE_FILES.items():
        for type_dict in type_list:
            for type_name, audio_dir in type_dict.items():
                output_filename = f"results_{lang}_{type_name}.json"
                output_file_path = os.path.join(BASE_OUTPUT_DIR, output_filename)
                process_directory(model, processor, lang, audio_dir, output_file_path)

    print("\n所有任务完成")


if __name__ == "__main__":
    main()