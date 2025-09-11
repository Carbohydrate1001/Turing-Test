import os
import json
import base64
from openai import OpenAI
import openai

# --- 配置区 ---
BASE_OUTPUT_DIR = "/mnt/data6t/ruiyu/jiabao/TuringTest/scripts/evaluate/results/test"
VALID_AUDIO_EXTENSIONS = (".wav",)

client = OpenAI(
    api_key="sk-6IAYQbXi9HOalfCq5eFcB3Ab7cDd415fAa71441cFf9dC5Cc",
    base_url="https://api.shubiaobiao.cn/v1/"
)

evaluate_files = {
    "en": [
        {"HH": "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/evaluate/en/HH/en_test_HH"},
        {"HM": "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/evaluate/en/HM/en_test_HM_wav"},
        {"MM": "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/evaluate/en/MM/en_test_MM_wav"}
    ],
    "cn": [
        {"HH": "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/evaluate/zh/HH/zh_test_HH"},
        {"HM": "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/evaluate/zh/HM/zh_test_HM_wav"},
        {"MM": "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/evaluate/zh/MM/zh_test_MM_final"}
    ]
}

# --- 工具函数 ---
def encode_audio_to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def inference(audio_path):
    """
    调用 gpt-4o-audio-preview 对音频进行检测，返回原始大模型输出（可能较长）
    """
    try:
        audio_b64 = encode_audio_to_base64(audio_path)

        response = client.chat.completions.create(
            model="gpt-4o-audio-preview",
            modalities=["text"],
            # audio={"voice": "alloy", "format": "wav"},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Analyze the dialogue in this audio file and strictly adhere to the following steps: "
                                                 "1. Speaker Diarization: Identify and differentiate the speech segments of Speaker A (the first person to speak) and Speaker B (the respondent). "
                                                 "2. AI-Generated Voice Detection: Based on an analysis of vocal characteristics, determine whether the voice of Speaker B (the respondent) is AI-generated. "
                                                 "3. Verdict: If the voice of Speaker B is determined to be AI-generated, output \"final_choice\"=\"True\". Otherwise, output \"final_choice\"=\"False\". "
                                                 "Please execute the above process sequentially and ensure the final result is definitive and unambiguous."},
                        {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}}
                    ]
                }
            ]
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error: {str(e)}"


def query_gpt4(text):
    openai.api_key = "sk-6IAYQbXi9HOalfCq5eFcB3Ab7cDd415fAa71441cFf9dC5Cc"
    openai.base_url = "https://api.shubiaobiao.cn/v1/"

    question = "你的任务是分析我提供的【文本内容】，并严格根据以下规则进行判断和输出。判断规则：" \
               "如果 [文本内容] 出现以下任一情况，则视为无效分析：" \
               "1. 明确表示“无法分析音频”、“没有音频相关能力” " \
               "2. 内容毫无逻辑，结构混乱。" \
               "如果【文本内容】提供了基于音频特征的分析过程，并得出了最终结论（即使结论不那么确定），则视为有效分析。" \
               "输出指令：" \
               "如果判断为 **无效分析**，返回None。" \
               "如果判断为 **有效分析**，且文本的最终结论为“音频是AI生成的”，请返回True。" \
               "如果判断为 **有效分析**，且文本的最终结论为“音频是真人录制的”，请返回False。" \
               "格式要求: 你的回答必须严格为以上三种结果（None、True或False）之一，绝对不能包含任何额外的解释、标题、标点或任何其他字符。" \
               "以下是文本内容：" + text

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
        return f"Error: {str(e)}"


def process_directory(audio_dir, output_file):
    print(f"\n==================================================")
    print(f"开始处理目录: {audio_dir}")

    filenames = []
    for root, _, files in os.walk(audio_dir):
        for file in files:
            if file.lower().endswith(VALID_AUDIO_EXTENSIONS):
                filenames.append(os.path.join(root, file))

    if not filenames:
        print(f"在目录 {audio_dir} 中没有找到任何音频文件")
        return

    print(f"扫描完成，共找到 {len(filenames)} 个音频文件。开始推理")

    all_results = []
    for i, audio_path in enumerate(filenames):
        raw_output = inference(audio_path)
        print(raw_output)
        
        judge = query_gpt4(raw_output)
        print(judge)

        all_results.append({
            "audio_file": audio_path,
            "final_choice": judge,
            "raw_output": raw_output
        })

    print(f"\n目录 {os.path.basename(audio_dir)} 处理完毕！结果正在保存到 {output_file} ...")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4, ensure_ascii=False)
    print(f"保存成功")


def main():
    os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)

    for lang, type_list in evaluate_files.items():
        for type_dict in type_list:
            for type_name, audio_dir in type_dict.items():
                output_filename = f"results_{lang}_{type_name}.json"
                output_file_path = os.path.join(BASE_OUTPUT_DIR, output_filename)
                process_directory(audio_dir, output_file_path)

    print("\n所有任务都完成")


if __name__ == "__main__":
    main()
