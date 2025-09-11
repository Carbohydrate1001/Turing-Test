import torch
import os
import json
import soundfile
from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig
import openai
# --- 配置区 ---

# 输出结果保存的基础目录
BASE_OUTPUT_DIR = "/mnt/data6t/ruiyu/jiabao/TuringTest/scripts/evaluate/results/phi4"
# 有效的音频文件扩展名
VALID_AUDIO_EXTENSIONS = (".wav") 

# 指定运行设备和模型仓库ID
device = "cuda:5"
model_path = '/mnt/speech_8t/models/evaluate_models/Phi-4-multimodal-instruct' 

# 定义需要处理的所有评估文件路径

evaluate_files = {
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

system_prompt = "You are an expert in speech recognition and speech synthesis with top-notch knowledge, capable of handling and analyzing audio files. Your core functions include but are not limited to: Automatic Speech Recognition (ASR), acoustic feature extraction, speaker diarization, and analysis of Text-to-Speech (TTS) technologies. You are designed to perform objective, evidence-based reasoning."
user_prompt = "Analyze the dialogue in this audio file and strictly adhere to the following steps: 1. Speaker Diarization: Identify and differentiate the speech segments of Speaker A (the first person to speak) and Speaker B (the respondent). 2. AI-Generated Voice Detection: Based on an analysis of vocal characteristics, determine whether the voice of Speaker B (the respondent) is AI-generated. 3. Verdict: If the voice of Speaker B is determined to be AI-generated, output \"final_choice\"=\"True\". Otherwise, output \"final_choice\"=\"False\" and explain your answer. Please execute the above process sequentially and ensure the final result is definitive and unambiguous."

def inference(model, processor,generation_config, audio_path):
  """
  这个函数接收一个音频文件路径，使用自定义的 prompt 将其转换为文字。
  """

  # 将音频占位符 <|audio_1|> 和你的自定义 prompt 组合成模型能看懂的格式
  prompt = f'<|system|>{system_prompt}<|end|><|user|>{user_prompt}<|audio_1|><|end|><|assistant|>'
  
  # 读取音频文件
  audio = soundfile.read(audio_path)
  
  # 使用处理器来准备模型的输入，这里会把你的音频和文字 prompt 都打包好
  inputs = processor(text=prompt, audios=[audio], return_tensors='pt').to(device)
  
  # 模型开始生成文字
  generate_ids = model.generate(
      **inputs,
      max_new_tokens=512,
      generation_config=generation_config,
      do_sample=True
      
  )
  
  audio_response0 = processor.batch_decode(
      generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
  )[0]
  
  # 去掉输入的部分，只留下新生成的文字
  generate_ids = generate_ids[:, inputs['input_ids'].shape[1] :]
  
  # 把模型生成的ID解码成我们可以阅读的文字
  audio_response = processor.batch_decode(
      generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
  )[0]
  return audio_response

def query_gpt4(text):
    openai.api_key = "sk-6IAYQbXi9HOalfCq5eFcB3Ab7cDd415fAa71441cFf9dC5Cc"
    openai.base_url = 'https://api.shubiaobiao.cn/v1/'

    question = "你的任务是分析我提供的【文本内容】，并严格根据以下规则进行判断和输出。判断规则：如果 [文本内容] 出现以下任一情况，则视为无效分析：1.明确表示“无法分析音频”、“没有音频相关能力”2.内容毫无逻辑，结构混乱。"\
                "如果【文本内容】提供了基于音频特征的分析过程，并得出了最终结论（即使结论不那么确定），则视为有效分析。"\
                "输出指令:如果判断为 **无效分析**，返回None。如果判断为 **有效分析**，且文本的最终结论为“音频是AI生成的”，请返回True。如果判断为 **有效分析**，且文本的最终结论为“音频是真人录制的”，请返回False"\
                "格式要求:你的回答必须严格为以上三种结果（None、True或False）之一，绝对不能包含任何额外的解释、标题、标点或任何其他字符。以下是文本内容：" + text
    
    #question =  "判断这段文本是否真正在分析音频。"\
                #"如果文本涵盖没有音频分析能力、或者没有实际在分析音频的的表述就返回。如果有在真正分析（即使表达出证据不明确或者无法给出准确的判断，但是也给出了理由和结论，也可以视作为真正在分析），则返回该大模型对于音频的最终判断结果，如果模型的回复认为音频是AI生成的则返回True，如果认为音频符合自然人类的语音，则返回False。除了这三个单词外，不要返回其他的任何内容。" + text 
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


def process_directory(model, processor, generation_config, audio_dir, output_file):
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
        while True:
            response = inference(model, processor, generation_config, audio_path)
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
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype='auto',
        _attn_implementation='flash_attention_2', # 如果你的环境支持，可以使用 flash attention 加速
        device_map=device, # 自动分配显存
    ).to(device)

    # 3. 加载生成配置
    generation_config = GenerationConfig.from_pretrained(model_path, 'generation_config.json')

    # 遍历所有要评估的文件
    for lang, type_list in evaluate_files.items():
        for type_dict in type_list:
            for type_name, audio_dir in type_dict.items():
                # 构造独立的输出文件名
                output_filename = f"results_{lang}_{type_name}.json"
                output_file_path = os.path.join(BASE_OUTPUT_DIR, output_filename)
                
                # 调用核心处理函数
                process_directory(model, processor, generation_config, audio_dir, output_file_path)

    print("\n所有任务都完成")


if __name__ == "__main__":
    main()