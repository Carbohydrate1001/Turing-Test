import os
import torch
import librosa
from io import BytesIO
from urllib.request import urlopen
from IPython.display import Audio
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from qwen_omni_utils import process_mm_info

# ================================================================
# 1. 配置区域：修改为本地模型路径
# ================================================================
MODEL_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/Qwen/Qwen2.5_omni"
USE_AUDIO_IN_VIDEO = True  # 是否将音频视为视频的一部分处理

# ================================================================
# 2. 加载模型与处理器（本地优先）
# ================================================================
print("正在加载模型，请稍候...")
model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype="auto",
    device_map="cuda:1",
    #attn_implementation="flash_attention_2"
)
processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH)
model.disable_talker()

attributes = dir(model)

with open("model_methods.txt", "w", encoding="utf-8") as f:
    for attr in attributes:
        f.write(attr + "\n")

print("模型加载完成。")

# ================================================================
# 3. 推理函数
# ================================================================
def inference(audio_path, prompt, sys_prompt):
    messages1 = [
        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
        {"role": "user", "content": [
                {"type": "audio", "audio": audio_path},
                {"type": "text", "text": prompt},
            ]
        },
    ]
    
    messages2 = [
        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
        {"role": "user", "content": [
                {"type": "audio", "audio": audio_path},
                {"type": "text", "text": prompt},
            ]
        },
    ]
    
    messages = [messages1, messages2]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # print("text:", text)
    audios, images, videos = process_mm_info(messages, use_audio_in_video=True)
    inputs = processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True, use_audio_in_video=True)
    inputs = inputs.to(model.device).to(model.dtype)
    # inputs["input_ids"].shape = [1, 1276]
    # inputs["input_features"].shape = [1, 128, 30000]

    output = model.generate(**inputs, use_audio_in_video=True, return_audio=False, thinker_max_new_tokens=256, thinker_do_sample=False, return_dict_in_generate=True, output_hidden_states=True)
    hidden_states = output.hidden_states # hidden_states的shape为(256, 29, [1, 180, 3584])

    text = processor.batch_decode(output.sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return text

# ================================================================
# 4. 示例运行
# ================================================================
audio_path = "/mnt/data6t/ruiyu/jiabao/TuringTest/Data/train/input/audio/zx_sipei_train_T04_4_HH.wav"
prompt = "对音频中的对话内容进行转录"

response = inference(audio_path, prompt=prompt, sys_prompt="You are a speech recognition model.")
print(response[0])
