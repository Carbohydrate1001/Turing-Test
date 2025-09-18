import argparse
import os
import json
import torch
import numpy as np
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from datasets import load_dataset
from qwen_omni_utils import process_mm_info

parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", type=int, default=3)
parser.add_argument("--random_sample", action="store_true", help="是否使用随机采样")
parser.add_argument("--prompt", type=str, default="understanding", help="understanding | transcribe | classify")
parser.add_argument("--hidden_type", type=str, default="all_layers",
                    choices=["last_hidden", "mean_pooling", "first_hidden", "all_layers"])
parser.add_argument("--device", type=str, default="0")

MODEL_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/Qwen/Qwen2.5_omni"

def map_dataset(dataset, prompt_type="understanding"):
    def encode(e):
        if e["language"] == "en":
            if prompt_type == "understanding":
                sys_prompt = "You are an expert in accurately identifying and analyzing a wide range of acoustic and semantic features in conversational audio, including but not limited to speech intensity, intonation, speech rate, pauses, stress patterns, semantic content, emotional cues, and prosodic characteristics."
                prompt = "Collect and comprehensively interpret the acoustic and semantic features of the respondent (the second speaker) in the audio conversation."
            elif prompt_type == "transcribe":
                sys_prompt = "You are an expert in accurately identifying and analyzing a wide range of acoustic and semantic features in conversational audio, including but not limited to speech intensity, intonation, speech rate, pauses, stress patterns, semantic content, emotional cues, and prosodic characteristics."
                prompt = "Transcribe the spoken dialogue from the audio recording."
            elif prompt_type == "classify":
                sys_prompt = "You are an expert in accurately identifying and analyzing a wide range of acoustic and semantic features in conversational audio, including but not limited to speech intensity, intonation, speech rate, pauses, stress patterns, semantic content, emotional cues, and prosodic characteristics."
                prompt = "Collect and comprehensively interpret the acoustic and semantic features of the respondent (the second speaker) in the audio conversation. Then identify whether the second speaker is a human or a machine."
            else:
                raise ValueError("Unsupported prompt type")
        elif e["language"] == "cn":
            if prompt_type == "understanding":
                sys_prompt = "你是一名专家，能够准确识别和分析会话音频中的各种声学和语义特征，包括但不限于：语音强度、语调、语速、停顿、重音模式、语义内容、情绪线索和韵律特征。"
                prompt = "收集并全面解读音频对话中受访者（第二位说话者）的声学和语义特征。"
            elif prompt_type == "transcribe":
                sys_prompt = "你是一名专家，能够准确识别和分析会话音频中的各种声学和语义特征，包括但不限于：语音强度、语调、语速、停顿、重音模式、语义内容、情绪线索和韵律特征。"
                prompt = "将音频录音中的口语对话转写成文字。"
            elif prompt_type == "classify":
                sys_prompt = "你是一名专家，能够准确识别和分析会话音频中的各种声学和语义特征，包括但不限于：语音强度、语调、语速、停顿、重音模式、语义内容、情绪线索和韵律特征。"
                prompt = "收集并全面解读音频对话中受访者（第二位说话者）的声学和语义特征，并判断第二位说话者是人类还是机器。"
            else:
                raise ValueError("Unsupported prompt type")
        
        messages_json = json.dumps([
            {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
            {"role": "user", "content": [
                {"type": "audio", "audio": e["audio"]},
                {"type": "text", "text": prompt}
            ]}
        ])
        return {"messages": messages_json, "label": e["label"], "label_text": e["label_text"]}
    
    return dataset.map(encode, batched=False)

def collate_fn(batch):
    messages_batch = [json.loads(item["messages"]) for item in batch]
    labels = [item["label"] for item in batch]
    return messages_batch, labels

def extract_hidden_states(model, processor, dataloader, device, hidden_type, save_dir=None, split=None):
    """
    hidden_type:
      - last_hidden / mean_pooling / first_hidden: 返回 [num_samples, hidden_dim]
      - all_layers: 保存 [T, L, B, S, D] 到 npz 文件，避免 OOM
    """
    all_hidden = []
    batch_idx = 0
    with torch.no_grad():
        for messages_batch, labels in dataloader:
            text = processor.apply_chat_template(messages_batch, tokenize=False, add_generation_prompt=True)
            audios, images, videos = process_mm_info(messages_batch, use_audio_in_video=True)

            inputs = processor(
                text=text,
                audio=audios,
                images=images,
                videos=videos,
                return_tensors="pt",
                padding=True,
                use_audio_in_video=True,
            ).to(device)

            output = model.generate(
                **inputs,
                use_audio_in_video=True,
                return_audio=False,
                thinker_max_new_tokens=512,
                thinker_do_sample=args.random_sample,
                return_dict_in_generate=True,
                output_hidden_states=True,
            )

            hidden_states = output.hidden_states  # list of [T] -> each is list of [L] -> each [B, S, D]

            if hidden_type == "all_layers":
                # stack to [T, L, B, S, D]
                batch_hidden = np.stack(
                    [np.stack([layer.cpu().numpy() for layer in t_step], axis=0) for t_step in hidden_states],
                    axis=0
                )
                save_path = os.path.join(save_dir, f"{split}_batch{batch_idx}.npz")
                np.savez_compressed(save_path, hidden=batch_hidden)
                print(f"Saved batch {batch_idx} hidden states to {save_path}, shape={batch_hidden.shape}")
                batch_idx += 1
                continue  # 不累计到内存，直接下一 batch

            # 其他模式：先把每个 time step 取出
            last_time_step = hidden_states[-1]  # 取最后生成的 time step
            if hidden_type == "last_hidden":
                last_layer_hidden = last_time_step[-1][:, -1, :].to(torch.float32).cpu().numpy()
                all_hidden.append(last_layer_hidden)
            elif hidden_type == "mean_pooling":
                last_layer_states = torch.cat([layer[-1:, :, :] for layer in last_time_step], dim=0)  # [L, B, D]
                mean_pooled = last_layer_states.mean(dim=0)  # [B, D]
                all_hidden.append(mean_pooled.to(torch.float32).cpu().numpy())
            elif hidden_type == "first_hidden":
                first_layer_hidden = last_time_step[0][:, -1, :].to(torch.float32).cpu().numpy()
                all_hidden.append(first_layer_hidden)
            else:
                raise ValueError(f"Unsupported hidden_type: {hidden_type}")

    if hidden_type != "all_layers":
        return np.concatenate(all_hidden, axis=0)
    return None

def main(args):
    DEVICE = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    
    save_dir = f"/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/Data/hidden_states/{args.hidden_type}_{args.prompt}_sample{args.random_sample}"
    os.makedirs(save_dir, exist_ok=True)
    
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype="auto",
        device_map=DEVICE
    )
    model.eval()
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH)

    data_files = {
        "train": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/Data/json/train_dataset.jsonl",
        "validation": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/Data/json/val_dataset.jsonl",
        "test": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/Data/json/test_dataset.jsonl",
    }
    dataset = load_dataset("json", data_files=data_files)

    for split in ["train", "validation", "test"]:
        print(f"Processing {split} dataset...")
        encoded_dataset = map_dataset(dataset[split], prompt_type=args.prompt)

        dataloader = torch.utils.data.DataLoader(
            encoded_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            collate_fn=collate_fn
        )

        hidden_states = extract_hidden_states(model, processor, dataloader, DEVICE,
                                              hidden_type=args.hidden_type,
                                              save_dir=save_dir, split=split)

        if hidden_states is not None:
            save_path = os.path.join(save_dir, f"{split}_data.npy")
            np.save(save_path, hidden_states)
            print(f"Saved {split} data to {save_path}, shape={hidden_states.shape}")
        else:
            print(f"Saved {split} hidden states by batch to {save_dir}")

if __name__ == "__main__":
    args = parser.parse_args()
    main(args)
