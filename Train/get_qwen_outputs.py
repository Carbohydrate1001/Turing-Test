import argparse
import os
import json
import torch
import numpy as np
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from datasets import load_dataset
from qwen_omni_utils import process_mm_info

MODEL_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/Qwen/Qwen2.5_omni"
SAVE_DIR = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/pooling_hidden_states_understanding_sampleTrue"

os.makedirs(SAVE_DIR, exist_ok=True)

def map_dataset(dataset, prompt_type="understanding"):
    if prompt_type == "understanding":
        sys_prompt = "You are an expert in accurately identifying and analyzing a wide range of acoustic and semantic features in conversational audio, including but not limited to speech intensity, intonation, speech rate, pauses, stress patterns, semantic content, emotional cues, and prosodic characteristics."
        prompt = "Collect and comprehensively interpret the acoustic and semantic features of the respondent (the second speaker) in the audio conversation."
    elif prompt_type == "transcribe":
        sys_prompt = "You are an expert in accurately identifying and analyzing a wide range of acoustic and semantic features in conversational audio, including but not limited to speech intensity, intonation, speech rate, pauses, stress patterns, semantic content, emotional cues, and prosodic characteristics."
        prompt = "Transcribe the spoken dialogue from the audio recording."
    elif prompt_type == "classify":
        sys_prompt = "You are an expert in accurately identifying and analyzing a wide range of acoustic and semantic features in conversational audio, including but not limited to speech intensity, intonation, speech rate, pauses, stress patterns, semantic content, emotional cues, and prosodic characteristics."
        prompt = "Collect and comprehensively interpret the acoustic and semantic features of the respondent (the second speaker) in the audio conversation. Then identify whether it's a human or a machine."
    else:
        raise ValueError("Unsupported prompt type")

    def encode(e):
        messages_json = json.dumps([
            {
                "role": "system", 
                "content": [{"type": "text", "text": sys_prompt}]
            },
            {
                "role": "user", 
                "content": [
                    {"type": "audio", "audio": e["audio"]},
                    {"type": "text", "text": prompt}
                ]
            }
        ])
        return {"messages": messages_json, "label": e["label"]}
    
    encoded_dataset = dataset.map(encode, batched=False)
    return encoded_dataset

# === 严格复用你代码里的 collate_fn 逻辑 ===
def collate_fn(batch):
    messages_batch = [json.loads(item["messages"]) for item in batch]
    labels = [item["label"] for item in batch]  # 保留标签，方便后续对齐
    return messages_batch, labels

def extract_hidden_states(model, processor, dataloader, device, output_mode="last_hidden"):
    all_hidden = []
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
                thinker_do_sample=True,
                return_dict_in_generate=True,
                output_hidden_states=True,
            )
            hidden_states = output.hidden_states

            if output_mode == "last_hidden":
                # 当前逻辑：最后一层、最后一个 token
                last_layer_hidden = hidden_states[-1][-1][:, -1, :].to(torch.float32).cpu().numpy()
            elif output_mode == "pooling":
                # 取最后一层的所有时间步最后一个 token
                last_layer_states = [hs[-1] for hs in hidden_states]   # list of [B, 1, D]
                last_layer_hidden = torch.cat(last_layer_states, dim=1)  # [B, T, D]
                mean_pooled = last_layer_hidden.mean(dim=1)              # [B, D]
                last_layer_hidden = mean_pooled.to(torch.float32).cpu().numpy()
            else:
                raise ValueError(f"Unsupported output_mode: {output_mode}")

            all_hidden.append(last_layer_hidden)

    # [num_samples, hidden_dim]
    return np.concatenate(all_hidden, axis=0)

def main(args):
    device = "cuda:5" if torch.cuda.is_available() else "cpu"
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype="auto",
        device_map=device
    )
    model.eval()
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH)

    data_files = {
        "train": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/train_dataset.jsonl",
        "validation": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/val_dataset.jsonl",
        "test": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/test_dataset.jsonl",
        "eval_test_complete": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/eval_test_complete_dataset.jsonl",
        "eval_test_eazy": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/eval_test_easy_dataset.jsonl",
        "eval_test_hard": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/eval_test_hard_dataset.jsonl"
    }
    dataset = load_dataset("json", data_files=data_files)

    # for split in ["train", "validation", "test", "eval_test"]:
    for split in ["eval_test_complete", "eval_test_eazy", "eval_test_hard"]:
        print(f"Processing {split} dataset...")
        encoded_dataset = map_dataset(dataset[split], prompt_type=args.prompt)

        # 构建 dataloader（不打乱顺序，保证和原始 label 对齐）
        dataloader = torch.utils.data.DataLoader(
            encoded_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            collate_fn=collate_fn
        )

        hidden_states = extract_hidden_states(model, processor, dataloader, device, args.output_mode)

        # 保存 hidden_states
        save_path = os.path.join(SAVE_DIR, f"{split}_hidden_states.npy")
        np.save(save_path, hidden_states)
        print(f"Saved {split} hidden states to {save_path}, shape={hidden_states.shape}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=3)
    parser.add_argument("--prompt", type=str, default="understanding", help="understanding | transcribe | classify")
    parser.add_argument("--output_mode", type=str, default="pooling",
                    choices=["last_hidden", "pooling"],
                    help="输出模式: last_hidden（默认） | pooling（时间步 mean pooling）")
    args = parser.parse_args()
    main(args)
