import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import json
import yaml
import torch
import numpy as np
from datasets import load_dataset
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from qwen_omni_utils import process_mm_info
from utils.prompts import PROMPTS

# Add parent directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Load parameters
parameter_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../utils/parameters.yaml")
with open(parameter_path, "r") as f:
    parameters = yaml.safe_load(f)

DEVICE = f"cuda:{parameters['device']}" if torch.cuda.is_available() else "cpu"
hidden_type = parameters["hidden_type"]
prompt_type = parameters["prompt"]
random_sample = parameters["random_sample"]
batch_size = parameters["extract_batch"]
seed = parameters["seed"]

BASE_PATH = parameters["base_path"]
SAVE_PATH = os.path.join(BASE_PATH, f"Data/hidden_states/{prompt_type}_{hidden_type}_sample{random_sample}/{seed}")
JSON_DIR = os.path.join(BASE_PATH, f"Data/json/{seed}")
MODEL_PATH = os.path.join(BASE_PATH, "models/Qwen2.5_omni")
os.makedirs(SAVE_PATH, exist_ok=True)

def map_dataset(dataset, prompt_type="understanding"):
    def encode(e):
        lang = e["language"]
        if lang not in PROMPTS or prompt_type not in PROMPTS[lang]:
            raise ValueError(f"Unsupported language {lang} or prompt {prompt_type}")
        sys_prompt = PROMPTS[lang][prompt_type]["system"]
        user_prompt = PROMPTS[lang][prompt_type]["user"]
        messages_json = json.dumps([
            {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
            {"role": "user", "content": [
                {"type": "audio", "audio": e["audio"]},
                {"type": "text", "text": user_prompt}
            ]}
        ])
        return {"messages": messages_json, "label": e["label"], "label_text": e["label_text"]}
    return dataset.map(encode, batched=False)


def collate_fn(batch):
    messages_batch = [json.loads(item["messages"]) for item in batch]
    labels = [item["label"] for item in batch]
    return messages_batch, labels


def extract_hidden_states(model, processor, dataloader):
    all_hidden_first, all_hidden_last = [], []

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
                use_audio_in_video=True
            ).to(DEVICE)

            output = model.generate(
                **inputs,
                use_audio_in_video=True,
                return_audio=False,
                thinker_max_new_tokens=512,
                thinker_do_sample=random_sample,
                return_dict_in_generate=True,
                output_hidden_states=True,
            )

            hidden_states = output.hidden_states

            first_layer_step0 = hidden_states[0][0]
            first_hidden = first_layer_step0.mean(dim=1).to(torch.float32).cpu().numpy()
            last_time_step = hidden_states[-1]
            last_hidden = last_time_step[-1][:, -1, :].to(torch.float32).cpu().numpy()
            all_hidden_first.append(first_hidden)
            all_hidden_last.append(last_hidden)

    return np.concatenate(all_hidden_first, axis=0), np.concatenate(all_hidden_last, axis=0)


def main():
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype="auto",
        device_map=DEVICE
    )
    model.eval()
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH)

    data_files = {
        "train": f"{JSON_DIR}/train_split.jsonl",
        "validation": f"{JSON_DIR}/validation_split.jsonl",
        "test": f"{JSON_DIR}/test_dataset.jsonl",
    }
    dataset = load_dataset("json", data_files=data_files)

    for split in ["train", "validation", "test"]:
        first_path = f"{SAVE_PATH}/{split}_first_mean.npy"
        last_path = f"{SAVE_PATH}/{split}_last_hidden.npy"
        if os.path.exists(first_path) and os.path.exists(last_path):
            print(f"[Skip] {split} hidden already exists: {first_path}, {last_path}")
            continue
        
        print(f"Processing {split} dataset...")
        encoded_dataset = map_dataset(dataset[split], prompt_type=prompt_type)

        dataloader = torch.utils.data.DataLoader(
            encoded_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            collate_fn=collate_fn
        )

        first_hidden, last_hidden = extract_hidden_states(model, processor, dataloader)
        np.save(first_path, first_hidden)
        np.save(last_path, last_hidden)
        print(f"[Saved] {split} hidden: {first_path} {last_path}, shapes={first_hidden.shape}, {last_hidden.shape}")


if __name__ == "__main__":
    main()