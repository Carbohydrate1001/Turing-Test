import argparse
import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from qwen_omni_utils import process_mm_info
import config as CFG
from modules import ODL

# ========== 配置 ==========
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser()
parser.add_argument("--dropout", type=float, default=0.1)
parser.add_argument("--dataset", type=str, default="Conversation")
parser.add_argument("--hidden_type", type=str, default="mean_pooling", choices=["mean_pooling", "last_hidden"])
parser.add_argument("--normalize", type=str, default="standard")
parser.add_argument("--use_sparse", action="store_true", help="是否使用稀疏权重")
parser.add_argument("--odl_batch_size", type=int, default=4)
parser.add_argument("--fl_batch_size", type=int, default=128)
parser.add_argument("--do_sample", action="store_true", help="是否采用随机采样")

# 模型与路径
MODEL_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/Qwen/Qwen2.5_omni"
ODL_CKPT_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/ODL_checkpoints/ODL_best.pt"
FL_MODEL_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/FL_checkpoints/"
OUTPUT_BASE = "/mnt/data6t/ruiyu/jiabao/TuringTest/scripts/evaluate/results/qwen"

system_prompt = "You are an expert in accurately identifying and analyzing a wide range of acoustic and semantic features in conversational audio, including but not limited to speech intensity, intonation, speech rate, pauses, stress patterns, semantic content, emotional cues, and prosodic characteristics."
user_prompt = "Collect and comprehensively interpret the acoustic and semantic features of the respondent (the second speaker) in the audio conversation."

processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH)

# 六组音频目录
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

# 有效音频扩展
VALID_AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".m4a")

# 构建新的collate函数，用于build_loaders进行批处理
def collate_fn(batch):
    # batch为一个len=batch_size的list，其中每一个item都是一个样本
    
    # messages_batch取出样本中的inputs部分，并获取messages构成messages list
    # 使用json，避免.map时被arrow强制统一格式
    messages_batch = [json.loads(item[0]["messages"]) for item in batch]
    # messages_batch = [item[0]["messages"] for item in batch]
    # scores_batch去除样本中的scores部分，构成scores list
    scores = torch.stack([torch.tensor(item[1]) for item in batch], dim=0)
    
    return messages_batch, scores

# ========== 工具函数 ==========
def get_group(score):
    if score in [1, 2]:
        return 1
    elif score == 3:
        return 2
    elif score in [4, 5]:
        return 3
    return 0

def is_nearby(pred, true, tolerance=1):
    if true == 1:
        return pred in [1, 2]
    elif true == 5:
        return pred in [4, 5]
    else:
        return abs(pred - true) <= tolerance

def extract_hidden_from_audio(audio_path, processor, model, pooling="mean_pooling"):
    conversation = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [
            {"type": "audio", "audio": audio_path},
            {"type": "text", "text": user_prompt}
        ]}
    ]
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
    inputs = processor(text=text, audio=audios, images=images, videos=videos,
                       return_tensors="pt", padding=True)
    inputs = inputs.to(model.device).to(model.dtype)

    with torch.no_grad():
        outputs = model(**inputs, thinker_max_new_tokens=256, thinker_do_sample=args.do_sample, output_hidden_states=True, return_dict=True)
        if pooling == "mean_pooling":
            hidden = outputs.hidden_states[-1].mean(dim=1).squeeze(0).cpu().numpy()
        else:
            hidden = outputs.hidden_states[-1][:, -1, :].squeeze(0).cpu().numpy()
    return hidden

def build_hidden_states_from_dir(audio_dir, processor, model, pooling="mean_pooling"):
    hidden_states = []
    filenames = []
    for root, _, files in os.walk(audio_dir):
        for file in files:
            if file.lower().endswith(VALID_AUDIO_EXTENSIONS):
                audio_path = os.path.join(root, file)
                hidden = extract_hidden_from_audio(audio_path, processor, model, pooling)
                hidden_states.append(hidden)
                filenames.append(audio_path)
    return np.array(hidden_states, dtype=np.float32), filenames

def get_concept_scores(hidden_states, target_layer, normalize_type="standard"):
    preds = []
    for hidden in hidden_states:
        hidden = torch.tensor(hidden).to(DEVICE)
        hidden = hidden.unsqueeze(0)
        
        if normalize_type == "standard":
            mean, std = hidden.mean(), hidden.std() + 1e-6
            hidden = (hidden - mean) / std
        
        with torch.no_grad():
            neg_log_likelihood, _, _ = target_layer(hidden)
            pred_label = torch.argmin(neg_log_likelihood, dim=2) + 1
            preds.append(pred_label.to(torch.float32).cpu().numpy())
    
    preds = np.vstack(preds)
    preds = torch.tensor(preds)
    preds = F.relu(preds)
    return preds

def evaluate_odl_predictions(preds, trues, concept_set):
    df = pd.DataFrame(preds.numpy(), columns=[f"pred_{c}" for c in concept_set])
    for i, c in enumerate(concept_set):
        df[f"true_{c}"] = trues[:, i] + 1

    pred_cols = [c for c in df.columns if c.startswith("pred_")]
    true_cols = ["true_" + c[len("pred_"):] for c in pred_cols]

    acc_per_column, group_acc_per_column, nearby_acc_per_column = {}, {}, {}
    for p, t in zip(pred_cols, true_cols):
        acc = (df[p] == df[t]).mean()
        acc_per_column[p[len("pred_"):]] = acc
        pred_groups = df[p].apply(get_group)
        true_groups = df[t].apply(get_group)
        group_acc = (pred_groups == true_groups).mean()
        group_acc_per_column[p[len("pred_"):]] = group_acc
        nearby_acc = np.mean([is_nearby(pred, true) for pred, true in zip(df[p], df[t])])
        nearby_acc_per_column[p[len("pred_"):]] = nearby_acc

    all_preds = df[pred_cols].values.flatten()
    all_trues = df[true_cols].values.flatten()
    overall_acc = (all_preds == all_trues).mean()
    all_pred_groups = np.array([get_group(x) for x in all_preds])
    all_true_groups = np.array([get_group(x) for x in all_trues])
    overall_group_acc = (all_pred_groups == all_true_groups).mean()
    overall_nearby_acc = np.mean([is_nearby(pred, true) for pred, true in zip(all_preds, all_trues)])

    return {
        'df': df,
        'acc_per_column': acc_per_column,
        'group_acc_per_column': group_acc_per_column,
        'nearby_acc_per_column': nearby_acc_per_column,
        'overall_acc': overall_acc,
        'overall_group_acc': overall_group_acc,
        'overall_nearby_acc': overall_nearby_acc
    }

def evaluate_fl_predictions(concept_scores, true_labels, W, b, batch_size=128):
    dataset = TensorDataset(concept_scores, torch.LongTensor(true_labels))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    correct, total, all_predictions = 0, 0, []
    with torch.no_grad():
        for features, labels in loader:
            features = features.to(DEVICE)
            labels = labels.to(DEVICE)
            logits = torch.matmul(features, W.T) + b
            predictions = torch.argmax(logits, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            all_predictions.extend(predictions.cpu().numpy())
    accuracy = correct / total
    return accuracy, all_predictions

# ========== 主程序 ==========
if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args = parser.parse_args()

    print("正在加载 Qwen 模型...")
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype="auto",
        device_map=DEVICE
    )
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH)
    print("模型加载完成！")

    # 加载 ODL 模型
    concept_set = CFG.concept_set[args.dataset]
    target_layer = ODL(len(concept_set), args.dropout).to(DEVICE)
    target_layer.load_state_dict(torch.load(ODL_CKPT_PATH, map_location=DEVICE))
    target_layer.eval()

    # 加载 FL 模型
    if args.use_sparse:
        W = torch.load(os.path.join(FL_MODEL_PATH, 'W_g_sparse.pt')).to(DEVICE)
        b = torch.load(os.path.join(FL_MODEL_PATH, 'b_g_sparse.pt')).to(DEVICE)
        print("使用稀疏权重")
    else:
        W = torch.load(os.path.join(FL_MODEL_PATH, 'W_g.pt')).to(DEVICE)
        b = torch.load(os.path.join(FL_MODEL_PATH, 'b_g.pt')).to(DEVICE)
        print("使用稠密权重")

    # 遍历六组目录
    for lang, type_list in evaluate_files.items():
        for type_dict in type_list:
            for type_name, audio_dir in type_dict.items():
                print(f"\n=== 处理 {lang} - {type_name} ===")
                hidden_states, files = build_hidden_states_from_dir(audio_dir, processor, model, pooling=args.hidden_type)

                # 读取 concept_scores.npy（保持原来方式）
                concept_scores_path = f"/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/concept_scores/{lang}_{type_name}_concept_scores.npy"
                if not os.path.exists(concept_scores_path):
                    print(f"缺少 concept_scores: {concept_scores_path}")
                    continue
                test_scores = np.load(concept_scores_path)

                # 获取 ODL 预测
                preds = get_concept_scores(hidden_states, target_layer, args.normalize)
                results = evaluate_odl_predictions(preds, test_scores, concept_set)

                # 保存 ODL 结果
                os.makedirs(OUTPUT_BASE, exist_ok=True)
                odl_csv_path = os.path.join(OUTPUT_BASE, f"odl_results_{lang}_{type_name}.csv")
                results['df'].to_csv(odl_csv_path, index=False, encoding="utf-8")
                print(f"ODL结果已保存到 {odl_csv_path}")

                # FL 分类
                labels = [0] * len(test_scores)  # ⚠️ 如果有真实 labels，需要替换这里
                fl_acc, fl_preds = evaluate_fl_predictions(preds, labels, W, b, args.batch_size)
                print(f"{lang}-{type_name} | ODL总体准确率: {results['overall_acc']:.4f} | FL准确率: {fl_acc:.4f}")
