import argparse
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset
import utils.config as CFG
from utils.modules import ODL
from utils.utils import normalize

parser = argparse.ArgumentParser()

parser.add_argument("--dataset", type=str, default="Conversation")
parser.add_argument("--base_path", type=str, default="/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/Data")

parser.add_argument("--random_sample", action="store_true", help="是否使用随机采样")
parser.add_argument("--prompt", type=str, default="understanding",
                    choices=["understanding", "transcribe", "classify"],
                    help="understanding | transcribe | classify")
parser.add_argument("--hidden_type", type=str, default="mean_pooling",
                    choices=["last_hidden", "mean_pooling", "first_hidden"],
                    help="last_hidden, mean_pooling")
parser.add_argument("--normalize", type=str, default="standard",
                    choices=["none", "standard", "l2"],
                    help="none | standard | l2")
parser.add_argument("--dropout", type=float, default=0.1)

parser.add_argument("--use_sparse", action="store_true", help="是否使用稀疏权重")
parser.add_argument("--batch_size", type=int, default=128)

parser.add_argument("--odl_folder", type=str, default="understanding--mean_pooling-standard-64-0.0001-4.14")

DEVICE = torch.device("cuda:5" if torch.cuda.is_available() else "cpu")

# ========== 工具函数 ==========
def standard_error(p, n):
    return float(np.sqrt(p * (1 - p) / n)) if n > 0 else 0.0

def get_group(score):
    try:
        s = int(score)
    except:
        return 0
    if s in [1, 2]:
        return 1
    elif s == 3:
        return 2
    elif s in [4, 5]:
        return 3
    return 0

def is_nearby(pred, true, tolerance=1):
    try:
        p = int(pred)
        t = int(true)
    except:
        return False
    if t == 1:
        return p in [1, 2]
    if t == 5:
        return p in [4, 5]
    return abs(p - t) <= tolerance

def get_preds(hidden_states, target_layer):
    preds = []
    for hidden in hidden_states:
        if args.normalize == "standard":
            mean, std = hidden.mean(), hidden.std() + 1e-6
            hidden = (hidden - mean) / std
        elif args.normalize == "l2":
            norm = np.linalg.norm(hidden) + 1e-6
            hidden = hidden / norm
        hidden = torch.tensor(hidden).to(DEVICE).unsqueeze(0)
        with torch.no_grad():
            neg_log_likelihood, _, _ = target_layer(hidden)
            pred_label = torch.argmin(neg_log_likelihood, dim=2) + 1
            preds.append(pred_label.to(torch.float32).cpu().numpy())
    preds = torch.tensor(np.vstack(preds))
    return preds

# ========== ODL 评估 ==========
def evaluate_odl_predictions(preds, trues, concept_set):
    exact_acc, exact_se = {}, {}
    group_acc, group_se = {}, {}
    nearby_acc, nearby_se = {}, {}

    for i, c in enumerate(concept_set):
        y_pred = preds[:, i].int().numpy()
        y_true = trues[:, i] + 1

        # exact
        acc_e = (y_pred == y_true).mean()
        se_e = standard_error(acc_e, len(y_true))
        exact_acc[c] = float(acc_e)
        exact_se[c] = float(se_e)

        # group
        pred_group = np.array([get_group(x) for x in y_pred], dtype=int)
        true_group = np.array([get_group(x) for x in y_true], dtype=int)
        acc_g = (pred_group == true_group).mean()
        se_g = standard_error(acc_g, len(y_true))
        group_acc[c] = float(acc_g)
        group_se[c] = float(se_g)

        # nearby
        acc_n = np.array([is_nearby(int(a), int(b)) for a, b in zip(y_pred, y_true)]).mean()
        se_n = standard_error(acc_n, len(y_true))
        nearby_acc[c] = float(acc_n)
        nearby_se[c] = float(se_n)

    # overall
    all_preds = preds.numpy().flatten().astype(int)
    all_trues = (trues + 1).flatten().astype(int)

    overall_exact = float((all_preds == all_trues).mean())
    overall_exact_se = standard_error(overall_exact, len(all_preds))
    overall_group = float((np.array([get_group(x) for x in all_preds]) ==
                           np.array([get_group(x) for x in all_trues])).mean())
    overall_group_se = standard_error(overall_group, len(all_preds))
    overall_nearby = float(np.array([is_nearby(int(a), int(b)) for a, b in zip(all_preds, all_trues)]).mean())
    overall_nearby_se = standard_error(overall_nearby, len(all_preds))

    return {
        'exact_acc_per_column': exact_acc,
        'exact_se_per_column': exact_se,
        'group_acc_per_column': group_acc,
        'group_se_per_column': group_se,
        'nearby_acc_per_column': nearby_acc,
        'nearby_se_per_column': nearby_se,
        'overall_exact': overall_exact,
        'overall_exact_se': overall_exact_se,
        'overall_group': overall_group,
        'overall_group_se': overall_group_se,
        'overall_nearby': overall_nearby,
        'overall_nearby_se': overall_nearby_se,
    }

# ========== FL 评估 ==========
def evaluate_fl_predictions(concept_scores, true_labels, W, batch_size=128, class_names=None):
    if not torch.is_tensor(concept_scores):
        concept_scores = torch.tensor(concept_scores, dtype=torch.float32)

    dataset = TensorDataset(concept_scores, torch.LongTensor(true_labels))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_preds, all_trues = [], []
    with torch.no_grad():
        for features, labels in loader:
            features = features.to(DEVICE)
            logits = torch.matmul(features, W.T)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_trues.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds, dtype=int)
    all_trues = np.array(all_trues, dtype=int)

    exact_corr = (all_preds == all_trues).astype(int)
    exact_acc = exact_corr.mean()
    exact_se = standard_error(exact_acc, len(exact_corr))

    classwise_results, merged_results = {}, {}
    if class_names is not None:
        class_names = np.array(class_names)
        for cls in np.unique(class_names):
            mask = class_names == cls
            if mask.sum() > 0:
                acc = (all_preds[mask] == all_trues[mask]).mean()
                se = standard_error(acc, mask.sum())
                classwise_results[cls] = (float(acc), float(se), int(mask.sum()))

        if np.any(np.isin(class_names, ["human", "machine"])):
            mask = np.isin(class_names, ["human", "machine"])
            if mask.sum() > 0:
                acc = (all_preds[mask] == all_trues[mask]).mean()
                se = standard_error(acc, mask.sum())
                merged_results["human+machine"] = (float(acc), float(se), int(mask.sum()))

    return (exact_acc, exact_se, classwise_results, merged_results)

# ========== 主程序 ==========
if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args = parser.parse_args()
    
    ODL_CKPT_PATH = f"/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/CKPT/ODL_checkpoints/{args.odl_folder}/best.pt"
    FL_MODEL_PATH = f"/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/CKPT/FL_checkpoints/{args.odl_folder}"

    base_path = args.base_path
    val_hidden_path = f"{base_path}/hidden_states/{args.hidden_type}_{args.prompt}_sample{args.random_sample}/validation_data.npy"
    val_scores_path = f"{base_path}/concept_scores/val_concept_scores.npy"
    test_hidden_path = f"{base_path}/hidden_states/{args.hidden_type}_{args.prompt}_sample{args.random_sample}/test_data.npy"

    # 1. 加载数据
    val_hidden_states = np.load(val_hidden_path, allow_pickle=True)
    val_scores = np.load(val_scores_path)
    test_hidden_states = np.load(test_hidden_path, allow_pickle=True)

    data_files = {
        "val": os.path.join(base_path, "json/val_dataset.jsonl"),
        "test": os.path.join(base_path, "json/test_dataset.jsonl"),
    }
    dataset = load_dataset("json", data_files=data_files)
    val_dataset = dataset["val"]
    test_dataset = dataset["test"]

    concept_set = CFG.concept_set[args.dataset]
    val_labels = [item["label"] for item in val_dataset]
    test_labels = [item["label"] for item in test_dataset]
    test_classes = [item["label_text"] for item in test_dataset]

    # 2. 加载目标层
    target_layer = ODL(len(concept_set), args.dropout).to(DEVICE)
    target_layer.load_state_dict(torch.load(ODL_CKPT_PATH, map_location=DEVICE))
    target_layer.eval()

    # 3. 获取预测分数
    val_concept_preds = get_preds(val_hidden_states, target_layer)
    test_concept_preds = get_preds(test_hidden_states, target_layer)

    # 4. ODL 评估
    val_results = evaluate_odl_predictions(val_concept_preds, val_scores, concept_set)

    # 5. 加载 FL 模型
    W = torch.load(os.path.join(FL_MODEL_PATH, 'W_dense.pt')).to(DEVICE)

    train_mean = torch.load(os.path.join(FL_MODEL_PATH, "train_mean"))
    train_std = torch.load(os.path.join(FL_MODEL_PATH, "train_std"))
    val_c, _, _ = normalize(val_concept_preds, d=0, mean=train_mean, std=train_std)
    test_c, _, _ = normalize(test_concept_preds, d=0, mean=train_mean, std=train_std)

    val_exact = evaluate_fl_predictions(val_c, val_labels, W, batch_size=args.batch_size)
    test_exact = evaluate_fl_predictions(test_c, test_labels, W, batch_size=args.batch_size, class_names=test_classes)

    # 6. 保存到 Results 目录
    odl_ckpt_dirname = os.path.basename(os.path.dirname(ODL_CKPT_PATH))
    RESULTS_SAVE_DIR = os.path.join(
        "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/CKPT/Results",
        odl_ckpt_dirname
    )
    os.makedirs(RESULTS_SAVE_DIR, exist_ok=True)

    # 只输出统计（包含 W_dense）
    stats_output_txt = os.path.join(RESULTS_SAVE_DIR, "evaluation_summary.txt")
    with open(stats_output_txt, "w", encoding="utf-8") as f:
        f.write("=== 验证集 ODL 评估结果（每列） ===\n")
        for k in val_results['exact_acc_per_column'].keys():
            f.write(f"{k}: exact {val_results['exact_acc_per_column'][k]:.4f} ± {val_results['exact_se_per_column'][k]:.4f} | "
                    f"group {val_results['group_acc_per_column'][k]:.4f} ± {val_results['group_se_per_column'][k]:.4f} | "
                    f"nearby {val_results['nearby_acc_per_column'][k]:.4f} ± {val_results['nearby_se_per_column'][k]:.4f}\n")

        f.write(f"\n总体 - exact: {val_results['overall_exact']:.4f} ± {val_results['overall_exact_se']:.4f}\n")
        f.write(f"总体 - group: {val_results['overall_group']:.4f} ± {val_results['overall_group_se']:.4f}\n")
        f.write(f"总体 - nearby: {val_results['overall_nearby']:.4f} ± {val_results['overall_nearby_se']:.4f}\n")

        f.write("\n=== 最终结果汇总（FL） ===\n")
        f.write(f"校验数据 - exact: {val_exact[0]:.4f} ± {val_exact[1]:.4f}\n")
        f.write(f"测试数据 - exact: {test_exact[0]:.4f} ± {test_exact[1]:.4f}\n")

        if test_exact[2]:
            f.write("\n=== 按 test_classes 分类统计 ===\n")
            for cls, (acc, se, n) in test_exact[2].items():
                f.write(f"{cls}: {acc:.4f} ± {se:.4f} (n={n})\n")

        if test_exact[3]:
            f.write("\n=== 合并类别统计 ===\n")
            for merged, (acc, se, n) in test_exact[3].items():
                f.write(f"{merged}: {acc:.4f} ± {se:.4f} (n={n})\n")

        f.write("\n=== FL 权重 (W_dense) ===\n")
        f.write(str(W.cpu().numpy()))

    print(f"统计结果已保存到 {stats_output_txt}")
