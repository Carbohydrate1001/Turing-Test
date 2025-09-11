import argparse
import os
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import config as CFG
from modules import ODL

# ========== 配置 ==========
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser()
parser.add_argument("--dropout", type=float, default=0.1)
parser.add_argument("--target", type=str, default="odl")
parser.add_argument("--dataset", type=str, default="Conversation")
parser.add_argument("--hidden", type=str, default="mean_pooling")
parser.add_argument("--normalize", type=str, default="standard")
parser.add_argument("--use_sparse", action="store_true", help="是否使用稀疏权重")
parser.add_argument("--batch_size", type=int, default=128)
parser.add_argument("--hidden_type", type=str, default="mean_pooling")

# 路径配置（按需修改）
ODL_CKPT_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/ODL_checkpoints/ODL_best.pt"
FL_MODEL_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/FL_checkpoints/"

TEST_MEAN_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/pooling_hidden_states_understanding_sampleFalse/test_hidden_states.npy"
TEST_LAST_HIDDEN_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/last_hidden_states/test_hidden_states.npy"
TEST_SCORES_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/concept_scores/test_concept_scores.npy"

EVAL_TEST_COMPLETE_MEAN_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/pooling_hidden_states_understanding_sampleFalse/eval_test_complete_hidden_states.npy"
EVAL_TEST_EZ_MEAN_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/pooling_hidden_states_understanding_sampleFalse/eval_test_easy_hidden_states.npy"
EVAL_TEST_HARD_MEAN_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/pooling_hidden_states_understanding_sampleFalse/eval_test_hard_hidden_states.npy"

ODL_OUTPUT_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/odl_predictions_vs_truth.csv"


# ========== 工具函数 ==========
def standard_error(p, n):
    """标准误差 SE = sqrt(p(1-p)/n)"""
    return float(np.sqrt(p * (1 - p) / n)) if n > 0 else 0.0


def get_group(score):
    """把评分映射为三类：[1,2] -> 1, [3] -> 2, [4,5] -> 3"""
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
    """邻近判断：允许 ±1（并对边界1/5按规则处理）"""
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


def get_concept_scores(hidden_states, target_layer, normalize_type="standard"):
    """用 ODL target_layer 对每个样本输出概念预测（1..K），返回 torch.tensor (N, num_concepts)"""
    preds = []
    for hidden in hidden_states:
        hidden = torch.tensor(hidden).to(DEVICE).unsqueeze(0)
        if normalize_type == "standard":
            mean, std = hidden.mean(), hidden.std() + 1e-6
            hidden = (hidden - mean) / std
        with torch.no_grad():
            neg_log_likelihood, _, _ = target_layer(hidden)
            pred_label = torch.argmin(neg_log_likelihood, dim=2) + 1  # 1..K
            preds.append(pred_label.to(torch.float32).cpu().numpy())
    preds = np.vstack(preds)  # shape (N, num_concepts)
    preds = torch.tensor(preds)
    preds = F.relu(preds)  # 保持原样（通常是正整数）
    return preds


# ========== ODL 评估（含三类指标） ==========
def evaluate_odl_predictions(preds, trues, concept_set):
    """
    preds: torch.tensor (N, C) 每个元素为 1..K
    trues: numpy array or list shape (N, C) 假设真实标签也为 0-based or 1-based concept scores;
           本代码假设 trues[:,i] 存的是 0-based label (0..4) 或 1-based (1..5)；调用处已有 +1 兼容。
    返回包含逐列与总体的 exact / group / nearby 的 accuracy 与 SE。
    """
    # 构建 dataframe（保持 pred 为数值）
    df = pd.DataFrame(preds.numpy(), columns=[f"pred_{c}" for c in concept_set])
    # 确保 trues 的值为 1..K（脚本中调用时 test_scores 已经是 0-based? 之前做过 +1）
    for i, c in enumerate(concept_set):
        df[f"true_{c}"] = trues[:, i] + 1  # 这里按照你原始做法把 true 加 1 (若原始已是1..5，会变成2..6 —— 若你的 true 已是1..5请将此行改为 df[f"true_{c}"]=trues[:,i])

    pred_cols = [c for c in df.columns if c.startswith("pred_")]
    true_cols = ["true_" + c[len("pred_"):] for c in pred_cols]

    # per-column dicts
    exact_acc = {}
    exact_se = {}
    group_acc = {}
    group_se = {}
    nearby_acc = {}
    nearby_se = {}

    for p_col, t_col in zip(pred_cols, true_cols):
        y_pred = df[p_col].astype(int).values
        y_true = df[t_col].astype(int).values

        # exact
        exact_corr = (y_pred == y_true).astype(int)
        acc_e = exact_corr.mean()
        se_e = standard_error(acc_e, len(exact_corr))
        exact_acc[p_col[len("pred_"):]] = float(acc_e)
        exact_se[p_col[len("pred_"):]] = float(se_e)

        # group (convert to groups)
        pred_group = np.array([get_group(x) for x in y_pred], dtype=int)
        true_group = np.array([get_group(x) for x in y_true], dtype=int)
        group_corr = (pred_group == true_group).astype(int)
        acc_g = group_corr.mean()
        se_g = standard_error(acc_g, len(group_corr))
        group_acc[p_col[len("pred_"):]] = float(acc_g)
        group_se[p_col[len("pred_"):]] = float(se_g)

        # nearby
        nearby_corr = np.array([is_nearby(int(a), int(b)) for a, b in zip(y_pred, y_true)], dtype=int)
        acc_n = nearby_corr.mean()
        se_n = standard_error(acc_n, len(nearby_corr))
        nearby_acc[p_col[len("pred_"):]] = float(acc_n)
        nearby_se[p_col[len("pred_"):]] = float(se_n)

    # overall (flatten across concepts)
    all_preds = df[pred_cols].values.flatten().astype(int)
    all_trues = df[true_cols].values.flatten().astype(int)

    overall_exact = float((all_preds == all_trues).astype(int).mean())
    overall_exact_se = standard_error(overall_exact, len(all_preds))

    overall_group_preds = np.array([get_group(x) for x in all_preds], dtype=int)
    overall_group_trues = np.array([get_group(x) for x in all_trues], dtype=int)
    overall_group = float((overall_group_preds == overall_group_trues).astype(int).mean())
    overall_group_se = standard_error(overall_group, len(all_preds))

    overall_nearby = float(np.array([is_nearby(int(a), int(b)) for a, b in zip(all_preds, all_trues)], dtype=int).mean())
    overall_nearby_se = standard_error(overall_nearby, len(all_preds))

    return {
        'df': df,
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


# ========== FL 评估（返回三类指标） ==========
def evaluate_fl_predictions(concept_scores, true_labels, W, b, batch_size=128):
    """
    对 FL 的预测做 exact / group / nearby 三类统计，并返回准确率和标准误差
    """
    if not torch.is_tensor(concept_scores):
        concept_scores = torch.tensor(concept_scores, dtype=torch.float32)

    dataset = TensorDataset(concept_scores, torch.LongTensor(true_labels))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_preds, all_trues = [], []
    with torch.no_grad():
        for features, labels in loader:
            features = features.to(DEVICE) - 3
            # logits = torch.matmul(features, W.T) + b
            logits = torch.matmul(features, W.T)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_trues.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds, dtype=int)
    all_trues = np.array(all_trues, dtype=int)

    # exact
    exact_corr = (all_preds == all_trues).astype(int)
    exact_acc = exact_corr.mean()
    exact_se = standard_error(exact_acc, len(exact_corr))

    # group
    pred_group = np.array([get_group(x) for x in all_preds], dtype=int)
    true_group = np.array([get_group(x) for x in all_trues], dtype=int)
    group_corr = (pred_group == true_group).astype(int)
    group_acc = group_corr.mean()
    group_se = standard_error(group_acc, len(group_corr))

    # nearby
    nearby_corr = np.array([is_nearby(int(p), int(t)) for p, t in zip(all_preds, all_trues)], dtype=int)
    nearby_acc = nearby_corr.mean()
    nearby_se = standard_error(nearby_acc, len(nearby_corr))

    return (exact_acc, exact_se), (group_acc, group_se), (nearby_acc, nearby_se)

# ========== 主程序 ==========
if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args = parser.parse_args()

    # 1. 加载数据
    print("loading data...")
    if args.hidden_type == "mean_pooling":
        test_hidden_states = np.load(TEST_MEAN_PATH, allow_pickle=True)
        eval_test_ez_hidden_states = np.load(EVAL_TEST_EZ_MEAN_PATH, allow_pickle=True)
        eval_test_complete_hidden_states = np.load(EVAL_TEST_COMPLETE_MEAN_PATH, allow_pickle=True)
        eval_test_hard_hidden_states = np.load(EVAL_TEST_HARD_MEAN_PATH, allow_pickle=True)
    elif args.hidden_type == "last_hidden":
        test_hidden_states = np.load(TEST_LAST_HIDDEN_PATH, allow_pickle=True)

    test_scores = np.load(TEST_SCORES_PATH)  # shape (N, num_concepts) 假定为 0-based 原始
    data_files = {
        "test": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/test_dataset.jsonl",
        "eval_test_ez": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/eval_test_easy_dataset.jsonl",
        "eval_test_hard": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/eval_test_hard_dataset.jsonl",
        "eval_test_complete": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/eval_test_complete_dataset.jsonl"
    }
    dataset = load_dataset("json", data_files=data_files)
    test_dataset = dataset["test"]
    eval_test_ez_dataset = dataset["eval_test_ez"]
    eval_test_hard_dataset = dataset["eval_test_hard"]
    eval_test_complete_dataset = dataset["eval_test_complete"]

    concept_set = CFG.concept_set[args.dataset]
    test_labels = [item["label"] for item in test_dataset]
    eval_test_ez_labels = [item["label"] for item in eval_test_ez_dataset]
    eval_test_hard_labels = [item["label"] for item in eval_test_hard_dataset]
    eval_test_complete_labels = [item["label"] for item in eval_test_complete_dataset]

    # 2. 加载目标层
    print("loading target layer...")
    target_layer = ODL(len(concept_set), args.dropout).to(DEVICE)
    target_layer.load_state_dict(torch.load(ODL_CKPT_PATH, map_location=DEVICE))
    target_layer.eval()

    # 3. 获取 ODL 小分预测
    print("fetching predictions...")
    test_concept_preds = get_concept_scores(test_hidden_states, target_layer, args.normalize)
    eval_test_ez_concept_preds = get_concept_scores(eval_test_ez_hidden_states, target_layer, args.normalize)
    eval_test_hard_concept_preds = get_concept_scores(eval_test_hard_hidden_states, target_layer, args.normalize)
    eval_test_complete_concept_preds = get_concept_scores(eval_test_complete_hidden_states, target_layer, args.normalize)

    # 4. ODL 评估（exact / group / nearby）
    print("evaluating odl results...")
    test_results = evaluate_odl_predictions(test_concept_preds, test_scores, concept_set)
    test_results['df'].to_csv(ODL_OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"ODL预测结果保存到 {ODL_OUTPUT_PATH}")

    print("\n=== 测试数据 ODL 评估结果（每列） ===")
    for k in test_results['exact_acc_per_column'].keys():
        print(f"{k}: exact {test_results['exact_acc_per_column'][k]:.4f} ± {test_results['exact_se_per_column'][k]:.4f} | "
              f"group {test_results['group_acc_per_column'][k]:.4f} ± {test_results['group_se_per_column'][k]:.4f} | "
              f"nearby {test_results['nearby_acc_per_column'][k]:.4f} ± {test_results['nearby_se_per_column'][k]:.4f}")

    print(f"\n总体 - exact: {test_results['overall_exact']:.4f} ± {test_results['overall_exact_se']:.4f}")
    print(f"总体 - group: {test_results['overall_group']:.4f} ± {test_results['overall_group_se']:.4f}")
    print(f"总体 - nearby: {test_results['overall_nearby']:.4f} ± {test_results['overall_nearby_se']:.4f}")

    # 5. 加载 FL 模型
    print("加载FL模型...")
    if args.use_sparse:
        W = torch.load(os.path.join(FL_MODEL_PATH, 'W_g_sparse.pt')).to(DEVICE)
        b = torch.load(os.path.join(FL_MODEL_PATH, 'b_g_sparse.pt')).to(DEVICE)
        print("使用稀疏权重")
    else:
        W = torch.load(os.path.join("/mnt/data6t/ruiyu/jiabao/TuringTest", 'W_dense.pt')).to(DEVICE)
        b = torch.load(os.path.join(FL_MODEL_PATH, 'b_g.pt')).to(DEVICE)
        print("使用稠密权重")

    # 6. FL 评估（每个数据集都给出三类指标）
    test_exact, test_group, test_nearby = evaluate_fl_predictions(test_concept_preds, test_labels, W, b, batch_size=args.batch_size)
    ez_exact, ez_group, ez_nearby = evaluate_fl_predictions(eval_test_ez_concept_preds, eval_test_ez_labels, W, b, batch_size=args.batch_size)
    hard_exact, hard_group, hard_nearby = evaluate_fl_predictions(eval_test_hard_concept_preds, eval_test_hard_labels, W, b, batch_size=args.batch_size)
    complete_exact, complete_group, complete_nearby = evaluate_fl_predictions(eval_test_complete_concept_preds, eval_test_complete_labels, W, b, batch_size=args.batch_size)

    print("\n=== 最终结果汇总（FL） ===")
    print(f"测试数据 - exact: {test_exact[0]:.4f} ± {test_exact[1]:.4f}")
    print(f"评估简单 - exact: {ez_exact[0]:.4f} ± {ez_exact[1]:.4f}")
    print(f"评估困难 - exact: {hard_exact[0]:.4f} ± {hard_exact[1]:.4f}")
    print(f"评估完整 - exact: {complete_exact[0]:.4f} ± {complete_exact[1]:.4f}")
