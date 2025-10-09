import os
import sys
import yaml
import json
import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import utils.config as CFG
from utils.modules import FusedODL, ODL
from utils.utils import fl_normalize, get_preds

# ===== Load parameters =====
parameter_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../utils/parameters.yaml")
with open(parameter_path, "r") as f:
    parameters = yaml.safe_load(f)

device_id = parameters["device"]
DEVICE = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
dataset_id = parameters["dataset"]
seed = parameters["seed"]

# ODL parameters
hidden_type = parameters["hidden_type"]
prompt_type = parameters["prompt"]
random_sample = parameters["random_sample"]
dropout = parameters["dropout"]
scale = parameters["scale"]
odl_batch_size = parameters["odl_batch_size"]
odl_lr = parameters["odl_lr"]

# FL parameters
fl_input_type = parameters["fl_input_type"]
fl_batch_size = parameters["fl_batch_size"]
fl_lr = parameters["fl_lr"]

BASE_PATH = parameters["base_path"]

# Path settings
hidden_root = f"{BASE_PATH}/Data/hidden_states/{prompt_type}_{hidden_type}_sample{random_sample}/{seed}"
odl_name = f"s{scale}_b{odl_batch_size}_l{odl_lr}_d{dropout}"
ODL_CKPT_PATH = f"{BASE_PATH}/CKPT/ODL_checkpoints/{prompt_type}_{hidden_type}_sample{random_sample}/{seed}/{odl_name}/best.pt"
FL_CKPT_DIR = f"{BASE_PATH}/CKPT/FL_checkpoints/{prompt_type}_{hidden_type}_sample{random_sample}/{seed}/{odl_name}"

# ===== Utility functions =====
"""def get_preds(hidden_states, target_layer, second_hidden=None):
    preds, zs = [], []
    with torch.no_grad():
        for i in range(len(hidden_states)):
            if hidden_type == "fuzed_hidden":
                x_first = torch.tensor(second_hidden[i], dtype=torch.float32, device=DEVICE).unsqueeze(0)
                x_last = torch.tensor(hidden_states[i], dtype=torch.float32, device=DEVICE).unsqueeze(0)
                neg_log_likelihood, _, z = target_layer(x_first, x_last)
            else:
                x = torch.tensor(hidden_states[i], dtype=torch.float32, device=DEVICE).unsqueeze(0)
                neg_log_likelihood, _, z = target_layer(x)
            pred_label = torch.argmin(neg_log_likelihood, dim=2) + 1
            preds.append(pred_label.cpu().numpy())
            zs.append(z.cpu().numpy())
    preds = torch.tensor(np.vstack(preds))
    zs = torch.tensor(np.vstack(zs))
    return preds, zs"""

def get_group(score):
    s = int(score)
    if s in [1, 2]: return 1
    if s == 3: return 2
    if s in [4, 5]: return 3
    return 0

def is_nearby(pred, true, tol=1):
    p, t = int(pred), int(true)
    if t == 1: return p in [1, 2]
    if t == 5: return p in [4, 5]
    return abs(p - t) <= tol

def evaluate_odl_predictions(preds, trues, concept_set):
    exact_acc, group_acc, nearby_acc = {}, {}, {}
    for i, c in enumerate(concept_set):
        y_pred = preds[:, i].int().numpy()
        y_true = trues[:, i] + 1
        exact_acc[c] = float((y_pred == y_true).mean())
        pg, tg = np.array([get_group(x) for x in y_pred]), np.array([get_group(x) for x in y_true])
        group_acc[c] = float((pg == tg).mean())
        nearby_acc[c] = float(np.array([is_nearby(a, b) for a, b in zip(y_pred, y_true)]).mean())

    all_preds = preds.numpy().flatten().astype(int)
    all_trues = (trues + 1).flatten().astype(int)
    overall_exact = float((all_preds == all_trues).mean())
    overall_group = float((np.array([get_group(x) for x in all_preds]) ==
                           np.array([get_group(x) for x in all_trues])).mean())
    overall_nearby = float(np.array([is_nearby(a, b) for a, b in zip(all_preds, all_trues)]).mean())
    return {
        "exact_acc_per_column": exact_acc,
        "group_acc_per_column": group_acc,
        "nearby_acc_per_column": nearby_acc,
        "overall_exact": overall_exact,
        "overall_group": overall_group,
        "overall_nearby": overall_nearby,
    }

def evaluate_fl_predictions(concept_scores, labels, W, batch_size=128):
    if not torch.is_tensor(concept_scores):
        concept_scores = torch.tensor(concept_scores, dtype=torch.float32)
    ds = TensorDataset(concept_scores, torch.LongTensor(labels))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    preds, trues = [], []
    with torch.no_grad():
        for feats, y in loader:
            feats = feats.to(DEVICE)
            logits = feats @ W.T
            p = torch.argmax(logits, dim=1).cpu().numpy()
            preds.extend(p)
            trues.extend(y.cpu().numpy())
    preds, trues = np.array(preds), np.array(trues)
    exact_acc = (preds == trues).mean()
    return exact_acc

# ===== Main =====
if __name__ == "__main__":

    print("Loading hidden states...")
    val_first_path = os.path.join(hidden_root, "validation_first_mean.npy")
    val_last_path = os.path.join(hidden_root, "validation_last_hidden.npy")
    test_first_path = os.path.join(hidden_root, "test_first_mean.npy")
    test_last_path = os.path.join(hidden_root, "test_last_hidden.npy")

    if hidden_type == "fuzed_hidden":
        val_first    = np.load(val_first_path, allow_pickle=True)
        val_last     = np.load(val_last_path, allow_pickle=True)
        
        test_first   = np.load(test_first_path, allow_pickle=True)
        test_last    = np.load(test_last_path, allow_pickle=True)

    elif hidden_type == "first_hidden":
        val_hidden_states   = np.load(val_first_path, allow_pickle=True)
        test_hidden_states  = np.load(test_first_path, allow_pickle=True)

    elif hidden_type == "last_hidden":
        val_hidden_states   = np.load(val_last_path, allow_pickle=True)
        test_hidden_states  = np.load(test_last_path, allow_pickle=True)

    print("Loading scores...")
    val_scores = np.load(os.path.join(BASE_PATH, f"Data/concept_scores/{seed}/validation_concept_scores.npy"), allow_pickle=True)
    
    print("Loading labels...")
    json_root = f"{BASE_PATH}/Data/json/{seed}"
    dataset_json = load_dataset("json", data_files={
        "validation": f"{json_root}/validation_split.jsonl",
        "test": f"{json_root}/test_dataset.jsonl",
    })
    val_labels = [d["label"] for d in dataset_json["validation"]]
    test_labels = [d["label"] for d in dataset_json["test"]]

    concept_set = CFG.concept_set[dataset_id]

    print("Loading ODL model...")
    if hidden_type == "fuzed_hidden":
        target_layer = FusedODL(len(concept_set), dropout).to(DEVICE)
    else:
        target_layer = ODL(len(concept_set), dropout).to(DEVICE)
    target_layer.load_state_dict(torch.load(ODL_CKPT_PATH, map_location=DEVICE))
    target_layer.eval()

    print("Running ODL inference...")
    if hidden_type == "fuzed_hidden":
        val_preds, val_logits = get_preds(val_last, target_layer, DEVICE, hidden_type, second_hidden=val_first)
        test_preds, test_logits = get_preds(test_last, target_layer, DEVICE, hidden_type, second_hidden=test_first)
    else:
        val_preds, val_logits = get_preds(val_hidden_states, target_layer, DEVICE, hidden_type)
        test_preds, test_logits = get_preds(test_hidden_states, target_layer, DEVICE, hidden_type)

    print("Evaluating ODL predictions...")
    val_results = evaluate_odl_predictions(val_preds, val_scores, concept_set)
    
    print("Loading FL weights...")
    W = torch.load(os.path.join(FL_CKPT_DIR, "W_dense.pt")).to(DEVICE)
    train_mean = torch.load(os.path.join(FL_CKPT_DIR, "train_mean"))
    train_std = torch.load(os.path.join(FL_CKPT_DIR, "train_std"))

    print("Normalizing features for FL...")
    if fl_input_type == "logits":
        val_c, _, _ = fl_normalize(val_logits, d=0, mean=train_mean, std=train_std)
        test_c, _, _ = fl_normalize(test_logits, d=0, mean=train_mean, std=train_std)
    else:
        val_c, _, _ = fl_normalize(val_preds, d=0, mean=train_mean, std=train_std)
        test_c, _, _ = fl_normalize(test_preds, d=0, mean=train_mean, std=train_std)

    print("Evaluating FL predictions...")
    val_acc = evaluate_fl_predictions(val_c, val_labels, W, fl_batch_size)
    test_acc = evaluate_fl_predictions(test_c, test_labels, W, fl_batch_size)

    print("========== Final Evaluation ==========")
    print(f"ODL Validation overall exact: {val_results['overall_exact']:.4f}")
    print(f"ODL Validation overall group: {val_results['overall_group']:.4f}")
    print(f"ODL Validation overall nearby: {val_results['overall_nearby']:.4f}")
    print(f"FL Validation accuracy: {val_acc:.4f}")
    print(f"FL Test accuracy: {test_acc:.4f}")
