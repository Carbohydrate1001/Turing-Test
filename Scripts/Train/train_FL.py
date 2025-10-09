import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
import numpy as np
import yaml
import json
from datasets import load_dataset
import utils.config as CFG
from utils.modules import FusedODL, ODL, FL
from utils.utils import fl_normalize, get_preds, standarize
from glm_saga.elasticnet import IndexedTensorDataset
from torch.utils.data import DataLoader, TensorDataset
import pytorch_lightning as pl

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
fl_epochs = parameters["fl_epochs"]
fl_lr = parameters["fl_lr"]

BASE_PATH = parameters["base_path"]
SAVE_PATH = f"{BASE_PATH}/CKPT/FL_checkpoints"
os.makedirs(SAVE_PATH, exist_ok=True)


def train():
    # Load hidden states according to parameters
    hidden_root = f"{BASE_PATH}/Data/hidden_states/{prompt_type}_{hidden_type}_sample{random_sample}/{seed}"
    json_root = f"{BASE_PATH}/Data/json/{seed}"
    odl_name = f"s{scale}_b{odl_batch_size}_l{odl_lr}_d{dropout}"
    odl_ckpt_path = f"{BASE_PATH}/CKPT/ODL_checkpoints/{prompt_type}_{hidden_type}_sample{random_sample}/{seed}/{odl_name}/best.pt"
    fl_ckpt_dir = f"{BASE_PATH}/CKPT/FL_checkpoints/{prompt_type}_{hidden_type}_sample{random_sample}/{seed}/{odl_name}"
    os.makedirs(fl_ckpt_dir, exist_ok=True)

    train_first_path = os.path.join(hidden_root, "train_first_mean.npy")
    train_last_path = os.path.join(hidden_root, "train_last_hidden.npy")
    val_first_path = os.path.join(hidden_root, "validation_first_mean.npy")
    val_last_path = os.path.join(hidden_root, "validation_last_hidden.npy")
    test_first_path = os.path.join(hidden_root, "test_first_mean.npy")
    test_last_path = os.path.join(hidden_root, "test_last_hidden.npy")

    if hidden_type == "fuzed_hidden":
        train_first  = np.load(train_first_path, allow_pickle=True)
        train_last   = np.load(train_last_path, allow_pickle=True)
        val_first    = np.load(val_first_path, allow_pickle=True)
        val_last     = np.load(val_last_path, allow_pickle=True)
        
        test_first   = np.load(test_first_path, allow_pickle=True)
        test_last    = np.load(test_last_path, allow_pickle=True)

    elif hidden_type == "first_hidden":
        train_hidden_states = np.load(train_first_path, allow_pickle=True)
        val_hidden_states   = np.load(val_first_path, allow_pickle=True)
        test_hidden_states  = np.load(test_first_path, allow_pickle=True)

    elif hidden_type == "last_hidden":
        train_hidden_states = np.load(train_last_path, allow_pickle=True)
        val_hidden_states   = np.load(val_last_path, allow_pickle=True)
        test_hidden_states  = np.load(test_last_path, allow_pickle=True)

    data_files = {
        "train": f"{json_root}/train_split.jsonl",
        "validation": f"{json_root}/validation_split.jsonl",
        "test": f"{json_root}/test_dataset.jsonl"
    }
    dataset = load_dataset("json", data_files=data_files)
    train_labels = [item["label"] for item in dataset["train"]]
    val_labels   = [item["label"] for item in dataset["validation"]]
    test_labels  = [item["label"] for item in dataset["test"]]

    concept_set = CFG.concept_set[dataset_id]

    print("Loading target layer...")
    if hidden_type == "fuzed_hidden":
        if FusedODL is None:
            raise ImportError("FusedODL not found, please check utils.modules for implementation and import.")
        target_layer = FusedODL(len(concept_set), dropout).to(DEVICE)
    else:
        target_layer = ODL(len(concept_set), dropout).to(DEVICE)

    target_layer.load_state_dict(torch.load(odl_ckpt_path, map_location=DEVICE))
    target_layer.eval()

    # Step 4. Obtain ODL/FusedODL output features (or concept labels)
    print("Fetching predictions...")
    if hidden_type == "fuzed_hidden":
        train_preds, train_logits = get_preds(train_last, target_layer, DEVICE, hidden_type, second_hidden=train_first)
        val_preds, val_logits   = get_preds(val_last, target_layer, DEVICE, hidden_type, second_hidden=val_first)
        test_preds, test_logits  = get_preds(test_last, target_layer, DEVICE, hidden_type, second_hidden=test_first)
    else:
        train_preds, train_logits = get_preds(train_hidden_states, target_layer, DEVICE, hidden_type, fl_input_type)
        val_preds, val_logits   = get_preds(val_hidden_states, target_layer, DEVICE, hidden_type, fl_input_type)
        test_preds, test_logits  = get_preds(test_hidden_states, target_layer, DEVICE, hidden_type, fl_input_type)

    if (fl_input_type == "logits"):
        train_input = train_logits
        val_input = val_logits
        test_input = test_logits
    else:
        train_input = train_preds
        val_input = val_preds
        test_input = test_preds
    
    # Step 5. Normalize to the same scale (along sample dimension 0)
    # Keep original normalize(train_preds, d=0) usage, return (normed, mean, std)
    train_c, train_mean, train_std = fl_normalize(train_input, d=0)
    val_c, _, _ = fl_normalize(val_input, d=0, mean=train_mean, std=train_std)
    test_c, _, _ = fl_normalize(test_input, d=0, mean=train_mean, std=train_std)

    # Save mean and std
    torch.save(train_mean, os.path.join(fl_ckpt_dir, 'train_mean'))
    torch.save(train_std,  os.path.join(fl_ckpt_dir, 'train_std'))

    # Step 6. Build datasets/loaders
    train_y = torch.LongTensor(train_labels)
    indexed_train_ds = IndexedTensorDataset(train_c, train_y)

    val_y = torch.LongTensor(val_labels)
    val_ds = TensorDataset(val_c, val_y)

    test_y = torch.LongTensor(test_labels)
    test_ds = TensorDataset(test_c, test_y)

    indexed_train_loader = DataLoader(indexed_train_ds, batch_size=fl_batch_size, num_workers=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=fl_batch_size, num_workers=8, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=fl_batch_size, num_workers=8, shuffle=False)

    # Step 7. Lightning training for FL
    trainer = pl.Trainer(
        max_epochs=fl_epochs,
        accelerator="cuda" if torch.cuda.is_available() else "cpu",
        devices=1,
        log_every_n_steps=10
    )

    model = FL(
        input_dim=train_c.shape[1],
        num_classes=CFG.class_num[dataset_id],
        lr=fl_lr,
        bias=False,
    )

    trainer.fit(model, indexed_train_loader, val_loader)
    trainer.test(model, test_loader)

    # Step 8. Save weights
    torch.save(model.linear.weight.data, os.path.join(fl_ckpt_dir, "W_dense.pt"))
    if model.linear.bias is not None:
        torch.save(model.linear.bias.data, os.path.join(fl_ckpt_dir, "b_dense.pt"))

    print(model.linear.weight.data)
    test_results = trainer.test(model, test_loader)
    return test_results[0]


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    train()
