import os
import sys
import json
import yaml
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import utils.config as CFG
from utils.utils import ordinal_regression_loss, standarize
from utils.modules import FusedODL, ODL

# Load parameters
parameter_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../utils/parameters.yaml")
with open(parameter_path, "r") as f:
    parameters = yaml.safe_load(f)

device_id = parameters["device"]
DEVICE = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
dataset_id = parameters["dataset"]
seed = parameters["seed"]

hidden_type = parameters["hidden_type"]
prompt_type = parameters["prompt"]
random_sample = parameters["random_sample"]
dropout = parameters["dropout"]
scale = parameters["scale"]
batch_size = parameters["odl_batch_size"]
epochs = parameters["odl_epochs"]
lr = parameters["odl_lr"]

BASE_PATH = parameters["base_path"]
SAVE_PATH = f"{BASE_PATH}/CKPT/ODL_checkpoints/{prompt_type}_{hidden_type}_sample{random_sample}/{seed}"
os.makedirs(SAVE_PATH, exist_ok=True)

# ---- Dataset Classes ----
class FuzedHiddenDataset(Dataset):
    def __init__(self, first_hidden_path, last_hidden_path, scores_path):
        self.first_hidden = np.load(first_hidden_path)  # (N, D1)
        self.last_hidden = np.load(last_hidden_path)    # (N, D2)
        self.scores = np.load(scores_path)              # (N,)

        assert len(self.first_hidden) == len(self.last_hidden) == len(self.scores), \
            f"Numbers do not match: first {len(self.first_hidden)}, last {len(self.last_hidden)}, scores {len(self.scores)}"

        self.first_hidden = standarize(self.first_hidden)
        self.last_hidden = standarize(self.last_hidden)

    def __len__(self):
        return len(self.scores)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.first_hidden[idx].astype(np.float32)),
            torch.from_numpy(self.last_hidden[idx].astype(np.float32)),
            torch.tensor(self.scores[idx], dtype=torch.long)
        )

class HiddenStateDataset(Dataset):
    def __init__(self, hidden_path, scores_path):
        self.hidden_states = np.load(hidden_path, allow_pickle=True)
        self.scores = np.load(scores_path)

        assert len(self.hidden_states) == len(self.scores), \
            f"Numbers do not match: hidden {len(self.hidden_states)} vs scores {len(self.scores)}"

    def __len__(self):
        return len(self.scores)

    def __getitem__(self, idx):
        x = self.hidden_states[idx]
        y = self.scores[idx]

        x = standarize(x)

        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


# ---- Training Function ----
def train():
    hidden_root = f"{BASE_PATH}/Data/hidden_states/{prompt_type}_{hidden_type}_sample{random_sample}/{seed}"
    score_root = f"{BASE_PATH}/Data/concept_scores/{seed}"
    experiment_name = f"s{scale}_b{batch_size}_l{lr}_d{dropout}"


    train_first_path = os.path.join(hidden_root, "train_first_mean.npy")
    train_last_path  = os.path.join(hidden_root, "train_last_hidden.npy")
    val_first_path   = os.path.join(hidden_root, "validation_first_mean.npy")
    val_last_path    = os.path.join(hidden_root, "validation_last_hidden.npy")
    
    train_scores_path = os.path.join(score_root, "train_concept_scores.npy")
    val_scores_path   = os.path.join(score_root, "validation_concept_scores.npy")
    
    if hidden_type == "fuzed_hidden":
        train_dataset = FuzedHiddenDataset(train_first_path, train_last_path, train_scores_path)
        val_dataset   = FuzedHiddenDataset(val_first_path, val_last_path, val_scores_path)
    elif hidden_type == "first_hidden":
        train_dataset = HiddenStateDataset(train_first_path, train_scores_path)
        val_dataset   = HiddenStateDataset(val_first_path, val_scores_path)
    elif hidden_type == "last_hidden":
        train_dataset = HiddenStateDataset(train_last_path, train_scores_path)
        val_dataset   = HiddenStateDataset(val_last_path, val_scores_path)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    # -------- Model --------
    concept_set = CFG.concept_set[dataset_id]
    
    if hidden_type == "fuzed_hidden":
        target_layer = FusedODL(len(concept_set), dropout, scale).to(DEVICE)
    else:
        target_layer = ODL(len(concept_set), dropout, scale).to(DEVICE)

    optimizer = torch.optim.Adam(target_layer.parameters(), lr=lr)

    # -------- Training loop --------
    best_val_loss = float("inf")
    best_train_loss = None
    best_epoch = -1

    for epoch in range(epochs):
        # ---- Training ----
        target_layer.train()
        train_losses = []
        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}] Training", leave=False)
        if hidden_type == "fuzed_hidden":
            for x_acoustic, x_final, ys in loop:
                x_acoustic, x_final, ys = x_acoustic.to(DEVICE), x_final.to(DEVICE), ys.to(DEVICE)
                neg_log_likelihood, _, _ = target_layer(x_acoustic, x_final)
                loss = torch.gather(neg_log_likelihood, 2, ys.unsqueeze(-1)).mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())
                loop.set_postfix(loss=loss.item())
        else:
            for xs, ys in loop:
                xs, ys = xs.to(DEVICE), ys.to(DEVICE)
                neg_log_likelihood, _, _ = target_layer(xs)
                loss = torch.gather(neg_log_likelihood, 2, ys.unsqueeze(-1)).mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())
                loop.set_postfix(loss=loss.item())

        avg_train_loss = np.mean(train_losses)

        # ---- Validation ----
        target_layer.eval()
        val_losses = []
        loop_val = tqdm(val_loader, desc=f"Epoch [{epoch+1}/{epochs}] Validation", leave=False)
        with torch.no_grad():
            if hidden_type == "fuzed_hidden":
                for x_acoustic, x_final, ys in loop_val:
                    x_acoustic, x_final, ys = x_acoustic.to(DEVICE), x_final.to(DEVICE), ys.to(DEVICE)
                    neg_log_likelihood, _, _ = target_layer(x_acoustic, x_final)
                    loss = torch.gather(neg_log_likelihood, 2, ys.unsqueeze(-1)).mean()
                    val_losses.append(loss.item())
                    loop_val.set_postfix(loss=loss.item())
            else:
                for xs, ys in loop_val:
                    xs, ys = xs.to(DEVICE), ys.to(DEVICE)
                    neg_log_likelihood, _, _ = target_layer(xs)
                    loss = torch.gather(neg_log_likelihood, 2, ys.unsqueeze(-1)).mean()
                    val_losses.append(loss.item())
                    loop_val.set_postfix(loss=loss.item())

        avg_val_loss = np.mean(val_losses)

        # ---- Save best ----
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_train_loss = avg_train_loss
            best_epoch = epoch
            save_path = os.path.join(SAVE_PATH, experiment_name)
            os.makedirs(save_path, exist_ok=True)
            ckpt_path = os.path.join(save_path, "best.pt")
            torch.save(target_layer.state_dict(), ckpt_path)

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")
    
    return {
        "train_loss": float(best_train_loss),
        "val_loss": float(best_val_loss),
        "best_val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch)
    }


if __name__ == "__main__":
    os.makedirs(SAVE_PATH, exist_ok=True)
    results = train()

    print("\n====== Training Summary ======")
    print(f"Best Epoch: {results['best_epoch']}")
    print(f"Train Loss at Best: {results['train_loss']:.6f}")
    print(f"Validation Loss at Best: {results['val_loss']:.6f}")
    print("================================\n")
