import argparse
import os
import numpy as np
import torch
import swanlab
from torch.utils.data import Dataset, DataLoader

import config as CFG
from modules import ODL

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="Conversation")
parser.add_argument("--train_scores", type=str,
                    default="/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/concept_scores/train_concept_scores.npy")
parser.add_argument("--val_scores", type=str,
                    default="/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/concept_scores/val_concept_scores.npy")
parser.add_argument("--save_dir", type=str,
                    default="/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/ODL_checkpoints")

parser.add_argument("--scale", type=float, default=3.7)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--epochs", type=int, default=500)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--dropout", type=float, default=0.1)

parser.add_argument("--pooling", type=str, choices=["none", "mean", "last"], default="mean",
                    help="序列池化策略: none(默认直接使用) / mean / last")
parser.add_argument("--normalize", type=str, choices=["none", "standard", "l2"], default="standard",
                    help="hidden_states 归一化方式: none | standard | l2")

MEAN_POOLING_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/pooling_hidden_states_understanding_sampleTrue"
LAST_HIDDEN_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/last_hidden_states"

# 构建数据集
class HiddenStateDataset(Dataset):
    def __init__(self, hidden_path, scores_path, normalize="none"):
        """
        hidden_path: npy 文件路径, shape [N, D] 或 [N, T, D]
        scores_path: npy 文件路径, shape [N, num_concepts]
        normalize: "none" | "standard" | "l2"
        """
        self.hidden_states = np.load(hidden_path, allow_pickle=True)
        self.scores = np.load(scores_path)

        assert len(self.hidden_states) == len(self.scores), \
            f"数量不匹配: hidden {len(self.hidden_states)} vs scores {len(self.scores)}"

        self.normalize = normalize

    def __len__(self):
        return len(self.scores)

    def __getitem__(self, idx):
        x = self.hidden_states[idx]
        y = self.scores[idx]

        # Normalize
        if self.normalize == "standard":
            mean, std = x.mean(), x.std() + 1e-6
            x = (x - mean) / std
        elif self.normalize == "l2":
            norm = np.linalg.norm(x) + 1e-6
            x = x / norm
        elif self.normalize == "none":
            pass
        else:
            raise ValueError(f"未知 normalize 策略: {self.normalize}")

        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


# 训练函数
def train(args):
    device = torch.device("cuda:5" if torch.cuda.is_available() else "cpu")

    # 数据集
    if args.pooling == "mean":
        train_dataset = HiddenStateDataset(
            os.path.join(MEAN_POOLING_PATH, "train_hidden_states.npy"),
            args.train_scores,
            normalize=args.normalize
        )
        val_dataset = HiddenStateDataset(
            os.path.join(MEAN_POOLING_PATH, "validation_hidden_states.npy"),
            args.val_scores,
            normalize=args.normalize
        )
    elif args.pooling == "last":
        train_dataset = HiddenStateDataset(
            os.path.join(LAST_HIDDEN_PATH, "train_hidden_states.npy"),
            args.train_scores,
            normalize=args.normalize
        )
        val_dataset = HiddenStateDataset(
            os.path.join(LAST_HIDDEN_PATH, "validation_hidden_states.npy"),
            args.val_scores,
            normalize=args.normalize
        )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # 模型
    concept_set = CFG.concept_set[args.dataset]
    target_layer = ODL(len(concept_set), args.dropout, args.scale).to(device)
    original_scales = target_layer.scale.detach().cpu().numpy()

    optimizer = torch.optim.Adam(target_layer.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    for epoch in range(args.epochs):
        # print(f"\nEpoch {epoch+1}/{args.epochs}")

        # ---- Training ----
        target_layer.train()
        train_losses = []
        for xs, ys in train_loader:
            xs, ys = xs.to(device), ys.to(device)

            neg_log_likelihood, _, _ = target_layer(xs)   # xs: [B, D]
            loss = torch.gather(neg_log_likelihood, 2, ys.unsqueeze(-1)).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        avg_train_loss = np.mean(train_losses)
        # print(f"Train loss: {avg_train_loss:.4f}")
        swanlab.log({"training_loss": avg_train_loss})

        # ---- Validation ----
        target_layer.eval()
        val_losses = []
        with torch.no_grad():
            for xs, ys in val_loader:
                xs, ys = xs.to(device), ys.to(device)
                neg_log_likelihood, link_mat, z = target_layer(xs)
                loss = torch.gather(neg_log_likelihood, 2, ys.unsqueeze(-1)).mean()
                val_losses.append(loss.item())

        avg_val_loss = np.mean(val_losses)
        # print(f"Val loss: {avg_val_loss:.4f}")
        swanlab.log({"val_loss": avg_val_loss})

        # scale = target_layer.scale.item()
        # swanlab.log({"scale": scale})

        # 保存最好模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = os.path.join(args.save_dir, "ODL_best.pt")
            torch.save(target_layer.state_dict(), save_path)
            # print(f"Saved best model to {save_path}")
        
    # print(target_layer.state_dict())
    scales = target_layer.scale.detach().cpu().numpy().tolist()
    original_scales = original_scales.tolist()
    line = swanlab.echarts.Line()
    line.add_xaxis(["记忆一致性", "逻辑连贯性", "读音正确性", "多语言混杂", "语言不精确性", "填充词使用", "隐喻与语用用意", "节奏", "语调", "重读", "辅助性发声", "微生理杂音", "发音不稳定性", "口音", "谄媚", "书面化表达", "语义上的情感表达", "声学上的情感表达"])
    line.add_yaxis("scale", scales)
    line.add_yaxis("initial_scale", original_scales)
    swanlab.log({"line": line})

# =========================
# Main
# =========================
if __name__ == "__main__":
    args = parser.parse_args()
    experiment_name = f"{args.pooling}-{args.normalize}-{args.batch_size}-{args.lr}-{args.scale}"
    swanlab.init(
        project="Qwen-CBLLM",
        workspace="Centauri",
        experiment_name=experiment_name,
        config={
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "dataset": args.dataset,
            "backbone": "qwen2_5omni",
            "pooling": args.pooling,
            "scale": args.scale
        }
    )

    os.makedirs(args.save_dir, exist_ok=True)
    train(args)
