import argparse
import json
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
import torch.nn.functional as F
import numpy as np
from datasets import load_dataset
import utils.config as CFG
from utils.modules import ODL, FL
from utils.utils import normalize
from glm_saga.elasticnet import IndexedTensorDataset, glm_saga
from torch.utils.data import DataLoader, TensorDataset
import pytorch_lightning as pl

DEVICE = torch.device("cuda:5" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser()
# 通用参数
parser.add_argument("--dataset", type=str, default="Conversation")
parser.add_argument("--base_path", type=str, default="/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/Data")
parser.add_argument("--save_dir", type=str,
                    default="/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/CKPT/FL_checkpoints")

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

parser.add_argument("--odl_folder", type=str, default="understanding--mean_pooling-standard-64-0.0001-4.14")

# FL参数
parser.add_argument("--mode", type=str, default="regular")
parser.add_argument("--batch_size", type=int, default=128)

# Saga参数
parser.add_argument("--saga_epoch", type=int, default=2000)
parser.add_argument("--saga_batch_size", type=int, default=64)

def get_preds(hidden_states, target_layer):
    preds = []
    for hidden in hidden_states:
        if args.normalize == "standard":
            mean, std = hidden.mean(), hidden.std() + 1e-6
            hidden = (hidden - mean) / std
        elif args.normalize == "l2":
            norm = np.linalg.norm(hidden) + 1e-6
            hidden = hidden / norm
        elif args.normalize == "none":
            pass
        else:
            raise ValueError(f"未知 normalize 策略: {args.normalize}")
        
        hidden = torch.tensor(hidden).to(DEVICE).unsqueeze(0)
        neg_log_likelihood, _, _ = target_layer(hidden)
        pred_label = torch.argmin(neg_log_likelihood, dim=2) + 1
        preds.append(pred_label.to(torch.float32).cpu().numpy())
        
    preds = torch.tensor(np.vstack(preds))
    
    return preds

def train(args):
    base_path = args.base_path
    hidden_base_path = f"{args.base_path}/hidden_states/{args.hidden_type}_{args.prompt}_sample{args.random_sample}"
    
    ODL_CKPT_PATH = f"/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/CKPT/ODL_checkpoints/{args.odl_folder}/best.pt"
    odl_ckpt_dirname = os.path.basename(os.path.dirname(ODL_CKPT_PATH))

    # 拼接 FL 保存路径
    fl_save_dir = os.path.join(
        "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/CKPT/FL_checkpoints",
        odl_ckpt_dirname
    )
    
    os.makedirs(fl_save_dir, exist_ok=True)
    
    # ========= 1. 加载数据 ==========
    print("loading data...")
    train_hidden_states = np.load(os.path.join(hidden_base_path, "train_data.npy"), allow_pickle=True)
    val_hidden_states = np.load(os.path.join(hidden_base_path, "validation_data.npy"), allow_pickle=True)
    test_hidden_states = np.load(os.path.join(hidden_base_path, "test_data.npy"), allow_pickle=True)
    
    data_files = {
        "train": os.path.join(base_path, "json/train_dataset.jsonl"),
        "validation": os.path.join(base_path, "json/val_dataset.jsonl"),
        "test": os.path.join(base_path, "json/test_dataset.jsonl"),
    }
    
    dataset = load_dataset("json", data_files=data_files)
    
    train_dataset = dataset["train"]
    val_dataset = dataset["validation"]
    test_dataset = dataset["test"]  
    
    concept_set = CFG.concept_set[args.dataset] # concepts.Conversation
    
    train_labels = [item["label"] for item in train_dataset]
    val_labels = [item["label"] for item in val_dataset]
    test_labels = [item["label"] for item in test_dataset]
    
    # ========= 2. 加载目标层 ==========
    print("loading target layer...")
    target_layer = ODL(len(concept_set), args.dropout).to(DEVICE)
    target_layer.load_state_dict(torch.load(ODL_CKPT_PATH, map_location=DEVICE))
    target_layer.eval()
    
    # ========= 3. 获取预测分数 ==========
    print("fetching predictions...")
    train_preds = get_preds(train_hidden_states, target_layer)
    val_preds = get_preds(val_hidden_states, target_layer)
    test_preds = get_preds(test_hidden_states, target_layer)
        
    # ========= 4. 训练FL ==========
    # 得到归一化后的训练特征，计算均值与标准差（沿着第0维计算）
    # train_c, train_mean, train_std = train_preds, train_preds.mean(), train_preds.std()
    # train_c = (train_c - train_mean) / train_std
    # train_c = F.relu(train_c)
    train_c, train_mean, train_std = normalize(train_preds, d=0)
    # train_c = F.relu(train_c)
    
    torch.save(train_mean, os.path.join(fl_save_dir, 'train_mean'))
    torch.save(train_std, os.path.join(fl_save_dir, 'train_std'))
    
    val_c, _, _ = normalize(val_preds, d=0, mean=train_mean, std=train_std)
    # val_c = F.relu(val_c)
    
    test_c, _, _ = normalize(test_preds, d=0, mean=train_mean, std=train_std)
    # test_c = F.relu(test_c)
    
    train_y = torch.LongTensor(train_labels)
    indexed_train_ds = IndexedTensorDataset(train_c, train_y) 

    val_y = torch.LongTensor(val_labels)
    val_ds = TensorDataset(val_c, val_y)

    test_y = torch.LongTensor(test_labels)
    test_ds = TensorDataset(test_c, test_y)

    # 绑定线性层的特征输入与标签输出
    indexed_train_loader = DataLoader(indexed_train_ds, batch_size=args.saga_batch_size, num_workers=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.saga_batch_size, num_workers=8, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.saga_batch_size, num_workers=8, shuffle=False)
    
    # sagaMethod(train_c, indexed_train_loader, val_loader, test_loader)
    
    trainer = pl.Trainer(
        max_epochs=200,
        accelerator="cuda" if torch.cuda.is_available() else "cpu",
        devices=1,
        log_every_n_steps=10
    )

    model = FL(
        input_dim=train_c.shape[1],
        num_classes=CFG.class_num[args.dataset],
        lr=1e-4,
        bias=False,           # 去掉 bias
        baseline_shift=0.0    # 输入统一减3
    )

    trainer.fit(model, indexed_train_loader, val_loader)

    trainer.test(model, test_loader)

    torch.save(model.linear.weight.data, os.path.join(fl_save_dir, "W_dense.pt"))
    if model.linear.bias is not None:
        torch.save(model.linear.bias.data, os.path.join(fl_save_dir, "b_dense.pt"))
    
    print(model.linear.weight.data)

def sagaMethod(train_c, indexed_train_loader, val_loader, test_loader):
    print("dim of concept features: ", train_c.shape[1])
    linear = torch.nn.Linear(train_c.shape[1], CFG.class_num[args.dataset])
    linear.weight.data.zero_()
    linear.bias.data.zero_()
    linear.bias.requires_grad = False
    STEP_SIZE = 0.05
    ALPHA = 0.99
    metadata = {}
    metadata['max_reg'] = {}
    metadata['max_reg']['nongrouped'] = 0.0007

    print("training final layer...")
    output_proj = glm_saga(linear, indexed_train_loader, STEP_SIZE, args.saga_epoch, ALPHA, k=10,
                            val_loader=val_loader, test_loader=test_loader, do_zero=True,
                            n_classes=CFG.class_num[args.dataset])

    print("save weights with test acc:", output_proj['path'][-1]['metrics']['acc_test'])
    W_g = output_proj['path'][-1]['weight']
    b_g = output_proj['path'][-1]['bias']


    output_proj = glm_saga(linear, indexed_train_loader, STEP_SIZE, args.saga_epoch, ALPHA, epsilon=1, k=1,
                            val_loader=val_loader, test_loader=test_loader, do_zero=False,
                            n_classes=CFG.class_num[args.dataset], metadata=metadata, n_ex=train_c.shape[0])
        
    print("save the sparse weights with test acc:", output_proj['path'][0]['metrics']['acc_test'])
    W_g_sparse = output_proj['path'][0]['weight']
    b_g_sparse = output_proj['path'][0]['bias']

    print(W_g_sparse)
    print(b_g_sparse)
        
    torch.save(W_g, f"/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/FL_checkpoints/{args.prompt}--{args.hidden_type}-{args.normalize}-{args.odl_batch_size}-{args.lr}-{args.scale}" + 'W_g_dense.pt')
    # torch.save(b_g, "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/FL_checkpoints/" + 'b_g.pt')
    torch.save(W_g_sparse, "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/FL_checkpoints/{args.prompt}--{args.hidden_type}-{args.normalize}-{args.odl_batch_size}-{args.lr}-{args.scale}" + 'W_g_sparse.pt')
    # torch.save(b_g_sparse, "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/FL_checkpoints/" + 'b_g_sparse.pt')


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args = parser.parse_args()
    
    os.makedirs(args.save_dir, exist_ok=True)
    train(args)