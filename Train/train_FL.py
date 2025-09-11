import argparse
import json
import os
import torch
import torch.nn.functional as F
import numpy as np
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor, BatchFeature
from datasets import load_dataset
import config as CFG
from modules import CBL, ODL, FL
from glm_saga.elasticnet import IndexedTensorDataset, glm_saga
from torch.utils.data import DataLoader, TensorDataset
from qwen_omni_utils import process_mm_info
from utils import normalize, eos_pooling
import pytorch_lightning as pl

DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="Conversation")
parser.add_argument("--target", type=str, default="odl")
parser.add_argument("--hidden_type", type=str, default="mean_pooling")
parser.add_argument("--mode", type=str, default="regular")
# parser.add_argument("--tune_layer_only", type=argparse.BooleanOptionalAction)
parser.add_argument("--cbl_only_batch_size", type=int, default=2)
parser.add_argument("--cp_path", type=str, default="/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/ODL_checkpoints/mean-standard-64-0.0001-3.7/ODL_best.pt")
parser.add_argument("--batch_size", type=int, default=128)
parser.add_argument("--normalize", type=str, default="standard")
parser.add_argument("--saga_epoch", type=int, default=2000)
parser.add_argument("--saga_batch_size", type=int, default=64)

parser.add_argument("--max_length", type=int, default=512)
parser.add_argument("--num_workers", type=int, default=0)
parser.add_argument("--dropout", type=float, default=0.1)

MEAN_POOLING_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/pooling_hidden_states_understanding_sampleTrue"
LAST_HIDDEN_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/last_hidden_states"
ODL_CKPT_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/ODL_checkpoints/mean-standard-64-0.0001-3.7/ODL_best.pt"

def get_preds(hidden_states):
    preds = []
    for hidden in hidden_states:
        hidden = torch.tensor(hidden).to(DEVICE)
        hidden = hidden.unsqueeze(0) # 对齐训练时batch维度
        if args.normalize == "standard":
            mean, std = hidden.mean(), hidden.std() + 1e-6
            normalized_hidden = (hidden - mean) / std
        neg_log_likelihood, _, _ = target_layer(normalized_hidden)
        pred_label = torch.argmin(neg_log_likelihood, dim=2) + 1
        preds.append(pred_label.to(torch.float32).cpu().numpy())
        
    preds = torch.tensor(np.vstack(preds))
    
    return preds

if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args = parser.parse_args()
    
    # ========= 1. 加载数据 ==========
    print("loading data...")
    # 预推理得到的hidden
    if args.hidden_type == "mean_pooling":
        train_hidden_states = np.load(os.path.join(MEAN_POOLING_PATH, "train_hidden_states.npy"), allow_pickle=True)
        val_hidden_states = np.load(os.path.join(MEAN_POOLING_PATH, "validation_hidden_states.npy"), allow_pickle=True)
        test_hidden_states = np.load(os.path.join(MEAN_POOLING_PATH, "test_hidden_states.npy"), allow_pickle=True)
    elif args.hidden_type == "last_hidden":
        train_hidden_states = np.load(os.path.join(LAST_HIDDEN_PATH, "train_hidden_states.npy"), allow_pickle=True)
        val_hidden_states = np.load(os.path.join(LAST_HIDDEN_PATH, "validation_hidden_states.npy"), allow_pickle=True)
        test_hidden_states = np.load(os.path.join(LAST_HIDDEN_PATH, "test_hidden_states.npy"), allow_pickle=True)
        
    data_files = {
        "train": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/train_dataset.jsonl",
        "validation": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/val_dataset.jsonl",
        "test": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/test_dataset.jsonl"
    }
        
    dataset = load_dataset("json", data_files=data_files)
    train_dataset = dataset["train"]
    val_dataset = dataset["validation"]
    test_dataset = dataset["test"]   
    
    # 读取概念集
    concept_set = CFG.concept_set[args.dataset] # concepts.Conversation
    
    # 读取labels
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
    if args.mode == "regular":
        train_preds = get_preds(train_hidden_states)
        val_preds = get_preds(val_hidden_states)
        test_preds = get_preds(test_hidden_states)
    elif args.mode == "examine":
        train_scores = torch.tensor(np.load("/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/concept_scores/train_concept_scores.npy"))
        val_scores = torch.tensor(np.load("/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/concept_scores/val_concept_scores.npy"))
        test_scores = torch.tensor(np.load("/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/concept_scores/test_concept_scores.npy"))
    
    # ========= 4. 训练FL ==========
    # 得到归一化后的训练特征，计算均值与标准差（沿着第0维计算）
    if args.mode == "regular":
        train_c, train_mean, train_std = train_preds, train_preds.mean(), train_preds.std()
        val_c, val_mean, val_std = val_preds, val_preds.mean(), val_preds.std()
        test_c, test_mean, test_std = test_preds, test_preds.mean(), test_preds.std()
    elif args.mode == "examine":
        train_c, train_mean, train_std = train_scores, train_scores.mean(), train_scores.std()
        val_c, val_mean, val_std = val_scores, val_scores.mean(), val_scores.std()
        test_c, test_mean, test_std = test_scores, test_scores.mean(), test_scores.std()
        
    # 调用ReLU，将负值截断为0（在我们这里貌似本身就不存在负值）
    train_c = F.relu(train_c) - 3
    val_c = F.relu(val_c) - 3
    test_c = F.relu(test_c) - 3
    
    model_name = "_ours.py"
    torch.save(train_mean, 'train_mean')
    torch.save(train_std, 'train_std')
    
    train_y = torch.LongTensor(train_labels)
    indexed_train_ds = IndexedTensorDataset(train_c, train_y) 

    val_y = torch.LongTensor(val_labels)
    val_ds = TensorDataset(val_c, val_y)

    test_y = torch.LongTensor(test_labels)
    test_ds = TensorDataset(test_c, test_y)

    # 绑定线性层的特征输入与标签输出
    indexed_train_loader = DataLoader(indexed_train_ds, batch_size=args.saga_batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.saga_batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.saga_batch_size, shuffle=False)

    """print("dim of concept features: ", train_c.shape[1])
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
    
    torch.save(W_g, "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/FL_checkpoints/" + 'W_g.pt')
    # torch.save(b_g, "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/FL_checkpoints/" + 'b_g.pt')
    torch.save(W_g_sparse, "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/FL_checkpoints/" + 'W_g_sparse.pt')
    # torch.save(b_g_sparse, "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/FL_checkpoints/" + 'b_g_sparse.pt')"""

    trainer = pl.Trainer(
        max_epochs=200,
        accelerator="cuda:1" if torch.cuda.is_available() else "cpu",
        devices=1,
        log_every_n_steps=10
    )

    model = FL(
        input_dim=train_c.shape[1],
        num_classes=CFG.class_num[args.dataset],
        lr=1e-2,
        bias=False,           # 去掉 bias
        baseline_shift=3.0    # 输入统一减3
    )

    trainer.fit(model, indexed_train_loader, val_loader)

    trainer.test(model, test_loader)

    torch.save(model.linear.weight.data, "W_dense.pt")
    if model.linear.bias is not None:
        torch.save(model.linear.bias.data, "b_dense.pt")
    
    print(model.linear.weight.data)
