import argparse
import os
import gc
import json
import time
import torch
import tqdm
import swanlab
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
import numpy as np
import config as CFG
import pandas as pd
# import flash_attn
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from datasets import load_dataset, load_from_disk, concatenate_datasets
from modules import CBL, ODL
from utils import cos_sim_cubed, ordinal_regression_loss, get_labels, eos_pooling, normalize
from qwen_omni_utils import process_mm_info
from tqdm import tqdm
from vllm import LLM, SamplingParams

"""swanlab.init(
    project="Qwen-CBLLM",
    workspace="Centauri",
    config={
        "learning_rate": 1e-4,
        "batch_size": 32,
        "epochs": 25,
        "dataset": "Conversation",
        "backbone": "qwen2_5omni"
    }
)"""

# os.environ["CUDA_VISIBLE_DEVICES"] = "1,2,3"

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="Conversation")
parser.add_argument("--backbone", type=str, default="qwen2_5omni", help="qwen2_5omni")
parser.add_argument('--tune_layer_only', action=argparse.BooleanOptionalAction)
parser.add_argument("--target", type=str, default="odl")
parser.add_argument("--cbl_only_batch_size", type=int, default=4)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--max_length", type=int, default=512)
parser.add_argument("--num_workers", type=int, default=4)
parser.add_argument("--thinker_devices", type=json.loads, default="[1]")
parser.add_argument("--dropout", type=float, default=0.1)
parser.add_argument("--prompt", type=str, default="understanding", help="understanding or transcribe")

MODEL_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/Qwen/Qwen2.5_omni"
TRAIN_SCORES_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/concept_scores/train_concept_scores.npy"
VAL_SCORES_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/concept_scores/val_concept_scores.npy"
TEST_SCORES_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/concept_scores/test_concept_scores.npy"
CBL_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/CBL_checkpoints"
ODL_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/ODL_checkpoints"

processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH)

# 将编码过的音频输入和得分打包为数据
class ClassificationDataset(torch.utils.data.Dataset):
    def __init__(self, inputs, scores):
        # inputs为一个包含了模型输入的DatasetDict，元素格式：
        # {
        #    "audio": "audio_path",
        #    "label": 0/1,
        #    "label_text": "human"/"machine",
        #    "messages": [...],
        # } 
        self.inputs = inputs
        
        # scores是一个二维数组，包含了每条数据的标签分数，形状为 (num_samples, num_concepts)
        self.scores = scores
            
    def __getitem__(self, idx):
        t = self.inputs[idx]
        y = self.scores[idx]

        return t, y

    def __len__(self):
        return len(self.inputs)

# 用传入的数据创建一个Dataset，然后封装成PyTorch的DataLoader
def build_loaders(inputs, scores, mode):
    # dataset[0] = ({'audio': '/mnt/data6t/ruiyu/jiabao/TuringTest/Data/train/input/audio/zx_sipei_train_T04_4_HH.wav', 'label': 0, 'label_text': 'human', 'messages': [...]}, array(...)) 获取一个(inputs[0], scores[0])的元组
    # dataset.inputs["messages"] 可以获取inputs中messages一列
    # dataset.inputs[0]["messages"] == dataset.inputs["messages"][0]
    dataset = ClassificationDataset(inputs, scores)
    
    # 获取封装的batch_size
    if args.tune_layer_only:
        batch_size = args.cbl_only_batch_size
    else:
        batch_size = args.batch_size
        
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, num_workers=args.num_workers, collate_fn=collate_fn,
                                            shuffle=True if mode == "train" else False)
    return dataloader

def map_dataset(dataset, processor, dataset_type):
    if args.prompt == "understanding":
        sys_prompt = "你是一个能够准确识别出对话音频中回应者一方各种声学以及语义行为特征的专家，包括但不限于语音强度、语调、语速、停顿、重音、语义特征、情感特征、语气特征等。"
        prompt = "对音频中回应方（第二个说话人）的语音及语义特征进行收集与综合理解"
    elif args.prompt == "transcribe":
        sys_prompt = "You are a speech recognition model."
        prompt = "对音频中的对话内容进行转录"
    
    # e代表map时遍历的数据
    def encode(e):
        # 构造消息
        messages_json = json.dumps([
            {
                "role": "system", 
                "content": [{"type": "text", "text": sys_prompt}]
            },
            {
                "role": "user", 
                "content": [
                    {"type": "audio", "audio": e["audio"]},
                    {"type": "text", "text": prompt}
                ]
            }
        ])
        
        # 更改后，构建数据集时仅构建messages，在训练组成batch时再调用processor，直接进行推理。这样也避免了提前转化成tensor数据的计算开销
        return {"messages": messages_json, "label": e["label"]}
    
    print(f"Constructing {dataset_type} dataset")
    
    # Dataset的返回类型是dict，键包括{"audio", "label", "label_text", "messages"}
    encoded_dataset = dataset.map(encode, batched=False)
    
    return encoded_dataset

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

"""def parallel_train(rank, world_size, args):
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    
    preLM = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype="auto"
    ).cuda(rank)
    
    return"""

if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args = parser.parse_args()
        
    # ==== 数据读取 ====        

    # 加载数据集
    print("loading data...")
        
    data_files = {
        "train": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/train_dataset.jsonl",
        "validation": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/val_dataset.jsonl",
        "test": "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/json/test_dataset.jsonl"
    }
        
    dataset = load_dataset("json", data_files=data_files)
    train_dataset = dataset["train"]
    val_dataset = dataset["validation"]
    test_dataset = dataset["test"]
            
    print("training data len: ", len(train_dataset))
    print("validation data len: ", len(val_dataset))
    print("test data len: ", len(test_dataset))
    print("tokenizing...")
    
    """if args.backbone == "qwen2_5omni":
        processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH)
    else:
        raise Exception("backbone should be qwen2_5omni")"""
    
    # 批数据集，column_names = ['audio', 'label', 'label_text', 'messages']
    encoded_train_dataset = map_dataset(train_dataset, processor, "train")  
    encoded_val_dataset = map_dataset(val_dataset, processor, "validation")  
    encoded_test_dataset = map_dataset(test_dataset, processor, "test")  
        
    # 读取概念集
    concept_set = CFG.concept_set[args.dataset] # concepts.Conversation
    print("concept_set:", len(concept_set))
        
    # 读取概念分数
    training_scores = np.load(TRAIN_SCORES_PATH) 
    validation_scores = np.load(VAL_SCORES_PATH)
    test_scores = np.load(TEST_SCORES_PATH)
        
    print("creating dataloader...")
    # 加载数据加载器
    train_loader = build_loaders(encoded_train_dataset, training_scores, mode="train")
    val_loader = build_loaders(encoded_val_dataset, validation_scores, mode="val")
    test_loader = build_loaders(encoded_test_dataset, test_scores, mode="test")
        
    # ==== 加载模型及目标层 ====            
    # 根据训练目标加载神经网络层
    if args.backbone == "qwen2_5omni":
        if args.tune_layer_only:
            preLM = Qwen2_5OmniForConditionalGeneration.from_pretrained(
                MODEL_PATH,
                torch_dtype="auto",
                device_map="cuda:3"
                # attn_implementation="flash_attention_2"
            )
            preLM.eval()
            # 加载使用cos_cubed_loss的原始cbl层
            if args.target == "cbl":
                print("loading target layer: Concept Bottleneck Layer...")
                target_layer = CBL(len(concept_set), args.dropout).to(preLM.device).to(preLM.dtype)
                model_name = "cbl"
            # 加载替换为ordinal_regression_loss的odl层
            elif args.target == "odl":
                print("loading target layer: Ordinal Regreesion Layer...")
                target_layer = ODL(len(concept_set), args.dropout).to(preLM.device).to(preLM.dtype)
                model_name = "odl"
            optimizer = torch.optim.Adam(target_layer.parameters(), lr=1e-4)
    else:
        raise Exception("backbone should be qwen2_5omni")
        
    # ==== 开始训练 ====
        
    print("start training...")
    best_loss = float("inf")
        
    if args.tune_layer_only:
        model_name += "_layer_only"
            
    start = time.time()
    if args.target == "cbl":
        epochs = CFG.cbl_epochs[args.dataset]
    elif args.target == "odl":
        epochs = CFG.odl_epochs[args.dataset]
            
    # 训练
    for e in range(epochs):
        print("Epoch", e+1, ":")
        if args.tune_layer_only:
            target_layer.train()
        training_loss = []
        # train_bar = tqdm(train_loader, desc="Training", ncols=100)

        for idx, (batch, scores) in enumerate(train_loader):
            
            # 训练CBL时并不需要labels
            # labels = torch.tensor([item["label"] for item in batch], dtype=torch.float32)
            
            messages_batch = [item for item in batch]
            scores = torch.stack([torch.tensor(item) for item in scores], dim=0)
            
            # 获取一个batch的text与audios
            text = processor.apply_chat_template(messages_batch, tokenize=False, add_generation_prompt=True)
            audios, images, videos = process_mm_info(messages_batch, use_audio_in_video=True)
            
            # 得到批处理的输入（自动padding）
            inputs = processor(
                text=text,
                audio=audios,
                images=images,
                videos=videos,
                return_tensors="pt",
                padding=True,
                use_audio_in_video=True,
            )
            
            # inputs：BatchFeature，一个表现类似字典的数据类型，可以通过键访问
            # inputs.shape
            inputs = inputs.to(preLM.device).to(preLM.dtype) 
            scores = scores.to(preLM.device).to(torch.int64)
                
            # Qwen2.5Omni不会计算梯度，其参数不会更新
            if args.tune_layer_only:
                with torch.no_grad():
                    # 需要优化：避免调用.generate()来获取last_hidden_state（有额外的线性层softmax）
                    output = preLM.generate(**inputs, use_audio_in_video=True, return_audio=False, thinker_max_new_tokens=256, thinker_do_sample=False, return_dict_in_generate=True, output_hidden_states=True)
                    hidden_states = output.hidden_states
                    
                    # 可以替换成.forward()，但需要检查传参方法
                    # LM_features = preLM.forward(input_ids=batch_input["input_ids"], attention_mask=batch_input["attention_mask"], input_features=batch_input["input_features"], feature_attention_mask=batch_input["feature_attention_mask"]).last_hidden_state[:, 0, :]
                    
                    # 用于检测是否正确处理数据（已验证）
                    # print(processor.batch_decode(output.sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0])
                
            # 取所有时间步输出的hidden_states，len(last_layer_states) = 128，last_layer_states[0].shape = [batch_size, seq_len, hidden_dim]
            # last_layer_states中包含了128个时间步下输出的张量
            # last_layer_states = [hs[-1] for hs in hidden_states] # for hs in hidden_states：在时间步维度上迭代，每次取最后一层
            
            # 将所有时间步的输出拼接起来。拼接后size(last_layer_hidden) = [batch_size, 128, 3584]
            # last_layer_hidden = torch.cat(last_layer_states, dim=1) 
            # 平均池化，dim=1表示沿着时间步维度进行平均池化。池化后size(mean_pooled) = [batch_size, 3584]
            # 有优化空间，可以考虑其他方式
            # mean_pooled = last_layer_hidden.mean(dim=1)
            # mean_pooled = F.normalize(mean_pooled, p=2, dim=1, eps=1e-6)
            
            # 取最后一个时间步的输出
            last_layer_hidden = hidden_states[-1][-1][:, -1, :]
                
            # 做分类任务，应该取何种hidden_states
            
            # last_hidden_state = torch.cat(last_hidden_state, dim=1)
            # 获取最后decoder层的输出。size = [batch_size, 3584]
                
            # 原cos_cubed损失函数
            if args.target == "cbl":
                cbl_features = target_layer(last_layer_hidden)
                loss = -cos_sim_cubed(cbl_features, scores).float()
            # 基于Ordinal regression的损失函数
            elif args.target == "odl": 
                neg_log_likelihood, _ = target_layer(last_layer_hidden)
                # loss = ordinal_regression_loss(probs, scores).float()
                # torch.gather：在neg_log_likelihood∈[4, 18, 5]的类别维度上，按照真实值取值
                # 取值后变为[4, 18]
                # NLL = -log(P(真实类别|输入))
                # loss = 1/N * Σ-log(P(label|logits))
                loss = torch.gather(neg_log_likelihood, 2, scores.unsqueeze(-1)).mean()
                
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            training_loss.append(loss.detach().cpu().float().numpy())
            # train_bar.set_postfix(loss=training_loss[-1])
                
        avg_training_loss = sum(training_loss) / len(training_loss)
        swanlab.log({"training_loss": avg_training_loss})
        print("training loss:", avg_training_loss)
            
        # 验证
        if args.tune_layer_only:
            target_layer.eval()
        val_loss = []
        # val_bar = tqdm(val_loader, desc="Validation", ncols=100)
        for idx, (batch, scores) in enumerate(val_loader):
            messages_batch = [item for item in batch]
            scores = torch.stack([torch.tensor(item) for item in scores], dim=0)
            
            # 获取一个batch的text与audios
            text = processor.apply_chat_template(messages_batch, tokenize=False, add_generation_prompt=True)
            audios, images, videos = process_mm_info(messages_batch, use_audio_in_video=True)
            
            # 得到批处理的输入（自动padding）
            inputs = processor(
                text=text,
                audio=audios,
                images=images,
                videos=videos,
                return_tensors="pt",
                padding=True,
                use_audio_in_video=True,
            )
            
            inputs = inputs.to(preLM.device).to(preLM.dtype) 
            scores = scores.to(preLM.device).to(torch.int64)
                
            with torch.no_grad():
                hidden_states = preLM.generate(**inputs, use_audio_in_video=True, return_audio=False, thinker_max_new_tokens=128, thinker_do_sample=False, return_dict_in_generate=True, output_hidden_states=True).hidden_states
            # last_layer_states = [hs[-1] for hs in hidden_states] 
            # last_layer_hidden = torch.cat(last_layer_states, dim=1) 
            # mean_pooled = last_layer_hidden.mean(dim=1)
            # mean_pooled = F.normalize(mean_pooled, p=2, dim=1, eps=1e-6)
            
            last_layer_hidden = hidden_states[-1][-1][:, -1, :]
            
            # 原cos_cubed损失函数
            if args.target == "cbl":
                cbl_features = target_layer(mean_pooled)
                loss = -cos_sim_cubed(cbl_features, scores).float()
            elif args.target == "odl": # 基于Ordinal regression的损失函数
                neg_log_likelihood, _ = target_layer(mean_pooled)
                # loss = ordinal_regression_loss(probs, scores).float()
                # torch.gather：在neg_log_likelihood∈[4, 18, 5]的类别维度上，按照真实值取值
                # NLL = -log(P(真实类别|输入))，计算的是模型在真实类别上的概率
                # loss = 1/N * Σ-log(P(label|logits))
                loss = torch.gather(neg_log_likelihood, 2, scores.unsqueeze(-1)).mean()
                
            val_loss.append(loss.detach().cpu().float().numpy())
            # val_bar.set_postfix(loss=val_loss[-1])
                
        avg_val_loss = sum(val_loss) / len(val_loss)
        swanlab.log({"validation_loss": avg_val_loss})
        print("validation loss:", avg_val_loss)
        if avg_val_loss < best_loss:
            print("saving best model...")
            best_loss = avg_val_loss
            if args.tune_layer_only:
                if args.target == "cbl":
                    torch.save(target_layer.state_dict(), os.path.join(CBL_PATH, f"Qwen2_5OCBL_{e}.pt"))
                    print(f"best model saved to {CBL_PATH}")
                elif args.target == "odl":
                    torch.save(target_layer.state_dict(), os.path.join(ODL_PATH, f"Qwen2_5OODL_{e}.pt"))
                    print(f"best model saved to {ODL_PATH}")
                
            
        
