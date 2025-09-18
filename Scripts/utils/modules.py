import torch
from torch import nn
import torch.nn.functional as F
from transformers import RobertaModel, GPT2Model
import os
from .utils import eos_pooling
import pytorch_lightning as pl

MODEL_PATH = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/Qwen/Qwen2.5_omni"

class CBL(nn.Module):
    def __init__(self, concept_dim, dropout):
        super().__init__()
        # 将输入从3584映射到concept_dim
        self.projection = nn.Linear(3584, concept_dim) 
        self.gelu = nn.GELU()
        self.fc = nn.Linear(concept_dim, concept_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        projected = self.projection(x)
        x = self.gelu(projected)
        x = self.fc(x)
        x = self.dropout(x)
        x = x + projected
        return x
    
class CBL_2(nn.Module):
    def __init__(self, concept_dim, dropout):
        super().__init__()
        # 将输入从3584映射到concept_dim
        self.projection = nn.Linear(3584, 253) 
        self.gelu1 = nn.GELU()
        self.projection2 = nn.Linear(253, concept_dim)
        self.gelu2 = nn.GELU()
        self.fc = nn.Linear(concept_dim, concept_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        projected = self.projection(x)
        x = self.gelu1(projected)
        projected2 = self.projection2(x)
        x = self.gelu2(projected2)
        x = self.fc(x)
        x = self.dropout(x)
        x = x + projected2
        return x
    
class ODL(nn.Module):
    def __init__(self, concept_dim, dropout, scale=0.0):
        super().__init__()
        self.concept_dim = concept_dim
        self.num_classes = 5
        self.num_cutpoints = self.num_classes - 1
        scales = [scale] * concept_dim
        self.scale = nn.Parameter(torch.tensor(scales))
        # 对切分点进行稀疏化处理。切分点稀疏可以提高loss性能
        # 可设为学习参数
        base_cutpoints = torch.arange(self.num_cutpoints).float() / (self.num_classes - 2)
        base_cutpoints = base_cutpoints.unsqueeze(0).repeat(concept_dim, 1)
        self.cutpoints = nn.Parameter(base_cutpoints)
        
        self.cbl = CBL(concept_dim=concept_dim, dropout=dropout)
    
    def forward(self, x):
        # x.shape = [batch_size, hidden_dim]
        # 获取神经元输出的logits，z.shape = [batch_size, num_concepts]
        z = self.cbl(x) 

        # logits = z.unsqueeze(-1)
        cutpoints = self.cutpoints * self.scale.unsqueeze(-1) - self.scale.unsqueeze(-1)/2
        
        # 计算神经元输出的logits与每个cutpoint之间的差值，并对应转换为概率
        probs = torch.sigmoid(cutpoints - z.unsqueeze(-1)) 
        # 计算每两个相邻类别的概率差，得到样本在每个类别的概率
        link_mat = probs[:, :, 1:] - probs[:, :, :-1] # σ(cutpoint_2 - z) - σ(cutpoint_1 - z), σ(cutpoint_3 - z) - σ(cutpoint_2 - z), σ(cutpoint_4 - z) - σ(cutpoint_3 - z)
        link_mat = torch.cat((
                probs[:, :, [0]], # σ(cutpoint_1 - z)
                link_mat, 
                (1 - probs[:, :, [-1]]) # 1 - σ(cutpoint_4 - z)
            ),
            dim=2
        )
        
        # 避免log(0)
        eps = 1e-15
        likelihoods = torch.clamp(link_mat, eps, 1-eps)
        
        # 取负对数似然
        neg_log_likelihood = -torch.log(likelihoods)
        
        return neg_log_likelihood, link_mat, z # 其中z即cbl_feature
    
class FL(pl.LightningModule):
    def __init__(self, input_dim, num_classes, lr=1e-2, bias=False, baseline_shift=3.0):
        super().__init__()
        # 线性层，可以选择是否带 bias
        self.linear = nn.Linear(input_dim, num_classes, bias=False)
        # baseline: 在 forward 时统一对输入减去 baseline_shift
        self.baseline_shift = baseline_shift
        self.criterion = nn.CrossEntropyLoss()
        self.lr = lr

    def forward(self, x):
        x = x - self.baseline_shift
        return self.linear(x)

    def training_step(self, batch, batch_idx):
        x, y, _ = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        w0, w1 = self.linear.weight[0], self.linear.weight[1]
        # 正则化约束 w0 + w1 ≈ 0
        sym_reg = torch.norm(w0 + w1, p=2)  
        loss = loss + 0.1 * sym_reg
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", acc, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log("test_loss", loss)
        self.log("test_acc", acc)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

"""class Qwen2_5OCBL(nn.Module):#
    def __init__(self, concept_dim, dropout):
        super().__init__()
        self.preLM = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            MODEL_PATH,
            torch_dtyp="auto",
            device_map="cuda:1"
        )
        for p in self.preLM.parameters():
            p.requires_grad = True
        self.projection = nn.Linear(3584, concept_dim)
        self.gelu = nn.GELU()
        self.fc = nn.Linear(concept_dim, concept_dim)
        self.dropout = nn.Dropout(dropout)
            
    def forward(self, t):
        features = self.preLM(input_ids=t["input_ids"], attention_mask=t["attention_mask"], input_features=t["input_features"], feature_attention_mask=t["feature_attention_mask"]).last_hidden_state[:, 0, :]
        projected = self.projection(features)
        x = self.gelu(projected)
        x = self.fc(x)
        x = self.dropout(x)
        x = x + projected
        return x"""

class RobertaCBL(nn.Module):
    def __init__(self, concept_dim, dropout):
        super().__init__()
        self.preLM = RobertaModel.from_pretrained('roberta-base')
        for p in self.preLM.parameters():
            p.requires_grad = True
        self.projection = nn.Linear(768, concept_dim)
        self.gelu = nn.GELU()
        self.fc = nn.Linear(concept_dim, concept_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, t):
        text_features = self.preLM(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).last_hidden_state[:, 0, :]
        projected = self.projection(text_features)
        x = self.gelu(projected)
        x = self.fc(x)
        x = self.dropout(x)
        x = x + projected
        return x

class GPT2CBL(nn.Module):
    def __init__(self, concept_dim, dropout):
        super().__init__()
        self.preLM = GPT2Model.from_pretrained('gpt2')
        for p in self.preLM.parameters():
            p.requires_grad = True
        self.projection = nn.Linear(768, concept_dim)
        self.gelu = nn.GELU()
        self.fc = nn.Linear(concept_dim, concept_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, t):
        text_features = self.preLM(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).last_hidden_state
        text_features = eos_pooling(text_features, t["attention_mask"])
        projected = self.projection(text_features)
        x = self.gelu(projected)
        x = self.fc(x)
        x = self.dropout(x)
        x = x + projected
        return x

class Roberta_Baseline(nn.Module):
    def __init__(self, class_num, projection_dim, dropout):
        super().__init__()
        self.preLM = RobertaModel.from_pretrained('roberta-base')
        for p in self.preLM.parameters():
            p.requires_grad = True
        self.projection = nn.Linear(768, projection_dim)
        self.dropout = nn.Dropout(dropout)
        self.gelu = nn.GELU()
        self.fc = nn.Linear(projection_dim, class_num)

    def forward(self, t):
        text_features = self.preLM(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).last_hidden_state[:, 0, :]
        projected = self.projection(text_features)
        x = self.gelu(projected)
        x = self.dropout(x)
        x = self.fc(x)
        return x

class GPT2_Baseline(nn.Module):
    def __init__(self, class_num, projection_dim, dropout):
        super().__init__()
        self.preLM = GPT2Model.from_pretrained('gpt2')
        for p in self.preLM.parameters():
            p.requires_grad = True
        self.projection = nn.Linear(768, projection_dim)
        self.dropout = nn.Dropout(dropout)
        self.gelu = nn.GELU()
        self.fc = nn.Linear(projection_dim, class_num)

    def forward(self, t):
        text_features = self.preLM(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).last_hidden_state
        text_features = eos_pooling(text_features, t["attention_mask"])
        projected = self.projection(text_features)
        x = self.gelu(projected)
        x = self.dropout(x)
        x = self.fc(x)
        return x

class MLP(nn.Module):
    def __init__(self, class_num, projection_dim, dropout):
        super().__init__()
        self.projection = nn.Linear(768, projection_dim)
        self.dropout = nn.Dropout(dropout)
        self.gelu = nn.GELU()
        self.fc1 = nn.Linear(projection_dim, projection_dim)
        self.fc2 = nn.Linear(projection_dim, class_num)

    def forward(self, t):
        projected = self.projection(t)
        x = self.gelu(projected)
        x = self.fc1(x)
        x = self.dropout(x)
        x = x + projected
        x = self.fc2(x)
        return x