import torch
from torch import nn
import pytorch_lightning as pl

class CBL(nn.Module):
    def __init__(self, concept_dim, dropout):
        super().__init__()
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
    
class ODL(nn.Module):
    def __init__(self, concept_dim, dropout, scale=0.0):
        super().__init__()
        self.concept_dim = concept_dim
        self.num_classes = 5
        self.num_cutpoints = self.num_classes - 1
        scales = [scale] * concept_dim
        self.scale = nn.Parameter(torch.tensor(scales))
        # Sparse cutpoints can improve the performance of the loss
        # Can also be set as fixed parameters
        base_cutpoints = torch.arange(self.num_cutpoints).float() / (self.num_classes - 2)
        base_cutpoints = base_cutpoints.unsqueeze(0).repeat(concept_dim, 1)
        self.cutpoints = nn.Parameter(base_cutpoints)
        
        self.cbl = CBL(concept_dim=concept_dim, dropout=dropout)
    
    def forward(self, x):
        # x.shape = [batch_size, hidden_dim]
        # Get the logits from CBL, z.shape = [batch_size, num_concepts]
        z = self.cbl(x) 

        cutpoints = self.cutpoints * self.scale.unsqueeze(-1) - self.scale.unsqueeze(-1)/2
        
        # Compute probability by comparing logits with cutpoints
        probs = torch.sigmoid(cutpoints - z.unsqueeze(-1)) 
        # Compute probability differences between adjacent categories
        link_mat = probs[:, :, 1:] - probs[:, :, :-1]  
        link_mat = torch.cat((
                probs[:, :, [0]],  # σ(cutpoint_1 - z)
                link_mat, 
                (1 - probs[:, :, [-1]])  # 1 - σ(cutpoint_last - z)
            ),
            dim=2
        )
        
        # Avoid log(0)
        eps = 1e-15
        likelihoods = torch.clamp(link_mat, eps, 1-eps)
        
        # Negative log-likelihood
        neg_log_likelihood = -torch.log(likelihoods)
        
        return neg_log_likelihood, link_mat, z
    
class FusedODL(nn.Module):
    def __init__(self, concept_dim, dropout, scale=0.0, input_dim=3584):
        super().__init__()
        self.concept_dim = concept_dim
        self.num_classes = 5
        self.num_cutpoints = self.num_classes - 1

        # α, β fusion weights
        self.weights = nn.Parameter(torch.tensor([0.5, 0.5]))

        # cutpoints
        scales = [scale] * concept_dim
        self.scale = nn.Parameter(torch.tensor(scales))
        base_cutpoints = torch.arange(self.num_cutpoints).float() / (self.num_classes - 2)
        base_cutpoints = base_cutpoints.unsqueeze(0).repeat(concept_dim, 1)
        self.cutpoints = nn.Parameter(base_cutpoints)

        # One CBL module for projection + residual
        self.cbl = CBL(concept_dim=concept_dim, dropout=dropout)

    def forward(self, x_acoustic, x_final):
        # 1) Fusion in the original feature space
        alpha, beta = torch.softmax(self.weights, dim=0)
        fused = alpha * x_acoustic + beta * x_final   # [B, 3584]

        # 2) Projection + residual
        z = self.cbl(fused)   # [B, concept_dim]

        # 3) Ordinal regression
        cutpoints = self.cutpoints * self.scale.unsqueeze(-1) - self.scale.unsqueeze(-1) / 2
        probs = torch.sigmoid(cutpoints - z.unsqueeze(-1))
        link_mat = probs[:, :, 1:] - probs[:, :, :-1]
        link_mat = torch.cat(
            (probs[:, :, [0]], link_mat, (1 - probs[:, :, [-1]])),
            dim=2
        )

        eps = 1e-15
        likelihoods = torch.clamp(link_mat, eps, 1 - eps)
        neg_log_likelihood = -torch.log(likelihoods)

        return neg_log_likelihood, link_mat, z    

class FL(pl.LightningModule):
    def __init__(self, input_dim, num_classes, lr=1e-3, bias=False):
        super().__init__()
        # Linear layer, can choose whether to include bias
        self.linear = nn.Linear(input_dim, num_classes, bias=False)
        self.criterion = nn.CrossEntropyLoss()
        self.lr = lr

    def forward(self, x):
        return self.linear(x)

    def training_step(self, batch, batch_idx):
        x, y, _ = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        # Symmetry regularization between first two classes
        w0, w1 = self.linear.weight[0], self.linear.weight[1]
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
