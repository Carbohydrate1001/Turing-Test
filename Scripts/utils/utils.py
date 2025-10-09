import torch
import torch.nn.functional as F
import numpy as np
from . import config as CFG

def ordinal_regression_loss(probs, target):
    device = probs.device
    
    target = (target - 1) / 4.0
    
    thresholds = torch.arange(1, 5, device=device).view(1, 1, -1)
    target_binary = (target.unsqueeze(-1) >= thresholds).float()
    target_binary = target_binary.to(dtype=probs.dtype)
    
    loss = F.binary_cross_entropy(probs, target_binary, reduction='mean')
    return loss


def standarize(x):
    mean, std = x.mean(), x.std() + 1e-6
    x = (x - mean) / std
    return x


def fl_normalize(x, d, mean=None, std=None):
    if mean is not None and std is not None:
        x_mean = mean
        x_std = std
    else:
        x_mean = torch.mean(x, dim=d)
        x_std = torch.std(x, dim=d)
    if d == -1:
        x = x - x_mean.unsqueeze(-1)
        x = x / (x_std.unsqueeze(-1) + 1e-12)
    else:
        x = x - x_mean.unsqueeze(0)
        x = x / (x_std.unsqueeze(0) + 1e-12)
    return x, x_mean, x_std


def get_preds(hidden_states, target_layer, device, hidden_type, second_hidden=None):
    preds, zs = [], []

    use_fused = (hidden_type == "fuzed_hidden")
    if use_fused and second_hidden is None:
        raise ValueError("fuzed_hidden mode needs second_hidden（first_hidden）")

    with torch.no_grad():
        for i in range(len(hidden_states)):
            if use_fused:
                x_first = standarize(second_hidden[i])
                x_last  = standarize(hidden_states[i])
                x_first = torch.tensor(x_first, dtype=torch.float32, device=device).unsqueeze(0)
                x_last  = torch.tensor(x_last,  dtype=torch.float32, device=device).unsqueeze(0)
                neg_log_likelihood, _, z = target_layer(x_first, x_last)
            else:
                x = standarize(hidden_states[i])
                x = torch.tensor(x, dtype=torch.float32, device=device).unsqueeze(0)
                neg_log_likelihood, _, z = target_layer(x)

            pred_label = torch.argmin(neg_log_likelihood, dim=2) + 1  # [B, num_concepts]
            preds.append(pred_label.detach().to(torch.float32).cpu().numpy())
            zs.append(z.detach().to(torch.float32).cpu().numpy())

    preds = torch.tensor(np.vstack(preds))
    zs = torch.tensor(np.vstack(zs))
    return preds, zs