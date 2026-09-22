import torch
import torch.nn as nn
import torch.nn.functional as F


class SupervisedContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def forward(self, features, labels):
        if features.ndim != 2:
            raise ValueError("features must have shape (batch, dimensions)")
        if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
            raise ValueError("labels must have one entry per feature")

        z = F.normalize(features, dim=1)
        logits = torch.matmul(z, z.T) / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()

        n = labels.shape[0]
        self_mask = torch.eye(n, dtype=torch.bool, device=features.device)
        positive_mask = (labels[:, None] == labels[None, :]) & ~self_mask
        exp_logits = torch.exp(logits.masked_fill(self_mask, float("-inf")))
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))

        positive_count = positive_mask.sum(dim=1)
        valid = positive_count > 0
        if not valid.any():
            raise ValueError("each batch must contain at least one positive pair")
        return -(log_prob * positive_mask).sum(dim=1)[valid].div(positive_count[valid]).mean()
