"""Training losses beyond plain cross-entropy."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class FocalLoss(nn.Module):
    """Focal loss (Lin et al. 2017), FL = (1 - p_t)^gamma * CE, exactly as the workshop's focal
    checkpoints were trained: gamma is an nn.Parameter (an optimiser given this module's parameters
    also learns it), and the workshop used reduction='sum' (summed over pixels)."""

    def __init__(self, gamma=2.0, reduction="mean"):
        super().__init__()
        self.gamma = nn.Parameter(torch.Tensor([gamma]))
        self.reduction = reduction

    def forward(self, logits, labels):
        ce = F.cross_entropy(logits, labels, reduction="none")
        loss = torch.pow(1 - torch.exp(-ce), self.gamma.to(logits.device)) * ce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
