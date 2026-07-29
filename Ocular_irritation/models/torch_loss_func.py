"""
torch_loss_func.py

Creation Date: 04/30/2026

Author: Yulin Zhao
"""

from torch.nn import Module
from torch.nn import BCEWithLogitsLoss
from torch.nn.functional import binary_cross_entropy_with_logits, sigmoid


class FocalLoss(Module):
    def __init__(self, alpha=0.25, gamma=2):
        super().__init__()

        self.alpha = alpha
        self.gamma = gamma

    def forward(self, raw_logits, targets):
        ce_loss = binary_cross_entropy_with_logits(raw_logits, targets, reduction="none")
        preds = sigmoid(raw_logits)
        return (targets * self.alpha * ce_loss * (1 - preds) ** self.gamma + (1 - targets) * (1 - self.alpha) * ce_loss * preds**self.gamma).mean()


class LabelSmoothingBCEWithLogitsLoss(Module):
    def __init__(self, label_smoothing=0.0, reduction="mean", pos_weight=None):
        super().__init__()
        self.label_smoothing = label_smoothing
        self.bce_with_logits = BCEWithLogitsLoss(
            reduction=reduction,
            pos_weight=pos_weight,
        )

    def forward(self, inputs, targets):
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + (1 - targets) * self.label_smoothing
        return self.bce_with_logits(inputs, targets)
