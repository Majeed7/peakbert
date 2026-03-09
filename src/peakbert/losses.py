from __future__ import annotations

import torch
import torch.nn.functional as F


class FocalLoss(torch.nn.Module):
    """Multi-class focal loss.

    Matches the common definition:
    FL = - (1 - p_t)^gamma * log(p_t)
    """

    def __init__(self, gamma: float = 2.0, reduction: str = "none") -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: (N, C), target: (N,) long
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        idx = target.unsqueeze(-1)
        log_p_t = log_probs.gather(-1, idx).squeeze(-1)
        p_t = probs.gather(-1, idx).squeeze(-1)
        loss = -((1.0 - p_t) ** self.gamma) * log_p_t
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def to_hot_class(values: torch.Tensor, *, min_val: float = 0.0, max_val: float, bin_size: float) -> torch.Tensor:
    """Convert continuous values to integer bin indices.

    values: (..., 1) or (...,) in [0, max_val]
    returns: (...,) long in [0, num_bins-1]
    """
    if values.ndim > 0 and values.shape[-1] == 1:
        values = values.squeeze(-1)
    if max_val <= min_val:
        raise ValueError(f"max_val must be > min_val. Got min_val={min_val}, max_val={max_val}")

    values = values.clamp(min=min_val, max=max_val)
    span = max_val - min_val
    num_bins = int(round(span / bin_size))
    # left-closed, right-open bins except last
    idx = torch.floor((values - min_val) / bin_size).long()
    return idx.clamp(min=0, max=num_bins - 1)
