"""Self-supervised losses of the world model (targets always come from the frozen experts or from
the EMA copy of the world model, never from labels), plus box utilities for evaluation."""
from __future__ import annotations

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- boxes
def box_area(b: torch.Tensor) -> torch.Tensor:
    return (b[..., 2] - b[..., 0]).clamp(min=0) * (b[..., 3] - b[..., 1]).clamp(min=0)


def box_iou(a: torch.Tensor, b: torch.Tensor):
    """Pairwise IoU for xyxy boxes a (N,4), b (M,4). Returns iou (N,M), union (N,M)."""
    area_a, area_b = box_area(a), box_area(b)
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / union.clamp_min(1e-9), union


# --------------------------------------------------------------------------- world model
def masked_mean(x: torch.Tensor, m: torch.Tensor, dims) -> torch.Tensor:
    m = m.float()
    return (x * m).sum(dims) / m.sum(dims).clamp_min(1.0)


def latent_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-sample smooth-L1 between predicted and (normalised, stop-gradient) target latents."""
    t = F.layer_norm(target.detach(), target.shape[-1:])
    return F.smooth_l1_loss(pred, t, reduction="none").mean(dim=(1, 2))


def occupancy_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, pos_weight: float) -> torch.Tensor:
    """Per-sample masked BCE. logits/target/mask (B,nx,ny)."""
    pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    l = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw, reduction="none")
    return masked_mean(l, mask, (1, 2))


def motion_loss(delta: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-sample smooth-L1 (metres) on track displacement. delta/target (B,M,2), mask (B,M)."""
    l = F.smooth_l1_loss(delta, target, reduction="none").sum(-1)
    return masked_mean(l, mask, 1)


def existence_loss(logit: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    l = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    return masked_mean(l, mask, 1)


def variance_loss(z: torch.Tensor, target_std: float = 1.0) -> torch.Tensor:
    """VICReg-style variance term over tokens, per sample: keeps latents from collapsing."""
    std = torch.sqrt(z.var(dim=1) + 1e-4)
    return F.relu(target_std - std).mean(-1)


def latent_std(z: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(z.var(dim=1) + 1e-8).mean(-1)
