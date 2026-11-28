"""What flows from the sensors into the system, and what only the evaluator may see."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Frame:
    """Sensor input of one time step. No labels travel with it.

    `sim` is only set by the synthetic world and is read only by the *simulated* experts (they need
    the renderer's ground truth to imitate a detector and a depth network). The world model, the
    tracker and the learners never read it."""
    image: torch.Tensor  # (3,H,W) in [0,1] at the network input size
    ego_prev: torch.Tensor  # (3,) (dx, dy, dyaw) of this frame in the previous one (zeros at a start)
    K: torch.Tensor  # (4,) fx, fy, cx, cy at the network input size
    index: int
    seq: str
    domain: str = ""
    sim: dict | None = None


@dataclass
class EvalTargets:
    """Labels for evaluation only. The agent and learners never receive these."""
    boxes: torch.Tensor  # (n,4) xyxy pixels at network input size
    labels: torch.Tensor  # (n,)
    depth: torch.Tensor | None  # (1,H,W) metres, or None
    domain: str
