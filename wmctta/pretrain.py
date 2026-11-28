"""Source-domain pre-training of the world model.

It uses exactly the test-time learning path (same targets from the frozen experts, same losses),
with three differences: every parameter is trained (input encoders too), the learning rate is
higher with a cosine schedule, and every frame goes to a replay buffer. No labels are used."""
from __future__ import annotations

import json
import math
import os
import time

import torch

from .agent import Agent
from .config import Config
from .experts import build_experts
from .learners import WorldModelLearner
from .world_model import WorldModel


def cosine_lr(i: int, n: int, base: float) -> float:
    warm = max(1, n // 20)
    if i < warm:
        return base * (i + 1) / warm
    p = (i - warm) / max(1, n - warm)
    return base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * p)))


def pretrain(cfg: Config, make_stream, out_dir: str, log=print, init: WorldModel | None = None,
             experts=None) -> WorldModel:
    """make_stream(k) -> iterable of (Frame, EvalTargets) for the k-th source sequence."""
    torch.manual_seed(cfg.seed)
    os.makedirs(out_dir, exist_ok=True)
    cfg = cfg.override(['online.method="fixed"'])
    wm = init or WorldModel(cfg)
    learner = WorldModelLearner(cfg, wm, evolution=False, pretrain=True)
    det, dep = experts if experts is not None else build_experts(cfg.experts, cfg.device, cfg.seed)
    agent = Agent(cfg, wm, det, dep, learner=learner)
    log(json.dumps({"budget": wm.budget_report()}))
    pc = cfg.pretrain
    n, k, run, t0 = 0, 0, {}, time.time()
    while n < pc.frames:
        for frame, _ in make_stream(k):
            learner.set_lr(cosine_lr(n, pc.frames, pc.lr))
            agent.step(frame)
            for name, v in learner.last.items():
                if isinstance(v, float):
                    run[name] = 0.98 * run.get(name, v) + 0.02 * v
            n += 1
            if n % pc.log_every == 0 or n == pc.frames:
                log(json.dumps({"frame": n, "seq": k, "lr": round(learner.lr, 6), "elapsed_s": round(time.time() - t0, 1),
                                **{a: round(b, 4) for a, b in run.items() if a in ("loss", "occ", "motion", "exist",
                                                                                   "latent", "var")}}))
            if n % pc.ckpt_every == 0 or n == pc.frames:
                torch.save(learner.ema.checkpoint(), os.path.join(out_dir, "world_model.pt"))
            if n >= pc.frames:
                break
        k += 1
    return learner.ema
