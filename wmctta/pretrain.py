"""Source-domain pre-training of the world model.

It uses exactly the test-time learning path (same targets from the frozen experts, same losses),
with three differences: every parameter is trained (input encoders too), the learning rate is
higher with a cosine schedule, and every frame goes to a replay buffer. No labels are used."""
from __future__ import annotations

import json
import math
import os
import sys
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


class Progress:
    """Progress bar: tqdm when installed (it comes with huggingface_hub), else one plain line every 10 s."""

    def __init__(self, total: int, desc: str, enabled: bool = True):
        self.total, self.n, self.t0, self.last, self.post = total, 0, time.time(), 0.0, ""
        self.bar = None
        if enabled:
            try:
                from tqdm.auto import tqdm

                self.bar = tqdm(total=total, desc=desc, unit="frame", dynamic_ncols=True, mininterval=1.0,
                                smoothing=0.05)
            except ImportError:
                pass
        self.plain = enabled and self.bar is None

    def update(self, info: dict) -> None:
        self.n += 1
        self.post = " ".join(f"{k}={v}" for k, v in info.items())
        if self.bar is not None:
            self.bar.set_postfix_str(self.post, refresh=False)
            self.bar.update(1)
        elif self.plain and (time.time() - self.last > 10 or self.n == self.total):
            self.last = time.time()
            el = self.last - self.t0
            eta = el / self.n * (self.total - self.n)
            print(f"[{self.n}/{self.total} {100 * self.n / self.total:.1f}%] {self.n / max(el, 1e-9):.1f} frame/s "
                  f"ETA {eta / 60:.1f} min | {self.post}", file=sys.stderr, flush=True)

    def write(self, msg: str) -> None:
        if self.bar is not None:
            self.bar.write(msg)
        else:
            print(msg, flush=True)

    def close(self) -> None:
        if self.bar is not None:
            self.bar.close()


def pretrain(cfg: Config, make_stream, out_dir: str, log=print, init: WorldModel | None = None,
             experts=None, progress: bool = True) -> WorldModel:
    """make_stream(k) -> iterable of (Frame, EvalTargets) for the k-th source sequence."""
    torch.manual_seed(cfg.seed)
    os.makedirs(out_dir, exist_ok=True)
    cfg = cfg.override(['online.method="fixed"'])
    wm = (init or WorldModel(cfg)).to(cfg.device)  # the world model and its learning run on cfg.device
    learner = WorldModelLearner(cfg, wm, evolution=False, pretrain=True)
    if experts is None:
        log(json.dumps({"status": "loading experts (RF-DETR, depth)", "device": cfg.device}))
    det, dep = experts if experts is not None else build_experts(cfg.experts, cfg.device, cfg.seed)
    agent = Agent(cfg, wm, det, dep, learner=learner)
    log(json.dumps({"budget": wm.budget_report()}))
    pc = cfg.pretrain
    log(json.dumps({"status": "training started", "frames": pc.frames}))
    bar = Progress(pc.frames, "pretrain", progress)

    def bar_log(msg: str) -> None:  # print above the bar instead of breaking it
        if getattr(log, "accepts_echo", False):
            log(msg, echo=bar.write)
        else:
            log(msg)
    n, k, run, ms, t0 = 0, 0, {}, {}, time.time()
    while n < pc.frames:
        for frame, _ in make_stream(k):
            learner.set_lr(cosine_lr(n, pc.frames, pc.lr))
            tm = agent.step(frame).timings_ms
            for name, v in tm.items():
                ms[name] = 0.9 * ms.get(name, v) + 0.1 * v
            for name, v in learner.last.items():
                if isinstance(v, float):
                    run[name] = 0.98 * run.get(name, v) + 0.02 * v
            n += 1
            bar.update({"loss": f"{run['loss']:.3f}" if "loss" in run else "-", "lr": f"{learner.lr:.1e}", "seq": k,
                        "ms": "/".join(f"{ms.get(a, 0):.0f}" for a in ("experts", "system", "learning_sync"))})
            if n % pc.log_every == 0 or n == pc.frames:
                keep = ("loss", "occ", "motion", "exist", "latent", "var")
                bar_log(json.dumps({"frame": n, "seq": k, "lr": round(learner.lr, 6),
                                    "elapsed_s": round(time.time() - t0, 1),
                                    "ms_experts_system_learn": [round(ms.get(a, 0)) for a in
                                                                ("experts", "system", "learning_sync")],
                                    **{a: round(b, 4) for a, b in run.items() if a in keep}}))
            if n % pc.ckpt_every == 0 or n == pc.frames:
                torch.save(learner.ema.checkpoint(), os.path.join(out_dir, "world_model.pt"))
                bar_log(json.dumps({"checkpoint": n, "path": os.path.join(out_dir, "world_model.pt")}))
            if n >= pc.frames:
                break
        k += 1
    bar.close()
    return learner.ema
