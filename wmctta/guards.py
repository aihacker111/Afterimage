"""Safety guards around test-time learning.

The experts are frozen, so the targets cannot drift; what can drift is the world model itself.
The rule is simple: on the most recent frames, with the same expert-grounded targets, the adapted
world model must not be worse than the source checkpoint by more than `worse_tol`, and its latent
tokens must keep their spread. A candidate structure from evolution must pass the same test.
Repeated failures reload the source checkpoint and drop memories written since the last pass.
"""
from __future__ import annotations

import torch

from .config import GuardCfg
from .core.genome import Genome
from .losses import latent_std
from .world_model import WorldModel


class Guards:
    def __init__(self, cfg: GuardCfg, source: WorldModel):
        self.cfg = cfg
        self.source = source
        self.failures = 0
        self.last_ok_step = 0
        self.n_param = sum(p.numel() for p in source.parameters())
        self.history: list[dict] = []

    @torch.no_grad()
    def anchor_check(self, learner, wm: WorldModel, samples: list[dict], genome: Genome | None = None,
                     banks: dict[int, torch.Tensor] | None = None) -> dict:
        if not samples:
            return {"ok": True, "loss_cur": 0.0, "loss_src": 0.0, "ratio": 1.0, "latent_std": 1.0}
        from .learners import stack_samples

        b = stack_samples(samples[-self.cfg.frames:])
        cur = float(learner.guard_loss(wm, b, genome, banks).mean())
        src = float(learner.guard_loss(self.source, b).mean())
        out = wm.step(b["raster"], b["tracks"], b["tmask"], b["state"], b["ego_prev"], genome=genome, banks=banks,
                      heads=False)
        std = float(latent_std(out.z_grid).mean())
        ratio = cur / max(src, 1e-9)
        return {"ok": ratio <= 1 + self.cfg.worse_tol and std >= self.cfg.var_min,
                "loss_cur": cur, "loss_src": src, "ratio": ratio, "latent_std": std}

    def check_budget(self, wm: WorldModel) -> None:
        n = sum(p.numel() for p in wm.parameters())
        if n != self.n_param:
            raise RuntimeError(f"world model size changed: {n} != {self.n_param}")

    def periodic(self, learner, step: int) -> dict | None:
        if not self.cfg.enabled or step % self.cfg.check_every:
            return None
        self.check_budget(learner.online)
        res = self.anchor_check(learner, learner.online, learner.recent_samples())
        res["step"] = step
        if res["ok"]:
            self.failures = 0
            self.last_ok_step = step
            learner.restore_lr()
            res["action"] = "pass"
        else:
            self.failures += 1
            if self.failures >= self.cfg.max_failures:
                removed = learner.recover(self.last_ok_step)
                self.failures = 0
                res["action"] = f"recover (reloaded source, removed {removed} memories)"
            else:
                learner.pause(self.cfg.pause_frames)
                learner.scale_lr(self.cfg.lr_backoff)
                res["action"] = f"pause {self.cfg.pause_frames} frames, lr x{self.cfg.lr_backoff}"
        self.history.append(res)
        return res
