"""Shadow-mode evolution of the shared core's structure.

* Variants share every weight with the main world model except a private copy of the one slot
  bank they mutated. They never produce outputs for the car.
* Every variant is scored on exactly the frames the main model sees, with the same targets
  (paired comparison), while its private slot keeps learning.
* After T frames, a variant replaces the main structure only if it is better by a relative
  margin delta, the lower confidence bound of the paired difference is above zero, and it passes
  the anchor guard. The model size is identical before and after.
* After a swap, the previous structure keeps running as a shadow for `monitor_window` frames; if
  it beats the new one the swap is rolled back.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from .config import CoreCfg, EvoCfg
from .core.genome import Genome, describe, genome_to_json, mutate

if TYPE_CHECKING:  # pragma: no cover
    from .learners import WorldModelLearner


@dataclass
class Trial:
    genome: Genome
    slot: int
    kind: str
    bank: torch.nn.Parameter
    opt: torch.optim.Optimizer
    state: torch.Tensor | None
    start_step: int
    is_rollback: bool = False
    diffs: list[float] = field(default_factory=list)  # main_loss - variant_loss per frame
    main_losses: list[float] = field(default_factory=list)


@dataclass
class Decision:
    kind: str  # accept | reject | rollback | keep | guard_reject
    trial: Trial
    mean_diff: float
    lcb: float
    rel: float
    guard: dict | None = None


def paired_decision(diffs: list[float], main_losses: list[float], burn_in: float, delta: float, z: float):
    """Returns (win, mean_diff, lower_confidence_bound, relative_gain) over the post burn-in part."""
    start = int(len(diffs) * burn_in)
    d = diffs[start:]
    m = main_losses[start:]
    n = len(d)
    if n < 2:
        return False, 0.0, -math.inf, 0.0
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / (n - 1)
    se = math.sqrt(var / n)
    lcb = mean - z * se
    base = max(1e-12, sum(m) / len(m))
    rel = mean / base
    return (rel > delta and lcb > 0), mean, lcb, rel


class ShadowEvolution:
    def __init__(self, evo: EvoCfg, core: CoreCfg, seed: int = 0):
        self.cfg = evo
        self.core_cfg = core
        self.rng = random.Random(seed)
        self.trials: list[Trial] = []
        self.monitoring = False
        self.n_accept = self.n_reject = self.n_rollback = 0

    # ------------------------------------------------------------------ trials
    def _new_trial(self, learner: "WorldModelLearner", genome: Genome, slot: int, kind: str,
                   bank: torch.Tensor, is_rollback: bool = False) -> Trial:
        p = torch.nn.Parameter(bank.detach().clone())
        opt = torch.optim.Adam([p], lr=self.cfg.trial_lr)
        st = learner.current_state()
        return Trial(genome, slot, kind, p, opt, None if st is None else st.detach().clone(),
                     learner.step_idx, is_rollback)

    def maybe_spawn(self, learner: "WorldModelLearner") -> None:
        if self.monitoring:
            return
        core = learner.online.core
        n_tokens = learner.n_tokens
        tries = 0
        while len(self.trials) < self.cfg.n_variants and tries < 50:
            tries += 1
            g, k, kind = mutate(core.genome, self.rng, self.core_cfg, self.cfg)
            if any(t.genome == g for t in self.trials):
                continue
            if core.flops(g, n_tokens) > self.core_cfg.max_core_gflops * 1e9:
                continue  # hard FLOP ceiling
            bank = core.fresh_bank(g[k].op) if kind == "op_swap" else core.banks[k].detach()
            self.trials.append(self._new_trial(learner, g, k, kind, bank))

    def cancel_all(self) -> None:
        self.trials.clear()
        self.monitoring = False

    # ------------------------------------------------------------------ per-frame update
    def observe(self, learner: "WorldModelLearner", batch: dict, main_loss: float) -> list[Decision]:
        """Run every shadow variant on the frame the main model just used (horizon-1 sample, B=1)."""
        if learner.step_idx % self.cfg.shadow_every:
            return []
        decisions = []
        for tr in list(self.trials):
            b = dict(batch)
            b["state"] = tr.state
            loss, _, out = learner.loss_fn(learner.online, b, genome=tr.genome, banks={tr.slot: tr.bank})
            (g,) = torch.autograd.grad(loss.sum(), [tr.bank], allow_unused=True)
            if g is not None:  # a slot turned into `skip` has nothing to learn
                tr.opt.zero_grad(set_to_none=True)
                tr.bank.grad = g
                tr.opt.step()
            tr.state = out.state.detach()
            tr.diffs.append(main_loss - float(loss.sum().detach()))
            tr.main_losses.append(main_loss)
            if len(tr.diffs) >= (self.cfg.monitor_window if tr.is_rollback else self.cfg.window):
                dec = self._decide(learner, tr)
                decisions.append(dec)
                if dec.kind in ("accept", "rollback"):
                    break  # the main structure changes: the remaining trials are now stale
        return decisions

    def _decide(self, learner: "WorldModelLearner", tr: Trial) -> Decision:
        win, mean, lcb, rel = paired_decision(tr.diffs, tr.main_losses, self.cfg.burn_in, self.cfg.delta, self.cfg.z)
        self.trials.remove(tr)
        if tr.is_rollback:
            self.monitoring = False
            if win:
                self.n_rollback += 1
                return Decision("rollback", tr, mean, lcb, rel)
            return Decision("keep", tr, mean, lcb, rel)
        if not win:
            self.n_reject += 1
            return Decision("reject", tr, mean, lcb, rel)
        guard = None
        if learner.guards is not None:
            guard = learner.guards.anchor_check(learner, learner.online, learner.recent_samples(),
                                                genome=tr.genome, banks={tr.slot: tr.bank.detach()})
        if guard is not None and not guard["ok"]:
            self.n_reject += 1
            return Decision("guard_reject", tr, mean, lcb, rel, guard)
        self.n_accept += 1
        return Decision("accept", tr, mean, lcb, rel, guard)

    def after_swap(self, learner: "WorldModelLearner", old_genome: Genome, slot: int, old_bank: torch.Tensor,
                   old_state: torch.Tensor | None) -> None:
        """Other trials were mutations of the old structure: drop them, then shadow the old one."""
        self.trials.clear()
        tr = self._new_trial(learner, old_genome, slot, "rollback_guard", old_bank, is_rollback=True)
        tr.state = None if old_state is None else old_state.detach().clone()
        self.trials.append(tr)
        self.monitoring = True

    @staticmethod
    def describe_decision(dec: Decision, d: int) -> dict:
        return {"decision": dec.kind, "slot": dec.trial.slot, "mutation": dec.trial.kind,
                "genome": describe(dec.trial.genome, d), "genome_json": genome_to_json(dec.trial.genome),
                "mean_diff": dec.mean_diff, "lcb": dec.lcb, "rel_gain": dec.rel,
                "frames": len(dec.trial.diffs), "guard": dec.guard}
