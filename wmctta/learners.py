"""The learning path of the world model.

When frame t+1 arrives, the frozen experts have already told us what is really there:
  * DA3 depth -> the observed occupancy map of t+1,
  * RF-DETR boxes, associated to tracks -> where each track really went and whether it is still seen,
  * free space at a track's predicted position -> evidence that it is gone,
and the EMA copy of the world model gives the latent of t+1. The online world model re-runs frame t
(and, with delayed targets, frames t+1-h) and is trained to have predicted all of that. No labels.

Methods
    raw    : detector boxes only (no tracker, no world model)
    cv     : tracker + fusion with a constant-velocity motion model, nothing learned
    frozen : tracker + fusion + world model from source pre-training, no test-time learning
    fixed  : frozen + test-time learning, structure fixed
    ours   : fixed + shadow evolution of the structure
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import torch

from .config import Config
from .core.genome import Genome, describe
from .evolution import Decision, ShadowEvolution
from .geometry import points_to_prev_frame, se2_compose, warp_occupancy
from .guards import Guards
from .losses import existence_loss, latent_loss, latent_std, motion_loss, occupancy_loss, variance_loss
from .memory import EpisodicMemory, RunningStats
from .world_model import WorldModel

METHODS = ("raw", "cv", "frozen", "fixed", "ours")


@dataclass
class FrameCache:
    """What the hot path hands to the learning path: expert outputs in BEV, no image, no labels."""
    raster: torch.Tensor  # (C,nx,ny)
    tracks: torch.Tensor  # (M,F) track tokens the world model saw at this frame
    track_mask: torch.Tensor  # (M,)
    tids: list[int]
    track_pos: torch.Tensor  # (M,2)
    ego_prev: torch.Tensor  # (3,)
    occ: torch.Tensor  # (nx,ny) observed map of this frame (from DA3)
    observed: torch.Tensor  # (nx,ny) bool
    obs: dict = field(default_factory=dict)  # tid -> (X, Y, score): tracks seen again this frame
    free: set = field(default_factory=set)  # tids whose predicted cell is free space this frame
    index: int = 0
    seq: str = ""


class BaseLearner:
    name = "base"

    def __init__(self, cfg: Config, source: WorldModel):
        self.cfg = cfg
        self.source = source.clone().eval()
        self.source.requires_grad_(False)
        self.step_idx = 0
        self.n_updates = 0
        self.last: dict = {}
        self.events: list[dict] = []

    def deploy_model(self) -> WorldModel:
        return self.source

    def observe(self, c: FrameCache) -> list[dict]:
        return []


class NoLearning(BaseLearner):
    """raw / cv / frozen: nothing is updated at test time."""

    def __init__(self, cfg: Config, source: WorldModel, name: str):
        super().__init__(cfg, source)
        self.name = name


SAMPLE_KEYS = ("raster", "tracks", "tmask", "state", "ego_prev", "ego_next", "h", "occ", "occ_mask",
               "mot_tgt", "mot_mask", "ex_tgt", "ex_mask", "lat_tgt", "lat_mask")


def stack_samples(samples: list[dict]) -> dict:
    return {k: torch.stack([s[k] for s in samples]) for k in SAMPLE_KEYS}


def cat_batches(a: dict, b: dict | None) -> dict:
    if b is None:
        return a
    return {k: torch.cat([a[k], b[k].to(a[k].dtype)]) for k in SAMPLE_KEYS}


class WorldModelLearner(BaseLearner):
    def __init__(self, cfg: Config, source: WorldModel, evolution: bool, pretrain: bool = False):
        super().__init__(cfg, source)
        oc = cfg.online
        self.name = "pretrain" if pretrain else ("ours" if evolution else "fixed")
        self.pretrain = pretrain
        self.horizons = tuple(sorted(cfg.pretrain.horizons if pretrain else oc.horizons))
        if self.horizons[0] != 1:
            raise ValueError("horizon 1 must be trained (it carries the state chain)")
        self.online = source.clone()
        self.online.requires_grad_(False)
        params = list(self.online.parameters()) if (pretrain or oc.train_all) else self.online.online_parameters()
        for p in params:
            p.requires_grad_(True)
        self.params = params
        self.ema = source.clone()
        self.ema.requires_grad_(False)
        self.base_lr = self.lr = cfg.pretrain.lr if pretrain else oc.lr
        self.opt = self._make_opt()
        if pretrain:
            self.memory = EpisodicMemory(cfg.pretrain.memory_size, cfg.seed, fifo=True)
            self.replay_k = cfg.pretrain.replay_k
        else:
            self.memory = EpisodicMemory(oc.memory_size, cfg.seed) if oc.memory else None
            self.replay_k = oc.replay_k
        self.surprise = RunningStats(oc.surprise_beta)
        self.guards = Guards(cfg.guard, self.source) if (cfg.guard.enabled and not pretrain) else None
        self.evo = ShadowEvolution(cfg.evo, cfg.core, cfg.seed) if (evolution and cfg.evo.enabled and not pretrain) else None
        self.loss_fn = self._loss
        self.n_tokens = self.online.n_tokens()
        self.device = next(self.online.parameters()).device  # the frame caches stay on the CPU
        self.paused_until = -1
        self._reset_chains()

    # ------------------------------------------------------------------ helpers used by evo/guards
    def _make_opt(self):
        return torch.optim.Adam(self.params, lr=self.lr, weight_decay=self.cfg.online.weight_decay)

    def set_lr(self, lr: float) -> None:
        self.lr = lr
        for g in self.opt.param_groups:
            g["lr"] = lr

    def _reset_chains(self) -> None:
        self.S_online = self.S_ema = None
        self.history: deque[dict] = deque(maxlen=max(self.horizons) + 1)
        self.recent: deque[dict] = deque(maxlen=max(self.cfg.guard.frames, self.cfg.evo.anchor_frames))

    def deploy_model(self) -> WorldModel:
        return self.online

    def current_state(self) -> torch.Tensor | None:
        return self.S_online

    def recent_samples(self) -> list[dict]:
        return list(self.recent)

    def pause(self, n: int) -> None:
        self.paused_until = self.step_idx + n
        if self.evo is not None:
            self.evo.cancel_all()

    def scale_lr(self, f: float) -> None:
        self.set_lr(self.lr * f)

    def restore_lr(self) -> None:
        self.set_lr(min(self.base_lr, self.lr * 2.0))

    def recover(self, last_ok_step: int) -> int:
        self.online.copy_from(self.source)
        self.ema.copy_from(self.source)
        self.lr = self.base_lr
        self.opt = self._make_opt()
        removed = self.memory.remove_since(last_ok_step) if self.memory is not None else 0
        if self.evo is not None:
            self.evo.cancel_all()
        self._reset_chains()
        return removed

    # ------------------------------------------------------------------ loss
    def _loss(self, wm: WorldModel, b: dict, genome: Genome | None = None, banks: dict | None = None):
        oc, fc = self.cfg.online, self.cfg.forecast
        out = wm.step(b["raster"], b["tracks"], b["tmask"], b["state"], b["ego_prev"], genome=genome, banks=banks)
        B, M = b["tmask"].shape
        dev = b["tmask"].device
        ar = torch.arange(B, device=dev)
        hi = b["h"] - 1
        l_occ = occupancy_loss(out.fc_logits[ar, hi], b["occ"], b["occ_mask"], fc.pos_weight)
        delta = out.track_delta[ar[:, None], torch.arange(M, device=dev)[None, :], hi[:, None]]  # (B,M,2)
        l_mot = motion_loss(delta, b["mot_tgt"], b["mot_mask"])
        l_ex = existence_loss(out.track_exist, b["ex_tgt"], b["ex_mask"])
        pred = wm.predict_latent(out.z_grid, out.state, b["ego_next"])
        l_lat = latent_loss(pred, b["lat_tgt"]) * b["lat_mask"].float()
        l_var = variance_loss(out.z_grid)
        total = (oc.w_occ * l_occ + oc.w_motion * l_mot + oc.w_exist * l_ex + oc.w_latent * l_lat
                 + oc.w_var * l_var)
        parts = {"occ": l_occ.detach(), "motion": l_mot.detach(), "exist": l_ex.detach(),
                 "latent": l_lat.detach(), "var": l_var.detach()}
        return total, parts, out

    def guard_loss(self, wm: WorldModel, b: dict, genome=None, banks=None) -> torch.Tensor:
        """What the guard compares with the source model: the expert-grounded terms only."""
        _, p, _ = self._loss(wm, b, genome, banks)
        oc = self.cfg.online
        return oc.w_occ * p["occ"] + oc.w_motion * p["motion"] + oc.w_exist * p["exist"]

    # ------------------------------------------------------------------ targets
    def _sample(self, src: dict, tgt: dict, h: int, poses: list[torch.Tensor]) -> dict:
        """Training sample for frame `src`, with targets observed at frame `tgt` = src + h."""
        cfg = self.cfg
        c, t = src["c"], tgt["c"]
        pose = torch.zeros(3)
        for e in poses:  # compose ego motions src -> tgt
            pose = se2_compose(pose, e)
        occ, occ_mask = warp_occupancy(t.occ[None], t.observed[None], pose[None], self.online.bev_grid)
        M = c.track_mask.shape[0]
        mot_tgt, mot_mask = torch.zeros(M, 2), torch.zeros(M, dtype=torch.bool)
        ex_tgt, ex_mask = torch.zeros(M), torch.zeros(M, dtype=torch.bool)
        for k, tid in enumerate(c.tids):
            o = t.obs.get(tid)
            if o is not None and o[2] >= cfg.track.pos_score:
                p_src = points_to_prev_frame(torch.tensor([o[0], o[1]]), pose)
                mot_tgt[k] = p_src - c.track_pos[k]
                mot_mask[k] = True
            if h == 1:
                if o is not None and o[2] >= cfg.track.pos_score:
                    ex_tgt[k], ex_mask[k] = 1.0, True
                elif tid in t.free:
                    ex_tgt[k], ex_mask[k] = 0.0, True
        state = src["S_in"]
        if state is None:
            state = self.online.core.state_init.detach().unsqueeze(0)
        ng = src["lat"].shape[0]
        sample = {
            "raster": c.raster, "tracks": c.tracks, "tmask": c.track_mask, "state": state[0],
            "ego_prev": c.ego_prev, "ego_next": t.ego_prev if h == 1 else torch.zeros(3),
            "h": torch.tensor(h), "occ": occ[0], "occ_mask": occ_mask[0],
            "mot_tgt": mot_tgt, "mot_mask": mot_mask, "ex_tgt": ex_tgt, "ex_mask": ex_mask,
            "lat_tgt": tgt["lat"] if h == 1 else torch.zeros(ng, tgt["lat"].shape[-1]),
            "lat_mask": torch.tensor(h == 1),
        }
        return {k: v.to(self.device) for k, v in sample.items()}

    # ------------------------------------------------------------------ main entry
    def observe(self, c: FrameCache) -> list[dict]:
        if self.history and (c.seq != self.history[-1]["c"].seq or c.index != self.history[-1]["c"].index + 1):
            self._reset_chains()
        d = self.device
        with torch.no_grad():
            e = self.ema.step(c.raster[None].to(d), c.tracks[None].to(d), c.track_mask[None].to(d), self.S_ema,
                              c.ego_prev[None].to(d), heads=False)
        self.S_ema = e.state
        self.history.append({"c": c, "S_in": None, "lat": e.z_grid[0]})
        if len(self.history) < 2:
            return []
        events = self._learn()
        self.events += events
        return events

    def _learn(self) -> list[dict]:
        hist = list(self.history)
        tgt = hist[-1]
        samples = []
        for h in self.horizons:
            if len(hist) < h + 1:
                break
            poses = [hist[-h + i]["c"].ego_prev for i in range(h)]
            samples.append(self._sample(hist[-1 - h], tgt, h, poses))
        self.step_idx += 1
        events: list[dict] = []
        if self.step_idx < self.paused_until:  # keep the state chain, skip learning
            with torch.no_grad():
                s = samples[0]
                out = self.online.step(s["raster"][None], s["tracks"][None], s["tmask"][None], s["state"][None],
                                       s["ego_prev"][None], heads=False)
            self.S_online = out.state
            tgt["S_in"] = self.S_online
            return events
        main = stack_samples(samples)
        n_main = len(samples)
        rep = self.memory.sample(self.replay_k, main["raster"].device) if self.memory is not None else None
        full = cat_batches(main, rep)
        loss, parts, out = self._loss(self.online, full)
        main_val = float(loss[0].detach())  # horizon 1 of the current frame
        decisions: list[Decision] = []
        if self.evo is not None:
            h1 = {k: v[:1] for k, v in main.items()}
            decisions = self.evo.observe(self, h1, main_val)
        total = loss[:n_main].mean() + (loss[n_main:].mean() if rep is not None else 0.0)
        self.opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.params, self.cfg.online.grad_clip)
        self.opt.step()
        self.n_updates += 1
        self.ema.ema_update(self.online, self.cfg.online.ema, params=None if self.pretrain else self.params)
        self.S_online = out.state[:1].detach()
        tgt["S_in"] = self.S_online
        z = self.surprise.update(main_val)
        stored = False
        if self.memory is not None and (self.pretrain or z > self.cfg.online.surprise_z):
            self.memory.add(samples[0], self.step_idx, max(z, 0.0))
            stored = True
        self.recent.append(samples[0])
        for dec in decisions:
            events.append(self._apply_decision(dec))
        if self.evo is not None and self.step_idx >= self.paused_until:
            self.evo.maybe_spawn(self)
        if self.guards is not None:
            g = self.guards.periodic(self, self.step_idx)
            if g is not None:
                events.append({"type": "guard", **g})
        self.last = {k: float(v[0]) for k, v in parts.items()}
        self.last.update(loss=main_val, surprise_z=z, stored=stored, lr=self.lr,
                         latent_std=float(latent_std(out.z_grid[:1]).item()),
                         memory=len(self.memory) if self.memory is not None else 0,
                         trials=len(self.evo.trials) if self.evo is not None else 0)
        return events

    def _apply_decision(self, dec: Decision) -> dict:
        info = {"type": "evolution", "step": self.step_idx,
                **ShadowEvolution.describe_decision(dec, self.cfg.core.d)}
        tr = dec.trial
        if dec.kind == "accept":
            k = tr.slot
            old_genome = self.online.core.genome
            old_bank = self.online.core.banks[k].detach().clone()
            old_state = self.S_online
            self._set_structure(tr.genome, k, tr.bank.detach())
            self.S_online = tr.state
            self.evo.after_swap(self, old_genome, k, old_bank, old_state)
        elif dec.kind == "rollback":
            self._set_structure(tr.genome, tr.slot, tr.bank.detach())
            self.S_online = tr.state
        if self.history:
            self.history[-1]["S_in"] = self.S_online
        info["main_genome"] = describe(self.online.core.genome, self.cfg.core.d)
        return info

    @torch.no_grad()
    def _set_structure(self, genome: Genome, k: int, bank: torch.Tensor) -> None:
        for wm in (self.online, self.ema):
            wm.core.set_genome(genome)
            wm.core.banks[k].copy_(bank)
        self.opt.state.pop(self.online.core.banks[k], None)  # stale Adam moments
        if self.guards is not None:
            self.guards.check_budget(self.online)


def build_learner(cfg: Config, source: WorldModel) -> BaseLearner:
    m = cfg.online.method
    if m in ("raw", "cv", "frozen"):
        return NoLearning(cfg, source, m)
    if m == "fixed":
        return WorldModelLearner(cfg, source, evolution=False)
    if m == "ours":
        return WorldModelLearner(cfg, source, evolution=True)
    raise ValueError(f"unknown method {m!r}; choose from {METHODS}")
