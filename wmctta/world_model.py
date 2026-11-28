"""The learned model: a world model over the outputs of two frozen experts.

    BEV raster (depth geometry + lifted detections) --RasterStem--> grid tokens  ┐
    tracks (from the tracker)                       --TrackEncoder-> track tokens ├─> SharedCore ─┬─> TrackHead
                                                                    state(t-1) ──┘  (K slots,    ├─> BEVForecaster
                                                                    ego motion ───>  restructures)└─> LatentPredictor
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn

from .config import Config
from .core.core import SharedCore
from .core.genome import Genome, genome_from_json, genome_to_json
from .geometry import BEVGrid
from .heads import BEVForecaster, LatentPredictor, RasterStem, TrackEncoder, TrackHead


@dataclass
class StepOut:
    z_grid: torch.Tensor  # (B,Ng,d)
    z_tracks: torch.Tensor  # (B,M,d)
    state: torch.Tensor  # (B,S,d)
    grid: tuple[int, int]
    track_delta: torch.Tensor | None = None  # (B,M,H,2) cumulative displacement, metres, frame t
    track_exist: torch.Tensor | None = None  # (B,M) logit: object present at t+1
    fc_logits: torch.Tensor | None = None  # (B,H,nx,ny) occupancy t+1..t+H in frame t


class WorldModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        if cfg.core.grid_stride != 4:
            raise ValueError("RasterStem downsamples by 4: core.grid_stride must be 4")
        self.cfg = cfg
        d = cfg.core.d
        self.stem = RasterStem(cfg.raster_channels, d)
        self.track_enc = TrackEncoder(cfg.track_feat_dim, d)
        self.core = SharedCore(cfg.core, seed=cfg.seed)
        self.track_head = TrackHead(d, cfg.forecast.horizon)
        self.forecast = BEVForecaster(d, cfg.raster_channels, cfg.forecast)
        self.latent = LatentPredictor(d, cfg.forecast, cfg.core.n_heads)
        self.bev_grid = BEVGrid(cfg.bev)

    # ------------------------------------------------------------------ parameter groups
    def input_modules(self) -> list[nn.Module]:
        return [self.stem, self.track_enc]

    def online_parameters(self) -> list[nn.Parameter]:
        """Updated at test time: shared core + every output head."""
        return (list(self.core.parameters()) + list(self.track_head.parameters())
                + list(self.forecast.parameters()) + list(self.latent.parameters()))

    def budget_report(self) -> dict[str, int]:
        count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
        rep = {"raster_stem": count(self.stem), "track_encoder": count(self.track_enc),
               "shared_core": count(self.core), "track_head": count(self.track_head),
               "bev_forecaster": count(self.forecast), "latent_predictor": count(self.latent)}
        rep["total"] = sum(rep.values())
        rep["updated_online"] = rep["total"] - rep["raster_stem"] - rep["track_encoder"]
        rep["slot_bank_params"] = self.core.P
        return rep

    def n_tokens(self) -> int:
        b = self.cfg.bev
        return ((b.nx + 3) // 4) * ((b.ny + 3) // 4) + self.cfg.track.max_tracks

    # ------------------------------------------------------------------ forward
    def step(self, raster: torch.Tensor, tracks: torch.Tensor, track_mask: torch.Tensor, state: torch.Tensor | None,
             ego_prev: torch.Tensor, *, genome: Genome | None = None,
             banks: dict[int, torch.Tensor] | None = None, heads: bool = True) -> StepOut:
        """raster (B,C,nx,ny); tracks (B,M,F); track_mask (B,M) bool; ego_prev (B,3)."""
        g_tok, grid = self.stem(raster)
        t_tok = self.track_enc(tracks)
        B, Ng = g_tok.shape[:2]
        tok = torch.cat([g_tok, t_tok], 1)
        mask = torch.cat([torch.ones(B, Ng, dtype=torch.bool, device=tok.device), track_mask], 1)
        z, new_state = self.core(tok, grid, state, ego_prev, genome=genome, banks=banks, key_mask=mask)
        out = StepOut(z_grid=z[:, :Ng], z_tracks=z[:, Ng:], state=new_state, grid=grid)
        if heads:
            out.track_delta, out.track_exist = self.track_head(out.z_tracks)
            out.fc_logits = self.forecast(raster, out.z_grid, grid, new_state)
        return out

    def predict_latent(self, z_grid: torch.Tensor, state: torch.Tensor, ego_next: torch.Tensor) -> torch.Tensor:
        return self.latent(z_grid, state, ego_next)

    # ------------------------------------------------------------------ copying / checkpoints
    @torch.no_grad()
    def copy_from(self, other: "WorldModel") -> None:
        for p, q in zip(self.parameters(), other.parameters()):
            p.copy_(q)
        for b, c in zip(self.buffers(), other.buffers()):
            b.copy_(c)
        self.core.set_genome(other.core.genome)

    @torch.no_grad()
    def ema_update(self, online: "WorldModel", momentum: float, params: list[nn.Parameter] | None = None) -> None:
        if params is None:
            pairs = zip(self.parameters(), online.parameters())
        else:
            ids = {id(p) for p in params}
            pairs = ((p, q) for p, q in zip(self.parameters(), online.parameters()) if id(q) in ids)
        for p, q in pairs:
            p.mul_(momentum).add_(q.detach(), alpha=1 - momentum)

    def clone(self) -> "WorldModel":
        return copy.deepcopy(self)

    def checkpoint(self) -> dict:
        return {"state_dict": self.state_dict(), "genome": genome_to_json(self.core.genome),
                "config": self.cfg.to_dict()}

    def load_checkpoint(self, ck: dict) -> None:
        self.load_state_dict(ck["state_dict"])
        self.core.set_genome(genome_from_json(ck["genome"]))


def load_world_model(path: str, map_location="cpu") -> tuple[WorldModel, Config]:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    cfg = Config.from_dict(ck["config"])
    wm = WorldModel(cfg)
    wm.load_checkpoint(ck)
    return wm, cfg
