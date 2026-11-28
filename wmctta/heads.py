"""Input encoders and output heads of the world model.

Inputs (frozen online, trained only on the source domain):
    RasterStem    : BEV raster from the experts -> grid tokens (stride 4)
    TrackEncoder  : per-track features -> track tokens
Outputs (updated online together with the shared core):
    TrackHead     : per track, displacement for t+1..t+H and existence at t+1
    BEVForecaster : occupancy logits for t+1..t+H = prior(current map) + residual
    LatentPredictor : grid latent of t+1 (JEPA-style target from the EMA copy)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ForecastCfg
from .core.operators import mha


def tokens_to_grid(z: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    B, N, d = z.shape
    h, w = grid
    return z.transpose(1, 2).reshape(B, d, h, w)


class RasterStem(nn.Module):
    def __init__(self, c_in: int, d: int):
        super().__init__()
        self.c1 = nn.Conv2d(c_in, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.c3 = nn.Conv2d(64, d, 3, stride=2, padding=1)
        self.norm = nn.LayerNorm(d)

    def forward(self, raster: torch.Tensor):
        x = F.gelu(self.c1(raster))
        x = F.gelu(self.c2(x))
        x = self.c3(x)
        grid = tuple(x.shape[-2:])
        return self.norm(x.flatten(2).transpose(1, 2)), grid


class TrackEncoder(nn.Module):
    def __init__(self, f_in: int, d: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(f_in, d), nn.GELU(), nn.Linear(d, d))
        self.type_emb = nn.Parameter(torch.zeros(d))
        self.norm = nn.LayerNorm(d)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.norm(self.mlp(feats) + self.type_emb)


class TrackHead(nn.Module):
    """Cumulative displacement (H,2) in metres and an existence logit for the next frame."""

    def __init__(self, d: int, horizon: int):
        super().__init__()
        self.H = horizon
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2 * horizon + 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        with torch.no_grad():
            self.mlp[-1].bias[-1] = 1.0  # start believing tracks persist

    def forward(self, z_tracks: torch.Tensor):
        o = self.mlp(z_tracks)
        B, M, _ = o.shape
        return o[..., :-1].view(B, M, self.H, 2), o[..., -1]


class LatentPredictor(nn.Module):
    def __init__(self, d: int, cfg: ForecastCfg, n_heads: int):
        super().__init__()
        a = cfg.latent_attn_dim
        self.n_heads = n_heads
        self.ego = nn.Sequential(nn.Linear(3, 64), nn.GELU(), nn.Linear(64, d))
        self.n1 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, cfg.latent_mlp_rank), nn.GELU(), nn.Linear(cfg.latent_mlp_rank, d))
        self.n2 = nn.LayerNorm(d)
        self.q, self.k, self.v = nn.Linear(d, a, bias=False), nn.Linear(d, a, bias=False), nn.Linear(d, a, bias=False)
        self.o = nn.Linear(a, d, bias=False)
        self.out = nn.LayerNorm(d, elementwise_affine=False)

    def forward(self, z, state, ego_next):
        x = z + self.ego(ego_next).unsqueeze(1)
        x = x + self.mlp(self.n1(x))
        x = x + self.o(mha(self.q(self.n2(x)), self.k(state), self.v(state), self.n_heads))
        return self.out(x)


class BEVForecaster(nn.Module):
    """Residual dynamics on the BEV grid: logits(t+h) = prior(current map) + delta_h."""

    def __init__(self, d: int, c_raster: int, cfg: ForecastCfg):
        super().__init__()
        self.cfg = cfg
        hid = cfg.hidden
        self.feat_proj = nn.Linear(d, cfg.feat_dim)
        self.enc0 = nn.Conv2d(c_raster + cfg.feat_dim, hid, 3, padding=1)
        self.enc1 = nn.Conv2d(hid, hid, 3, stride=2, padding=1)
        self.enc2 = nn.Conv2d(hid, hid, 3, stride=2, padding=1)
        self.mid = nn.Conv2d(hid, hid, 3, padding=2, dilation=2)
        self.film = nn.Linear(d, 2 * hid)
        self.dec1 = nn.Conv2d(2 * hid, hid, 3, padding=1)
        self.dec0 = nn.Conv2d(2 * hid, hid, 3, padding=1)
        self.out = nn.Conv2d(hid, cfg.horizon, 1)
        for m in (self.out, self.film):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def prior(self, raster: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        p = raster[:, 0] * c.prior_occ + raster[:, 1] * c.prior_free + raster[:, 2] * c.prior_unknown
        return p.unsqueeze(1)

    def forward(self, raster, z_grid, grid, state):
        f = tokens_to_grid(self.feat_proj(z_grid), grid)
        f = F.interpolate(f, size=raster.shape[-2:], mode="bilinear", align_corners=False)
        e0 = F.gelu(self.enc0(torch.cat([raster, f], 1)))
        e1 = F.gelu(self.enc1(e0))
        e2 = F.gelu(self.enc2(e1))
        gamma, beta = self.film(state.mean(1)).chunk(2, -1)
        m = F.gelu(self.mid(e2)) * (1 + gamma[..., None, None]) + beta[..., None, None]
        u1 = F.interpolate(m, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = F.gelu(self.dec1(torch.cat([u1, e1], 1)))
        u0 = F.interpolate(d1, size=e0.shape[-2:], mode="bilinear", align_corners=False)
        d0 = F.gelu(self.dec0(torch.cat([u0, e0], 1)))
        return self.prior(raster) + self.out(d0)
