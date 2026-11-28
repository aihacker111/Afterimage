"""Shared self-restructuring core of the world model.

K slots, each with a fixed bank of P parameters, wired as a directed acyclic graph over the
residual stream. Tokens are the BEV grid cells followed by (masked, padded) track tokens.
A latent state of `n_state` tokens is carried from frame to frame and receives the ego motion,
so the core knows how the car moved since the last frame.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..config import CoreCfg
from . import operators as ops
from .genome import Genome, default_genome, full_mask, mask_tensor


def sincos_2d(h: int, w: int, d: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Fixed 2D sine-cosine positional encoding (h*w, d)."""
    if d % 4:
        raise ValueError("d must be divisible by 4 for 2D sincos")
    q = d // 4
    omega = 1.0 / (10000 ** (torch.arange(q, device=device, dtype=dtype) / q))
    ys, xs = torch.meshgrid(torch.arange(h, device=device, dtype=dtype),
                            torch.arange(w, device=device, dtype=dtype), indexing="ij")
    oy = ys.reshape(-1, 1) * omega
    ox = xs.reshape(-1, 1) * omega
    return torch.cat([oy.sin(), oy.cos(), ox.sin(), ox.cos()], 1)


class SharedCore(nn.Module):
    def __init__(self, cfg: CoreCfg, seed: int = 0):
        super().__init__()
        self.cfg = cfg
        d, K = cfg.d, cfg.n_slots
        a = cfg.state_attn_dim
        if a % cfg.n_heads:
            raise ValueError("state_attn_dim must be divisible by n_heads")
        # ---- fixed infrastructure (counted inside the core budget)
        self.ego = nn.Sequential(nn.Linear(3, 64), nn.GELU(), nn.Linear(64, d))
        self.slot_norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(K))
        self.state_norm = nn.LayerNorm(d)
        self.out_norm = nn.LayerNorm(d)
        self.state_init = nn.Parameter(torch.randn(cfg.n_state, d) * 0.02)
        self.su_q = nn.Linear(d, a, bias=False)
        self.su_k = nn.Linear(d, a, bias=False)
        self.su_v = nn.Linear(d, a, bias=False)
        self.su_o = nn.Linear(a, d, bias=False)
        self.su_gate = nn.Parameter(torch.full((d,), -2.0))  # sigmoid(-2) ~ 0.12 update rate
        infra = sum(p.numel() for p in self.parameters())
        P = (cfg.core_budget - infra) // K
        if P <= 0:
            raise ValueError(f"core_budget {cfg.core_budget} is smaller than the infrastructure {infra}")
        self.P = P
        # ---- the slot banks: the only place structure lives
        self.banks = nn.ParameterList(nn.Parameter(torch.zeros(P)) for _ in range(K))
        self._layouts = {name: op.layout(d, P, cfg.n_heads) for name, op in ops.REGISTRY.items()
                         if name in cfg.ops or name in cfg.init_genome}
        for name, lay in self._layouts.items():
            if ops.layout_numel(lay) > P:
                raise AssertionError(f"operator {name} overflows its bank")
        self.genome: Genome = default_genome(cfg)
        self._gen = torch.Generator().manual_seed(seed)
        for k, s in enumerate(self.genome):
            self.init_bank(self.banks[k], s.op)

    # ------------------------------------------------------------------ structure helpers
    def layout(self, op_name: str):
        return self._layouts[op_name]

    @torch.no_grad()
    def init_bank(self, bank: torch.Tensor, op_name: str) -> None:
        bank.zero_()
        ops.get(op_name).init(ops.views(bank, self.layout(op_name)), self.cfg.d, self._gen)

    def fresh_bank(self, op_name: str) -> torch.Tensor:
        b = torch.zeros(self.P, device=self.banks[0].device, dtype=self.banks[0].dtype)
        self.init_bank(b, op_name)
        return b

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def utilisation(self, genome: Genome | None = None) -> list[float]:
        g = genome or self.genome
        return [ops.layout_numel(self.layout(s.op)) / self.P for s in g]

    def flops(self, genome: Genome | None, n_tokens: int) -> int:
        g = genome or self.genome
        d, S, a = self.cfg.d, self.cfg.n_state, self.cfg.state_attn_dim
        total = sum(ops.get(s.op).flops(d, n_tokens, S, self.layout(s.op)) for s in g)
        total += 2 * S * d * a + 2 * n_tokens * d * a * 2 + 2 * S * n_tokens * a * 2 + 2 * S * a * d
        return total

    def set_genome(self, genome: Genome) -> None:
        if len(genome) != self.cfg.n_slots:
            raise ValueError("genome length mismatch")
        self.genome = tuple(genome)

    # ------------------------------------------------------------------ forward
    def forward(self, tokens: torch.Tensor, grid: tuple[int, int], state: torch.Tensor | None,
                ego_prev: torch.Tensor, genome: Genome | None = None,
                banks: dict[int, torch.Tensor] | None = None, key_mask: torch.Tensor | None = None):
        """tokens (B,N,d): the h*w BEV grid tokens first, then (padded) track tokens.
        key_mask (B,N) marks real tokens; ego_prev (B,3) motion from t-1 to t.

        Returns latent tokens z (B,N,d) and the new state (B,n_state,d)."""
        cfg = self.cfg
        g = genome or self.genome
        B, N, d = tokens.shape
        h, w = grid
        pos = sincos_2d(h, w, d, tokens.device, tokens.dtype)
        if N > h * w:
            pos = torch.cat([pos, pos.new_zeros(N - h * w, d)])
        x0 = tokens + pos.unsqueeze(0)
        if state is None:
            state = self.state_init.unsqueeze(0).expand(B, -1, -1)
        S = state + self.ego(ego_prev).unsqueeze(1)
        Sn = self.state_norm(S)
        ctx = {"grid": grid, "state": Sn, "n_heads": cfg.n_heads, "key_mask": key_mask}
        hist = [x0]
        cur = x0
        full = full_mask(d)
        for k, gene in enumerate(g):
            bank = banks[k] if banks is not None and k in banks else self.banks[k]
            op = ops.get(gene.op)
            if gene.op != "skip":
                xin = self.slot_norms[k](hist[gene.src])
                delta = op.forward(xin, ops.views(bank, self.layout(gene.op)), ctx)
                if gene.mask != full:
                    delta = delta * mask_tensor(gene.mask, d, delta.device, delta.dtype)
                cur = cur + delta
            hist.append(cur)
        z = self.out_norm(cur)
        # state update: the state reads the new scene and keeps a gated running summary
        q = self.su_q(Sn)
        upd = self.su_o(ops.mha(q, self.su_k(z), self.su_v(z), cfg.n_heads, key_mask))
        gate = torch.sigmoid(self.su_gate)
        new_state = (1 - gate) * S + gate * upd
        return z, new_state


def genome_slot_diff(a: Genome, b: Genome) -> list[int]:
    return [k for k, (x, y) in enumerate(zip(a, b)) if x != y]

