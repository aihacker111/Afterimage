"""Slot operators that read their weights from a flat, fixed-size parameter bank.

Every slot of the shared core owns exactly P parameters (its bank). An operator only defines
how to *interpret* the bank: changing the operator of a slot reinterprets the same bytes, so the
size of the model can never change. All operators are residual branches: they return a delta
that is added to the residual stream, and their output projection is zero-initialised so a
freshly (re)initialised slot starts as the identity.
"""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F

Layout = list[tuple[str, tuple[int, ...]]]


def layout_numel(layout: Layout) -> int:
    return sum(math.prod(s) for _, s in layout)


def views(bank: torch.Tensor, layout: Layout) -> dict[str, torch.Tensor]:
    out, off = {}, 0
    for name, shape in layout:
        n = math.prod(shape)
        out[name] = bank[off:off + n].view(shape)
        off += n
    return out


class Operator:
    name: str = ""

    def layout(self, d: int, P: int, n_heads: int) -> Layout:
        raise NotImplementedError

    def init(self, v: dict[str, torch.Tensor], d: int, gen: torch.Generator) -> None:
        raise NotImplementedError

    def forward(self, x: torch.Tensor, v: dict[str, torch.Tensor], ctx: dict) -> torch.Tensor:
        raise NotImplementedError

    def flops(self, d: int, N: int, S: int, layout: Layout) -> int:
        raise NotImplementedError


def _normal_(t: torch.Tensor, std: float, gen: torch.Generator) -> None:
    t.copy_(torch.randn(t.shape, generator=gen) * std)


def _heads_dim(P: int, d: int, n_heads: int, n_mats: int) -> int:
    a = (P // (n_mats * d)) // n_heads * n_heads
    if a < n_heads:
        raise ValueError(f"slot budget {P} too small for attention with d={d}, heads={n_heads}")
    return a


class Skip(Operator):
    name = "skip"

    def layout(self, d, P, n_heads):
        return []

    def init(self, v, d, gen):
        pass

    def forward(self, x, v, ctx):
        return torch.zeros_like(x)

    def flops(self, d, N, S, layout):
        return 0


def mha(q, k, v, n_heads, key_mask: torch.Tensor | None = None):
    """Multi-head attention; key_mask (B,Nk) bool, True = key may be attended to."""
    B, Nq, a = q.shape
    Nk = k.shape[1]
    hd = a // n_heads
    q = q.view(B, Nq, n_heads, hd).transpose(1, 2)
    k = k.view(B, Nk, n_heads, hd).transpose(1, 2)
    v = v.view(B, Nk, n_heads, hd).transpose(1, 2)
    mask = None if key_mask is None else key_mask[:, None, None, :]
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return o.transpose(1, 2).reshape(B, Nq, a)


class TokenAttention(Operator):
    """Self-attention among all tokens of the current frame: BEV cells and tracks."""
    name = "token_attn"

    def layout(self, d, P, n_heads):
        a = _heads_dim(P, d, n_heads, 4)
        return [("wq", (d, a)), ("wk", (d, a)), ("wv", (d, a)), ("wo", (a, d))]

    def init(self, v, d, gen):
        for n in ("wq", "wk", "wv"):
            _normal_(v[n], d ** -0.5, gen)
        v["wo"].zero_()

    def forward(self, x, v, ctx):
        o = mha(x @ v["wq"], x @ v["wk"], x @ v["wv"], ctx["n_heads"], ctx.get("key_mask"))
        return o @ v["wo"]

    def flops(self, d, N, S, layout):
        a = layout[0][1][1]
        return 2 * N * d * a * 3 + 2 * N * N * a * 2 + 2 * N * a * d


class TemporalAttention(Operator):
    """All tokens attend to the latent state carried over from previous frames."""
    name = "temporal_attn"

    def layout(self, d, P, n_heads):
        a = _heads_dim(P, d, n_heads, 4)
        return [("wq", (d, a)), ("wk", (d, a)), ("wv", (d, a)), ("wo", (a, d))]

    def init(self, v, d, gen):
        TokenAttention.init(self, v, d, gen)

    def forward(self, x, v, ctx):
        s = ctx["state"]
        o = mha(x @ v["wq"], s @ v["wk"], s @ v["wv"], ctx["n_heads"])
        return o @ v["wo"]

    def flops(self, d, N, S, layout):
        a = layout[0][1][1]
        return 2 * N * d * a + 2 * S * d * a * 2 + 2 * N * S * a * 2 + 2 * N * a * d


class LowRankMLP(Operator):
    name = "lowrank_mlp"

    def layout(self, d, P, n_heads):
        r = P // (2 * d + 1)
        if r < 1:
            raise ValueError("slot budget too small for lowrank_mlp")
        return [("w1", (d, r)), ("b1", (r,)), ("w2", (r, d))]

    def init(self, v, d, gen):
        _normal_(v["w1"], d ** -0.5, gen)
        v["b1"].zero_()
        v["w2"].zero_()

    def forward(self, x, v, ctx):
        return F.gelu(x @ v["w1"] + v["b1"]) @ v["w2"]

    def flops(self, d, N, S, layout):
        r = layout[0][1][1]
        return 2 * N * d * r * 2


class DepthwiseConv(Operator):
    """3x3 depthwise convolution on the BEV token grid followed by a low-rank channel mix.
    Track tokens (after the grid tokens) are left untouched."""
    name = "dwconv"

    def layout(self, d, P, n_heads):
        r = (P - 10 * d) // (2 * d)
        if r < 1:
            raise ValueError("slot budget too small for dwconv")
        return [("wdw", (d, 1, 3, 3)), ("bdw", (d,)), ("w1", (d, r)), ("w2", (r, d))]

    def init(self, v, d, gen):
        _normal_(v["wdw"], 1.0 / 3.0, gen)
        v["bdw"].zero_()
        _normal_(v["w1"], d ** -0.5, gen)
        v["w2"].zero_()

    def forward(self, x, v, ctx):
        B, N, d = x.shape
        h, w = ctx["grid"]
        ng = h * w
        g = x[:, :ng].transpose(1, 2).reshape(B, d, h, w)
        g = F.conv2d(g, v["wdw"], v["bdw"], padding=1, groups=d)
        y = F.gelu(g).flatten(2).transpose(1, 2)
        out = F.gelu(y @ v["w1"]) @ v["w2"]
        if N > ng:
            out = torch.cat([out, out.new_zeros(B, N - ng, d)], 1)
        return out

    def flops(self, d, N, S, layout):
        r = layout[2][1][1]
        return 2 * N * d * 9 + 2 * N * d * r * 2


class PrototypeRead(Operator):
    """Attention read from a learned bank of prototypes (keys/values live in the slot bank)."""
    name = "proto_read"

    def layout(self, d, P, n_heads):
        M = P // (2 * d)
        if M < 1:
            raise ValueError("slot budget too small for proto_read")
        return [("keys", (M, d)), ("vals", (M, d))]

    def init(self, v, d, gen):
        _normal_(v["keys"], 1.0, gen)
        v["vals"].zero_()

    def forward(self, x, v, ctx):
        att = torch.softmax(x @ v["keys"].t() / math.sqrt(x.shape[-1]), dim=-1)
        return att @ v["vals"]

    def flops(self, d, N, S, layout):
        M = layout[0][1][0]
        return 2 * N * M * d * 2


REGISTRY: dict[str, Operator] = {op.name: op for op in (
    Skip(), TokenAttention(), TemporalAttention(), LowRankMLP(), DepthwiseConv(), PrototypeRead())}


def get(name: str) -> Operator:
    if name not in REGISTRY:
        raise KeyError(f"unknown operator {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name]


InitFn = Callable[[dict[str, torch.Tensor], int, torch.Generator], None]
