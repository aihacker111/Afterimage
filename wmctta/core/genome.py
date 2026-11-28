"""Genome of the shared core: which operator each slot runs, where it reads from, and which
output channels it may write. Mutations never change the number of parameters."""
from __future__ import annotations

import random
from dataclasses import dataclass
from functools import lru_cache

import torch

from ..config import CoreCfg, EvoCfg


@dataclass(frozen=True)
class SlotGene:
    op: str
    src: int  # index into the residual-stream history: 0 = core input, k = output after slot k-1
    mask: int  # bitmask over the d output channels (bit i set = channel i written)


Genome = tuple[SlotGene, ...]


def full_mask(d: int) -> int:
    return (1 << d) - 1


def default_genome(cfg: CoreCfg) -> Genome:
    if len(cfg.init_genome) != cfg.n_slots:
        raise ValueError(f"init_genome has {len(cfg.init_genome)} ops but n_slots={cfg.n_slots}")
    return tuple(SlotGene(op, k, full_mask(cfg.d)) for k, op in enumerate(cfg.init_genome))


@lru_cache(maxsize=512)
def _mask_list(mask: int, d: int) -> tuple[float, ...]:
    return tuple(float((mask >> i) & 1) for i in range(d))


def mask_tensor(mask: int, d: int, device=None, dtype=torch.float32) -> torch.Tensor:
    return torch.tensor(_mask_list(mask, d), device=device, dtype=dtype)


def active_fraction(mask: int, d: int) -> float:
    return bin(mask & full_mask(d)).count("1") / d


def genome_to_json(g: Genome) -> list[dict]:
    return [{"op": s.op, "src": s.src, "mask": hex(s.mask)} for s in g]


def genome_from_json(items: list[dict]) -> Genome:
    return tuple(SlotGene(it["op"], int(it["src"]), int(it["mask"], 16)) for it in items)


def describe(g: Genome, d: int) -> str:
    parts = []
    for k, s in enumerate(g):
        extra = "" if s.src == k else f"<-h{s.src}"
        frac = active_fraction(s.mask, d)
        extra += "" if frac == 1.0 else f"[{frac:.0%}]"
        parts.append(f"{s.op}{extra}")
    return " | ".join(parts)


def mutate(g: Genome, rng: random.Random, core: CoreCfg, evo: EvoCfg, max_tries: int = 20):
    """One structural mutation at one slot. Returns (new_genome, slot, kind)."""
    kinds = ["op_swap", "reroute", "mask"]
    weights = [evo.p_op_swap, evo.p_reroute, evo.p_mask]
    for _ in range(max_tries):
        kind = rng.choices(kinds, weights)[0]
        k = rng.randrange(len(g))
        s = g[k]
        if kind == "op_swap":
            choices = [o for o in core.ops if o != s.op]
            new = SlotGene(rng.choice(choices), s.src, s.mask)
        elif kind == "reroute":
            choices = [j for j in range(k + 1) if j != s.src]
            if not choices:
                continue
            new = SlotGene(s.op, rng.choice(choices), s.mask)
        else:
            if s.op == "skip":
                continue
            n = max(1, round(core.d * evo.mask_flip_frac))
            m = s.mask
            for i in rng.sample(range(core.d), n):
                m ^= 1 << i
            if active_fraction(m, core.d) < evo.min_active_frac:
                continue
            new = SlotGene(s.op, s.src, m)
        out = list(g)
        out[k] = new
        return tuple(out), k, kind
    raise RuntimeError("could not find a valid mutation")
