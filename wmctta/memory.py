"""Episodic memory: a fixed-size buffer of training samples (BEV rasters, track tokens, state and
the targets of the moment), never images. Online it keeps surprising moments; during source
pre-training it keeps every frame (experience replay)."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch


class RunningStats:
    """Exponential running mean/variance with a warm-up count."""

    def __init__(self, beta: float, warmup: int = 20):
        self.beta, self.warmup = beta, warmup
        self.n, self.mean, self.var = 0, 0.0, 0.0

    def update(self, x: float) -> float:
        """Returns the z-score of x *before* x is absorbed."""
        if self.n == 0:
            z = 0.0
            self.mean, self.var = x, 0.0
        else:
            std = math.sqrt(self.var) if self.var > 0 else 0.0
            z = (x - self.mean) / std if std > 1e-12 else 0.0
            b = max(self.beta, 1.0 / (self.n + 1))
            delta = x - self.mean
            self.mean += b * delta
            self.var = (1 - b) * (self.var + b * delta * delta)
        self.n += 1
        return z if self.n > self.warmup else 0.0


@dataclass
class MemoryItem:
    sample: dict  # name -> tensor without batch dimension
    step: int
    surprise: float


class EpisodicMemory:
    def __init__(self, capacity: int, seed: int = 0, age_decay: float = 0.999, fifo: bool = False):
        self.capacity = capacity
        self.items: list[MemoryItem] = []
        self.rng = random.Random(seed)
        self.age_decay = age_decay
        self.fifo = fifo  # pre-training: plain ring buffer

    def __len__(self) -> int:
        return len(self.items)

    def _priority(self, it: MemoryItem, now: int) -> float:
        return it.surprise * self.age_decay ** max(0, now - it.step)

    @staticmethod
    def _compact(t: torch.Tensor) -> torch.Tensor:
        t = t.detach()
        return t.half() if t.is_floating_point() and t.numel() > 256 else t.clone()

    def add(self, sample: dict, step: int, surprise: float) -> None:
        it = MemoryItem({k: self._compact(v) for k, v in sample.items()}, step, surprise)
        if len(self.items) < self.capacity:
            self.items.append(it)
            return
        if self.fifo:
            self.items.pop(0)
            self.items.append(it)
            return
        j = min(range(len(self.items)), key=lambda i: self._priority(self.items[i], step))
        if self._priority(self.items[j], step) < surprise:
            self.items[j] = it

    def sample(self, k: int, device) -> dict | None:
        if not self.items or k <= 0:
            return None
        picks = self.rng.sample(self.items, min(k, len(self.items)))
        out = {}
        for name in picks[0].sample:
            t = torch.stack([p.sample[name] for p in picks]).to(device)
            out[name] = t.float() if t.dtype == torch.float16 else t
        return out

    def remove_since(self, step: int) -> int:
        before = len(self.items)
        self.items = [it for it in self.items if it.step <= step]
        return before - len(self.items)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for it in self.items for t in it.sample.values())
