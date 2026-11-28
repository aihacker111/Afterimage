"""Procedural driving world with continuous weather / time-of-day shift.

It exists so the whole pipeline (pre-training, hot path, learning path, evolution, guards,
metrics) can be run and tested end-to-end without SHIFT, RF-DETR or Depth Anything 3. Geometry is exact: the
renderer uses the same pinhole camera and BEV conventions as `wmctta.geometry`, depth is
planar and objects are rendered as camera-facing boxes at their nearest depth.
It is a test bed, not a benchmark: claims about real driving need SHIFT / nuScenes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ..config import CLASSES  # noqa: F401  (re-exported for loaders)
from ..frame import EvalTargets, Frame

# length, width, height (m)
SIZES = {0: (0.6, 0.6, 1.75), 1: (4.5, 1.9, 1.5), 2: (8.0, 2.5, 3.2), 3: (11.0, 2.6, 3.2),
         4: (2.1, 0.8, 1.4), 5: (1.8, 0.6, 1.6)}
CLASS_P = np.array([0.22, 0.48, 0.08, 0.05, 0.08, 0.09])
LANES = (-5.25, -1.75, 1.75, 5.25)

DOMAINS = {
    #          brightness contrast fog   noise  tint                 rain night
    "clear":    (1.00, 1.00, 0.000, 0.010, (1.00, 1.00, 1.00), 0.0, 0.0),
    "overcast": (0.80, 0.85, 0.002, 0.015, (0.95, 0.97, 1.00), 0.0, 0.0),
    "dusk":     (0.55, 0.90, 0.003, 0.020, (1.10, 0.85, 0.70), 0.0, 0.3),
    "night":    (0.18, 1.00, 0.004, 0.040, (0.80, 0.85, 1.10), 0.0, 1.0),
    "fog":      (0.85, 0.70, 0.060, 0.020, (1.00, 1.00, 1.00), 0.0, 0.0),
    "rain":     (0.60, 0.80, 0.015, 0.030, (0.90, 0.95, 1.00), 1.0, 0.1),
}


@dataclass
class DomainParams:
    brightness: float
    contrast: float
    fog: float
    noise: float
    tint: tuple[float, float, float]
    rain: float
    night: float

    @staticmethod
    def of(name: str) -> "DomainParams":
        b, c, f, n, t, r, nt = DOMAINS[name]
        return DomainParams(b, c, f, n, t, r, nt)

    @staticmethod
    def lerp(a: "DomainParams", b: "DomainParams", w: float) -> "DomainParams":
        L = lambda x, y: (1 - w) * x + w * y  # noqa: E731
        return DomainParams(L(a.brightness, b.brightness), L(a.contrast, b.contrast), L(a.fog, b.fog),
                            L(a.noise, b.noise), tuple(L(x, y) for x, y in zip(a.tint, b.tint)),
                            L(a.rain, b.rain), L(a.night, b.night))


def schedule_params(schedule: list[tuple[str, int]], transition: int, t: int) -> tuple[DomainParams, str]:
    """Piecewise-constant domains with linear transitions of `transition` frames between them."""
    start = 0
    for i, (name, n) in enumerate(schedule):
        if t < start + n or i == len(schedule) - 1:
            cur = DomainParams.of(name)
            if i > 0 and t - start < transition:
                prev = DomainParams.of(schedule[i - 1][0])
                w = (t - start + 1) / (transition + 1)
                return DomainParams.lerp(prev, cur, w), name
            return cur, name
        start += n
    raise AssertionError


class SyntheticWorld:
    def __init__(self, seed: int, img_h: int, img_w: int, hfov_deg: float = 90.0, cam_h: float = 1.6,
                 dt: float = 0.1, n_objects: int = 14, odo_noise: float = 0.0):
        self.rng = np.random.default_rng(seed)
        self.H, self.W = img_h, img_w
        f = (img_w / 2) / math.tan(math.radians(hfov_deg) / 2)
        self.K = np.array([f, f, (img_w - 1) / 2, (img_h - 1) / 2], dtype=np.float64)
        self.cam_h, self.dt, self.odo_noise = cam_h, dt, odo_noise
        self.ex, self.ey, self.eyaw = 0.0, self.rng.choice([-1.75, 1.75]), 0.0
        self.lane_y = self.ey
        self.speed = self.rng.uniform(7.0, 12.0)
        self.phase = self.rng.uniform(0, 2 * math.pi)
        self.t = 0
        self.objects: list[dict] = []
        self._uid = 0
        for _ in range(n_objects):
            self.objects.append(self._spawn(initial=True))
        self.noise_seed = int(self.rng.integers(1 << 30))

    # ------------------------------------------------------------------ simulation
    def _spawn(self, initial: bool) -> dict:
        r = self.rng
        cls = int(r.choice(6, p=CLASS_P))
        ahead = r.uniform(4.0, 60.0) if initial else r.uniform(45.0, 65.0)
        if cls in (0, 5):  # pedestrians and bicycles near the road edge
            y = r.choice([-1, 1]) * r.uniform(6.0, 9.0)
            heading = r.uniform(-math.pi, math.pi) if cls == 0 else r.choice([0.0, math.pi])
            speed = r.uniform(0.5, 1.6) if cls == 0 else r.uniform(3.0, 6.0)
        else:
            y = float(r.choice(LANES)) + r.normal(0, 0.2)
            oncoming = y > 0 and r.random() < 0.5
            heading = math.pi if oncoming else 0.0
            speed = r.uniform(4.0, 13.0)
        l, w, h = SIZES[cls]
        color = r.uniform(0.15, 0.95, 3)
        self._uid += 1
        return {"uid": self._uid, "difficulty": float(r.uniform()), "cls": cls, "x": self.ex + ahead, "y": y, "yaw": heading, "speed": speed,
                "size": (l * r.uniform(0.9, 1.1), w * r.uniform(0.9, 1.1), h * r.uniform(0.9, 1.1)),
                "color": color}

    def pose(self) -> tuple[float, float, float]:
        return self.ex, self.ey, self.eyaw

    def step(self) -> np.ndarray:
        """Advance one tick. Returns ego motion (dx, dy, dyaw) of the new pose in the old frame."""
        x0, y0, a0 = self.pose()
        self.t += 1
        self.speed = float(np.clip(self.speed + self.rng.normal(0, 0.15), 5.0, 14.0))
        target_y = self.lane_y + 0.8 * math.sin(0.05 * self.t + self.phase)
        self.eyaw = 0.4 * math.atan2(target_y - self.ey, 8.0)
        self.ex += self.speed * self.dt * math.cos(self.eyaw)
        self.ey += self.speed * self.dt * math.sin(self.eyaw)
        for o in self.objects:
            o["x"] += o["speed"] * self.dt * math.cos(o["yaw"])
            o["y"] += o["speed"] * self.dt * math.sin(o["yaw"])
            if o["cls"] == 0 and self.rng.random() < 0.02:
                o["yaw"] += self.rng.normal(0, 0.8)
        for i, o in enumerate(self.objects):
            rel = o["x"] - self.ex
            if rel < -10.0 or rel > 75.0 or abs(o["y"]) > 14.0:
                self.objects[i] = self._spawn(initial=False)
        dx, dy = self.ex - x0, self.ey - y0
        c, s = math.cos(-a0), math.sin(-a0)
        m = np.array([c * dx - s * dy, s * dx + c * dy, self.eyaw - a0])
        if self.odo_noise > 0:
            m = m + self.rng.normal(0, self.odo_noise, 3) * np.array([1.0, 1.0, 0.1])
        return m

    # ------------------------------------------------------------------ rendering
    def _ego_coords(self, wx, wy):
        c, s = math.cos(self.eyaw), math.sin(self.eyaw)
        dx, dy = wx - self.ex, wy - self.ey
        return c * dx + s * dy, -s * dx + c * dy

    def render(self, dom: DomainParams) -> dict:
        H, W = self.H, self.W
        fx, fy, cx, cy = self.K
        v, u = np.mgrid[0:H, 0:W].astype(np.float64)
        depth = np.full((H, W), 1000.0)
        img = np.zeros((H, W, 3))
        # sky
        sky_t = np.clip(v / max(cy, 1), 0, 1)[..., None]
        img[:] = (1 - sky_t) * np.array([0.35, 0.55, 0.85]) + sky_t * np.array([0.75, 0.82, 0.9])
        # ground plane
        below = v > cy + 0.5
        z = np.where(below, self.cam_h * fy / np.maximum(v - cy, 1e-6), 1e6)
        ground = below & (z < 300.0)
        X = z
        Y = -(u - cx) / fx * z
        c, s = math.cos(self.eyaw), math.sin(self.eyaw)
        wx = self.ex + c * X - s * Y
        wy = self.ey + s * X + c * Y
        gx, gy = np.floor(wx * 2.0).astype(np.int64), np.floor(wy * 2.0).astype(np.int64)
        h = (gx * 73856093) ^ (gy * 19349663) ^ self.noise_seed
        tex = ((h % 1000) / 1000.0 - 0.5) * 0.08
        road = np.abs(wy) < 7.0
        gcol = np.where(road, 0.33, np.where(np.abs(wy) < 10.0, 0.55, 0.0))[..., None] * np.ones(3)
        grass = ~road & (np.abs(wy) >= 10.0)
        gcol[grass] = np.array([0.25, 0.42, 0.18])
        gcol = gcol + tex[..., None]
        for ly in (-3.5, 0.0, 3.5):  # dashed lane lines between the four lanes
            m = road & (np.abs(wy - ly) < 0.08) & (np.mod(wx, 6.0) < 3.0)
            gcol[m] = 0.85
        for ly in (-7.0, 7.0):
            gcol[np.abs(wy - ly) < 0.1] = 0.9
        img[ground] = gcol[ground]
        depth[ground] = z[ground]
        # objects, nearest last so they overwrite with a z-test
        obj_id = np.full((H, W), -1)
        cands = []
        for i, o in enumerate(self.objects):
            l, w, hh = o["size"]
            ca, sa = math.cos(o["yaw"]), math.sin(o["yaw"])
            corners = []
            for a in (-l / 2, l / 2):
                for b in (-w / 2, w / 2):
                    cxw, cyw = o["x"] + ca * a - sa * b, o["y"] + sa * a + ca * b
                    Xe, Ye = self._ego_coords(cxw, cyw)
                    corners += [(Xe, Ye, 0.0), (Xe, Ye, hh)]
            P = np.array(corners)
            if P[:, 0].min() < 1.0:
                continue
            us = fx * (-P[:, 1]) / P[:, 0] + cx
            vs = fy * (self.cam_h - P[:, 2]) / P[:, 0] + cy
            u0, u1, v0, v1 = us.min(), us.max(), vs.min(), vs.max()
            if u1 < 0 or u0 > W - 1 or v1 < 0 or v0 > H - 1:
                continue
            cands.append((P[:, 0].min(), i, u0, u1, v0, v1))
        boxes = []
        for zmin, i, u0, u1, v0, v1 in sorted(cands, key=lambda t: -t[0]):
            o = self.objects[i]
            iu0, iu1 = max(0, int(math.floor(u0))), min(W - 1, int(math.ceil(u1)))
            iv0, iv1 = max(0, int(math.floor(v0))), min(H - 1, int(math.ceil(v1)))
            sl = (slice(iv0, iv1 + 1), slice(iu0, iu1 + 1))
            m = depth[sl] > zmin
            rr = (v[sl] - v0) / max(v1 - v0, 1e-6)
            col = np.broadcast_to(o["color"], m.shape + (3,)).copy()
            shade = (0.75 + 0.25 * (1 - rr))[..., None]
            col = col * shade
            if o["cls"] == 0:
                col[rr < 0.15] = np.array([0.8, 0.6, 0.5])
            else:
                col[(rr > 0.1) & (rr < 0.4)] = np.array([0.12, 0.14, 0.18])
                col[rr > 0.88] = 0.08
            img[sl][m] = col[m]
            depth[sl][m] = zmin
            obj_id[sl][m] = i
            cands_box = (max(u0, 0.0), max(v0, 0.0), min(u1, W - 1.0), min(v1, H - 1.0))
            boxes.append((i, cands_box, o["cls"], zmin))
        out_boxes, out_labels, out_dist, out_diff = [], [], [], []
        for i, (bx0, by0, bx1, by1), cls, zmin in boxes:
            area = max(bx1 - bx0, 0) * max(by1 - by0, 0)
            if bx1 - bx0 < 3 or by1 - by0 < 3 or area <= 0:
                continue
            vis = (obj_id == i).sum() / area
            if vis < 0.3:
                continue
            out_boxes.append((bx0, by0, bx1, by1))
            out_labels.append(cls)
            out_dist.append(zmin)
            out_diff.append(self.objects[i]["difficulty"])
        img = self._apply_domain(img, depth, dom, out_boxes, out_labels)
        return {"image": img, "depth": depth, "boxes": np.array(out_boxes, dtype=np.float32).reshape(-1, 4),
                "labels": np.array(out_labels, dtype=np.int64), "dist": np.array(out_dist, dtype=np.float32),
                "difficulty": np.array(out_diff, dtype=np.float32)}

    def _apply_domain(self, img, depth, dom: DomainParams, boxes, labels):
        H, W = self.H, self.W
        rng = np.random.default_rng(self.noise_seed + self.t)
        img = img * dom.brightness * np.array(dom.tint)
        if dom.night > 0:
            v, u = np.mgrid[0:H, 0:W].astype(np.float64)
            cone = np.exp(-((u - W / 2) / (0.35 * W)) ** 2) * np.clip((v - H / 2) / (H / 2), 0, 1)
            img = img * (1 + dom.night * 2.5 * cone[..., None])
            for (x0, y0, x1, y1), cls in zip(boxes, labels):
                if cls in (1, 2, 3, 4):
                    hgt, wid = y1 - y0, x1 - x0
                    ry = slice(int(y0 + 0.55 * hgt), max(int(y0 + 0.55 * hgt) + 1, int(y0 + 0.7 * hgt)))
                    for xa in (x0 + 0.05 * wid, x1 - 0.15 * wid):
                        rx = slice(int(xa), max(int(xa) + 1, int(xa + 0.1 * wid)))
                        img[ry, rx] = img[ry, rx] * (1 - dom.night) + dom.night * np.array([1.0, 0.15, 0.1])
        if dom.fog > 0:
            t = np.exp(-dom.fog * np.minimum(depth, 300.0))[..., None]
            img = img * t + (1 - t) * 0.75 * max(dom.brightness, 0.2)
        if dom.rain > 0:
            n = int(dom.rain * 0.004 * H * W)
            xs, ys = rng.integers(0, W, n), rng.integers(0, H, n)
            ln = max(2, H // 25)
            for k in range(ln):
                yy = np.clip(ys + k, 0, H - 1)
                img[yy, xs] = img[yy, xs] + 0.12 * dom.rain
        img = (img - 0.5) * dom.contrast + 0.5
        img = img + rng.normal(0, dom.noise, img.shape)
        return np.clip(img, 0, 1)


def render_frame(world: SyntheticWorld, dom: DomainParams) -> dict:
    r = world.render(dom)
    return {"image": torch.from_numpy(r["image"]).permute(2, 0, 1).float(),
            "depth": torch.from_numpy(r["depth"]).float().unsqueeze(0),
            "boxes": torch.from_numpy(r["boxes"]), "labels": torch.from_numpy(r["labels"]),
            "dist": torch.from_numpy(r["dist"]), "difficulty": torch.from_numpy(r["difficulty"])}


class SyntheticStream:
    """Online stream: one long drive through a schedule of domains, yields (Frame, EvalTargets)."""

    def __init__(self, img_h: int, img_w: int, schedule: list[tuple[str, int]], transition: int = 50,
                 seed: int = 100, odo_noise: float = 0.0, warmup: int = 5):
        self.world = SyntheticWorld(seed, img_h, img_w, odo_noise=odo_noise)
        for _ in range(warmup):
            self.world.step()
        self.schedule, self.transition = schedule, transition
        self.n = sum(n for _, n in schedule)
        self.seed = seed

    def __len__(self):
        return self.n

    def __iter__(self):
        K = torch.tensor(self.world.K, dtype=torch.float32)
        ego = torch.zeros(3)
        for t in range(self.n):
            dom, name = schedule_params(self.schedule, self.transition, t)
            r = render_frame(self.world, dom)
            sim = {"boxes": r["boxes"], "labels": r["labels"], "dist": r["dist"], "difficulty": r["difficulty"],
                   "depth": r["depth"], "domain_params": dom, "K": K}
            yield (Frame(r["image"], ego, K, t, f"synthetic-{self.seed}", name, sim),
                   EvalTargets(r["boxes"], r["labels"], r["depth"], name))
            ego = torch.tensor(self.world.step(), dtype=torch.float32)
