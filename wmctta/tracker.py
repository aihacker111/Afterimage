"""Objects in the world: lifting detections into BEV, tracking them, projecting them back, and
fusing the world model's beliefs with the detector's boxes.

Nothing here is learned. The *motion* used for association and the *existence* used for fusion
come from outside: from the world model (methods frozen / fixed / ours) or from a constant-velocity
rule (baseline `cv`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .config import BEVCfg, Config, TrackCfg
from .experts import Detections
from .geometry import BEVGrid, flying_pixels, points_to_next_frame

VEHICLES = (1, 2, 3)


def compatible(a: int, b: int) -> bool:
    """Same class, or both vehicles (the detector flips between car / truck / bus on one object)."""
    return a == b or (a in VEHICLES and b in VEHICLES)


def box_iou(a: torch.Tensor, b: torch.Tensor) -> float:
    ix = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    iy = max(0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))
    inter = ix * iy
    ua = (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])) + \
        (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])) - inter
    return inter / ua if ua > 0 else 0.0


# ----------------------------------------------------------------------------- lifting / projection
@dataclass
class Lifted:
    pos: torch.Tensor  # (n,2) BEV X forward, Y left (m)
    size: torch.Tensor  # (n,2) width, height (m)
    valid: torch.Tensor  # (n,) bool


def lift_detections(det: Detections, depth: torch.Tensor, K: torch.Tensor, bev: BEVCfg, stride: int) -> Lifted:
    """Place each box in BEV with the expert depth inside it (robust near-surface percentile)."""
    n = len(det)
    pos, size, valid = torch.zeros(n, 2), torch.zeros(n, 2), torch.zeros(n, dtype=torch.bool)
    if n == 0:
        return Lifted(pos, size, valid)
    d = depth[0]
    hd, wd = d.shape
    fl = flying_pixels(depth[None], bev.flying_tol)[0, 0]
    fx, fy, cx, cy = (float(v) for v in K)
    for i, (x0, y0, x1, y1) in enumerate(det.boxes.tolist()):
        w, h = x1 - x0, y1 - y0
        a0, a1 = int((x0 + 0.25 * w) / stride), int(math.ceil((x1 - 0.25 * w) / stride))
        b0, b1 = int((y0 + 0.3 * h) / stride), int(math.ceil((y1 - 0.1 * h) / stride))
        a0, b0 = max(0, min(a0, wd - 1)), max(0, min(b0, hd - 1))
        a1, b1 = max(a0 + 1, min(a1, wd)), max(b0 + 1, min(b1, hd))
        patch = d[b0:b1, a0:a1][~fl[b0:b1, a0:a1]]
        patch = patch[patch > 0]  # 0 = no measurement (e.g. the masked hood rows)
        if patch.numel() == 0:
            continue
        z = float(torch.quantile(patch, 0.3))
        if not (0.5 < z < bev.max_range):
            continue
        u = 0.5 * (x0 + x1)
        pos[i] = torch.tensor([z, -(u - cx) / fx * z])
        size[i] = torch.tensor([w / fx * z, h / fy * z])
        valid[i] = True
    return Lifted(pos, size, valid)


def project_box(pos: torch.Tensor, size: torch.Tensor, K: torch.Tensor, cam_h: float, img_hw) -> torch.Tensor | None:
    """BEV position + metric size -> image box (object standing on the ground plane)."""
    X, Y = float(pos[0]), float(pos[1])
    if X < 1.0:
        return None
    fx, fy, cx, cy = (float(v) for v in K)
    H, W = img_hw
    u = cx - fx * Y / X
    vb = cy + fy * cam_h / X
    bw, bh = fx * float(size[0]) / X, fy * float(size[1]) / X
    x0, x1 = max(0.0, u - bw / 2), min(W - 1.0, u + bw / 2)
    y0, y1 = max(0.0, vb - bh), min(H - 1.0, vb)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return torch.tensor([x0, y0, x1, y1])


# ----------------------------------------------------------------------------- tracks
@dataclass
class Track:
    tid: int
    label: int
    pos: torch.Tensor  # (2,) current frame
    prev_pos: torch.Tensor  # (2,) one frame earlier, expressed in the current frame
    size: torch.Tensor  # (2,) metres
    box: torch.Tensor  # (4,) last image box (observed or projected)
    score: float
    quality: float = 0.0  # running mean of the detector scores this track was matched with
    age: int = 0
    hits: int = 1
    misses: int = 0
    matched_now: bool = True
    free_now: bool = False
    pred: torch.Tensor | None = None  # (H,2) positions t+1..t+H in the current frame
    exist_next: float = 0.5  # belief that the object is there next frame
    exist_prev: float = 0.5  # the belief formed one frame ago about *now*


@dataclass
class StepInfo:
    det_to_tid: dict[int, int] = field(default_factory=dict)
    obs: dict[int, tuple[float, float, float]] = field(default_factory=dict)  # tid -> (X, Y, score)
    free: set[int] = field(default_factory=set)  # unmatched tracks whose predicted cell is free space


class TrackManager:
    def __init__(self, cfg: Config):
        self.cfg: TrackCfg = cfg.track
        self.bev = cfg.bev
        self.grid = BEVGrid(cfg.bev)
        self.img_hw = (cfg.experts.img_h, cfg.experts.img_w)
        self.H = cfg.forecast.horizon
        self.tracks: list[Track] = []
        self.next_id = 1

    def reset(self) -> None:
        self.tracks = []

    # ------------------------------------------------------------------ frame change
    def advance(self, ego: torch.Tensor) -> None:
        """Express every track in the new frame (ego = pose of the new frame in the old one)."""
        for t in self.tracks:
            t.pos = points_to_next_frame(t.pos, ego)
            t.prev_pos = points_to_next_frame(t.prev_pos, ego)
            if t.pred is not None:
                t.pred = points_to_next_frame(t.pred, ego.expand(t.pred.shape[0], 3))
            t.exist_prev = t.exist_next

    def predicted_now(self, t: Track) -> torch.Tensor:
        return t.pred[0] if t.pred is not None else t.pos + (t.pos - t.prev_pos)

    # ------------------------------------------------------------------ association
    def _associate(self, det: Detections, lifted: Lifted):
        T, D = len(self.tracks), len(det)
        if T == 0 or D == 0:
            return [], list(range(T)), list(range(D))
        big = 1e6
        cost = np.full((T, D), big)
        for i, t in enumerate(self.tracks):
            p = self.predicted_now(t)
            rng = float(torch.linalg.norm(p))
            gate = self.cfg.gate_m + self.cfg.gate_per_m * rng
            for j in range(D):
                if not lifted.valid[j]:
                    continue
                lj = int(det.labels[j])
                if not compatible(lj, t.label):
                    continue
                dist = float(torch.linalg.norm(lifted.pos[j] - p))
                if dist <= gate:
                    cost[i, j] = dist - 0.5 * float(det.scores[j])  # prefer confident boxes
        r, c = linear_sum_assignment(cost)
        matches = [(i, j) for i, j in zip(r, c) if cost[i, j] < big]
        mt, md = {i for i, _ in matches}, {j for _, j in matches}
        return matches, [i for i in range(T) if i not in mt], [j for j in range(D) if j not in md]

    def step(self, det: Detections, lifted: Lifted, occ: torch.Tensor, observed: torch.Tensor,
             K: torch.Tensor) -> StepInfo:
        """Associate, update, coast, drop and give birth. occ/observed (nx,ny) of this frame."""
        info = StepInfo()
        matches, un_t, un_d = self._associate(det, lifted)
        for i, j in matches:
            t = self.tracks[i]
            meas = lifted.pos[j].clone()
            a = self.cfg.pos_alpha if float(det.scores[j]) >= self.cfg.pos_score else self.cfg.pos_alpha_weak
            p = self.predicted_now(t) if t.hits >= 2 else meas
            t.prev_pos = t.pos
            t.pos = p + a * (meas - p)
            t.size = 0.7 * t.size + 0.3 * lifted.size[j]
            t.box = det.boxes[j].clone()
            t.score = float(det.scores[j])
            t.quality = 0.5 * t.quality + 0.5 * t.score
            t.label = int(det.labels[j]) if t.score > 0.5 else t.label
            t.hits += 1
            t.misses = 0
            t.matched_now, t.free_now = True, False
            info.det_to_tid[j] = t.tid
            info.obs[t.tid] = (float(meas[0]), float(meas[1]), t.score)  # learning target: the measurement itself
        for i in un_t:
            t = self.tracks[i]
            p = self.predicted_now(t)
            t.prev_pos, t.pos = t.pos, p
            t.misses += 1
            t.matched_now = False
            ix, iy, ok = self.grid.cell_index(p[0:1], p[1:2])
            t.free_now = bool(ok[0] and observed[ix[0], iy[0]] and occ[ix[0], iy[0]] < 0.5)
            if t.free_now:
                info.free.add(t.tid)
            box = project_box(p, t.size, K, self.bev.cam_height, self.img_hw)
            if box is not None:
                t.box = box
        keep = []
        for t in self.tracks:
            inside = self.bev.x_min - 5 <= float(t.pos[0]) <= self.bev.x_max + 5 and \
                self.bev.y_min - 5 <= float(t.pos[1]) <= self.bev.y_max + 5
            if t.misses <= self.cfg.max_misses and inside and float(t.pos[0]) > 0.5:
                keep.append(t)
        self.tracks = self._merge_duplicates(keep)
        for j in sorted(un_d, key=lambda j: -float(det.scores[j])):  # strongest box first
            if not (lifted.valid[j] and float(det.scores[j]) >= self.cfg.birth_score):
                continue
            full = len(self.tracks) >= self.cfg.max_tracks
            if full or self._covered(det.boxes[j], lifted.pos[j], int(det.labels[j])):
                continue
            s0 = float(det.scores[j])
            self.tracks.append(Track(self.next_id, int(det.labels[j]), lifted.pos[j].clone(), lifted.pos[j].clone(),
                                     lifted.size[j].clone(), det.boxes[j].clone(), s0, quality=s0))
            info.det_to_tid[j] = self.next_id
            self.next_id += 1
        for t in self.tracks:
            t.age += 1
        return info

    def _covered(self, box: torch.Tensor, pos: torch.Tensor, label: int) -> bool:
        """A box on an object that already has a track (a duplicate detection)."""
        c = self.cfg
        for t in self.tracks:
            if not compatible(label, t.label):
                continue
            if box_iou(box, t.box) >= c.birth_iou or float(torch.linalg.norm(pos - t.pos)) < c.birth_sep_m:
                return True
        return False

    def _merge_duplicates(self, tracks: list[Track]) -> list[Track]:
        """Two tracks on one object: keep the one seen more often (then the older one)."""
        c = self.cfg
        gone: set[int] = set()
        for a in range(len(tracks)):
            for b in range(a + 1, len(tracks)):
                ta, tb = tracks[a], tracks[b]
                if ta.tid in gone or tb.tid in gone or not compatible(ta.label, tb.label):
                    continue
                if float(torch.linalg.norm(ta.pos - tb.pos)) < c.merge_m and box_iou(ta.box, tb.box) >= c.merge_iou:
                    loser = tb if (ta.hits, -ta.tid) >= (tb.hits, -tb.tid) else ta
                    gone.add(loser.tid)
        return [t for t in tracks if t.tid not in gone]

    # ------------------------------------------------------------------ world model interface
    def features(self, n_classes: int) -> tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor]:
        """Fixed-size track tokens: (M,F) features, (M,) mask, ids, (M,2) positions."""
        M = self.cfg.max_tracks
        F = 14 + n_classes
        feats, mask, pos = torch.zeros(M, F), torch.zeros(M, dtype=torch.bool), torch.zeros(M, 2)
        b = self.bev
        H, W = self.img_hw
        tids = []
        for k, t in enumerate(self.tracks[:M]):
            v = t.pos - t.prev_pos
            rng = float(torch.linalg.norm(t.pos))
            u = 0.5 * float(t.box[0] + t.box[2])
            f = [float(t.pos[0]) / b.x_max, float(t.pos[1]) / max(abs(b.y_min), b.y_max), float(v[0]), float(v[1]),
                 float(t.size[0]) / 5, float(t.size[1]) / 3, t.score, t.misses / 5, min(t.age, 20) / 20,
                 float(t.matched_now), u / W, float(t.box[3]) / H, math.log1p(rng) / 4, t.exist_prev]
            feats[k, :14] = torch.tensor(f)
            feats[k, 14 + t.label] = 1.0
            mask[k] = True
            pos[k] = t.pos
            tids.append(t.tid)
        return feats, mask, tids, pos

    def set_predictions(self, tids: list[int], pred: torch.Tensor, exist: torch.Tensor) -> None:
        """pred (n,H,2) positions t+1..t+H in the current frame, exist (n,) for t+1."""
        by_id = {t.tid: t for t in self.tracks}
        for k, tid in enumerate(tids):
            t = by_id[tid]
            t.pred = pred[k].detach().clone()
            t.exist_next = float(exist[k])

    def set_constant_velocity(self, existence: float) -> None:
        h = torch.arange(1, self.H + 1, dtype=torch.float32).view(-1, 1)
        for t in self.tracks:
            t.pred = t.pos + h * (t.pos - t.prev_pos)
            t.exist_next = existence


# ----------------------------------------------------------------------------- fusion
def fuse(det: Detections, info: StepInfo, tm: TrackManager) -> Detections:
    """Detector boxes + track beliefs -> output boxes.

    * A box matched to an established track is boosted by the belief that the object exists:
      s' = 1 - (1 - s)(1 - boost * existence). Persistent objects outrank one-frame flickers.
    * An established track the detector missed this frame keeps a box (projected from its predicted
      position) while its existence stays high and depth does not show free space there. Its score
      is existence x track quality (running mean of the scores it was detected with), so a track
      born from weak boxes cannot outrank real detections.
    * Every detector box is kept: fusion never removes what the detector saw."""
    c = tm.cfg
    by_id = {t.tid: t for t in tm.tracks}
    scores = det.scores.clone()
    for j, tid in info.det_to_tid.items():
        t = by_id.get(tid)
        if t is not None and t.hits >= c.min_age:
            scores[j] = 1 - (1 - scores[j]) * (1 - c.boost * t.exist_prev)
    boxes, extra_s, extra_l = [], [], []
    for t in tm.tracks:
        if t.matched_now or t.free_now or t.hits < c.min_age:
            continue
        e = t.exist_prev * c.coast_decay ** (t.misses - 1)
        if e >= c.coast_min:
            boxes.append(t.box)
            extra_s.append(e * t.quality)
            extra_l.append(t.label)
    if not boxes:
        return Detections(det.boxes, scores, det.labels)
    return Detections(torch.cat([det.boxes, torch.stack(boxes)]), torch.cat([scores, torch.tensor(extra_s)]),
                      torch.cat([det.labels, torch.tensor(extra_l, dtype=torch.long)]))


# ----------------------------------------------------------------------------- BEV raster
def build_raster(occ: torch.Tensor, observed: torch.Tensor, counts: torch.Tensor, det: Detections, lifted: Lifted,
                 grid: BEVGrid, n_classes: int) -> torch.Tensor:
    """(4 + C, nx, ny): occupied / free / unknown, log point count, per-class detection score disks."""
    o = occ * observed.float()
    fr = (1 - occ) * observed.float()
    un = 1 - observed.float()
    det_r = torch.zeros(n_classes, grid.nx, grid.ny)
    if len(det):
        Xc, Yc = grid.centers()
        for j in range(len(det)):
            if not lifted.valid[j]:
                continue
            r = max(grid.cfg.res, 0.5 * float(lifted.size[j, 0]))
            m = (Xc - lifted.pos[j, 0]) ** 2 + (Yc - lifted.pos[j, 1]) ** 2 <= r * r
            c = int(det.labels[j])
            det_r[c] = torch.where(m, torch.maximum(det_r[c], det.scores[j]), det_r[c])
    return torch.cat([torch.stack([o, fr, un, torch.log1p(counts) / 4]), det_r])
