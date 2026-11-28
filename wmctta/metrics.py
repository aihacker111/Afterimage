"""Evaluation (uses labels; never connected to the learning path).

* DetectionEvaluator: COCO-style mAP@[.5:.95] and AP50 (101-point interpolation, greedy
  matching in score order, classes without ground truth excluded).
* OccupancyEvaluator: forecast IoU of occupied cells at each horizon, against the map built from
  ground-truth depth at t+h and warped into frame t; plus two "static world" baselines.
* DepthEvaluator: AbsRel of the frozen depth expert (identical for every method; context only).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from .geometry import BEVGrid, occupancy_from_depth, scale_intrinsics, se2_compose, warp_occupancy
from .losses import box_iou

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def average_precision(tp: np.ndarray, scores: np.ndarray, n_gt: int) -> float:
    """101-point interpolated AP from per-detection true-positive flags."""
    if n_gt == 0:
        return float("nan")
    if tp.size == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    tp = tp[order].astype(np.float64)
    fp = 1.0 - tp
    tpc, fpc = np.cumsum(tp), np.cumsum(fp)
    recall = tpc / n_gt
    precision = tpc / np.maximum(tpc + fpc, np.finfo(np.float64).eps)
    for i in range(len(precision) - 2, -1, -1):  # monotone envelope
        precision[i] = max(precision[i], precision[i + 1])
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, rs, side="left")
    q = np.zeros_like(rs)
    valid = idx < len(precision)
    q[valid] = precision[idx[valid]]
    return float(q.mean())


class DetectionEvaluator:
    def __init__(self, num_classes: int, max_dets: int = 100):
        self.C = num_classes
        self.max_dets = max_dets
        self.reset()

    def reset(self) -> None:
        # per class: list of (scores, tp matrix [n_det, n_thr]); and GT counts
        self.scores = defaultdict(list)
        self.tps = defaultdict(list)
        self.n_gt = np.zeros(self.C, dtype=np.int64)
        self.n_images = 0

    @torch.no_grad()
    def add(self, pred: dict, gt_boxes: torch.Tensor, gt_labels: torch.Tensor) -> None:
        """pred: boxes (n,4) xyxy px, scores (n,), labels (n,). gt: boxes (m,4) xyxy px, labels (m,)."""
        self.n_images += 1
        pb, ps, pl = pred["boxes"].cpu(), pred["scores"].cpu(), pred["labels"].cpu()
        if ps.numel() > self.max_dets:
            keep = ps.topk(self.max_dets).indices
            pb, ps, pl = pb[keep], ps[keep], pl[keep]
        gb, gl = gt_boxes.cpu(), gt_labels.cpu()
        for c in range(self.C):
            dm, gm = pl == c, gl == c
            n_g = int(gm.sum())
            self.n_gt[c] += n_g
            if dm.sum() == 0:
                continue
            s = ps[dm].numpy()
            order = np.argsort(-s, kind="mergesort")
            s = s[order]
            tp = np.zeros((len(s), len(IOU_THRESHOLDS)), dtype=bool)
            if n_g:
                iou = box_iou(pb[dm][order], gb[gm])[0].numpy()  # (n_det, n_gt)
                for ti, thr in enumerate(IOU_THRESHOLDS):
                    taken = np.zeros(n_g, dtype=bool)
                    for di in range(len(s)):
                        cand = np.where(~taken, iou[di], -1.0)
                        j = int(cand.argmax())
                        if cand[j] >= thr:
                            taken[j] = True
                            tp[di, ti] = True
            self.scores[c].append(s)
            self.tps[c].append(tp)

    def compute(self) -> dict:
        ap = np.full((self.C, len(IOU_THRESHOLDS)), np.nan)
        for c in range(self.C):
            if self.n_gt[c] == 0:
                continue
            if self.scores[c]:
                s = np.concatenate(self.scores[c])
                tp = np.concatenate(self.tps[c])
            else:
                s, tp = np.zeros(0), np.zeros((0, len(IOU_THRESHOLDS)), dtype=bool)
            for ti in range(len(IOU_THRESHOLDS)):
                ap[c, ti] = average_precision(tp[:, ti], s, int(self.n_gt[c]))
        has = ~np.isnan(ap[:, 0])
        return {
            "mAP": float(np.nanmean(ap[has])) if has.any() else float("nan"),
            "AP50": float(np.nanmean(ap[has, 0])) if has.any() else float("nan"),
            "per_class_AP": [float(ap[c].mean()) if has[c] else None for c in range(self.C)],
            "images": self.n_images,
            "gt": int(self.n_gt.sum()),
        }


class OccupancyEvaluator:
    """Forecast quality against future ground-truth geometry.

    For each frame t the agent's forecast (H maps in frame t) is stored. When frame t+h arrives
    with GT depth, its occupancy is built, warped into frame t and compared on cells observed in
    both. IoU is accumulated over the whole window (sum of intersections / sum of unions)."""

    def __init__(self, grid: BEVGrid, horizon: int, img_hw: tuple[int, int], depth_hw: tuple[int, int]):
        self.grid, self.H = grid, horizon
        self.img_hw, self.depth_hw = img_hw, depth_hw
        self.pending: dict[int, dict] = {}
        self.egos: dict[int, torch.Tensor] = {}
        self.seq = None
        self.reset()

    def reset(self) -> None:
        self.acc = {k: np.zeros((self.H, 2)) for k in ("forecast", "static_model", "static_gt")}

    def _gt_occ(self, depth: torch.Tensor, K: torch.Tensor):
        d = F.interpolate(depth[None], self.depth_hw, mode="nearest")
        Kd = scale_intrinsics(K[None], self.depth_hw[1] / self.img_hw[1], self.depth_hw[0] / self.img_hw[0])
        return occupancy_from_depth(d, Kd, self.grid)

    @torch.no_grad()
    def add(self, t: int, seq: str, ego_prev: torch.Tensor, K: torch.Tensor, forecast_prob: torch.Tensor,
            model_occ: torch.Tensor, model_obs: torch.Tensor, gt_depth: torch.Tensor | None) -> None:
        if seq != self.seq:
            self.pending.clear()
            self.egos.clear()
            self.seq = seq
        self.egos[t] = ego_prev.cpu().float()
        if gt_depth is None:
            return
        occ_gt, obs_gt = self._gt_occ(gt_depth.cpu(), K.cpu())
        # score older forecasts whose horizon lands on t
        for h in range(1, self.H + 1):
            src = self.pending.get(t - h)
            if src is None:
                continue
            pose = torch.zeros(3)
            ok = True
            for k in range(t - h + 1, t + 1):  # compose motions t-h -> t
                if k not in self.egos:
                    ok = False
                    break
                pose = se2_compose(pose, self.egos[k])
            if not ok:
                continue
            tgt, m = warp_occupancy(occ_gt, obs_gt, pose[None], self.grid)
            m = m[0] & src["gt_obs"]
            tgt = tgt[0] > 0.5
            preds = {"forecast": src["fc"][h - 1] > 0.5,
                     "static_model": src["model_occ"] > 0.5,
                     "static_gt": src["gt_occ"] > 0.5}
            for k, p in preds.items():
                inter = (p & tgt & m).sum().item()
                union = ((p | tgt) & m).sum().item()
                self.acc[k][h - 1] += (inter, union)
        self.pending[t] = {"fc": forecast_prob.cpu(), "model_occ": model_occ.cpu(), "gt_occ": occ_gt[0],
                           "gt_obs": obs_gt[0]}
        for old in [k for k in self.pending if k < t - self.H]:
            del self.pending[old]
        for old in [k for k in self.egos if k < t - self.H]:
            del self.egos[old]

    def compute(self) -> dict:
        out = {}
        for k, a in self.acc.items():
            out[k] = [float(i / u) if u > 0 else float("nan") for i, u in a]
        return out


class DepthEvaluator:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.sum, self.n = 0.0, 0

    @torch.no_grad()
    def add(self, pred: torch.Tensor, gt: torch.Tensor | None, max_depth: float) -> None:
        if gt is None:
            return
        g = F.interpolate(gt[None].cpu(), pred.shape[-2:], mode="nearest")[0]
        p = pred.cpu()
        m = (g > 0) & (g < max_depth)
        if m.any():
            self.sum += float(((p[m] - g[m]).abs() / g[m]).mean())
            self.n += 1

    def compute(self) -> dict:
        return {"abs_rel": self.sum / self.n if self.n else float("nan")}


class Latency:
    def __init__(self):
        self.t = defaultdict(list)

    def add(self, timings: dict) -> None:
        for k, v in timings.items():
            self.t[k].append(v)

    def compute(self) -> dict:
        return {k: {"mean_ms": float(np.mean(v)), "p95_ms": float(np.percentile(v, 95))} for k, v in self.t.items()}
