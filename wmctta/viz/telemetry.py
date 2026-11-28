"""Turn the agent's state after each frame into a compact JSON snapshot for the viewer.

Everything here is read-only: the viewer observes the system, it never feeds anything back.
Ground-truth boxes are included only to show which objects the system recovered; they are taken
from EvalTargets, which the agent and learners never see.
"""
from __future__ import annotations

import base64
import io
import math
from collections import deque

import numpy as np
import torch
from PIL import Image

from ..core.genome import active_fraction
from ..losses import box_iou
from ..metrics import DetectionEvaluator


def _jpeg(img: torch.Tensor, width: int, quality: int) -> str:
    arr = (img.permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
    im = Image.fromarray(arr)
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _boxes(det, min_score: float, n_raw: int | None = None) -> list:
    out = []
    for i, (b, s, lab) in enumerate(zip(det.boxes.tolist(), det.scores.tolist(), det.labels.tolist())):
        if s < min_score:
            continue
        row = [round(v, 1) for v in b] + [round(s, 3), int(lab)]
        if n_raw is not None:
            row.append(int(i >= n_raw))  # 1 = box kept by the world model while the detector missed it
        out.append(row)
    return out


def _bev(occ: torch.Tensor, obs: torch.Tensor, fc1: torch.Tensor, step: int) -> dict:
    """One byte per cell: bits 0-1 state (0 unknown, 1 free, 2 occupied), bits 2-5 forecast t+1 (0-15)."""
    o = occ[::step, ::step].cpu().numpy() > 0.5
    v = obs[::step, ::step].cpu().numpy()
    p = fc1[::step, ::step].cpu().numpy()
    state = np.where(v, np.where(o, 2, 1), 0).astype(np.uint8)
    q = np.clip(np.round(p * 15), 0, 15).astype(np.uint8)
    cells = state | (q << 2)
    return {"nx": int(cells.shape[0]), "ny": int(cells.shape[1]), "cells": base64.b64encode(cells.tobytes()).decode()}


class Telemetry:
    def __init__(self, agent, img_width: int = 384, jpeg_quality: int = 70, bev_step: int = 1,
                 min_score: float = 0.3, map_window: int = 100):
        self.agent = agent
        self.cfg = agent.cfg
        self.img_width, self.quality, self.bev_step = img_width, jpeg_quality, bev_step
        self.min_score = min_score
        self.window = map_window
        C = self.cfg.num_classes
        self.ev_raw, self.ev_fused = DetectionEvaluator(C), DetectionEvaluator(C)
        self.map_hist: deque = deque(maxlen=200)
        self.n_events = 0
        self.n = 0
        self.recovered_total = 0

    def _recovered(self, out, tgt) -> int:
        """Ground-truth objects found only by a kept (coasting) box, not by any confident raw box."""
        n_raw = len(out.raw)
        if len(out.fused) <= n_raw or tgt.labels.numel() == 0:
            return 0
        coast = out.fused.boxes[n_raw:][out.fused.scores[n_raw:] >= self.min_score]
        if coast.numel() == 0:
            return 0
        hit_c = (box_iou(tgt.boxes, coast)[0] > 0.5).any(1)
        raw_ok = out.raw.boxes[out.raw.scores >= self.min_score]
        hit_r = (box_iou(tgt.boxes, raw_ok)[0] > 0.5).any(1) if raw_ok.numel() else torch.zeros_like(hit_c)
        return int((hit_c & ~hit_r).sum())

    @torch.no_grad()
    def snapshot(self, frame, out, tgt) -> dict:
        a, cfg = self.agent, self.cfg
        self.n += 1
        self.ev_raw.add(out.raw.as_dict(), tgt.boxes, tgt.labels)
        self.ev_fused.add(out.fused.as_dict(), tgt.boxes, tgt.labels)
        if self.n % self.window == 0:
            r, f = self.ev_raw.compute(), self.ev_fused.compute()
            self.map_hist.append({"frame": self.n, "domain": tgt.domain, "raw": r["mAP"], "fused": f["mAP"]})
            self.ev_raw.reset()
            self.ev_fused.reset()
        rec = self._recovered(out, tgt)
        self.recovered_total += rec
        tracks = []
        for t in a.tracker.tracks:
            pred = t.pred.tolist() if t.pred is not None else []
            tracks.append([t.tid, round(float(t.pos[0]), 2), round(float(t.pos[1]), 2), round(t.exist_next, 3),
                           int(not t.matched_now), int(t.label), [[round(x, 2), round(y, 2)] for x, y in pred],
                           round(float(t.size[0]), 2), int(t.hits), round(float(t.quality), 3)])
        snap = {
            "t": self.n, "frame": frame.index, "seq": frame.seq, "domain": tgt.domain,
            "img": _jpeg(frame.image, self.img_width, self.quality),
            "W": cfg.experts.img_w, "H": cfg.experts.img_h,
            "raw": _boxes(out.raw, self.min_score),
            "fused": _boxes(out.fused, self.min_score, len(out.raw)),
            "gt": [[round(v, 1) for v in b] + [int(lab)] for b, lab in zip(tgt.boxes.tolist(), tgt.labels.tolist())],
            "bev": _bev(out.occupancy, out.observed, out.forecast[0], self.bev_step),
            "bev_extent": [cfg.bev.x_min, cfg.bev.x_max, cfg.bev.y_min, cfg.bev.y_max],
            "min_hits": cfg.track.min_age,
            "hfov": round(2 * math.atan(cfg.experts.img_w / (2 * float(frame.K[0]))), 4),
            "tracks": tracks, "recovered": rec, "recovered_total": self.recovered_total,
            "map": list(self.map_hist)[-1] if self.map_hist else None,
            "timing": {k: round(v, 1) for k, v in out.timings_ms.items()},
            "method": a.method,
            "brain": None, "learn": None, "guard": None, "events": [],
        }
        L = a.learner
        wm = getattr(L, "online", None) or (a.hot if a.uses_world_model else None)
        if wm is not None:
            d = cfg.core.d
            snap["brain"] = {
                "genome": [{"op": s.op, "src": s.src, "mask": round(active_fraction(s.mask, d), 3)}
                           for s in wm.core.genome],
                "trials": [], "accepted": 0, "rejected": 0, "rolled_back": 0,
                "budget": wm.budget_report()["total"],
            }
        if hasattr(L, "online"):
            if getattr(L, "evo", None) is not None:
                ev = L.evo
                b = snap["brain"]
                b.update(accepted=ev.n_accept, rejected=ev.n_reject, rolled_back=ev.n_rollback,
                         monitoring=ev.monitoring, window=cfg.evo.window)
                for tr in ev.trials:
                    g = tr.genome[tr.slot]
                    diffs = tr.diffs[int(len(tr.diffs) * cfg.evo.burn_in):]
                    b["trials"].append({
                        "slot": tr.slot, "kind": tr.kind, "op": g.op, "src": g.src,
                        "mask": round(active_fraction(g.mask, d), 3), "frames": len(tr.diffs),
                        "window": cfg.evo.monitor_window if tr.is_rollback else cfg.evo.window,
                        "gain": round(float(np.mean(diffs)) / max(1e-9, float(np.mean(tr.main_losses))), 4)
                        if diffs else 0.0,
                        "rollback": tr.is_rollback})
            last = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in L.last.items()}
            last["paused"] = L.step_idx < getattr(L, "paused_until", -1)
            snap["learn"] = last
            g = L.guards.history[-1] if getattr(L, "guards", None) is not None and L.guards.history else None
            snap["guard"] = None if g is None else {"step": g["step"], "action": g["action"],
                                                    "ratio": round(g["ratio"], 3)}
            new = L.events[self.n_events:]
            self.n_events = len(L.events)
            snap["events"] = [{k: e.get(k) for k in ("type", "step", "decision", "mutation", "slot", "rel_gain",
                                                     "action", "ratio", "main_genome")} for e in new]
        return snap
