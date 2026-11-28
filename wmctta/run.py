"""Run one method over a stream and evaluate it window by window (labels used only here)."""
from __future__ import annotations

import json
import time
from collections import Counter

import numpy as np

from .agent import Agent
from .config import Config
from .core.genome import describe, genome_to_json
from .metrics import DepthEvaluator, DetectionEvaluator, Latency, OccupancyEvaluator
from .world_model import WorldModel


def _fmt(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def run_online(cfg: Config, source: WorldModel, stream, window: int = 100, log=print, experts=None) -> dict:
    det, dep = experts if experts is not None else (None, None)
    agent = Agent(cfg, source, det, dep)
    C = cfg.num_classes
    raw_w, fus_w, raw_all, fus_all = (DetectionEvaluator(C) for _ in range(4))
    e = cfg.experts
    occ = OccupancyEvaluator(agent.grid, cfg.forecast.horizon, (e.img_h, e.img_w),
                             (e.img_h // e.depth_stride, e.img_w // e.depth_stride))
    occ_total = {k: np.zeros_like(v) for k, v in occ.acc.items()}
    dep_all = DepthEvaluator()
    lat = Latency()
    windows, domains, tracks = [], Counter(), []
    t0, n = time.time(), 0

    def close_window():
        o = occ.compute()
        for k in occ_total:
            occ_total[k] += occ.acc[k]
        r, f = raw_w.compute(), fus_w.compute()
        H = cfg.forecast.horizon
        row = {"frames": n, "domain": domains.most_common(1)[0][0] if domains else "",
               "mAP_raw": _fmt(r["mAP"]), "mAP": _fmt(f["mAP"]), "AP50_raw": _fmt(r["AP50"]), "AP50": _fmt(f["AP50"]),
               "occ_iou_h1": _fmt(o["forecast"][0]), "occ_iou_static_h1": _fmt(o["static_model"][0]),
               f"occ_iou_h{H}": _fmt(o["forecast"][-1]), f"occ_iou_static_h{H}": _fmt(o["static_model"][-1]),
               "tracks": _fmt(float(np.mean(tracks))) if tracks else 0}
        lr = getattr(agent.learner, "last", {})
        if lr:
            row["learner"] = {k: (_fmt(v) if isinstance(v, float) else v) for k, v in lr.items()}
        if hasattr(agent.learner, "online"):
            row["genome"] = describe(agent.learner.online.core.genome, cfg.core.d)
        windows.append(row)
        log(json.dumps(row))
        for ev in (raw_w, fus_w):
            ev.reset()
        occ.reset()
        domains.clear()
        tracks.clear()

    for frame, tgt in stream:
        out = agent.step(frame)
        for ev in (raw_w, raw_all):
            ev.add(out.raw.as_dict(), tgt.boxes, tgt.labels)
        for ev in (fus_w, fus_all):
            ev.add(out.fused.as_dict(), tgt.boxes, tgt.labels)
        occ.add(frame.index, frame.seq, frame.ego_prev, frame.K, out.forecast, out.occupancy, out.observed, tgt.depth)
        dep_all.add(out.depth, tgt.depth, cfg.experts.max_depth)
        lat.add(out.timings_ms)
        domains[tgt.domain] += 1
        tracks.append(out.n_tracks)
        n += 1
        if n % window == 0:
            close_window()
    agent.drain()
    if n % window:
        close_window()
    agent.close()
    r, f = raw_all.compute(), fus_all.compute()
    learner = agent.learner
    summary = {
        "method": cfg.online.method, "frames": n, "wall_s": round(time.time() - t0, 1),
        "mAP_raw": _fmt(r["mAP"]), "mAP": _fmt(f["mAP"]), "AP50_raw": _fmt(r["AP50"]), "AP50": _fmt(f["AP50"]),
        "per_class_AP": f["per_class_AP"], "expert_depth_abs_rel": _fmt(dep_all.compute()["abs_rel"]),
        "occ_iou": {k: [float(i / u) if u > 0 else None for i, u in a] for k, a in occ_total.items()},
        "latency": lat.compute(), "learning_ms_mean": float(np.mean(agent.learn_ms)) if agent.learn_ms else 0.0,
        "learning_dropped": agent.n_dropped, "windows": windows, "budget": source.budget_report(),
        "events": getattr(learner, "events", []),
    }
    if getattr(learner, "evo", None) is not None:
        ev = learner.evo
        summary["evolution"] = {"accepted": ev.n_accept, "rejected": ev.n_reject, "rolled_back": ev.n_rollback,
                                "final_genome": describe(learner.online.core.genome, cfg.core.d),
                                "final_genome_json": genome_to_json(learner.online.core.genome)}
    if getattr(learner, "memory", None) is not None:
        summary["memory"] = {"items": len(learner.memory), "bytes": learner.memory.nbytes()}
    if getattr(learner, "guards", None) is not None:
        summary["guards"] = learner.guards.history
    return summary
