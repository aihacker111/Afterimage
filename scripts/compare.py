#!/usr/bin/env python
"""Markdown comparison of run_online results: `python scripts/compare.py runs/online/*.json`."""
from __future__ import annotations

import json
import sys


def _f(x, pct=True):
    if x is None:
        return "–"
    return f"{100 * x:.1f}" if pct else f"{x:.3f}"


def table(results: dict) -> str:
    any_res = next(iter(results.values()))
    H = len(any_res["occ_iou"]["forecast"])
    lines = [
        f"| Method | mAP (output) | AP50 (output) | mAP RF-DETR alone | Occ IoU t+1 | static t+1 | Occ IoU t+{H} | "
        f"static t+{H} | System ms | Learn ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in results.items():
        o = r["occ_iou"]
        lines.append(
            f"| {name} | {_f(r['mAP'])} | {_f(r['AP50'])} | {_f(r['mAP_raw'])} | {_f(o['forecast'][0])} | "
            f"{_f(o['static_model'][0])} | {_f(o['forecast'][-1])} | {_f(o['static_model'][-1])} | "
            f"{r['latency'].get('system', {}).get('mean_ms', 0):.1f} | {r['learning_ms_mean']:.1f} |")
    out = "\n".join(lines) + "\n"
    names = list(results)
    n_win = max(len(r["windows"]) for r in results.values())
    lines = ["", "Output mAP per window (domain = majority in window; `raw` = RF-DETR alone)", "",
             "| Window | Domain | " + " | ".join(names) + " |", "| --- | --- | " + " | ".join("---" for _ in names) + " |"]
    for i in range(n_win):
        dom = next((r["windows"][i]["domain"] for r in results.values() if i < len(r["windows"])), "")
        vals = [_f(r["windows"][i]["mAP"]) if i < len(r["windows"]) else "–" for r in results.values()]
        lines.append(f"| {i} | {dom} | " + " | ".join(vals) + " |")
    out += "\n".join(lines) + "\n"
    for name, r in results.items():
        if "evolution" in r:
            e = r["evolution"]
            out += (f"\n{name}: evolution accepted {e['accepted']}, rejected {e['rejected']}, "
                    f"rolled back {e['rolled_back']}; final core: {e['final_genome']}\n")
        if r.get("guards"):
            acts = [g["action"].split(" ")[0] for g in r["guards"]]
            out += f"{name}: guard checks {len(acts)}: " + ", ".join(f"{a} {acts.count(a)}" for a in sorted(set(acts))) + "\n"
    return out


if __name__ == "__main__":
    res = {}
    for p in sys.argv[1:]:
        with open(p) as f:
            r = json.load(f)
        res[p.rsplit("/", 1)[-1].removesuffix(".json")] = r
    print(table(res))
