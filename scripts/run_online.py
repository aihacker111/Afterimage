#!/usr/bin/env python
"""Run every method on the same stream and compare them.

    python scripts/run_online.py --ckpt runs/src/world_model.pt --methods raw cv frozen fixed ours \
        --schedule clear:150 dusk:250 night:300 fog:300 rain:300 --out runs/online
SHIFT (after scripts/download.py): discrete val sequences, ordered day -> dusk -> night and
clear -> cloudy -> overcast -> rainy -> foggy, --per-domain of each, as one continual stream:
    python scripts/run_online.py --ckpt runs/src_shift/world_model.pt --data shift \
        --shift-dir data/shift/discrete/videos/val/front --downloads data/downloads.json \
        --out runs/shift --set 'device="cuda"'
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from compare import table  # noqa: E402

from wmctta.data.shift import SHIFT_SETTINGS  # noqa: E402
from wmctta.experts import build_experts  # noqa: E402
from wmctta.run import run_online  # noqa: E402
from wmctta.world_model import load_world_model  # noqa: E402


def make_stream(args, cfg):
    e = cfg.experts
    if args.data == "synthetic":
        from wmctta.data.synthetic import SyntheticStream

        sched = [(s.split(":")[0], int(s.split(":")[1])) for s in args.schedule]
        return SyntheticStream(e.img_h, e.img_w, sched, transition=args.transition, seed=args.stream_seed,
                               odo_noise=args.odo_noise)
    from wmctta.data.shift import ShiftSequences, resolve_shift_dir

    view = "front"
    if args.shift_dir:
        r = resolve_shift_dir(args.shift_dir)
        args.img_root, args.ann, view = r["img_root"], r["ann"], r["view"]
        args.depth_root = args.depth_root or r["depth_root"]
    seqs = args.sequences
    if seqs is None:  # continual stream from discrete domains: day -> dusk -> night, clear -> ... -> foggy
        base = ShiftSequences(args.img_root, args.ann, e.img_h, e.img_w, view=view)
        seqs = base.ordered_by_domain(args.per_domain, seed=args.stream_seed)
        print(json.dumps({"stream": [base.domain_of(s) for s in seqs]}), flush=True)
    return ShiftSequences(args.img_root, args.ann, e.img_h, e.img_w, view=view, depth_root=args.depth_root,
                          sequences=seqs, max_frames=args.max_frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--methods", nargs="+", default=["raw", "cv", "frozen", "fixed", "ours"])
    ap.add_argument("--data", choices=["synthetic", "shift"], default="synthetic")
    ap.add_argument("--schedule", nargs="*", default=["clear:150", "dusk:250", "night:300", "fog:300", "rain:300"])
    ap.add_argument("--transition", type=int, default=50)
    ap.add_argument("--stream-seed", type=int, default=100)
    ap.add_argument("--odo-noise", type=float, default=0.0)
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--shift-dir", help="one downloaded <split>/<view> folder of SHIFT")
    ap.add_argument("--downloads", help="downloads.json from scripts/download.py (weight paths)")
    ap.add_argument("--img-root")
    ap.add_argument("--ann")
    ap.add_argument("--depth-root", help="SHIFT depth, used only to evaluate occupancy forecasts")
    ap.add_argument("--sequences", nargs="*", default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--per-domain", type=int, default=3, help="SHIFT: sequences per weather/time-of-day domain")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    source, cfg0 = load_world_model(args.ckpt)
    extra = json.load(open(args.downloads)).get("set", []) if args.downloads else []
    base = SHIFT_SETTINGS if args.data == "shift" else []
    cfg0 = cfg0.override(base + extra + args.set)
    experts = build_experts(cfg0.experts, cfg0.device, cfg0.seed)  # loaded once, shared by all methods
    results = {}
    for m in args.methods:
        cfg = cfg0.override([f'online.method="{m}"'])
        print(f"=== {m} ===", flush=True)
        with open(os.path.join(args.out, f"{m}.windows.jsonl"), "w") as f:
            def log(msg, f=f):
                print(msg, flush=True)
                f.write(msg + "\n")
                f.flush()

            summary = run_online(cfg, source, make_stream(args, cfg), window=args.window, log=log, experts=experts)
        with open(os.path.join(args.out, f"{m}.json"), "w") as f:
            json.dump(summary, f, indent=2, default=str)
        results[m] = summary
    md = table(results)
    with open(os.path.join(args.out, "comparison.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
