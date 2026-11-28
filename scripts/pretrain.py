#!/usr/bin/env python
"""Pre-train the world model on the source domain (clear daytime), self-supervised by the frozen
experts. No labels are read.

Synthetic, simulated experts (no downloads):
    python scripts/pretrain.py --preset cpu_demo --data synthetic --out runs/src
SHIFT with RF-DETR + Depth Anything 3 (GPU), after `python scripts/download.py all --root data`:
    python scripts/pretrain.py --preset paper --data shift \
        --shift-dir data/shift/discrete/videos/train/front --downloads data/downloads.json \
        --out runs/src_shift --set 'device="cuda"'
  Only sequences that start clear/daytime are used (--select), as the source domain.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wmctta.config import preset  # noqa: E402
from wmctta.data.shift import SHIFT_SETTINGS  # noqa: E402
from wmctta.pretrain import pretrain  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="cpu_demo")
    ap.add_argument("--data", choices=["synthetic", "shift"], default="synthetic")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="config overrides section.key=value")
    ap.add_argument("--seq-len", type=int, default=300, help="synthetic: frames per source sequence")
    ap.add_argument("--shift-dir", help="one downloaded <split>/<view> folder of SHIFT")
    ap.add_argument("--img-root")
    ap.add_argument("--ann")
    ap.add_argument("--sequences", nargs="*", default=None)
    ap.add_argument("--select", default="clear/daytime", help="weather/timeofday of the source sequences")
    ap.add_argument("--downloads", help="downloads.json from scripts/download.py (weight paths)")
    ap.add_argument("--no-progress", action="store_true", help="no progress bar (log lines only)")
    args = ap.parse_args()

    extra = json.load(open(args.downloads)).get("set", []) if args.downloads else []
    base = SHIFT_SETTINGS if args.data == "shift" else []
    cfg = preset(args.preset).override(base + extra + args.set)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        f.write(cfg.to_json())
    log_f = open(os.path.join(args.out, "pretrain_log.jsonl"), "a")

    def log(msg: str, echo=None):
        (echo or (lambda m: print(m, flush=True)))(msg)
        log_f.write(msg + "\n")
        log_f.flush()

    log.accepts_echo = True

    e = cfg.experts
    if args.data == "synthetic":
        from wmctta.data.synthetic import SyntheticStream

        def make_stream(k):
            return SyntheticStream(e.img_h, e.img_w, [("clear", args.seq_len)], seed=10_000 + k)
    else:
        from wmctta.data.shift import ShiftSequences, resolve_shift_dir

        view = "front"
        if args.shift_dir:
            r = resolve_shift_dir(args.shift_dir)
            args.img_root, args.ann, view = r["img_root"], r["ann"], r["view"]
        allseq = ShiftSequences(args.img_root, args.ann, e.img_h, e.img_w, view=view)
        names = args.sequences
        if names is None:
            w, _, tod = args.select.partition("/")
            names = allseq.sequences_where(w or None, tod or None)
        if not names:
            raise SystemExit(f"no SHIFT sequence matches --select {args.select}")
        log(json.dumps({"source_sequences": len(names)}))

        def make_stream(k):
            return ShiftSequences(args.img_root, args.ann, e.img_h, e.img_w, view=view,
                                  sequences=[names[k % len(names)]])
    pretrain(cfg, make_stream, args.out, log=log, progress=not args.no_progress)
    log(json.dumps({"saved": os.path.join(args.out, "world_model.pt")}))


if __name__ == "__main__":
    main()
