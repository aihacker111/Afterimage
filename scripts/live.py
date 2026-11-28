#!/usr/bin/env python
"""Watch the system perceive and learn in real time, in a browser.

Synthetic world, simulated experts (CPU, nothing to download):
    python scripts/live.py --ckpt runs/src/world_model.pt
SHIFT with RF-DETR + Depth Anything 3 (on the GPU server):
    python scripts/live.py --ckpt runs/src_shift/world_model.pt --data shift \
        --shift-dir data/shift/discrete/videos/val/front --downloads data/downloads.json --set 'device="cuda"'

Then open http://localhost:8000 . From another computer, tunnel the port first:
    ssh -L 8000:localhost:8000 <user>@<server>      and open http://localhost:8000 locally.
--record runs/live/replay.jsonl also writes every snapshot; put that file next to
wmctta/viz/viewer.html (as replay.jsonl) and any static web host plays it back.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_online import make_stream  # noqa: E402

from wmctta.agent import Agent  # noqa: E402
from wmctta.data.shift import SHIFT_SETTINGS  # noqa: E402
from wmctta.experts import build_experts  # noqa: E402
from wmctta.viz.server import Control, LiveServer  # noqa: E402
from wmctta.viz.telemetry import Telemetry  # noqa: E402
from wmctta.world_model import load_world_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--method", default="ours", choices=["raw", "cv", "frozen", "fixed", "ours"])
    ap.add_argument("--data", choices=["synthetic", "shift"], default="synthetic")
    ap.add_argument("--schedule", nargs="*", default=["clear:150", "dusk:250", "night:300", "fog:300", "rain:300"])
    ap.add_argument("--transition", type=int, default=50)
    ap.add_argument("--stream-seed", type=int, default=100)
    ap.add_argument("--odo-noise", type=float, default=0.0)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 exposes the page on the network (no auth!)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--fps", type=float, default=10.0, help="start speed; 0 = as fast as possible")
    ap.add_argument("--start-paused", action="store_true")
    ap.add_argument("--loop", action="store_true", help="start the stream again when it ends")
    ap.add_argument("--record", default=None, help="write every snapshot to this .jsonl file")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--img-width", type=int, default=384, help="width of the camera image sent to the browser")
    ap.add_argument("--jpeg-quality", type=int, default=70)
    ap.add_argument("--bev-step", type=int, default=1, help="send every n-th BEV cell (smaller recordings)")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--shift-dir")
    ap.add_argument("--downloads")
    ap.add_argument("--img-root")
    ap.add_argument("--ann")
    ap.add_argument("--depth-root")
    ap.add_argument("--sequences", nargs="*", default=None)
    ap.add_argument("--per-domain", type=int, default=3)
    args = ap.parse_args()

    source, cfg = load_world_model(args.ckpt)
    extra = json.load(open(args.downloads)).get("set", []) if args.downloads else []
    base = SHIFT_SETTINGS if args.data == "shift" else []
    cfg = cfg.override(base + extra + args.set + [f'online.method="{args.method}"'])
    det, dep = build_experts(cfg.experts, cfg.device, cfg.seed)
    agent = Agent(cfg, source, det, dep)
    tel = Telemetry(agent, img_width=args.img_width, jpeg_quality=args.jpeg_quality, bev_step=args.bev_step)
    control = Control(args.fps)
    control.paused = args.start_paused
    server = LiveServer(args.host, args.port, control)
    server.info = {"method": args.method, "data": args.data}
    server.start()
    shown = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    print(f"viewer: http://{shown}:{args.port}", flush=True)
    rec = None
    if args.record:
        os.makedirs(os.path.dirname(os.path.abspath(args.record)), exist_ok=True)
        rec = open(args.record, "w")
    n = 0
    try:
        while True:
            for frame, tgt in make_stream(args, cfg):
                control.wait()
                t0 = time.perf_counter()
                out = agent.step(frame)
                snap = tel.snapshot(frame, out, tgt)
                server.publish(snap)
                if rec is not None:
                    rec.write(json.dumps(snap, separators=(",", ":")) + "\n")
                n += 1
                if n % 100 == 0:
                    m = snap.get("map") or {}
                    print(json.dumps({"frames": n, "domain": snap["domain"], "mAP_raw": m.get("raw"),
                                      "mAP_out": m.get("fused"), "recovered": snap["recovered_total"]}), flush=True)
                if args.max_frames and n >= args.max_frames:
                    raise StopIteration
                if control.fps > 0:
                    time.sleep(max(0.0, 1.0 / control.fps - (time.perf_counter() - t0)))
            if not args.loop:
                break
    except (StopIteration, KeyboardInterrupt):
        pass
    finally:
        if rec is not None:
            rec.close()
    print("stream finished; the page stays available (Ctrl+C to quit)", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.close()


if __name__ == "__main__":
    main()
