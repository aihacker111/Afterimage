#!/usr/bin/env python
"""Sanity check of the SHIFT extrinsics convention before trusting ego motion.

    python scripts/check_shift_poses.py --ann data/shift/discrete/videos/train/front/ann_index \
        --img-root data/shift/discrete/videos/train/front/videos

A car at 10 Hz should show forward speeds of roughly 0-20 m/s with small lateral motion and
yaw rates of a few degrees per frame at most. Large lateral or negative forward motion while
driving means the convention is wrong: retry with --world-to-cam.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from wmctta.data.shift import ShiftSequences, pose_matrix  # noqa: E402
from wmctta.geometry import ego_motion_from_camera_poses  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--img-root", required=True)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--world-to-cam", action="store_true")
    ap.add_argument("--n-seq", type=int, default=5)
    args = ap.parse_args()
    s = ShiftSequences(args.img_root, args.ann, 64, 96, extrinsics_world_to_cam=args.world_to_cam)
    for seq in s.seqs[:args.n_seq]:
        frames = s.frames(seq)
        T = [pose_matrix(f["extrinsics"], args.world_to_cam) for f in frames if f.get("extrinsics")]
        m = np.array([ego_motion_from_camera_poses(torch.tensor(a), torch.tensor(b)).numpy()
                      for a, b in zip(T[:-1], T[1:])])
        if len(m) == 0:
            print(seq, "no extrinsics")
            continue
        fwd, lat, yaw = m[:, 0] * args.fps, m[:, 1] * args.fps, np.degrees(m[:, 2])
        print(f"{seq}: forward m/s median {np.median(fwd):6.2f} [p5 {np.percentile(fwd, 5):6.2f}, "
              f"p95 {np.percentile(fwd, 95):6.2f}] | lateral m/s median {np.median(np.abs(lat)):5.2f} | "
              f"|yaw| deg/frame p95 {np.percentile(np.abs(yaw), 95):5.2f}")
    print("expected: forward mostly >= 0 and < 20 m/s, lateral much smaller than forward, small yaw")


if __name__ == "__main__":
    main()
