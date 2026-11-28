"""SHIFT dataset (Sun et al., CVPR 2022) loader for one camera view.

Expected layout (after `shift-dev` download + unzip, or reading the zips directly):

    <img_root>/<seq>/<frame>_img_front.jpg          (or <img_root> = .../img.zip)
    <depth_root>/<seq>/<frame>_depth_front.png      (optional, or depth.zip)
    <ann_file> = .../det_2d.json                    (Scalabel format; boxes used for evaluation only)

Depth decoding follows shift-dev (`_load_depth`): with the PNG read as RGB,
    depth_m = (B * 256**2 + G * 256 + R) / 256**3 * 1000.

Ego motion is derived from per-frame `extrinsics` (location + Euler XYZ rotation, read as a
camera-to-world pose). That convention is the Scalabel one as far as we know; run
`scripts/check_shift_poses.py` once on your copy: it prints speeds and yaw rates, which must
look like a car at 10 Hz. Set `extrinsics_world_to_cam=True` if the check says the inverse.
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial.transform import Rotation

from ..config import CLASSES
from ..frame import EvalTargets, Frame
from ..geometry import ego_motion_from_camera_poses, scale_intrinsics

SHIFT_FULL_W, SHIFT_FULL_H = 1280, 800
DEFAULT_K = (640.0, 640.0, 640.0, 400.0)  # 90 degree HFOV front camera


class _Reader:
    def __init__(self, root: str):
        self.root = root
        self.zip = zipfile.ZipFile(root) if root.endswith(".zip") else None

    def read(self, rel: str) -> bytes:
        if self.zip is not None:
            return self.zip.read(rel)
        with open(os.path.join(self.root, rel), "rb") as f:
            return f.read()


def decode_shift_depth(png_bytes: bytes) -> np.ndarray:
    rgb = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB")).astype(np.float64)
    return (rgb[..., 2] * 65536.0 + rgb[..., 1] * 256.0 + rgb[..., 0]) / 16777216.0 * 1000.0


def pose_matrix(extr: dict, world_to_cam: bool = False) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", extr["rotation"]).as_matrix()
    T[:3, 3] = extr["location"]
    return np.linalg.inv(T) if world_to_cam else T


def resolve_shift_dir(view_dir: str) -> dict:
    """Paths inside one downloaded `<...>/<split>/<view>` folder of SHIFT.

    Images: an extracted `img/` folder (videos, after scripts/download.py) or `img.zip` (1 fps);
    labels: `det_2d.json`; depth (optional, evaluation only): `depth.zip` or `depth/`."""
    def pick(*names):
        for n in names:
            p = os.path.join(view_dir, n)
            if os.path.exists(p):
                return p
        return None

    img = pick("img", "img.zip")
    ann = pick("det_2d.json")
    if img is None or ann is None:
        raise FileNotFoundError(f"{view_dir}: need img/ (or img.zip) and det_2d.json; "
                                f"videos come as img.tar and must be decompressed (scripts/download.py does it)")
    return {"img_root": img, "ann": ann, "depth_root": pick("depth", "depth.zip"),
            "view": os.path.basename(os.path.normpath(view_dir))}


class ShiftSequences:
    """Iterates sequences of SHIFT as (Frame, EvalTargets), resized to the network input size."""

    def __init__(self, img_root: str, ann_file: str, img_h: int, img_w: int, view: str = "front",
                 depth_root: str | None = None, sequences: list[str] | None = None,
                 extrinsics_world_to_cam: bool = False, max_frames: int | None = None):
        self.img = _Reader(img_root)
        self.depth = _Reader(depth_root) if depth_root else None
        self.view, self.H, self.W = view, img_h, img_w
        self.w2c = extrinsics_world_to_cam
        with open(ann_file) as f:
            ann = json.load(f)
        frames = ann["frames"] if isinstance(ann, dict) else ann
        by_seq = defaultdict(list)
        for fr in frames:
            by_seq[fr["videoName"]].append(fr)
        for v in by_seq.values():
            v.sort(key=lambda fr: fr.get("frameIndex", int(fr["name"].split("_")[0])))
        self.seqs = sequences or sorted(by_seq)
        self.by_seq = by_seq
        self.cat = {c: i for i, c in enumerate(CLASSES)}
        self.max_frames = max_frames

    def sequences_where(self, weather: str | None = None, timeofday: str | None = None) -> list[str]:
        """Sequences whose first frame has these coarse attributes (e.g. clear / daytime)."""
        out = []
        for seq in self.seqs:
            a = self.by_seq[seq][0].get("attributes") or {}
            if (weather is None or a.get("weather_coarse") == weather) and \
                    (timeofday is None or a.get("timeofday_coarse") == timeofday):
                out.append(seq)
        return out

    def __len__(self):
        n = sum(len(self.by_seq[s]) for s in self.seqs)
        return min(n, self.max_frames) if self.max_frames else n

    def _intrinsics(self, fr: dict) -> torch.Tensor:
        intr = fr.get("intrinsics")
        if intr:
            fx, fy = intr["focal"]
            cx, cy = intr["center"]
            K = torch.tensor([fx, fy, cx, cy], dtype=torch.float32)
        else:
            K = torch.tensor(DEFAULT_K)
        return scale_intrinsics(K, self.W / SHIFT_FULL_W, self.H / SHIFT_FULL_H)

    def load(self, seq: str, i: int, prev_T: np.ndarray | None):
        """Frame i of a sequence -> (image, ego, K, boxes xyxy px, labels, depth|None, domain, num, T)."""
        fr = self.by_seq[seq][i]
        sx, sy = self.W / SHIFT_FULL_W, self.H / SHIFT_FULL_H
        num = fr["name"].split("_")[0]
        img = Image.open(io.BytesIO(self.img.read(f"{seq}/{num}_img_{self.view}.jpg"))).convert("RGB")
        img = img.resize((self.W, self.H), Image.BILINEAR)
        image = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
        T = pose_matrix(fr["extrinsics"], self.w2c) if fr.get("extrinsics") else None
        if prev_T is not None and T is not None:
            ego = ego_motion_from_camera_poses(torch.tensor(prev_T), torch.tensor(T)).float()
        else:
            ego = torch.zeros(3)
        boxes, labels = [], []
        for lab in fr.get("labels") or []:
            if lab.get("category") in self.cat and lab.get("box2d"):
                b = lab["box2d"]
                boxes.append([b["x1"] * sx, b["y1"] * sy, b["x2"] * sx, b["y2"] * sy])
                labels.append(self.cat[lab["category"]])
        depth = None
        if self.depth is not None:
            d = decode_shift_depth(self.depth.read(f"{seq}/{num}_depth_{self.view}.png"))
            depth = F.interpolate(torch.from_numpy(d).float()[None, None], (self.H, self.W), mode="nearest")[0]
        attrs = fr.get("attributes") or {}
        domain = f"{attrs.get('weather_coarse', '?')}/{attrs.get('timeofday_coarse', '?')}"
        return (image, ego, self._intrinsics(fr), torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                torch.tensor(labels, dtype=torch.long), depth, domain, int(num), T)

    def __iter__(self):
        count = 0
        for seq in self.seqs:
            prev_T = None
            for i in range(len(self.by_seq[seq])):
                if self.max_frames and count >= self.max_frames:
                    return
                image, ego, K, boxes, labels, depth, domain, num, prev_T = self.load(seq, i, prev_T)
                yield Frame(image, ego, K, num, seq, domain), EvalTargets(boxes, labels, depth, domain)
                count += 1
