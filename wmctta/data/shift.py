"""SHIFT dataset (Sun et al., CVPR 2022) loader for one camera view.

Images, any of:
    <view>/videos/<seq>.mp4                        (10 fps, as shipped in img.tar; decoded on the fly)
    <view>/img/<seq>/<frame>_img_<view>.jpg         (decompressed frames)
    <view>/img.zip                                  (1 fps images)
Annotations (Scalabel; boxes are used for evaluation only), either:
    <view>/ann_index/{_sequences.json, <seq>.jsonl} (built once by scripts/download.py; low memory)
    <view>/det_2d.json                              (loaded whole: fine for small files only)
Depth (optional, evaluation of occupancy forecasts only): <view>/depth.zip or <view>/depth/

Depth decoding follows shift-dev (`_load_depth`): with the PNG read as RGB,
    depth_m = (B * 256**2 + G * 256 + R) / 256**3 * 1000.

Ego motion is derived from per-frame `extrinsics` (location + Euler XYZ rotation, read as a
camera-to-world pose). Run `scripts/check_shift_poses.py` once on your copy: it prints speeds and
yaw rates, which must look like a car at 10 Hz. Set `extrinsics_world_to_cam=True` if the check says
the inverse.
"""
from __future__ import annotations

import io
import json
import os
import random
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
WEATHER_ORDER = ("clear", "cloudy", "overcast", "rainy", "foggy")
TIME_ORDER = ("daytime", "dawn/dusk", "night")
KEEP_FRAME_KEYS = ("name", "videoName", "frameIndex", "attributes", "intrinsics", "extrinsics")
# Settings every SHIFT run needs, applied before downloads.json and --set (which can override them).
# The front camera sees the ego car's hood along the bottom ~6% of the image.
SHIFT_SETTINGS = ["experts.hood_frac=0.06"]


# ----------------------------------------------------------------------------- annotations
def compact_frame(fr: dict) -> dict:
    out = {k: fr[k] for k in KEEP_FRAME_KEYS if k in fr}
    out["labels"] = [{"category": lab.get("category"), "box2d": lab.get("box2d")}
                     for lab in fr.get("labels") or [] if lab.get("box2d")]
    return out


def _frame_number(fr: dict) -> int:
    return int(fr.get("frameIndex", int(fr["name"].split("_")[0])))


def iter_det2d_frames(path: str):
    """Stream frames out of a (possibly multi-GB) det_2d.json; uses ijson when installed."""
    try:
        import ijson
    except ImportError:
        ijson = None
    with open(path, "rb") as f:
        head = f.read(4096).lstrip()
        f.seek(0)
        if ijson is not None:
            prefix = "item" if head[:1] == b"[" else "frames.item"
            yield from ijson.items(f, prefix, use_float=True)
            return
        if os.path.getsize(path) > 1 << 30:
            raise RuntimeError(f"{path} is larger than 1 GB: `pip install ijson` to index it without loading it whole")
        data = json.load(f)
    yield from (data["frames"] if isinstance(data, dict) else data)


def build_annotation_index(det2d_json: str, out_dir: str, log=print) -> str:
    """det_2d.json -> out_dir/<seq>.jsonl (compact frames) + out_dir/_sequences.json. Idempotent."""
    meta_path = os.path.join(out_dir, "_sequences.json")
    if os.path.exists(meta_path):
        return out_dir
    os.makedirs(out_dir, exist_ok=True)
    meta: dict[str, dict] = {}
    buf: dict[str, list] = defaultdict(list)

    def flush(seq):
        with open(os.path.join(out_dir, f"{seq}.jsonl"), "a") as f:
            for fr in buf.pop(seq):
                f.write(json.dumps(fr) + "\n")

    last = None
    for i, fr in enumerate(iter_det2d_frames(det2d_json)):
        seq = fr["videoName"]
        if seq != last and last in buf:
            flush(last)
        last = seq
        c = compact_frame(fr)
        buf[seq].append(c)
        m = meta.setdefault(seq, {"n": 0, "attributes": c.get("attributes") or {}, "first": _frame_number(c)})
        m["n"] += 1
        if _frame_number(c) < m["first"]:
            m["first"], m["attributes"] = _frame_number(c), c.get("attributes") or {}
        if len(buf[seq]) >= 1000:
            flush(seq)
        if i and i % 100_000 == 0:
            log(f"  indexed {i} frames, {len(meta)} sequences")
    for seq in list(buf):
        flush(seq)
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    return out_dir


class ShiftAnnotations:
    """Per-sequence access to annotations, from an index folder or a det_2d.json file."""

    def __init__(self, path: str):
        self.path = path
        self._cache: tuple[str, list] | None = None
        if os.path.isdir(path):
            with open(os.path.join(path, "_sequences.json")) as f:
                self.meta = json.load(f)
            self._mem = None
        else:
            by_seq = defaultdict(list)
            for fr in iter_det2d_frames(path):
                by_seq[fr["videoName"]].append(compact_frame(fr))
            self._mem = {s: sorted(v, key=_frame_number) for s, v in by_seq.items()}
            self.meta = {s: {"n": len(v), "attributes": v[0].get("attributes") or {}} for s, v in self._mem.items()}

    def sequences(self) -> list[str]:
        return sorted(self.meta)

    def frames(self, seq: str) -> list[dict]:
        if self._mem is not None:
            return self._mem[seq]
        if self._cache is None or self._cache[0] != seq:
            with open(os.path.join(self.path, f"{seq}.jsonl")) as f:
                fr = [json.loads(line) for line in f if line.strip()]
            self._cache = (seq, sorted(fr, key=_frame_number))
        return self._cache[1]


# ----------------------------------------------------------------------------- images
class _Reader:
    def __init__(self, root: str):
        self.root = root
        self.zip = zipfile.ZipFile(root) if root.endswith(".zip") else None

    def read(self, rel: str) -> bytes:
        if self.zip is not None:
            return self.zip.read(rel)
        with open(os.path.join(self.root, rel), "rb") as f:
            return f.read()


class _ImageSource:
    """Frame `num` of sequence `seq` as a PIL image, from frames on disk or from MP4 videos.

    Videos are decoded sequentially (the loader always walks forward through a sequence);
    asking for an earlier frame reopens the video."""

    def __init__(self, root: str, view: str):
        self.root, self.view = root, view
        self.video = os.path.isdir(root) and any(n.endswith(".mp4") for n in os.listdir(root))
        self.reader = None if self.video else _Reader(root)
        self._cap = None
        self._cap_seq, self._next = None, 0

    def get(self, seq: str, num: int) -> Image.Image:
        if not self.video:
            data = self.reader.read(f"{seq}/{num:08d}_img_{self.view}.jpg")
            return Image.open(io.BytesIO(data)).convert("RGB")
        import cv2  # optional dependency, only for video input

        if self._cap_seq != seq or num < self._next:
            if self._cap is not None:
                self._cap.release()
            self._cap = cv2.VideoCapture(os.path.join(self.root, f"{seq}.mp4"))
            self._cap_seq, self._next = seq, 0
        frame = None
        while self._next <= num:
            ok, frame = self._cap.read()
            if not ok:
                raise IndexError(f"{seq}.mp4 has no frame {num}")
            self._next += 1
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


# ----------------------------------------------------------------------------- helpers
def decode_shift_depth(png_bytes: bytes) -> np.ndarray:
    rgb = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB")).astype(np.float64)
    return (rgb[..., 2] * 65536.0 + rgb[..., 1] * 256.0 + rgb[..., 0]) / 16777216.0 * 1000.0


def pose_matrix(extr: dict, world_to_cam: bool = False) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", extr["rotation"]).as_matrix()
    T[:3, 3] = extr["location"]
    return np.linalg.inv(T) if world_to_cam else T


def resolve_shift_dir(view_dir: str) -> dict:
    """Paths inside one downloaded `<...>/<split>/<view>` folder of SHIFT."""
    def pick(*names):
        for n in names:
            p = os.path.join(view_dir, n)
            if os.path.exists(p):
                return p
        return None

    img = pick("videos", "img", "img.zip")
    ann = pick("ann_index", "det_2d.json")
    if img is None or ann is None:
        raise FileNotFoundError(f"{view_dir}: need videos/ (or img/, img.zip) and ann_index/ (or det_2d.json); "
                                f"scripts/download.py prepares them from img.tar and det_2d.json")
    return {"img_root": img, "ann": ann, "depth_root": pick("depth", "depth.zip"),
            "view": os.path.basename(os.path.normpath(view_dir))}


def domain_key(attrs: dict) -> tuple[int, int]:
    w, t = attrs.get("weather_coarse"), attrs.get("timeofday_coarse")
    return (TIME_ORDER.index(t) if t in TIME_ORDER else len(TIME_ORDER),
            WEATHER_ORDER.index(w) if w in WEATHER_ORDER else len(WEATHER_ORDER))


# ----------------------------------------------------------------------------- loader
class ShiftSequences:
    """Iterates sequences of SHIFT as (Frame, EvalTargets), resized to the network input size."""

    def __init__(self, img_root: str, ann: str, img_h: int, img_w: int, view: str = "front",
                 depth_root: str | None = None, sequences: list[str] | None = None,
                 extrinsics_world_to_cam: bool = False, max_frames: int | None = None):
        self.images = _ImageSource(img_root, view)
        self.depth = _Reader(depth_root) if depth_root else None
        self.ann = ShiftAnnotations(ann)
        self.view, self.H, self.W = view, img_h, img_w
        self.w2c = extrinsics_world_to_cam
        available = self.ann.sequences()
        if self.images.video:  # only sequences whose video was extracted
            have = {n[:-4] for n in os.listdir(img_root) if n.endswith(".mp4")}
            available = [s for s in available if s in have]
        self.seqs = list(sequences) if sequences is not None else available
        self.cat = {c: i for i, c in enumerate(CLASSES)}
        self.max_frames = max_frames

    # ---------------------------------------------------------------- selection
    def attributes(self, seq: str) -> dict:
        return self.ann.meta[seq].get("attributes") or {}

    def domain_of(self, seq: str) -> str:
        a = self.attributes(seq)
        return f"{a.get('weather_coarse', '?')}/{a.get('timeofday_coarse', '?')}"

    def sequences_where(self, weather: str | None = None, timeofday: str | None = None) -> list[str]:
        """Sequences whose first frame has these coarse attributes (e.g. clear / daytime)."""
        out = []
        for seq in self.seqs:
            a = self.attributes(seq)
            if (weather is None or a.get("weather_coarse") == weather) and \
                    (timeofday is None or a.get("timeofday_coarse") == timeofday):
                out.append(seq)
        return out

    def ordered_by_domain(self, per_domain: int | None = None, seed: int = 0) -> list[str]:
        """A continual stream built from discrete domains: daytime -> dawn/dusk -> night, and within
        each, clear -> cloudy -> overcast -> rainy -> foggy. `per_domain` sequences from each."""
        groups = defaultdict(list)
        for s in self.seqs:
            groups[domain_key(self.attributes(s))].append(s)
        rng = random.Random(seed)
        out = []
        for k in sorted(groups):
            g = sorted(groups[k])
            rng.shuffle(g)
            out += g[:per_domain] if per_domain else g
        return out

    def frames(self, seq: str) -> list[dict]:
        return self.ann.frames(seq)

    def __len__(self):
        n = sum(self.ann.meta[s]["n"] for s in self.seqs)
        return min(n, self.max_frames) if self.max_frames else n

    # ---------------------------------------------------------------- reading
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
        fr = self.frames(seq)[i]
        sx, sy = self.W / SHIFT_FULL_W, self.H / SHIFT_FULL_H
        num = int(fr["name"].split("_")[0])
        img = self.images.get(seq, num).resize((self.W, self.H), Image.BILINEAR)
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
            d = decode_shift_depth(self.depth.read(f"{seq}/{num:08d}_depth_{self.view}.png"))
            depth = F.interpolate(torch.from_numpy(d).float()[None, None], (self.H, self.W), mode="nearest")[0]
        attrs = fr.get("attributes") or {}
        domain = f"{attrs.get('weather_coarse', '?')}/{attrs.get('timeofday_coarse', '?')}"
        return (image, ego, self._intrinsics(fr), torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                torch.tensor(labels, dtype=torch.long), depth, domain, num, T)

    def __iter__(self):
        count = 0
        for seq in self.seqs:
            prev_T = None
            for i in range(len(self.frames(seq))):
                if self.max_frames and count >= self.max_frames:
                    return
                image, ego, K, boxes, labels, depth, domain, num, prev_T = self.load(seq, i, prev_T)
                yield Frame(image, ego, K, num, seq, domain), EvalTargets(boxes, labels, depth, domain)
                count += 1
