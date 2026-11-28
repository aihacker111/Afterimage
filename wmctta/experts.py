"""The two frozen experts: an object detector and a metric depth estimator.

Real experts
    RFDETRDetector : RF-DETR (Roboflow, DINOv2 backbone), `pip install rfdetr`
    DA3Depth       : Depth Anything 3, `pip install` from ByteDance-Seed/Depth-Anything-3
Simulated experts (synthetic test bed only)
    SimulatedDetector / SimulatedDepth degrade with weather and darkness the way real models do
    (misses that depend on distance, size and visibility and persist over time, low-score true
    positives, flickering false positives, noisy and biased depth with blurred edges). They read
    the renderer's ground truth through `Frame.sim`; the world model never sees that field.
"""
from __future__ import annotations

import math
import os
import zlib
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .config import CLASSES, ExpertsCfg

# detector class name -> CLASSES index; COCO names, plus SHIFT's own spelling for detectors trained on it
COCO_TO_OURS = {"person": 0, "car": 1, "truck": 2, "bus": 3, "motorcycle": 4, "bicycle": 5, "pedestrian": 0}


@dataclass
class Detections:
    boxes: torch.Tensor  # (n,4) xyxy pixels at the network input size
    scores: torch.Tensor  # (n,)
    labels: torch.Tensor  # (n,) indices into CLASSES

    @staticmethod
    def empty() -> "Detections":
        return Detections(torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, dtype=torch.long))

    def __len__(self) -> int:
        return int(self.scores.numel())

    def as_dict(self) -> dict:
        return {"boxes": self.boxes, "scores": self.scores, "labels": self.labels}


def drop_hood_boxes(det: Detections, img_h: int, hood_frac: float) -> Detections:
    """Remove boxes that sit in the band of the image showing the ego car's own hood.

    A box is the hood when it reaches the band and starts no higher than half a band above it:
    anything real that close to the camera also rises well above the band.
    """
    if hood_frac <= 0 or len(det) == 0:
        return det
    band = hood_frac * img_h
    y0, y1 = det.boxes[:, 1], det.boxes[:, 3]
    keep = ~((y1 >= img_h - band) & (y0 >= img_h - 1.5 * band))
    return Detections(det.boxes[keep], det.scores[keep], det.labels[keep])


def mask_hood_depth(depth: torch.Tensor, hood_frac: float) -> torch.Tensor:
    """Depth 0 (= no measurement) on the hood rows of a (1,h,w) depth map."""
    if hood_frac <= 0:
        return depth
    h = depth.shape[-2]
    r = h - int(math.ceil(hood_frac * h))
    depth = depth.clone()
    depth[..., r:, :] = 0.0
    return depth


# ----------------------------------------------------------------------------- real experts
class RFDETRDetector:
    """Frozen RF-DETR. Boxes are returned at the size of the image it is given."""

    def __init__(self, cfg: ExpertsCfg):
        import rfdetr  # optional dependency

        cls = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium",
               "large": "RFDETRLarge"}[cfg.rfdetr_size]
        kwargs = {"pretrain_weights": cfg.rfdetr_weights} if cfg.rfdetr_weights else {}
        self.model = getattr(rfdetr, cls)(**kwargs)  # default weights are downloaded on first use
        try:
            from rfdetr.assets.coco_classes import COCO_CLASSES
        except ImportError:  # older package layout
            from rfdetr.util.coco_classes import COCO_CLASSES
        # class id -> name: the model's own names when it has them (a fine-tuned checkpoint), else COCO
        names = getattr(self.model, "class_names", None)
        self.names = names if isinstance(names, (dict, list, tuple)) and len(names) else COCO_CLASSES
        self.cfg = cfg

    def _name(self, cid: int) -> str:
        if isinstance(self.names, dict):
            return self.names.get(int(cid), "")
        return self.names[int(cid)] if 0 <= int(cid) < len(self.names) else ""

    @torch.no_grad()
    def __call__(self, frame) -> Detections:
        from PIL import Image

        arr = (frame.image.permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
        det = self.model.predict(Image.fromarray(arr), threshold=self.cfg.det_threshold)
        names = det.data.get("class_name") if getattr(det, "data", None) else None
        keep, labels = [], []
        for i, cid in enumerate(det.class_id):
            name = str(names[i]) if names is not None else self._name(cid)
            if name in COCO_TO_OURS:
                keep.append(i)
                labels.append(COCO_TO_OURS[name])
        if not keep:
            return Detections.empty()
        k = np.array(keep)
        out = Detections(torch.tensor(det.xyxy[k], dtype=torch.float32),
                         torch.tensor(det.confidence[k], dtype=torch.float32), torch.tensor(labels))
        if len(out) > self.cfg.max_dets:
            idx = out.scores.topk(self.cfg.max_dets).indices
            out = Detections(out.boxes[idx], out.scores[idx], out.labels[idx])
        return out


class DA3Depth:
    """Frozen Depth Anything 3 (metric). Returns depth (1, H/stride, W/stride) in metres."""

    def __init__(self, cfg: ExpertsCfg, device: str = "cpu"):
        # DA3 prints three INFO lines for every image; keep warnings and errors only
        # (export DA3_LOG_LEVEL=INFO to see them again).
        os.environ.setdefault("DA3_LOG_LEVEL", "WARN")
        from depth_anything_3.api import DepthAnything3  # optional dependency

        try:  # the logger reads the variable once, at import: also set it if DA3 was imported earlier
            from depth_anything_3.utils.logger import LOG_LEVELS, logger

            logger.level = LOG_LEVELS.get(os.environ["DA3_LOG_LEVEL"].upper(), LOG_LEVELS["WARN"])
        except (ImportError, AttributeError, KeyError):
            pass

        self.model = DepthAnything3.from_pretrained(cfg.da3_path or cfg.da3_model).to(device).eval()
        self.cfg = cfg

    @torch.no_grad()
    def __call__(self, frame) -> torch.Tensor:
        arr = (frame.image.permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
        try:
            pred = self.model.inference([arr])
        except (TypeError, ValueError, AttributeError):  # API documented with file paths
            import tempfile

            from PIL import Image

            with tempfile.NamedTemporaryFile(suffix=".png") as f:
                Image.fromarray(arr).save(f.name)
                pred = self.model.inference([f.name])
        d = torch.as_tensor(np.asarray(pred.depth[0]), dtype=torch.float32)
        if self.cfg.da3_metric_scale:  # README FAQ: metric_depth = focal * net_output / 300
            H, W = frame.image.shape[-2:]
            ph, pw = d.shape
            fx, fy = float(frame.K[0]) * pw / W, float(frame.K[1]) * ph / H
            d = 0.5 * (fx + fy) * d / 300.0
        c = self.cfg
        hd, wd = c.img_h // c.depth_stride, c.img_w // c.depth_stride
        d = F.interpolate(d[None, None], (hd, wd), mode="bilinear", align_corners=False)[0]
        return d.clamp(0.1, c.max_depth)


# ----------------------------------------------------------------------------- simulated experts
def visibility_quality(dom) -> float:
    """Overall image quality in [0,1] for a synthetic domain (1 = clear daylight)."""
    dark = 1.0 - min(1.0, dom.brightness / 0.8)
    q = 1.0 - 0.6 * dark - 0.3 * dom.rain - 0.25 * (1.0 - dom.contrast) - 2.0 * dom.noise
    return float(np.clip(q, 0.05, 1.0))


class SimulatedDetector:
    def __init__(self, cfg: ExpertsCfg, seed: int = 0):
        self.cfg = cfg
        self.seed = seed

    def __call__(self, frame) -> Detections:
        sim = frame.sim
        rng = np.random.default_rng((self.seed * 1_000_003 + frame.index * 7919 + zlib.crc32(frame.seq.encode())) % (2 ** 32))
        dom = sim["domain_params"]
        q = visibility_quality(dom)
        H, W = self.cfg.img_h, self.cfg.img_w
        boxes, scores, labels = [], [], []
        for b, lab, dist, diff in zip(sim["boxes"].tolist(), sim["labels"].tolist(), sim["dist"].tolist(),
                                      sim["difficulty"].tolist()):
            hpx = b[3] - b[1]
            vis = math.exp(-dom.fog * dist) * (1.0 - 0.8 * dom.night * min(1.0, dist / 30.0))
            p = q * vis * (0.35 + 0.65 * min(1.0, hpx / 14.0))
            u = 0.6 * diff + 0.4 * rng.random()  # hard objects stay hard: misses persist over time
            if u < p:
                s = float(np.clip(0.25 + 0.7 * p + rng.normal(0, 0.1), 0.05, 0.99))
            elif rng.random() < 0.3:
                s = float(rng.uniform(0.05, 0.25))  # weak true positive
            else:
                continue
            w, h = b[2] - b[0], b[3] - b[1]
            sig = 0.02 + 0.08 * (1 - q)
            jit = rng.normal(0, sig, 4) * np.array([w, h, w, h])
            nb = np.array(b) + jit
            if lab in (1, 2, 3) and rng.random() < 0.1 * (1 - q):
                lab = int(rng.choice([1, 2, 3]))
            boxes.append(nb)
            scores.append(s)
            labels.append(lab)
        n_fp = rng.poisson(0.5 + 4.0 * (1 - q))
        f = float(sim["K"][0])
        cx, cy = float(sim["K"][2]), float(sim["K"][3])
        for _ in range(n_fp):  # flickering false positives standing on the ground
            X, Y = rng.uniform(5, 40), rng.uniform(-8, 8)
            wm, hm = rng.uniform(0.6, 2.5), rng.uniform(1.2, 2.0)
            u0 = cx - f * Y / X
            vb = cy + f * 1.6 / X
            bw, bh = f * wm / X, f * hm / X
            boxes.append(np.array([u0 - bw / 2, vb - bh, u0 + bw / 2, vb]))
            scores.append(float(rng.uniform(0.45, 0.75) if rng.random() < 0.15 else rng.uniform(0.05, 0.45)))
            labels.append(int(rng.choice(len(CLASSES))))
        if not boxes:
            return Detections.empty()
        bx = np.stack(boxes)
        bx[:, [0, 2]] = bx[:, [0, 2]].clip(0, W - 1)
        bx[:, [1, 3]] = bx[:, [1, 3]].clip(0, H - 1)
        ok = (bx[:, 2] - bx[:, 0] > 1) & (bx[:, 3] - bx[:, 1] > 1)
        out = Detections(torch.tensor(bx[ok], dtype=torch.float32), torch.tensor(scores, dtype=torch.float32)[ok],
                         torch.tensor(labels, dtype=torch.long)[ok])
        if len(out) > self.cfg.max_dets:
            idx = out.scores.topk(self.cfg.max_dets).indices
            out = Detections(out.boxes[idx], out.scores[idx], out.labels[idx])
        return out


class SimulatedDepth:
    def __init__(self, cfg: ExpertsCfg, seed: int = 0):
        self.cfg = cfg
        self.seed = seed

    def __call__(self, frame) -> torch.Tensor:
        sim = frame.sim
        c = self.cfg
        hd, wd = c.img_h // c.depth_stride, c.img_w // c.depth_stride
        gt = sim["depth"].clamp(max=c.max_depth)  # (1,H,W); sky -> max_depth like a trained model
        d = F.interpolate(gt[None], (hd, wd), mode="area")[0]  # smooth edges -> flying pixels
        q = visibility_quality(sim["domain_params"])
        g = torch.Generator().manual_seed((self.seed * 31 + frame.index) % (2 ** 31))
        sigma = 0.02 + 0.2 * (1 - q)
        field = torch.randn(1, 1, max(2, hd // 8), max(2, wd // 8), generator=g) * sigma
        field = F.interpolate(field, (hd, wd), mode="bilinear", align_corners=False)[0]
        bias = 0.15 * (1 - q)
        return (d * torch.exp(bias + field)).clamp(0.1, c.max_depth)


def build_experts(cfg: ExpertsCfg, device: str = "cpu", seed: int = 0):
    det = SimulatedDetector(cfg, seed) if cfg.detector == "simulated" else RFDETRDetector(cfg)
    dep = SimulatedDepth(cfg, seed) if cfg.depth == "simulated" else DA3Depth(cfg, device)
    return det, dep
