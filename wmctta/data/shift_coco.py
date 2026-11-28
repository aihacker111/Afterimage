"""SHIFT -> COCO detection dataset in the layout RF-DETR trains on.

Only the source domain is exported (clear / daytime by default): the detector learns what SHIFT
objects look like in good weather, and every other weather stays unseen until test time, where
Afterimage has to cope with it. Validation and test frames come from held-out *train* sequences,
so the val split used by the continual stream is never touched.

Layout:  <out>/{train,valid,test}/_annotations.coco.json + JPEG frames
Classes: the six SHIFT classes, spelled as in COCO ("person", not "pedestrian") so the detector
wrapper maps them exactly like the COCO-pretrained model. Category 0 is an unannotated parent
category, the convention RF-DETR expects from Roboflow exports.
"""
from __future__ import annotations

import json
import os
import random

from PIL import Image

from ..config import CLASSES
from .shift import ShiftSequences

COCO_NAMES = ("person", "car", "truck", "bus", "motorcycle", "bicycle")  # same order as CLASSES
assert len(COCO_NAMES) == len(CLASSES)
PARENT = "road-users"


def categories() -> list[dict]:
    return [{"id": 0, "name": PARENT, "supercategory": "none"}] + [
        {"id": k + 1, "name": n, "supercategory": PARENT} for k, n in enumerate(COCO_NAMES)]


def split_sequences(seqs: list[str], holdout: float, seed: int = 0) -> dict[str, list[str]]:
    """Hold out a share of the sequences (whole sequences: neighbouring frames are near-duplicates)."""
    if len(seqs) < 4:
        raise ValueError(f"need at least 4 sequences to hold some out for validation, got {len(seqs)}")
    seqs = sorted(seqs)
    random.Random(seed).shuffle(seqs)
    n_hold = max(2, round(holdout * len(seqs)))
    hold = seqs[:n_hold]
    return {"train": sorted(seqs[n_hold:]), "valid": sorted(hold[0::2]), "test": sorted(hold[1::2])}


def export_split(shift: ShiftSequences, seqs: list[str], out_dir: str, stride: int, min_box: float = 2.0,
                 jpeg_quality: int = 92, log=print) -> dict:
    """Every `stride`-th frame of each sequence, resized to the detector's input size."""
    os.makedirs(out_dir, exist_ok=True)
    images, anns = [], []
    per_class = [0] * len(COCO_NAMES)
    for s_i, seq in enumerate(seqs):
        n = len(shift.frames(seq))
        for i in range(0, n, stride):
            image, _, _, boxes, labels, _, _, num, _ = shift.load(seq, i, None)
            name = f"{seq}_{num:08d}.jpg"
            arr = (image.permute(1, 2, 0).clamp(0, 1) * 255).byte().numpy()
            Image.fromarray(arr).save(os.path.join(out_dir, name), quality=jpeg_quality)
            img_id = len(images)
            H, W = arr.shape[:2]
            images.append({"id": img_id, "file_name": name, "height": H, "width": W})
            for (x0, y0, x1, y1), lab in zip(boxes.tolist(), labels.tolist()):
                x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
                w, h = x1 - x0, y1 - y0
                if w < min_box or h < min_box:
                    continue
                anns.append({"id": len(anns), "image_id": img_id, "category_id": int(lab) + 1,
                             "bbox": [round(x0, 2), round(y0, 2), round(w, 2), round(h, 2)],
                             "area": round(w * h, 2), "iscrowd": 0})
                per_class[int(lab)] += 1
        if (s_i + 1) % 20 == 0 or s_i + 1 == len(seqs):
            log(json.dumps({"split": os.path.basename(out_dir), "sequences": f"{s_i + 1}/{len(seqs)}",
                            "images": len(images), "boxes": len(anns)}))
    with open(os.path.join(out_dir, "_annotations.coco.json"), "w") as f:
        json.dump({"images": images, "annotations": anns, "categories": categories()}, f)
    return {"sequences": len(seqs), "images": len(images), "boxes": len(anns),
            "per_class": dict(zip(COCO_NAMES, per_class))}


def build_coco_dataset(shift: ShiftSequences, out: str, weather: str | None = "clear",
                       timeofday: str | None = "daytime", stride: int = 10, eval_stride: int | None = None,
                       holdout: float = 0.05, seed: int = 0, max_seqs: int | None = None, log=print) -> dict:
    seqs = shift.sequences_where(weather, timeofday)
    if not seqs:
        raise ValueError(f"no {weather}/{timeofday} sequences found")
    if max_seqs:
        seqs = sorted(seqs)[:max_seqs]
    parts = split_sequences(seqs, holdout, seed)
    log(json.dumps({"domain": f"{weather}/{timeofday}", **{k: len(v) for k, v in parts.items()}}))
    stats = {}
    for split, ss in parts.items():
        st = stride if split == "train" else (eval_stride or stride)
        stats[split] = export_split(shift, ss, os.path.join(out, split), st, log=log)
    meta = {"domain": f"{weather}/{timeofday}", "stride": stride, "eval_stride": eval_stride or stride,
            "image_size": [shift.H, shift.W], "classes": list(COCO_NAMES), "splits": parts, "stats": stats}
    with open(os.path.join(out, "dataset.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta
