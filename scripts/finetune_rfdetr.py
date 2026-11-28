#!/usr/bin/env python
"""Fine-tune RF-DETR on SHIFT's source domain (clear / daytime), then use it as the frozen detector.

1) Export a COCO dataset from the downloaded SHIFT *train* split (no other weather, no val split):
    python scripts/finetune_rfdetr.py prepare --shift-dir data/shift/discrete/videos/train/front \
        --out data/shift_coco
2) Fine-tune from the COCO weights (needs:  pip install -U "rfdetr[train]"):
    python scripts/finetune_rfdetr.py train --data data/shift_coco --out runs/rfdetr_shift \
        --downloads data/downloads.json
   The best checkpoint is written to data/downloads.json, so pretrain.py / run_online.py / live.py
   use it from then on. The previous (COCO) weights are kept there under "rfdetr_coco" for comparisons;
   `python scripts/finetune_rfdetr.py use-coco --downloads data/downloads.json` switches back.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wmctta.config import preset  # noqa: E402

SIZES = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "large": "RFDETRLarge"}


# ----------------------------------------------------------------------------- downloads.json
def record_weights(manifest_path: str, weights: str, size: str) -> dict:
    """Point experts.rfdetr_weights at the fine-tuned checkpoint; keep the previous setting to switch back."""
    m = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {"shift": {}, "set": []}
    sets = {s.split("=")[0]: s for s in m.get("set", [])}
    if "rfdetr_coco" not in m:  # remember the COCO detector once
        m["rfdetr_coco"] = {k: sets[k] for k in ("experts.rfdetr_weights", "experts.rfdetr_size") if k in sets}
    sets["experts.rfdetr_weights"] = f'experts.rfdetr_weights="{os.path.abspath(weights)}"'
    sets["experts.rfdetr_size"] = f'experts.rfdetr_size="{size}"'
    m["set"] = list(sets.values())
    m["rfdetr_shift"] = {"weights": os.path.abspath(weights), "size": size}
    with open(manifest_path, "w") as f:
        json.dump(m, f, indent=2)
    return m


def use_coco(manifest_path: str) -> dict:
    m = json.load(open(manifest_path))
    sets = {s.split("=")[0]: s for s in m.get("set", [])}
    sets.pop("experts.rfdetr_weights", None)
    sets.pop("experts.rfdetr_size", None)
    sets.update(m.get("rfdetr_coco", {}))
    m["set"] = list(sets.values())
    with open(manifest_path, "w") as f:
        json.dump(m, f, indent=2)
    return m


def best_checkpoint(out: str) -> str:
    for name in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth",
                 "checkpoint.pth"):
        p = os.path.join(out, name)
        if os.path.exists(p):
            return p
    found = sorted(glob.glob(os.path.join(out, "*.pth")), key=os.path.getmtime)
    if not found:
        raise FileNotFoundError(f"no checkpoint in {out}")
    return found[-1]


# ----------------------------------------------------------------------------- commands
def cmd_prepare(args) -> None:
    from wmctta.data.shift import ShiftSequences, resolve_shift_dir
    from wmctta.data.shift_coco import build_coco_dataset

    e = preset("paper").experts
    h, w = args.img_h or e.img_h, args.img_w or e.img_w
    r = resolve_shift_dir(args.shift_dir)
    shift = ShiftSequences(r["img_root"], r["ann"], h, w, view=r["view"])
    weather, tod = (args.select.split("/", 1) + [None])[:2] if args.select else (None, None)
    meta = build_coco_dataset(shift, args.out, weather or None, tod or None, stride=args.stride,
                              eval_stride=args.eval_stride, holdout=args.holdout, seed=args.seed,
                              max_seqs=args.max_seqs)
    print(json.dumps({"wrote": args.out, **{k: {kk: vv for kk, vv in v.items() if kk != "per_class"}
                                            for k, v in meta["stats"].items()}}))
    print(json.dumps({"train boxes per class": meta["stats"]["train"]["per_class"]}))


def cmd_train(args) -> None:
    try:
        import rfdetr
    except ImportError:
        sys.exit('rfdetr is not installed: pip install -U "rfdetr[train]"')
    for split in ("train", "valid", "test"):
        if not os.path.exists(os.path.join(args.data, split, "_annotations.coco.json")):
            sys.exit(f"{args.data}/{split}/_annotations.coco.json missing: run `prepare` first")
    os.makedirs(args.out, exist_ok=True)
    model = getattr(rfdetr, SIZES[args.size])()  # starts from the COCO weights
    kw = dict(dataset_dir=args.data, epochs=args.epochs, batch_size=args.batch_size,
              grad_accum_steps=args.grad_accum, lr=args.lr, output_dir=args.out, early_stopping=True)
    if args.resolution:
        kw["resolution"] = args.resolution
    if args.resume:
        kw["resume"] = args.resume
    print(json.dumps({"training": SIZES[args.size], **{k: v for k, v in kw.items()}}), flush=True)
    model.train(**kw)
    best = best_checkpoint(args.out)
    print(json.dumps({"best_checkpoint": best}), flush=True)
    check(best, args.size, args.data, args.threshold)
    if args.downloads:
        record_weights(args.downloads, best, args.size)
        print(json.dumps({"recorded_in": args.downloads, "experts.rfdetr_weights": best}), flush=True)


def check(weights: str, size: str, data: str, threshold: float = 0.3, n: int = 50) -> None:
    """Load the checkpoint the way the system will and make sure its classes map onto ours."""
    import rfdetr
    from PIL import Image

    from wmctta.experts import COCO_TO_OURS

    model = getattr(rfdetr, SIZES[size])(pretrain_weights=weights)
    ann = json.load(open(os.path.join(data, "test", "_annotations.coco.json")))
    seen, unknown = collections.Counter(), collections.Counter()
    for im in ann["images"][:: max(1, len(ann["images"]) // n)][:n]:
        det = model.predict(Image.open(os.path.join(data, "test", im["file_name"])).convert("RGB"),
                            threshold=threshold)
        names = det.data.get("class_name") if getattr(det, "data", None) else None
        if names is None:
            sys.exit("this rfdetr version returns no class names with predictions: pip install -U rfdetr")
        for nm in names:
            (seen if str(nm) in COCO_TO_OURS else unknown)[str(nm)] += 1
    print(json.dumps({"check_detections": dict(seen), "unmapped_names": dict(unknown)}), flush=True)
    if unknown and not seen:
        sys.exit("the fine-tuned model's class names do not match the system's classes")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="export SHIFT train (clear/daytime) as a COCO dataset")
    p.add_argument("--shift-dir", required=True, help="downloaded <train split>/<view> folder")
    p.add_argument("--out", default="data/shift_coco")
    p.add_argument("--select", default="clear/daytime", help="weather/timeofday of the source domain")
    p.add_argument("--stride", type=int, default=10, help="every n-th frame (neighbours are near-duplicates)")
    p.add_argument("--eval-stride", type=int, default=25, help="stride for the held-out valid/test frames")
    p.add_argument("--holdout", type=float, default=0.05, help="share of train sequences for valid + test")
    p.add_argument("--max-seqs", type=int, default=None)
    p.add_argument("--img-h", type=int, default=None, help="default: the system's detector input (paper preset)")
    p.add_argument("--img-w", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train", help="fine-tune RF-DETR from its COCO weights")
    t.add_argument("--data", default="data/shift_coco")
    t.add_argument("--out", default="runs/rfdetr_shift")
    t.add_argument("--size", default="medium", choices=list(SIZES))
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--grad-accum", type=int, default=2, help="batch-size x grad-accum = 16 is the recommended total")
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--resolution", type=int, default=None, help="square input size (multiple of 56); default: model's")
    t.add_argument("--resume", default=None, help="<out>/checkpoint.pth to continue an interrupted run")
    t.add_argument("--threshold", type=float, default=0.3, help="score threshold of the final sanity check")
    t.add_argument("--downloads", default=None, help="data/downloads.json: make the system use the new weights")
    c = sub.add_parser("use-coco", help="switch the system back to the COCO-pretrained RF-DETR")
    c.add_argument("--downloads", required=True)
    args = ap.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "train":
        cmd_train(args)
    else:
        use_coco(args.downloads)
        print(f"{args.downloads}: back to the COCO RF-DETR")


if __name__ == "__main__":
    main()
