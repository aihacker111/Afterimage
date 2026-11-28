#!/usr/bin/env python
"""Download everything the real pipeline needs: SHIFT, RF-DETR weights, Depth Anything 3 weights.

    # everything with the defaults used in the README (front camera, 10 fps videos)
    python scripts/download.py all --root data

    # one piece at a time
    python scripts/download.py shift --root data/shift --shift discrete --split "[train]"
    python scripts/download.py shift --root data/shift --shift continuous/1x --split "[val]"
    python scripts/download.py rfdetr --size medium --out data/weights
    python scripts/download.py da3 --model depth-anything/DA3METRIC-LARGE --out data/weights

SHIFT
    Uses the official downloader (download.py of SysCV/shift-dev, fetched from GitHub on first use)
    for the groups img (images), det_2d (2D boxes and tracks; evaluation only) and depth
    (24-bit depth; evaluation of occupancy forecasts only). At 10 fps the images come as one .tar of
    MP4 videos; they are decompressed into `img/<seq>/<frame:08d>_img_<view>.jpg`, the same layout
    and frame naming as shift-dev's own decompressor (needs OpenCV). By downloading you accept the
    SHIFT license (CC BY-NC-SA 4.0).
Weights
    RF-DETR: instantiating the model class makes the `rfdetr` package download its COCO weights;
    we do it inside --out and record the .pth path. Depth Anything 3: `huggingface_hub`
    snapshot of the model repo.
Everything found is written to <root>/downloads.json, with the --set overrides to use.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

SHIFT_DOWNLOADER = "https://raw.githubusercontent.com/SysCV/shift-dev/main/download.py"


# ----------------------------------------------------------------------------- SHIFT
def shift_view_dirs(root: str, shift: str, framerate: str, splits: list[str], view: str) -> list[str]:
    """Where the official downloader puts one view of each split."""
    if shift == "discrete":
        return [os.path.join(root, "discrete", framerate, s, view) for s in splits]
    length = shift.split("/")[-1]
    return [os.path.join(root, "continuous", framerate, length, s, view) for s in splits]


def fetch_official_downloader(cache_dir: str, base_url: str | None = None) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "shift_download.py")
    if not os.path.exists(path):
        print(f"fetching {SHIFT_DOWNLOADER}")
        urllib.request.urlretrieve(SHIFT_DOWNLOADER, path)
    if base_url:  # file server moved or mirrored: point the official script at it
        src = open(path).read()
        lines = [f'BASE_URL = "{base_url.rstrip("/")}/"' if ln.startswith("BASE_URL =") else ln
                 for ln in src.splitlines()]
        open(path, "w").write("\n".join(lines) + "\n")
    try:
        import tqdm  # noqa: F401  (the official script needs it)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "tqdm"])
    return path


def decompress_video_tar(tar_path: str, view: str, out_dir: str | None = None) -> str:
    """img.tar of MP4 videos -> <out_dir>/<seq>/<frame:08d>_img_<view>.jpg (shift-dev naming)."""
    import cv2  # optional dependency, only for 10 fps data

    out_dir = out_dir or tar_path[:-4]
    done_flag = os.path.join(out_dir, ".complete")
    if os.path.exists(done_flag):
        return out_dir
    os.makedirs(out_dir, exist_ok=True)
    with tarfile.open(tar_path) as tf, tempfile.TemporaryDirectory() as tmp:
        members = [m for m in tf.getmembers() if m.name.endswith(".mp4")]
        for i, m in enumerate(members):
            seq = os.path.basename(m.name)[:-4]
            seq_dir = os.path.join(out_dir, seq)
            os.makedirs(seq_dir, exist_ok=True)
            if hasattr(tarfile, "data_filter"):  # safe extraction (Python >= 3.12)
                tf.extract(m, tmp, filter="data")
            else:
                tf.extract(m, tmp)
            cap = cv2.VideoCapture(os.path.join(tmp, m.name))
            k = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                cv2.imwrite(os.path.join(seq_dir, f"{k:08d}_img_{view}.jpg"), frame)
                k += 1
            cap.release()
            os.remove(os.path.join(tmp, m.name))
            print(f"  [{i + 1}/{len(members)}] {seq}: {k} frames", flush=True)
    open(done_flag, "w").close()
    return out_dir


def check_host(url: str) -> None:
    """Fail early and clearly when the SHIFT file server cannot be reached."""
    import socket
    from urllib.parse import urlparse

    host = urlparse(url).hostname
    try:
        socket.getaddrinfo(host, 443)
    except socket.gaierror as e:
        raise SystemExit(
            f"Cannot resolve {host} ({e}).\n"
            f"  1) Test on this machine: nslookup {host}   and   nslookup {host} 8.8.8.8\n"
            f"     If only the second works, your DNS/proxy blocks it: fix DNS or set https_proxy.\n"
            f"  2) If neither works, the server may have moved: open https://www.vis.xyz/shift/download/ ,\n"
            f"     follow its file-server link, and rerun with --base-url <that address>.\n"
            f"  3) Or download the files in a browser into <root>/<shift>/<framerate>/<split>/<view>/\n"
            f"     and rerun with --skip-fetch (decompression and indexing only).") from None


def download_shift(root: str, shift: str, framerate: str, splits: list[str], view: str, groups: list[str],
                   skip_fetch: bool = False, base_url: str | None = None) -> dict:
    if not skip_fetch:
        script = fetch_official_downloader(os.path.join(root, ".cache"), base_url)
        for ln in open(script):
            if ln.startswith("BASE_URL ="):
                check_host(ln.split("=", 1)[1].strip().strip('"').strip("'"))
        cmd = [sys.executable, script, "--view", f"[{view}]", "--group", "[" + ", ".join(groups) + "]",
               "--split", "[" + ", ".join(splits) + "]", "--framerate", f"[{framerate}]", "--shift", shift, root]
        print(" ".join(cmd), flush=True)
        subprocess.check_call(cmd)
    out = {}
    for d, split in zip(shift_view_dirs(root, shift, framerate, splits, view), splits):
        tar = os.path.join(d, "img.tar")
        if os.path.exists(tar):
            print(f"decompressing {tar}", flush=True)
            decompress_video_tar(tar, view)
        from wmctta.data.shift import resolve_shift_dir

        try:
            out[f"{shift}/{framerate}/{split}/{view}"] = {"dir": d, **resolve_shift_dir(d)}
        except FileNotFoundError as e:
            raise SystemExit(f"SHIFT files missing after download: {e}\n"
                             f"Check the downloader errors above (network, disk space, --base-url).") from None
    return out


# ----------------------------------------------------------------------------- weights
def download_rfdetr(size: str, out: str) -> str | None:
    try:
        import rfdetr
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "rfdetr"])
        import rfdetr
    cls = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "large": "RFDETRLarge"}[size]
    os.makedirs(out, exist_ok=True)
    before = set(glob.glob(os.path.join(out, "*.pth")))
    cwd = os.getcwd()
    os.chdir(out)  # the package saves its default weights in the working directory
    try:
        getattr(rfdetr, cls)()
    finally:
        os.chdir(cwd)
    found = sorted(set(glob.glob(os.path.join(out, "*.pth"))) - before) or sorted(glob.glob(os.path.join(out, f"*{size}*.pth")))
    if not found:
        print("RF-DETR loaded, but no .pth appeared in --out (the package may cache it elsewhere); "
              "the default weights will be used.")
        return None
    return os.path.abspath(found[-1])


def download_da3(model_id: str, out: str) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "huggingface_hub"])
        from huggingface_hub import snapshot_download
    local = os.path.join(out, model_id.replace("/", "__"))
    return os.path.abspath(snapshot_download(repo_id=model_id, local_dir=local))


# ----------------------------------------------------------------------------- main
def _list(s: str) -> list[str]:
    return [x.strip() for x in s.strip().lstrip("[").rstrip("]").split(",") if x.strip()]


def main():
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["shift", "rfdetr", "da3", "all"])
    ap.add_argument("--root", default="data", help="SHIFT goes to <root>/shift (or <root> with `shift`), weights to <root>/weights")
    ap.add_argument("--shift", default=None, help="discrete | continuous/1x | continuous/10x | continuous/100x")
    ap.add_argument("--framerate", default="videos", choices=["images", "videos"])
    ap.add_argument("--split", default=None, help='e.g. "[train, val]"')
    ap.add_argument("--view", default="front")
    ap.add_argument("--groups", default="[img, det_2d, depth]")
    ap.add_argument("--skip-fetch", action="store_true", help="only decompress/index what is already on disk")
    ap.add_argument("--base-url", default=None, help="SHIFT file server, if it moved (default: the official one)")
    ap.add_argument("--size", default="medium", help="RF-DETR size")
    ap.add_argument("--model", default="depth-anything/DA3METRIC-LARGE", help="Depth Anything 3 model id")
    ap.add_argument("--out", default=None, help="weights folder (default <root>/weights)")
    args = ap.parse_args()

    shift_root = args.root if args.what == "shift" else os.path.join(args.root, "shift")
    weights = args.out or os.path.join(args.root, "weights")
    manifest_path = os.path.join(args.root, "downloads.json")
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {"shift": {}, "set": []}
    groups = _list(args.groups)
    if args.what in ("shift", "all"):
        jobs = ([(args.shift, _list(args.split or "[train, val]"))] if args.shift else
                # source domain (clear daytime sequences are picked later) + gradually shifting target domain
                [("discrete", _list(args.split or "[train]")), ("continuous/1x", _list(args.split or "[val]"))])
        for shift, splits in jobs:
            manifest["shift"].update(download_shift(shift_root, shift, args.framerate, splits, args.view, groups,
                                                    args.skip_fetch, args.base_url))
    sets = {s.split("=")[0]: s for s in manifest.get("set", [])}
    if args.what in ("rfdetr", "all"):
        p = download_rfdetr(args.size, weights)
        sets["experts.rfdetr_size"] = f'experts.rfdetr_size="{args.size}"'
        if p:
            sets["experts.rfdetr_weights"] = f'experts.rfdetr_weights="{p}"'
    if args.what in ("da3", "all"):
        p = download_da3(args.model, weights)
        sets["experts.da3_model"] = f'experts.da3_model="{args.model}"'
        sets["experts.da3_path"] = f'experts.da3_path="{p}"'
    manifest["set"] = list(sets.values())
    os.makedirs(args.root, exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nwrote {manifest_path}")
    for k, v in manifest["shift"].items():
        print(f"  SHIFT {k}: --shift-dir {v['dir']}")
    if manifest["set"]:
        print("  add to --set: " + " ".join(f"'{s}'" for s in manifest["set"]))


if __name__ == "__main__":
    main()
