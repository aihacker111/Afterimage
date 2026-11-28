#!/usr/bin/env python
"""Download everything the real pipeline needs: SHIFT, RF-DETR weights, Depth Anything 3 weights.

    # everything with the defaults (front camera, 10 fps videos, discrete train + val)
    python scripts/download.py all --root data

    # one piece at a time
    python scripts/download.py shift --root data/shift --split "[val]"
    python scripts/download.py rfdetr --size medium --out data/weights
    python scripts/download.py da3 --model depth-anything/DA3METRIC-LARGE --out data/weights

SHIFT
    The official file server (dl.cv.ethz.ch) no longer resolves (shift-dev issue #80), so the default
    source is the community mirror on Hugging Face (`KevinConnorLee/SHIFT`). It holds
    discrete/videos/{train,val}/front (img.tar of MP4 videos, det_2d.json, seq.csv); it has no
    continuous/ split and no per-split depth, so occupancy forecasts cannot be scored against SHIFT
    depth (detection is unaffected). A continual stream is built from discrete val sequences ordered
    by domain (see run_online.py --order-domains). Sizes: train img.tar ~60 GB, val ~10 GB.
    `--source ethz` uses the official downloader instead, should the server come back (or with
    --base-url for a new address).
    After download, for each split: det_2d.json is indexed per sequence (ann_index/, streamed with
    ijson, low memory) and the needed MP4s are copied out of img.tar into videos/ (no decoding;
    frames are decoded on the fly). For train only the source-domain sequences (--select,
    default clear/daytime) are extracted. By downloading you accept the SHIFT license
    (CC BY-NC-SA 4.0).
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
import shutil
import tarfile
import urllib.request

SHIFT_DOWNLOADER = "https://raw.githubusercontent.com/SysCV/shift-dev/main/download.py"
HF_MIRROR = "KevinConnorLee/SHIFT"
HF_FILES = ("det_2d.json", "seq.csv", "img.tar")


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


def extract_videos(tar_path: str, out_dir: str, only: set[str] | None = None) -> int:
    """Copy <seq>.mp4 members of img.tar into out_dir (no decoding). Returns the number extracted."""
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    with tarfile.open(tar_path) as tf:
        for m in tf:
            if not m.name.endswith(".mp4"):
                continue
            seq = os.path.basename(m.name)[:-4]
            dst = os.path.join(out_dir, f"{seq}.mp4")
            if (only is not None and seq not in only) or os.path.exists(dst):
                continue
            src = tf.extractfile(m)
            with open(dst + ".part", "wb") as f:
                shutil.copyfileobj(src, f)
            os.replace(dst + ".part", dst)
            n += 1
            if n % 50 == 0:
                print(f"  extracted {n} videos", flush=True)
    return n


def prepare_split(view_dir: str, select: str | None) -> None:
    """det_2d.json -> ann_index/; img.tar -> videos/ (only sequences matching `select`, if given)."""
    from wmctta.data.shift import ShiftAnnotations, build_annotation_index

    ann = os.path.join(view_dir, "det_2d.json")
    if os.path.exists(ann):
        print(f"indexing {ann}", flush=True)
        build_annotation_index(ann, os.path.join(view_dir, "ann_index"))
    tar = os.path.join(view_dir, "img.tar")
    if os.path.exists(tar) and os.path.isdir(os.path.join(view_dir, "ann_index")):
        only = None
        if select:
            w, _, tod = select.partition("/")
            meta = ShiftAnnotations(os.path.join(view_dir, "ann_index")).meta
            only = {s for s, m in meta.items()
                    if (not w or m["attributes"].get("weather_coarse") == w)
                    and (not tod or m["attributes"].get("timeofday_coarse") == tod)}
            print(f"{len(only)} sequences match {select}", flush=True)
        n = extract_videos(tar, os.path.join(view_dir, "videos"), only)
        print(f"extracted {n} new videos into {os.path.join(view_dir, 'videos')}", flush=True)


def download_shift_hf(root: str, splits: list[str], view: str, repo: str) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "huggingface_hub"])
        from huggingface_hub import hf_hub_download
    for split in splits:
        for name in HF_FILES:
            rel = f"discrete/videos/{split}/{view}/{name}"
            print(f"downloading {repo}:{rel}", flush=True)
            hf_hub_download(repo_id=repo, filename=rel, repo_type="dataset", local_dir=root)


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
            f"  2) If neither works, the server is gone (shift-dev issue #80): use --source hf (default),\n"
            f"     or --base-url <new address> if one is announced.\n"
            f"  3) Or download the files in a browser into <root>/<shift>/<framerate>/<split>/<view>/\n"
            f"     and rerun with --skip-fetch (decompression and indexing only).") from None


def download_shift(root: str, shift: str, framerate: str, splits: list[str], view: str, groups: list[str],
                   skip_fetch: bool = False, base_url: str | None = None, source: str = "hf",
                   hf_repo: str = HF_MIRROR, select: str | None = "clear/daytime") -> dict:
    if source == "hf" and (shift != "discrete" or framerate != "videos"):
        raise SystemExit("the Hugging Face mirror only has discrete/videos (no continuous/, no images/)")
    if not skip_fetch:
        if source == "hf":
            download_shift_hf(root, splits, view, hf_repo)
        else:
            script = fetch_official_downloader(os.path.join(root, ".cache"), base_url)
            for ln in open(script):
                if ln.startswith("BASE_URL ="):
                    check_host(ln.split("=", 1)[1].strip().strip('"').strip("'"))
            cmd = [sys.executable, script, "--view", f"[{view}]", "--group", "[" + ", ".join(groups) + "]",
                   "--split", "[" + ", ".join(splits) + "]", "--framerate", f"[{framerate}]", "--shift", shift, root]
            print(" ".join(cmd), flush=True)
            subprocess.check_call(cmd)
    from wmctta.data.shift import resolve_shift_dir

    out = {}
    for d, split in zip(shift_view_dirs(root, shift, framerate, splits, view), splits):
        prepare_split(d, select if split == "train" else None)
        try:
            out[f"{shift}/{framerate}/{split}/{view}"] = {"dir": d, **resolve_shift_dir(d)}
        except FileNotFoundError as e:
            raise SystemExit(f"SHIFT files missing after download: {e}\n"
                             f"Check the errors above (network, disk space, --source/--base-url).") from None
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
    ap.add_argument("--source", default="hf", choices=["hf", "ethz"],
                    help="hf: Hugging Face mirror (default; the official server is gone); ethz: official script")
    ap.add_argument("--hf-repo", default=HF_MIRROR)
    ap.add_argument("--shift", default="discrete", help="discrete | continuous/1x | continuous/10x | continuous/100x")
    ap.add_argument("--select", default="clear/daytime",
                    help="weather/timeofday of the train sequences to extract ('' = all)")
    ap.add_argument("--framerate", default="videos", choices=["images", "videos"])
    ap.add_argument("--split", default="[train, val]", help='e.g. "[train, val]"')
    ap.add_argument("--view", default="front")
    ap.add_argument("--groups", default="[img, det_2d, depth]", help="--source ethz only")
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
        manifest["shift"].update(download_shift(shift_root, args.shift, args.framerate, _list(args.split), args.view,
                                                groups, args.skip_fetch, args.base_url, args.source, args.hf_repo,
                                                args.select or None))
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
