"""Download helpers on a tiny fake SHIFT video split (no network)."""
import importlib.util
import json
import os
import tarfile

import numpy as np
import pytest

from wmctta.data.shift import ShiftAnnotations, ShiftSequences, build_annotation_index, resolve_shift_dir

cv2 = pytest.importorskip("cv2")
spec = importlib.util.spec_from_file_location(
    "dl", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "download.py"))
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)

DOMAINS = {"seq-a": ("clear", "daytime"), "seq-b": ("foggy", "daytime"), "seq-c": ("clear", "night")}


def _video(path, n=4, size=(96, 64)):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    if not w.isOpened():
        pytest.skip("OpenCV cannot write mp4 here")
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), 40 * i, np.uint8))
    w.release()


def _fake_split(tmp_path, split="val"):
    root = str(tmp_path / "shift")
    (d,) = dl.shift_view_dirs(root, "discrete", "videos", [split], "front")
    os.makedirs(d)
    frames = []
    with tarfile.open(os.path.join(d, "img.tar"), "w") as tf:
        for seq, (w, t) in DOMAINS.items():
            _video(str(tmp_path / f"{seq}.mp4"))
            tf.add(str(tmp_path / f"{seq}.mp4"), arcname=f"{seq}.mp4")
            frames += [{"name": f"{i:08d}_img_front.jpg", "videoName": seq, "frameIndex": i,
                        "attributes": {"weather_coarse": w, "timeofday_coarse": t},
                        "labels": [{"category": "car", "box2d": {"x1": 1, "y1": 2, "x2": 30, "y2": 40}, "id": "x"}]}
                       for i in range(4)]
    with open(os.path.join(d, "det_2d.json"), "w") as f:
        json.dump({"frames": frames}, f)
    return root, d


def test_index_matches_whole_file(tmp_path):
    _, d = _fake_split(tmp_path)
    idx = build_annotation_index(os.path.join(d, "det_2d.json"), str(tmp_path / "idx"))
    a, b = ShiftAnnotations(idx), ShiftAnnotations(os.path.join(d, "det_2d.json"))
    assert a.sequences() == b.sequences() == sorted(DOMAINS)
    assert a.frames("seq-b") == b.frames("seq-b") and len(a.frames("seq-b")) == 4
    assert a.meta["seq-c"]["attributes"]["timeofday_coarse"] == "night"


def test_prepare_split_extracts_only_selected_videos(tmp_path):
    root, d = _fake_split(tmp_path, "train")
    out = dl.download_shift(root, "discrete", "videos", ["train"], "front", [], skip_fetch=True,
                            select="clear/daytime")
    entry = out["discrete/videos/train/front"]
    assert sorted(os.listdir(os.path.join(d, "videos"))) == ["seq-a.mp4"]
    r = resolve_shift_dir(d)
    assert r["img_root"] == entry["img_root"].rstrip("/") and r["ann"].endswith("ann_index")
    seqs = ShiftSequences(r["img_root"], r["ann"], 32, 48, view=r["view"])
    assert seqs.seqs == ["seq-a"]  # only sequences whose video is on disk
    items = list(seqs)
    assert len(items) == 4 and items[0][0].image.shape == (3, 32, 48)
    assert float(items[3][0].image.mean()) > float(items[0][0].image.mean())  # decoded in order
    assert items[0][1].labels.tolist() == [1]


def test_val_stream_is_ordered_by_domain(tmp_path):
    root, d = _fake_split(tmp_path, "val")
    dl.download_shift(root, "discrete", "videos", ["val"], "front", [], skip_fetch=True, select=None)
    r = resolve_shift_dir(d)
    seqs = ShiftSequences(r["img_root"], r["ann"], 32, 48)
    order = seqs.ordered_by_domain(per_domain=1)
    assert [seqs.domain_of(s) for s in order] == ["clear/daytime", "foggy/daytime", "clear/night"]
    s2 = ShiftSequences(r["img_root"], r["ann"], 32, 48, sequences=order)
    frames = [f for f, _ in s2]
    assert [f.seq for f in frames[::4]] == order and frames[5].index == 1
