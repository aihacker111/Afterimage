"""Download helpers on a tiny fake SHIFT video split (no network)."""
import importlib.util
import json
import os
import tarfile

import numpy as np
import pytest

from wmctta.data.shift import ShiftSequences, resolve_shift_dir

cv2 = pytest.importorskip("cv2")
spec = importlib.util.spec_from_file_location(
    "dl", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "download.py"))
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)


def _video(path, n=4, size=(96, 64)):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    if not w.isOpened():
        pytest.skip("OpenCV cannot write mp4 here")
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), 40 * i, np.uint8))
    w.release()


def test_layout_decompress_and_read(tmp_path):
    root = str(tmp_path / "shift")
    (d,) = dl.shift_view_dirs(root, "continuous/1x", "videos", ["val"], "front")
    assert d.endswith(os.path.join("continuous", "videos", "1x", "val", "front"))
    os.makedirs(d)
    _video(str(tmp_path / "abc-123.mp4"))
    with tarfile.open(os.path.join(d, "img.tar"), "w") as tf:
        tf.add(str(tmp_path / "abc-123.mp4"), arcname="abc-123.mp4")
    frames = [{"name": f"{i:08d}_img_front.jpg", "videoName": "abc-123", "frameIndex": i,
               "attributes": {"weather_coarse": "clear", "timeofday_coarse": "daytime"}, "labels": []}
              for i in range(4)]
    with open(os.path.join(d, "det_2d.json"), "w") as f:
        json.dump({"frames": frames}, f)
    out = dl.download_shift(root, "continuous/1x", "videos", ["val"], "front", ["img", "det_2d"], skip_fetch=True)
    entry = out["continuous/1x/videos/val/front"]
    assert os.path.isfile(os.path.join(d, "img", "abc-123", "00000003_img_front.jpg"))
    r = resolve_shift_dir(d)
    assert r["img_root"] == entry["img_root"] and r["depth_root"] is None and r["view"] == "front"
    seqs = ShiftSequences(r["img_root"], r["ann"], 32, 48, view=r["view"])
    assert seqs.sequences_where("clear", "daytime") == ["abc-123"]
    items = list(seqs)
    assert len(items) == 4 and items[0][0].image.shape == (3, 32, 48)
    assert float(items[3][0].image.mean()) > float(items[0][0].image.mean())  # frames kept in order
