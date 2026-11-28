"""SHIFT loader on a tiny fake copy written in the documented layout."""
import io
import json
import math
import zipfile

import numpy as np
import torch
from PIL import Image

from wmctta.data.shift import ShiftSequences, decode_shift_depth


def _png_depth(meters: np.ndarray) -> bytes:
    v = np.round(meters / 1000.0 * 16777216.0).astype(np.int64)
    rgb = np.stack([v % 256, (v // 256) % 256, v // 65536], -1).astype(np.uint8)  # R, G, B
    buf = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(buf, "PNG")
    return buf.getvalue()


def _jpg(h=800, w=1280) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((h, w, 3), 120, np.uint8)).save(buf, "JPEG")
    return buf.getvalue()


def _make(tmp_path, n=4):
    img_zip, dep_zip = tmp_path / "img.zip", tmp_path / "depth.zip"
    frames = []
    with zipfile.ZipFile(img_zip, "w") as zi, zipfile.ZipFile(dep_zip, "w") as zd:
        for i in range(n):
            num = f"{i * 10:08d}"
            zi.writestr(f"seqA/{num}_img_front.jpg", _jpg())
            zd.writestr(f"seqA/{num}_depth_front.png", _png_depth(np.full((800, 1280), 12.5)))
            # camera moves 1 m forward per frame (camera z axis), camera-to-world pose
            frames.append({
                "name": f"{num}_img_front.jpg", "videoName": "seqA", "frameIndex": i,
                "intrinsics": {"focal": [640.0, 640.0], "center": [640.0, 400.0]},
                "extrinsics": {"location": [0.0, 0.0, float(i)], "rotation": [0.0, 0.0, 0.0]},
                "attributes": {"weather_coarse": "clear", "timeofday_coarse": "daytime"},
                "labels": [{"category": "car", "box2d": {"x1": 100, "y1": 200, "x2": 300, "y2": 400}},
                           {"category": "traffic sign", "box2d": {"x1": 0, "y1": 0, "x2": 5, "y2": 5}}],
            })
    ann = tmp_path / "det_2d.json"
    ann.write_text(json.dumps({"frames": frames}))
    return str(img_zip), str(dep_zip), str(ann)


def test_depth_decoding_roundtrip():
    d = np.array([[0.5, 12.25, 999.0]])
    assert np.allclose(decode_shift_depth(_png_depth(d)), d, atol=1e-3)


def test_stream(tmp_path):
    img, dep, ann = _make(tmp_path)
    seqs = ShiftSequences(img, ann, 64, 96, depth_root=dep)
    items = list(seqs)
    assert len(items) == 4
    f0, t0 = items[0]
    f1, _ = items[1]
    assert f0.image.shape == (3, 64, 96) and torch.equal(f0.ego_prev, torch.zeros(3))
    assert torch.allclose(f1.ego_prev, torch.tensor([1.0, 0.0, 0.0]), atol=1e-5)
    assert t0.labels.tolist() == [1]  # "traffic sign" ignored, car = class 1
    assert torch.allclose(t0.boxes, torch.tensor([[100 * 96 / 1280, 200 * 64 / 800, 300 * 96 / 1280, 400 * 64 / 800]]))
    assert abs(float(t0.depth.mean()) - 12.5) < 1e-3
    assert math.isclose(float(f0.K[0]), 640 * 96 / 1280, rel_tol=1e-6)
