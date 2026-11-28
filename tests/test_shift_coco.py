"""SHIFT -> COCO export for fine-tuning RF-DETR, and the downloads.json switch."""
import importlib.util
import json
import os
import zipfile

from test_shift_loader import _jpg

from wmctta.data.shift import ShiftSequences
from wmctta.data.shift_coco import COCO_NAMES, build_coco_dataset, split_sequences


def _fake(tmp_path):
    img_zip = tmp_path / "img.zip"
    frames = []
    seqs = {f"s{k}": ("clear", "daytime") for k in range(6)}
    seqs |= {"fog0": ("foggy", "daytime"), "n0": ("clear", "night")}
    with zipfile.ZipFile(img_zip, "w") as zi:
        for seq, (wea, tod) in seqs.items():
            for i in range(6):
                num = f"{i:08d}"
                zi.writestr(f"{seq}/{num}_img_front.jpg", _jpg(80, 128))
                frames.append({"name": f"{num}_img_front.jpg", "videoName": seq, "frameIndex": i,
                               "intrinsics": {"focal": [640.0, 640.0], "center": [640.0, 400.0]},
                               "attributes": {"weather_coarse": wea, "timeofday_coarse": tod},
                               "labels": [
                                   {"category": "pedestrian", "box2d": {"x1": 100, "y1": 200, "x2": 160, "y2": 400}},
                                   {"category": "bus", "box2d": {"x1": 0, "y1": 0, "x2": 5, "y2": 5}}]})
    ann = tmp_path / "det_2d.json"
    ann.write_text(json.dumps({"frames": frames}))
    return ShiftSequences(str(img_zip), str(ann), 64, 96)


def test_export_source_domain_only(tmp_path):
    out = tmp_path / "coco"
    meta = build_coco_dataset(_fake(tmp_path), str(out), stride=2, eval_stride=3, holdout=0.3, log=lambda m: None)
    used = sum(meta["splits"].values(), [])
    assert sorted(used) == [f"s{k}" for k in range(6)]  # no fog, no night
    assert not set(meta["splits"]["train"]) & set(meta["splits"]["valid"] + meta["splits"]["test"])
    tr = json.load(open(out / "train" / "_annotations.coco.json"))
    assert len(tr["images"]) == 3 * len(meta["splits"]["train"])  # frames 0, 2, 4
    cats = {c["id"]: c["name"] for c in tr["categories"]}
    assert cats[0] == "road-users" and [cats[k + 1] for k in range(6)] == list(COCO_NAMES)
    a = tr["annotations"][0]
    assert cats[a["category_id"]] == "person"  # SHIFT "pedestrian" is exported with the COCO name
    assert len(tr["annotations"]) == len(tr["images"])  # the 5x5 px bus is below 2 px after resizing
    assert abs(a["bbox"][2] - 60 * 96 / 1280) < 0.01
    assert all(os.path.exists(out / "train" / im["file_name"]) for im in tr["images"])
    for split in ("valid", "test"):
        assert json.load(open(out / split / "_annotations.coco.json"))["images"]


def test_split_is_deterministic():
    seqs = [f"q{k}" for k in range(40)]
    a, b = split_sequences(seqs, 0.1, seed=3), split_sequences(list(reversed(seqs)), 0.1, seed=3)
    assert a == b and len(a["valid"]) + len(a["test"]) == 4


def test_record_and_switch_back(tmp_path):
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "finetune_rfdetr.py")
    spec = importlib.util.spec_from_file_location("ft", path)
    ft = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ft)
    m = tmp_path / "downloads.json"
    old = ['experts.rfdetr_size="medium"', 'experts.rfdetr_weights="/w/coco.pth"', 'experts.da3_path="/w/da3"']
    m.write_text(json.dumps({"shift": {}, "set": old}))
    ft.record_weights(str(m), "/runs/best.pth", "medium")
    s = json.load(open(m))["set"]
    assert 'experts.rfdetr_weights="/runs/best.pth"' in s and 'experts.da3_path="/w/da3"' in s
    ft.record_weights(str(m), "/runs/best2.pth", "medium")  # a second run keeps the COCO weights remembered
    ft.use_coco(str(m))
    s = json.load(open(m))["set"]
    assert 'experts.rfdetr_weights="/w/coco.pth"' in s and len(s) == 3
