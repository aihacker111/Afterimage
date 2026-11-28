import numpy as np
import torch

from wmctta.config import preset
from wmctta.data.synthetic import SyntheticStream
from wmctta.experts import SimulatedDepth, SimulatedDetector
from wmctta.losses import existence_loss, motion_loss, occupancy_loss
from wmctta.metrics import DetectionEvaluator, average_precision


def test_simulated_detector_degrades_with_weather_and_is_deterministic():
    cfg = preset("cpu_demo")
    det = SimulatedDetector(cfg.experts, seed=0)
    recall = {}
    for dom in ("clear", "night"):
        ev = DetectionEvaluator(cfg.num_classes)
        for frame, tgt in SyntheticStream(cfg.experts.img_h, cfg.experts.img_w, [(dom, 40)], seed=7):
            ev.add(det(frame).as_dict(), tgt.boxes, tgt.labels)
        recall[dom] = ev.compute()["AP50"]
    assert recall["clear"] > recall["night"] + 0.2
    f, _ = next(iter(SyntheticStream(cfg.experts.img_h, cfg.experts.img_w, [("fog", 1)], seed=7)))
    a, b = det(f), det(f)
    assert torch.equal(a.boxes, b.boxes) and torch.equal(a.scores, b.scores)


def test_simulated_depth_is_metric_and_clamps_sky():
    cfg = preset("cpu_demo")
    dep = SimulatedDepth(cfg.experts)
    f, t = next(iter(SyntheticStream(cfg.experts.img_h, cfg.experts.img_w, [("clear", 1)], seed=3)))
    d = dep(f)
    e = cfg.experts
    assert d.shape == (1, e.img_h // e.depth_stride, e.img_w // e.depth_stride)
    assert float(d.max()) <= e.max_depth + 1e-4
    g = torch.nn.functional.interpolate(t.depth[None], d.shape[-2:], mode="nearest")[0]
    m = g < 40
    assert float(((d[m] - g[m]).abs() / g[m]).median()) < 0.1


def test_perfect_detections_give_map_one():
    ev = DetectionEvaluator(3)
    gt = torch.tensor([[10, 10, 50, 50], [60, 60, 90, 100.0]])
    lab = torch.tensor([0, 2])
    ev.add({"boxes": gt.clone(), "scores": torch.tensor([0.9, 0.8]), "labels": lab}, gt, lab)
    r = ev.compute()
    assert abs(r["mAP"] - 1.0) < 1e-9 and r["per_class_AP"][1] is None


def test_average_precision_ranking():
    assert abs(average_precision(np.array([False, True]), np.array([0.9, 0.8]), 1) - 0.5) < 0.01
    assert average_precision(np.array([True, False]), np.array([0.9, 0.8]), 1) == 1.0
    assert average_precision(np.zeros(0, bool), np.zeros(0), 3) == 0.0


def test_masked_losses_are_per_sample():
    l = occupancy_loss(torch.zeros(2, 4, 4), torch.zeros(2, 4, 4), torch.tensor([True, False])[:, None, None].expand(2, 4, 4), 2.0)
    assert l.shape == (2,) and l[1] == 0 and l[0] > 0
    d = torch.zeros(2, 3, 2)
    t = torch.ones(2, 3, 2)
    m = torch.tensor([[True, False, False], [False, False, False]])
    assert torch.allclose(motion_loss(d, t, m), torch.tensor([1.0, 0.0]))
    e = existence_loss(torch.zeros(2, 3), torch.ones(2, 3), m)
    assert e[1] == 0 and abs(float(e[0]) - float(np.log(2))) < 1e-6


def test_ego_hood_is_ignored():
    import torch

    from wmctta.experts import Detections, drop_hood_boxes, mask_hood_depth

    H = 400  # hood band = bottom 24 px at hood_frac 0.06
    det = Detections(torch.tensor([[100., 380., 600., 399.],   # the hood itself -> dropped
                                   [10., 371., 60., 399.],     # small box low in the band -> dropped
                                   [200., 250., 400., 399.],   # a real close car reaching the bottom -> kept
                                   [300., 150., 340., 200.]]),  # far object -> kept
                     torch.tensor([.9, .8, .7, .6]), torch.tensor([3, 2, 1, 0]))
    kept = drop_hood_boxes(det, H, 0.06)
    assert kept.labels.tolist() == [1, 0] and len(kept) == 2
    assert drop_hood_boxes(det, H, 0.0) is det
    d = mask_hood_depth(torch.full((1, 100, 160), 5.0), 0.06)
    assert (d[0, 94:] == 0).all() and (d[0, :94] == 5.0).all()
