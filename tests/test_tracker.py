import math

import torch

from wmctta.config import preset
from wmctta.experts import Detections
from wmctta.geometry import BEVGrid
from wmctta.tracker import Lifted, TrackManager, build_raster, fuse, lift_detections, project_box


def _K(cfg):
    W, H = cfg.experts.img_w, cfg.experts.img_h
    return torch.tensor([W / 2, W / 2, (W - 1) / 2, (H - 1) / 2])


def _flat(cfg, value):
    e = cfg.experts
    return torch.full((1, e.img_h // e.depth_stride, e.img_w // e.depth_stride), value)


def test_project_then_lift_roundtrip():
    cfg = preset("cpu_demo")
    K = _K(cfg)
    pos, size = torch.tensor([15.0, -2.0]), torch.tensor([1.8, 1.5])
    box = project_box(pos, size, K, cfg.bev.cam_height, (cfg.experts.img_h, cfg.experts.img_w))
    det = Detections(box[None], torch.tensor([0.9]), torch.tensor([1]))
    lifted = lift_detections(det, _flat(cfg, 15.0), K, cfg.bev, cfg.experts.depth_stride)
    assert lifted.valid[0]
    assert torch.allclose(lifted.pos[0], pos, atol=0.3)
    assert torch.allclose(lifted.size[0], size, atol=0.3)


def _mk_det(cfg, positions, scores, label=1):
    K = _K(cfg)
    boxes = [project_box(torch.tensor(p), torch.tensor([1.8, 1.5]), K, cfg.bev.cam_height,
                         (cfg.experts.img_h, cfg.experts.img_w)) for p in positions]
    det = Detections(torch.stack(boxes), torch.tensor(scores), torch.full((len(boxes),), label))
    lifted = Lifted(torch.tensor(positions), torch.tensor([[1.8, 1.5]] * len(positions)),
                    torch.ones(len(positions), dtype=torch.bool))
    return det, lifted


def test_tracker_follows_moving_object_with_predicted_motion():
    cfg = preset("cpu_demo")
    tm = TrackManager(cfg)
    grid = BEVGrid(cfg.bev)
    occ, obs = torch.zeros(grid.nx, grid.ny), torch.zeros(grid.nx, grid.ny, dtype=torch.bool)
    K = _K(cfg)
    x = 10.0
    for t in range(6):
        if t:
            tm.advance(torch.zeros(3))
        det, lifted = _mk_det(cfg, [[x, 0.0]], [0.9])
        info = tm.step(det, lifted, occ, obs, K)
        tid = info.det_to_tid[0]
        # an oracle world model: object moves +4 m per frame (beyond the static gate of 3 m + 0.05 r)
        tm.set_predictions([tid], torch.tensor([[[x + 4.0 * (h + 1), 0.0] for h in range(cfg.forecast.horizon)]]),
                           torch.tensor([0.9]))
        x += 4.0
    assert len(tm.tracks) == 1 and tm.tracks[0].hits == 6


def test_fusion_boosts_persistent_tracks_and_coasts_missed_ones():
    cfg = preset("cpu_demo")
    tm = TrackManager(cfg)
    grid = BEVGrid(cfg.bev)
    occ, obs = torch.zeros(grid.nx, grid.ny), torch.zeros(grid.nx, grid.ny, dtype=torch.bool)
    K = _K(cfg)
    for _ in range(3):
        det, lifted = _mk_det(cfg, [[12.0, 0.0]], [0.6])
        info = tm.step(det, lifted, occ, obs, K)
        tm.set_predictions(list(info.det_to_tid.values()), torch.tensor([[[12.0, 0.0]] * cfg.forecast.horizon]),
                           torch.tensor([0.9]))
        tm.advance(torch.zeros(3))
    det, lifted = _mk_det(cfg, [[12.0, 0.0]], [0.6])
    info = tm.step(det, lifted, occ, obs, K)
    out = fuse(det, info, tm)
    assert float(out.scores[0]) > 0.6  # boosted: 1 - 0.4 * (1 - 0.5 * 0.9)
    assert math.isclose(float(out.scores[0]), 1 - 0.4 * (1 - 0.5 * 0.9), rel_tol=1e-5)
    tm.set_predictions(list(info.det_to_tid.values()), torch.tensor([[[12.0, 0.0]] * cfg.forecast.horizon]),
                       torch.tensor([0.9]))
    tm.advance(torch.zeros(3))
    empty = Detections.empty()
    info = tm.step(empty, Lifted(torch.zeros(0, 2), torch.zeros(0, 2), torch.zeros(0, dtype=torch.bool)), occ, obs, K)
    out = fuse(empty, info, tm)
    q = tm.tracks[0].quality  # 0.6: every match had score 0.6
    assert len(out) == 1 and math.isclose(float(out.scores[0]), 0.9 * q, rel_tol=1e-5)  # coasting box
    # depth now sees free space where the track should be: no coasting box
    tm.set_predictions([tm.tracks[0].tid], torch.tensor([[[12.0, 0.0]] * cfg.forecast.horizon]), torch.tensor([0.9]))
    tm.advance(torch.zeros(3))
    ix, iy, _ = grid.cell_index(torch.tensor([12.0]), torch.tensor([0.0]))
    obs[ix, iy] = True
    info = tm.step(empty, Lifted(torch.zeros(0, 2), torch.zeros(0, 2), torch.zeros(0, dtype=torch.bool)), occ, obs, K)
    assert len(fuse(empty, info, tm)) == 0 and tm.tracks[0].tid in info.free


def test_raster_channels():
    cfg = preset("cpu_demo")
    grid = BEVGrid(cfg.bev)
    det, lifted = _mk_det(cfg, [[10.0, 2.0]], [0.7], label=2)
    occ = torch.zeros(grid.nx, grid.ny)
    obs = torch.ones(grid.nx, grid.ny, dtype=torch.bool)
    r = build_raster(occ, obs, torch.zeros(grid.nx, grid.ny), det, lifted, grid, cfg.num_classes)
    assert r.shape == (cfg.raster_channels, grid.nx, grid.ny)
    ix, iy, _ = grid.cell_index(torch.tensor([10.0]), torch.tensor([2.0]))
    assert math.isclose(float(r[4 + 2, ix, iy]), 0.7, rel_tol=1e-6) and float(r[4 + 1].max()) == 0.0
    assert torch.equal(r[1], torch.ones_like(r[1]))  # all observed free


def test_one_object_one_track(cfg):
    """Several overlapping boxes on one object (car 0.9 + bus 0.6) start one track, not two."""
    import torch

    from wmctta.experts import Detections
    from wmctta.tracker import Lifted, TrackManager

    tm = TrackManager(cfg)
    K = torch.tensor([320.0, 320.0, 320.0, 192.0])
    occ = torch.zeros(cfg.bev.nx, cfg.bev.ny)
    det = Detections(torch.tensor([[300., 180., 340., 210.], [302., 181., 341., 212.]]),
                     torch.tensor([0.9, 0.6]), torch.tensor([1, 3]))
    lifted = Lifted(torch.tensor([[20.0, 0.0], [20.4, -0.1]]), torch.tensor([[2.0, 1.5], [2.0, 1.5]]),
                    torch.tensor([True, True]))
    for _ in range(3):
        tm.advance(torch.zeros(3))
        tm.step(det, lifted, occ, occ.bool(), K)
    assert len(tm.tracks) == 1 and tm.tracks[0].hits == 3
