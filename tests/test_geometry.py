import math

import torch

from wmctta.config import BEVCfg
from wmctta.data.synthetic import DomainParams, SyntheticWorld
from wmctta.geometry import (BEVGrid, backproject, flying_pixels, ego_motion_from_camera_poses, occupancy_from_depth,
                             scale_intrinsics, se2_compose, se2_inverse, warp_occupancy)


def test_se2_compose_inverse_roundtrip():
    p = torch.tensor([[1.5, -0.3, 0.4]])
    q = torch.tensor([[2.0, 1.0, -0.2]])
    pq = se2_compose(p, q)
    back = se2_compose(se2_inverse(p), pq)
    assert torch.allclose(back, q, atol=1e-6)
    assert torch.allclose(se2_compose(p, se2_inverse(p)), torch.zeros(1, 3), atol=1e-6)


def _Ry(theta):
    c, s = math.cos(theta), math.sin(theta)
    return torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=torch.float64)


def test_ego_motion_from_camera_poses_left_turn_forward():
    T0 = torch.eye(4, dtype=torch.float64)
    T1 = torch.eye(4, dtype=torch.float64)
    yaw = math.radians(10)
    T1[:3, :3] = _Ry(-yaw)  # turning left: forward rotates towards -x (left) in the camera frame
    T1[:3, 3] = torch.tensor([-0.5, 0.0, 2.0])  # 2 m forward, 0.5 m to the left
    m = ego_motion_from_camera_poses(T0, T1)
    assert torch.allclose(m, torch.tensor([2.0, 0.5, yaw], dtype=torch.float64), atol=1e-9)
    # independent of where the world origin is
    W = torch.eye(4, dtype=torch.float64)
    W[:3, :3] = _Ry(0.7)
    W[:3, 3] = torch.tensor([10.0, -3.0, 4.0])
    assert torch.allclose(ego_motion_from_camera_poses(W @ T0, W @ T1), m, atol=1e-9)


def test_scale_intrinsics_pixel_centres():
    K = torch.tensor([[100.0, 100.0, 49.5, 29.5]])  # centre of a 100x60 image
    Ks = scale_intrinsics(K, 0.5, 0.5)  # 50x30 image
    assert torch.allclose(Ks, torch.tensor([[50.0, 50.0, 24.5, 14.5]]))


def _wall_scene(H=60, W=100, wall_z=10.0, cam_h=1.6):
    f = W / 2
    K = torch.tensor([[f, f, (W - 1) / 2, (H - 1) / 2]])
    v = torch.arange(H, dtype=torch.float32).view(H, 1).expand(H, W)
    depth = torch.where(v > (H - 1) / 2 + 0.5, cam_h * f / (v - (H - 1) / 2).clamp_min(1e-3), torch.full_like(v, 1000.0))
    u = torch.arange(W).view(1, W).expand(H, W)
    wall = (u >= 40) & (u < 60) & (depth > wall_z)
    depth = torch.where(wall, torch.full_like(depth, wall_z), depth)
    return depth.view(1, 1, H, W), K


def test_occupancy_wall_and_free_space():
    cfg = BEVCfg(x_max=20.0, y_min=-10.0, y_max=10.0, res=0.5)
    grid = BEVGrid(cfg)
    depth, K = _wall_scene()
    occ, obs = occupancy_from_depth(depth, K, grid)
    ix = int((10.0 - cfg.x_min) / cfg.res)
    iy = int((0.0 - cfg.y_min) / cfg.res)
    assert occ[0, ix, iy] == 1  # the wall at X=10 m, Y=0
    assert obs[0, ix - 6, iy] and occ[0, ix - 6, iy] == 0  # free road in front of it
    assert not obs[0, ix + 8, iy]  # behind the wall: unknown
    pts = backproject(depth, K, cfg.cam_height)
    ground = pts[0, :, 2].abs() < 1e-3
    assert ground.any()  # ground pixels back-project to height 0


def test_warp_translation_and_rotation():
    cfg = BEVCfg(x_max=20.0, y_min=-10.0, y_max=10.0, res=0.5)
    grid = BEVGrid(cfg)
    occ = torch.zeros(1, grid.nx, grid.ny)
    obs = torch.ones(1, grid.nx, grid.ny, dtype=torch.bool)
    ix, iy = int(8.0 / 0.5), int((0.0 + 10.0) / 0.5)  # cell centred at (8.25, 0.25) in the source frame
    occ[0, ix, iy] = 1
    # source frame is 2 m ahead of the target frame
    w, m = warp_occupancy(occ, obs, torch.tensor([[2.0, 0.0, 0.0]]), grid)
    nz = (w[0] > 0.5).nonzero()
    assert nz.tolist() == [[ix + 4, iy]]
    # source frame turned +90 deg and placed 5 m ahead: source (8.25, 0.25) -> target (4.75, 8.25)
    w, m = warp_occupancy(occ, obs, torch.tensor([[5.0, 0.0, math.pi / 2]]), grid)
    nz = (w[0] > 0.5).nonzero().tolist()
    assert nz == [[int(4.75 / 0.5), int((8.25 + 10) / 0.5)]]


def test_synthetic_renderer_matches_camera_model():
    world = SyntheticWorld(3, 96, 160)
    world.objects = []
    r = world.render(DomainParams.of("clear"))
    fx, fy, cx, cy = world.K
    v = 90
    expected = world.cam_h * fy / (v - cy)
    assert abs(r["depth"][v, 80] - expected) < 1e-6


def test_sky_at_max_depth_and_flying_pixels_make_no_obstacles():
    cfg = BEVCfg(x_max=20.0, y_min=-10.0, y_max=10.0, res=0.5, max_range=60.0)
    grid = BEVGrid(cfg)
    depth, K = _wall_scene()
    depth = torch.where(depth > 500, torch.full_like(depth, 80.0), depth)  # sky predicted at max_depth
    occ, _ = occupancy_from_depth(depth, K, grid)
    assert occ.sum() > 0 and occ[0, :, :].nonzero()[:, 0].min() >= int(9.5 / 0.5)  # only the wall
    # a blurred edge: one pixel half-way between wall (10 m) and background (80 m) is flagged
    d = torch.tensor([[[[10.0, 10.0, 45.0, 80.0, 80.0]] * 3]])
    fl = flying_pixels(d, 0.1)
    assert fl[0, 0, 1].tolist() == [False, False, True, False, False]


def test_point_transforms_are_inverse_and_match_ego_motion():
    from wmctta.geometry import points_to_next_frame, points_to_prev_frame

    ego = torch.tensor([2.0, 0.5, 0.3])  # frame t in frame t-1
    p = torch.tensor([[10.0, -1.0], [3.0, 4.0]])
    q = points_to_next_frame(p, ego.expand(2, 3))
    assert torch.allclose(points_to_prev_frame(q, ego.expand(2, 3)), p, atol=1e-6)
    # a static world point straight ahead, car drives 2 m forward without turning
    assert torch.allclose(points_to_next_frame(torch.tensor([10.0, 0.0]), torch.tensor([2.0, 0.0, 0.0])),
                          torch.tensor([8.0, 0.0]))
