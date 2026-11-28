"""Camera and bird's-eye-view (BEV) geometry. Nothing in this file is learned.

Conventions
-----------
* Camera frame (OpenCV): x right, y down, z forward. Depth maps hold planar depth z.
* BEV / ego frame of a time step: origin on the ground right below the camera,
  X forward, Y left, Z up. A BEV map is a tensor (..., nx, ny): rows index X, columns index Y.
* Ego motion `a = (dx, dy, dyaw)` is the pose of frame t+1 expressed in frame t
  (yaw positive = turning left, counter-clockwise seen from above).
* Intrinsics are packed as (fx, fy, cx, cy) with pixel centres at integer coordinates.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .config import BEVCfg

OCC, FREE, UNKNOWN = 0, 1, 2


# ----------------------------------------------------------------------------- intrinsics
def scale_intrinsics(K: torch.Tensor, sx: float, sy: float) -> torch.Tensor:
    """Intrinsics of an image resized by (sx, sy), pixel-centre convention."""
    fx, fy, cx, cy = K.unbind(-1)
    return torch.stack([fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5], -1)


def intrinsics_from_hfov(width: int, height: int, hfov_deg: float) -> torch.Tensor:
    f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return torch.tensor([f, f, (width - 1) / 2.0, (height - 1) / 2.0], dtype=torch.float32)


# ----------------------------------------------------------------------------- SE(2)
def se2_compose(p_ab: torch.Tensor, p_bc: torch.Tensor) -> torch.Tensor:
    """Pose of frame c in frame a, from pose of b in a and pose of c in b. Shapes (..., 3)."""
    dx, dy, th = p_ab.unbind(-1)
    ex, ey, ph = p_bc.unbind(-1)
    c, s = torch.cos(th), torch.sin(th)
    return torch.stack([dx + c * ex - s * ey, dy + s * ex + c * ey, th + ph], -1)


def se2_inverse(p: torch.Tensor) -> torch.Tensor:
    dx, dy, th = p.unbind(-1)
    c, s = torch.cos(th), torch.sin(th)
    return torch.stack([-(c * dx + s * dy), -(-s * dx + c * dy), -th], -1)


def ego_motion_from_camera_poses(T_wc_t: torch.Tensor, T_wc_t1: torch.Tensor) -> torch.Tensor:
    """(dx, dy, dyaw) of camera t+1 in BEV frame t, from 4x4 camera-to-world matrices.

    Works for any world convention because only the relative motion is used."""
    T_rel = torch.linalg.inv(T_wc_t) @ T_wc_t1  # pose of cam t+1 in cam t
    t = T_rel[..., :3, 3]
    f = T_rel[..., :3, :3] @ torch.tensor([0.0, 0.0, 1.0], dtype=T_rel.dtype, device=T_rel.device)
    dx = t[..., 2]
    dy = -t[..., 0]
    yaw = torch.atan2(-f[..., 0], f[..., 2])
    return torch.stack([dx, dy, yaw], -1)


# ----------------------------------------------------------------------------- BEV grid
class BEVGrid:
    def __init__(self, cfg: BEVCfg):
        self.cfg = cfg
        self.nx, self.ny = cfg.nx, cfg.ny

    def cell_index(self, X: torch.Tensor, Y: torch.Tensor):
        ix = torch.floor((X - self.cfg.x_min) / self.cfg.res).long()
        iy = torch.floor((Y - self.cfg.y_min) / self.cfg.res).long()
        valid = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return ix, iy, valid

    def centers(self, device=None, dtype=torch.float32):
        c = self.cfg
        xs = c.x_min + (torch.arange(self.nx, device=device, dtype=dtype) + 0.5) * c.res
        ys = c.y_min + (torch.arange(self.ny, device=device, dtype=dtype) + 0.5) * c.res
        return torch.meshgrid(xs, ys, indexing="ij")  # (nx, ny) each

    def normalized(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """grid_sample coordinates (align_corners=False) for metric points; last dim = (y, x)."""
        c = self.cfg
        gx = 2.0 * (Y - c.y_min) / (c.y_max - c.y_min) - 1.0  # width axis = Y
        gy = 2.0 * (X - c.x_min) / (c.x_max - c.x_min) - 1.0  # height axis = X
        return torch.stack([gx, gy], -1)


def backproject(depth: torch.Tensor, K: torch.Tensor, cam_height: float) -> torch.Tensor:
    """depth (B,1,h,w) with intrinsics K (B,4) *at this resolution* -> points (B,h*w,3) in BEV frame."""
    B, _, h, w = depth.shape
    v, u = torch.meshgrid(torch.arange(h, device=depth.device, dtype=depth.dtype),
                          torch.arange(w, device=depth.device, dtype=depth.dtype), indexing="ij")
    fx, fy, cx, cy = (K[:, i].view(B, 1, 1) for i in range(4))
    z = depth[:, 0]
    xc = (u - cx) / fx * z
    yc = (v - cy) / fy * z
    pts = torch.stack([z, -xc, cam_height - yc], -1)
    return pts.reshape(B, h * w, 3)


def flying_pixels(depth: torch.Tensor, tol: float) -> torch.Tensor:
    """Pixels whose depth lies strictly between a nearer and a farther neighbour (3x3).

    Upsampled or blurred depth maps interpolate across object boundaries; back-projected, these
    pixels float in empty space between the object and the background. Pixels on the object
    (nearest) or on the background (farthest) side of an edge are kept."""
    if tol <= 0:
        return torch.zeros_like(depth, dtype=torch.bool)
    mx = F.max_pool2d(depth, 3, 1, 1)
    mn = -F.max_pool2d(-depth, 3, 1, 1)
    return (mn < depth * (1 - tol)) & (mx > depth * (1 + tol))


@torch.no_grad()
def occupancy_from_depth(depth: torch.Tensor, K: torch.Tensor, grid: BEVGrid):
    """Geometric current map from a depth map.

    Returns occ (B,nx,ny) in {0,1} and observed (B,nx,ny) bool. A cell is occupied when an
    obstacle-height point falls in it; free when ground is seen in it or a ray to a ground /
    obstacle point passes through it (2D ray carving); unknown otherwise.
    Note: 2D carving can call a cell under a ray free although a low object hides below the
    ray. This is the usual BEV approximation; obstacles hit directly still win over free.
    """
    c = grid.cfg
    B = depth.shape[0]
    pts = backproject(depth, K, c.cam_height)
    X, Y, Z = pts.unbind(-1)
    d = depth.reshape(B, -1)
    ok = (d > 0) & (d < c.max_range) & ~flying_pixels(depth, c.flying_tol).reshape(B, -1)
    ground = ok & (Z <= c.z_ground)
    obst = ok & (Z > c.z_ground) & (Z < c.z_max)
    n_cells = grid.nx * grid.ny
    bidx = torch.arange(B, device=depth.device).view(B, 1)

    def scatter(mask, Xs, Ys):
        ix, iy, valid = grid.cell_index(Xs, Ys)
        m = mask & valid
        flat = (bidx.expand_as(ix) * n_cells + ix * grid.ny + iy)[m]
        return torch.bincount(flat, minlength=B * n_cells).view(B, grid.nx, grid.ny) > 0

    occ = scatter(obst, X, Y)
    free = scatter(ground, X, Y)
    # Free space up to the farthest ground / obstacle point of each image column, stopping one cell
    # short of it. Every pixel of a column lies on the same BEV bearing, so this is ray carving done
    # per column: dense at any range, without the gaps that sampling points along rays leaves.
    w = depth.shape[-1]
    r = torch.sqrt(X ** 2 + Y ** 2)
    col = torch.arange(w, device=depth.device).repeat(depth.shape[-2]).expand(B, -1)  # (B,P) column of each pixel
    reach = torch.where(ground | obst, r - c.res, torch.zeros_like(r))
    r_free = torch.zeros(B, w, device=depth.device, dtype=depth.dtype).scatter_reduce(1, col, reach, reduce="amax")
    Xc, Yc = grid.centers(depth.device, depth.dtype)
    fx, cx = K[:, 0].view(B, 1, 1), K[:, 2].view(B, 1, 1)
    u = torch.round(cx - fx * Yc / Xc.clamp_min(1e-6)).long()  # (B,nx,ny) image column of each cell
    inside = (u >= 0) & (u < w) & (Xc > 0)
    lim = torch.gather(r_free, 1, u.clamp(0, w - 1).view(B, -1)).view(B, grid.nx, grid.ny)
    free = free | (inside & (torch.sqrt(Xc ** 2 + Yc ** 2) <= lim))
    free = free & ~occ
    observed = occ | free
    return occ.float(), observed


@torch.no_grad()
def point_counts(depth: torch.Tensor, K: torch.Tensor, grid: BEVGrid) -> torch.Tensor:
    """Number of valid back-projected depth points per BEV cell (B,nx,ny)."""
    c = grid.cfg
    B = depth.shape[0]
    X, Y, Z = backproject(depth, K, c.cam_height).unbind(-1)
    d = depth.reshape(B, -1)
    ok = (d > 0) & (d < c.max_range) & (Z < c.z_max) & ~flying_pixels(depth, c.flying_tol).reshape(B, -1)
    ix, iy, valid = grid.cell_index(X, Y)
    m = ok & valid
    n_cells = grid.nx * grid.ny
    bidx = torch.arange(B, device=depth.device).view(B, 1).expand_as(ix)
    flat = (bidx * n_cells + ix * grid.ny + iy)[m]
    return torch.bincount(flat, minlength=B * n_cells).view(B, grid.nx, grid.ny).float()


def occupancy_onehot(occ: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """(B,nx,ny) -> (B,3,nx,ny) channels occupied / free / unknown."""
    o = occ * observed.float()
    fr = (1 - occ) * observed.float()
    un = 1 - observed.float()
    return torch.stack([o, fr, un], 1)


def warp_bev(maps: torch.Tensor, pose_src_in_tgt: torch.Tensor, grid: BEVGrid, mode: str = "nearest"):
    """Resample BEV maps defined in a source frame into a target frame.

    maps (B,C,nx,ny); pose_src_in_tgt (B,3) = pose of the source frame expressed in the target
    frame. Cells that fall outside the source map get zeros (use a mask channel to track them)."""
    B = maps.shape[0]
    Xt, Yt = grid.centers(maps.device, maps.dtype)
    Xt = Xt.unsqueeze(0).expand(B, -1, -1)
    Yt = Yt.unsqueeze(0).expand(B, -1, -1)
    dx, dy, th = (pose_src_in_tgt[:, i].view(B, 1, 1) for i in range(3))
    px, py = Xt - dx, Yt - dy
    c, s = torch.cos(th), torch.sin(th)
    Xs = c * px + s * py  # R(-th) applied
    Ys = -s * px + c * py
    g = grid.normalized(Xs, Ys)
    return F.grid_sample(maps, g, mode=mode, padding_mode="zeros", align_corners=False)


def warp_occupancy(occ: torch.Tensor, observed: torch.Tensor, pose_src_in_tgt: torch.Tensor, grid: BEVGrid):
    stacked = torch.stack([occ, observed.float()], 1)
    w = warp_bev(stacked, pose_src_in_tgt, grid, mode="nearest")
    return w[:, 0], w[:, 1] > 0.5


def points_to_next_frame(p: torch.Tensor, ego: torch.Tensor) -> torch.Tensor:
    """BEV points (...,2) in frame t-1 -> frame t, with ego = pose of frame t in frame t-1 (...,3)."""
    dx, dy, th = ego[..., 0:1], ego[..., 1:2], ego[..., 2:3]
    px, py = p[..., 0:1] - dx, p[..., 1:2] - dy
    c, s = torch.cos(th), torch.sin(th)
    return torch.cat([c * px + s * py, -s * px + c * py], -1)


def points_to_prev_frame(p: torch.Tensor, ego: torch.Tensor) -> torch.Tensor:
    """Inverse of `points_to_next_frame`: frame t -> frame t-1."""
    dx, dy, th = ego[..., 0:1], ego[..., 1:2], ego[..., 2:3]
    c, s = torch.cos(th), torch.sin(th)
    x, y = p[..., 0:1], p[..., 1:2]
    return torch.cat([c * x - s * y + dx, s * x + c * y + dy], -1)
