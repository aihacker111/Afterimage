import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wmctta.config import preset  # noqa: E402
from wmctta.world_model import WorldModel  # noqa: E402


@pytest.fixture
def cfg():
    torch.manual_seed(0)
    return preset("test")


@pytest.fixture
def wm(cfg):
    return WorldModel(cfg)


def model_inputs(cfg, B=1, n_tracks=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    M = cfg.track.max_tracks
    raster = torch.rand(B, cfg.raster_channels, cfg.bev.nx, cfg.bev.ny, generator=g)
    tracks = torch.randn(B, M, cfg.track_feat_dim, generator=g)
    mask = torch.zeros(B, M, dtype=torch.bool)
    mask[:, :n_tracks] = True
    return raster, tracks, mask
