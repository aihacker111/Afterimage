"""The world model and its learning run on cfg.device (GPU); geometry and tracking stay on the CPU.
Skipped where no GPU is present: run `python -m pytest tests/test_device.py` on the GPU server."""
import pytest
import torch

from wmctta.agent import Agent
from wmctta.data.synthetic import SyntheticStream
from wmctta.pretrain import pretrain
from wmctta.world_model import WorldModel

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _stream(cfg, n, dom="clear", seed=0):
    return SyntheticStream(cfg.experts.img_h, cfg.experts.img_w, [(dom, n)], seed=seed)


@pytest.mark.parametrize("method", ["frozen", "fixed", "ours"])
def test_online_on_gpu(cfg, method):
    cfg = cfg.override(['device="cuda"', f'online.method="{method}"'])
    agent = Agent(cfg, WorldModel(cfg))
    assert next(agent.hot.parameters()).is_cuda
    for frame, _ in _stream(cfg, 12, "night"):
        out = agent.step(frame)
        assert not out.forecast.is_cuda and not out.fused.boxes.is_cuda
    if method != "frozen":
        assert agent.learner.n_updates > 0 and next(agent.learner.online.parameters()).is_cuda


def test_pretrain_on_gpu(cfg, tmp_path):
    cfg = cfg.override(['device="cuda"', "pretrain.frames=12", "pretrain.log_every=6", "pretrain.ckpt_every=12"])
    wm = pretrain(cfg, lambda k: _stream(cfg, 6, seed=k), str(tmp_path), log=lambda m: None, progress=False)
    assert next(wm.parameters()).is_cuda
    assert (tmp_path / "world_model.pt").exists()
