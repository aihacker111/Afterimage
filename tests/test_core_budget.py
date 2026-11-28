import random

import pytest
import torch

from wmctta.config import OPERATORS, preset
from wmctta.core import operators as ops
from wmctta.core.genome import SlotGene, full_mask, genome_from_json, genome_to_json, mutate
from wmctta.world_model import WorldModel

from conftest import model_inputs


def _core_inputs(cfg, wm):
    raster, tracks, mask = model_inputs(cfg)
    g_tok, grid = wm.stem(raster)
    tok = torch.cat([g_tok, wm.track_enc(tracks)], 1)
    key_mask = torch.cat([torch.ones(1, g_tok.shape[1], dtype=torch.bool), mask], 1)
    return tok.detach(), grid, key_mask


@pytest.mark.parametrize("name", ["test", "cpu_demo", "paper"])
def test_core_budget_is_exact_and_fits_every_operator(name):
    cfg = preset(name)
    core = WorldModel(cfg).core
    assert cfg.core.core_budget - cfg.core.n_slots < core.param_count() <= cfg.core.core_budget
    for op in OPERATORS:
        assert ops.layout_numel(core.layout(op)) <= core.P


def test_paper_world_model_is_within_the_agreed_range():
    rep = WorldModel(preset("paper")).budget_report()
    assert 2.5e6 <= rep["total"] <= 5e6
    assert rep["shared_core"] == 2_000_000


def test_mutations_never_change_size_and_always_run(cfg, wm):
    rng = random.Random(0)
    raster, tracks, mask = model_inputs(cfg)
    n0 = sum(p.numel() for p in wm.parameters())
    g = wm.core.genome
    for _ in range(60):
        g, k, kind = mutate(g, rng, cfg.core, cfg.evo)
        assert all(s.src <= i for i, s in enumerate(g))
        with torch.no_grad():
            wm.core.banks[k].copy_(wm.core.fresh_bank(g[k].op))
        wm.core.set_genome(g)
        out = wm.step(raster, tracks, mask, None, torch.zeros(1, 3))
        assert torch.isfinite(out.z_grid).all() and torch.isfinite(out.fc_logits).all()
        assert sum(p.numel() for p in wm.parameters()) == n0


@pytest.mark.parametrize("op", [o for o in OPERATORS if o != "skip"])
def test_fresh_slot_starts_as_identity(cfg, wm, op):
    tok, grid, key_mask = _core_inputs(cfg, wm)
    ego = torch.zeros(1, 3)
    k = 1
    skip_g, new_g = list(wm.core.genome), list(wm.core.genome)
    skip_g[k] = SlotGene("skip", k, full_mask(cfg.core.d))
    new_g[k] = SlotGene(op, k, full_mask(cfg.core.d))
    with torch.no_grad():
        z_skip, _ = wm.core(tok, grid, None, ego, genome=tuple(skip_g), key_mask=key_mask)
        z_new, _ = wm.core(tok, grid, None, ego, genome=tuple(new_g), banks={k: wm.core.fresh_bank(op)},
                           key_mask=key_mask)
    assert torch.allclose(z_skip, z_new, atol=1e-6)


def test_padded_tracks_do_not_influence_real_tokens(cfg, wm):
    raster, tracks, mask = model_inputs(cfg, n_tracks=2)
    with torch.no_grad():
        a = wm.step(raster, tracks, mask, None, torch.zeros(1, 3))
        tracks2 = tracks.clone()
        tracks2[:, 2:] = torch.randn_like(tracks2[:, 2:]) * 10  # change only padded slots
        b = wm.step(raster, tracks2, mask, None, torch.zeros(1, 3))
    assert torch.allclose(a.z_grid, b.z_grid, atol=1e-5)
    assert torch.allclose(a.track_delta[:, :2], b.track_delta[:, :2], atol=1e-5)
    assert torch.allclose(a.state, b.state, atol=1e-5)


def test_bank_override_does_not_touch_main_weights(cfg, wm):
    tok, grid, key_mask = _core_inputs(cfg, wm)
    before = wm.core.banks[0].detach().clone()
    other = torch.nn.Parameter(wm.core.banks[0].detach().clone() + 0.1)
    z, _ = wm.core(tok, grid, None, torch.zeros(1, 3), banks={0: other}, key_mask=key_mask)
    z.sum().backward()
    assert other.grad is not None
    assert wm.core.banks[0].grad is None
    assert torch.equal(before, wm.core.banks[0].detach())


def test_genome_json_roundtrip(wm):
    g = wm.core.genome
    assert genome_from_json(genome_to_json(g)) == g


def test_flops_ceiling_counts_attention_quadratically(wm):
    g = wm.core.genome
    assert wm.core.flops(g, 64) > 2 * wm.core.flops(g, 16)
