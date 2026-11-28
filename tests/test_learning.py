"""Learning path, evolution, guards and the hot path working together."""
import dataclasses

import torch

from wmctta.agent import Agent
from wmctta.data.synthetic import SyntheticStream
from wmctta.evolution import Decision, paired_decision
from wmctta.frame import Frame
from wmctta.learners import FrameCache, WorldModelLearner
from wmctta.memory import EpisodicMemory, RunningStats
from wmctta.run import run_online


def _stream(cfg, n=10, dom="clear", seed=0):
    return SyntheticStream(cfg.experts.img_h, cfg.experts.img_w, [(dom, n)], seed=seed)


def _caches(cfg, wm, n=10):
    """Real caches produced by the hot path (method `frozen` produces them without learning)."""
    cfg = cfg.override(['online.method="frozen"'])
    agent = Agent(cfg, wm)
    out = []
    agent._submit = lambda c: out.append(c)  # capture instead of learning
    agent.method = "fixed"
    for frame, _ in _stream(cfg, n):
        agent.step(frame)
    return out


def test_paired_decision_rules():
    win, mean, lcb, rel = paired_decision([0.1] * 20, [1.0] * 20, 0.25, 0.01, 2.0)
    assert win and rel > 0.01 and lcb > 0
    assert not paired_decision([0.05, -0.05] * 10, [1.0] * 20, 0.25, 0.01, 2.0)[0]
    assert not paired_decision([0.001] * 20, [1.0] * 20, 0.25, 0.01, 2.0)[0]


def test_nothing_learned_ever_sees_labels():
    names = {f.name for f in dataclasses.fields(FrameCache)}
    assert not names & {"boxes", "labels", "depth", "targets", "sim", "image"}
    assert "sim" in {f.name for f in dataclasses.fields(Frame)}  # only simulated experts read it


def test_targets_use_ego_motion_correctly(cfg, wm):
    learner = WorldModelLearner(cfg, wm, evolution=False)
    M, nx, ny = cfg.track.max_tracks, cfg.bev.nx, cfg.bev.ny
    base = dict(raster=torch.zeros(cfg.raster_channels, nx, ny), tracks=torch.zeros(M, cfg.track_feat_dim),
                track_mask=torch.zeros(M, dtype=torch.bool), occ=torch.zeros(nx, ny),
                observed=torch.ones(nx, ny, dtype=torch.bool))
    pos = torch.zeros(M, 2)
    pos[0] = torch.tensor([10.0, 1.0])
    c0 = FrameCache(**base, tids=[7], track_pos=pos, ego_prev=torch.zeros(3), index=0, seq="s")
    # car drives 2 m forward; the object is seen at X=9 in the new frame -> it moved +1 m in frame 0
    c1 = FrameCache(**base, tids=[7], track_pos=pos, ego_prev=torch.tensor([2.0, 0.0, 0.0]),
                    obs={7: (9.0, 1.0, 0.9)}, index=1, seq="s")
    lat = torch.zeros(wm.n_tokens() - M, cfg.core.d)
    s = learner._sample({"c": c0, "S_in": None, "lat": lat}, {"c": c1, "S_in": None, "lat": lat}, 1,
                        [c1.ego_prev])
    assert s["mot_mask"][0] and torch.allclose(s["mot_tgt"][0], torch.tensor([1.0, 0.0]))
    assert s["ex_mask"][0] and s["ex_tgt"][0] == 1.0
    c1.obs = {}
    c1.free = {7}
    s = learner._sample({"c": c0, "S_in": None, "lat": lat}, {"c": c1, "S_in": None, "lat": lat}, 1,
                        [c1.ego_prev])
    assert not s["mot_mask"][0] and s["ex_mask"][0] and s["ex_tgt"][0] == 0.0


def test_learner_updates_only_online_parameters(cfg, wm):
    learner = WorldModelLearner(cfg, wm, evolution=False)
    stem0 = [p.detach().clone() for p in learner.online.stem.parameters()]
    core0 = learner.online.core.banks[0].detach().clone()
    for c in _caches(cfg, wm, 6):
        learner.observe(c)
    assert learner.n_updates == 5  # one-frame delay
    assert all(torch.equal(a, b) for a, b in zip(stem0, learner.online.stem.parameters()))
    assert not torch.equal(core0, learner.online.core.banks[0])
    assert torch.isfinite(torch.tensor(learner.last["loss"]))


def test_delayed_horizons_and_sequence_break(cfg, wm):
    cfg.online.horizons = (1, 2)
    learner = WorldModelLearner(cfg, wm, evolution=False)
    cs = _caches(cfg, wm, 5)
    for c in cs[:4]:
        learner.observe(c)
    assert learner.n_updates == 3
    learner.observe(dataclasses.replace(cs[4], index=cs[4].index + 10))
    assert learner.n_updates == 3 and len(learner.history) == 1


def test_accept_and_rollback_keep_size_and_sync_ema(cfg, wm):
    learner = WorldModelLearner(cfg, wm, evolution=True)
    for c in _caches(cfg, wm, 4):
        learner.observe(c)
    n0 = sum(p.numel() for p in learner.online.parameters())
    tr = learner.evo.trials[0]
    old_genome = learner.online.core.genome
    with torch.no_grad():
        tr.bank.add_(0.01)
    info = learner._apply_decision(Decision("accept", tr, 0.1, 0.05, 0.1))
    assert learner.online.core.genome == tr.genome == learner.ema.core.genome
    assert torch.equal(learner.online.core.banks[tr.slot], tr.bank.detach())
    assert sum(p.numel() for p in learner.online.parameters()) == n0
    assert learner.evo.monitoring and len(learner.evo.trials) == 1 and learner.evo.trials[0].is_rollback
    assert info["decision"] == "accept"
    learner._apply_decision(Decision("rollback", learner.evo.trials[0], 0.1, 0.05, 0.1))
    assert learner.online.core.genome == old_genome


def test_guards_pass_on_source_and_recover_after_damage(cfg, wm):
    learner = WorldModelLearner(cfg, wm, evolution=False)
    for c in _caches(cfg, wm, 6):
        learner.observe(c)
    res = learner.guards.anchor_check(learner, learner.source, learner.recent_samples())
    assert res["ok"] and abs(res["ratio"] - 1.0) < 1e-6
    with torch.no_grad():  # wreck the shared core and the heads
        for b in learner.online.core.banks:
            b.add_(torch.randn_like(b) * 5)
        for p in learner.online.track_head.parameters():
            p.add_(torch.randn_like(p) * 5)
    assert not learner.guards.anchor_check(learner, learner.online, learner.recent_samples())["ok"]
    cfg.guard.max_failures = 1
    learner.guards.periodic(learner, cfg.guard.check_every)
    assert torch.equal(learner.online.core.banks[0], learner.source.core.banks[0])


def test_running_stats_and_memory():
    rs = RunningStats(0.1, warmup=5)
    for _ in range(50):
        rs.update(1.0 + 0.01 * torch.randn(()).item())
    assert rs.update(5.0) > 10
    mem = EpisodicMemory(2)
    mk = lambda v: {"x": torch.full((600,), v), "m": torch.ones(3, dtype=torch.bool)}  # noqa: E731
    mem.add(mk(1.0), 1, 3.0)
    mem.add(mk(2.0), 2, 4.0)
    mem.add(mk(3.0), 3, 1.0)  # less surprising than both: not kept
    assert sorted(it.surprise for it in mem.items) == [3.0, 4.0]
    mem.add(mk(4.0), 4, 9.0)
    b = mem.sample(2, "cpu")
    assert b["x"].dtype == torch.float32 and b["m"].dtype == torch.bool and b["x"].shape == (2, 600)
    assert mem.remove_since(2) == 1
    fifo = EpisodicMemory(2, fifo=True)
    for i in range(4):
        fifo.add(mk(float(i)), i, 0.0)
    assert [it.step for it in fifo.items] == [2, 3]


def test_hot_path_receives_published_weights(cfg, wm):
    cfg.online.method = "fixed"
    agent = Agent(cfg, wm)
    b0 = agent.hot.core.banks[0].detach().clone()
    for frame, _ in _stream(cfg, 6):
        out = agent.step(frame)
    assert not torch.equal(b0, agent.hot.core.banks[0])
    assert torch.equal(agent.hot.core.banks[0], agent.learner.online.core.banks[0])
    assert out.forecast.shape[0] == cfg.forecast.horizon


def test_all_methods_run_end_to_end(cfg, wm):
    for m in ("raw", "cv", "frozen", "fixed", "ours"):
        c = cfg.override([f'online.method="{m}"'])
        s = run_online(c, wm, SyntheticStream(64, 96, [("clear", 8), ("fog", 8)], transition=2), window=8,
                       log=lambda x: None)
        assert s["frames"] == 16 and len(s["windows"]) == 2
        if m == "raw":
            assert s["mAP"] == s["mAP_raw"]
