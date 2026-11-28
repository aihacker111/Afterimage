"""Hot path + learning path.

Hot path, every frame (never waits for learning):
    image -> RF-DETR (frozen) -> boxes ┐
          -> DA3 (frozen)     -> depth ┴> BEV map + lifted boxes -> tracker (association with the
             world model's predicted positions) -> fusion -> output boxes
          -> world model (core + heads) -> next positions / existence of tracks, occupancy t+1..t+H
Learning path (sync for experiments, or a background thread):
    FrameCache (BEV raster, track tokens, observations) -> updates its own copy of the world model
    -> publishes weights and structure into the hot-path copy.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field

import torch

from .config import Config
from .experts import Detections, build_experts, drop_hood_boxes, mask_hood_depth
from .frame import Frame
from .geometry import BEVGrid, occupancy_from_depth, point_counts, scale_intrinsics
from .learners import BaseLearner, FrameCache, build_learner
from .tracker import TrackManager, build_raster, fuse, lift_detections
from .world_model import WorldModel


@dataclass
class Output:
    raw: Detections  # what the detector said
    fused: Detections  # what the system outputs
    depth: torch.Tensor  # (1,hd,wd) metres (expert)
    occupancy: torch.Tensor  # (nx,ny) current map {0,1}
    observed: torch.Tensor  # (nx,ny) bool
    forecast: torch.Tensor  # (H,nx,ny) occupancy probabilities t+1..t+H in frame t
    n_tracks: int = 0
    timings_ms: dict = field(default_factory=dict)


class Agent:
    def __init__(self, cfg: Config, source: WorldModel, detector=None, depth=None, learner: BaseLearner | None = None):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        if detector is None or depth is None:
            d0, d1 = build_experts(cfg.experts, cfg.device, cfg.seed)
            detector, depth = detector or d0, depth or d1
        self.detector, self.depth_expert = detector, depth
        self.learner = learner or build_learner(cfg, source.to(self.device))
        self.hot = self.learner.deploy_model().clone().eval()
        self.hot.requires_grad_(False)
        self.method = cfg.online.method
        self.tracker = TrackManager(cfg)
        self.grid = BEVGrid(cfg.bev)
        self.S_hot = None
        self.prev: tuple[str, int] | None = None
        self.lock = threading.Lock()
        self.n_learned = self.n_dropped = 0
        self.learn_ms: list[float] = []
        self._q: queue.Queue | None = None
        self._thread: threading.Thread | None = None
        if not cfg.online.sync and self.method in ("fixed", "ours"):
            self._q = queue.Queue()
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    @property
    def uses_world_model(self) -> bool:
        return self.method not in ("raw", "cv")

    # ------------------------------------------------------------------ learning path
    def _learn(self, cache: FrameCache) -> None:
        t0 = time.perf_counter()
        with torch.enable_grad():  # the sync path is called from inside the no-grad hot path
            self.learner.observe(cache)
        self.n_learned += 1
        if self.n_learned % self.cfg.online.publish_every == 0:
            with self.lock:
                self.hot.copy_from(self.learner.deploy_model())
        self.learn_ms.append((time.perf_counter() - t0) * 1e3)

    def _worker(self) -> None:
        while True:
            cache = self._q.get()
            if cache is None:
                break
            self._learn(cache)

    def _submit(self, cache: FrameCache) -> None:
        if self.method not in ("fixed", "ours"):
            return
        if self._q is None:
            self._learn(cache)
            return
        while self._q.qsize() >= self.cfg.online.max_queue:  # overloaded: skip learning, never the car
            try:
                self._q.get_nowait()
                self.n_dropped += 1
            except queue.Empty:
                break
        self._q.put(cache)

    def close(self) -> None:
        if self._thread is not None:
            self._q.put(None)
            self._thread.join()
            self._thread = None

    def drain(self) -> None:
        if self._q is not None:
            while not self._q.empty():
                time.sleep(0.01)

    # ------------------------------------------------------------------ hot path
    def _static_forecast(self, occ: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        fc = self.cfg.forecast
        p = torch.where(obs, torch.where(occ > 0.5, torch.tensor(fc.prior_occ), torch.tensor(fc.prior_free)),
                        torch.tensor(fc.prior_unknown))
        return torch.sigmoid(p).unsqueeze(0).expand(fc.horizon, -1, -1)

    @torch.no_grad()
    def step(self, frame: Frame) -> Output:
        cfg = self.cfg
        new_seq = self.prev is None or self.prev != (frame.seq, frame.index - 1)
        self.prev = (frame.seq, frame.index)
        if new_seq:
            self.tracker.reset()
            self.S_hot = None
        else:
            self.tracker.advance(frame.ego_prev)
        t0 = time.perf_counter()
        det = drop_hood_boxes(self.detector(frame), cfg.experts.img_h, cfg.experts.hood_frac)
        depth = mask_hood_depth(self.depth_expert(frame), cfg.experts.hood_frac)
        t1 = time.perf_counter()
        st = cfg.experts.depth_stride
        Kd = scale_intrinsics(frame.K[None], depth.shape[-1] / cfg.experts.img_w, depth.shape[-2] / cfg.experts.img_h)
        occ, obs = occupancy_from_depth(depth[None], Kd, self.grid)
        occ, obs = occ[0], obs[0]
        lifted = lift_detections(det, depth, frame.K, cfg.bev, st)
        n_tracks = 0
        cache = None
        if self.method == "raw":
            fused, forecast = det, self._static_forecast(occ, obs)
        else:
            info = self.tracker.step(det, lifted, occ, obs, frame.K)
            fused = fuse(det, info, self.tracker)
            n_tracks = len(self.tracker.tracks)
            if self.uses_world_model:
                counts = point_counts(depth[None], Kd, self.grid)[0]
                raster = build_raster(occ, obs, counts, det, lifted, self.grid, cfg.num_classes)
                feats, mask, tids, pos = self.tracker.features(cfg.num_classes)
                d = self.device  # world model on the GPU; geometry and tracking stay on the CPU
                ego = frame.ego_prev.view(1, 3).to(d)
                with self.lock:
                    out = self.hot.step(raster[None].to(d), feats[None].to(d), mask[None].to(d), self.S_hot, ego)
                self.S_hot = out.state
                n = len(tids)
                pred = pos[:n, None, :] + out.track_delta[0, :n].float().cpu()
                self.tracker.set_predictions(tids, pred, torch.sigmoid(out.track_exist[0, :n]).float().cpu())
                forecast = torch.sigmoid(out.fc_logits[0]).float().cpu()
                cache = FrameCache(raster, feats, mask, tids, pos, frame.ego_prev.clone(), occ, obs,
                                   dict(info.obs), set(info.free), frame.index, frame.seq)
            else:
                self.tracker.set_constant_velocity(cfg.track.cv_existence)
                forecast = self._static_forecast(occ, obs)
        t2 = time.perf_counter()
        timings = {"experts": (t1 - t0) * 1e3, "system": (t2 - t1) * 1e3}
        if cache is not None:
            self._submit(cache)
            if self._q is None:
                timings["learning_sync"] = (time.perf_counter() - t2) * 1e3
        return Output(det, fused, depth, occ, obs, forecast, n_tracks, timings)
