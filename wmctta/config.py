"""Configuration of the three-model system.

    RF-DETR (frozen)  ─┐
                       ├─> world model (learned, self-restructuring) ─> map, forecasts, fused boxes
    Depth Anything 3 ──┘   (frozen)

Everything that defines the *budget* of the world model lives here. The online system never
changes it: self-restructuring only rearranges what is inside the fixed budget.
"""
from __future__ import annotations

import copy
import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any

OPERATORS = ("skip", "token_attn", "temporal_attn", "lowrank_mlp", "dwconv", "proto_read")
CLASSES = ("pedestrian", "car", "truck", "bus", "motorcycle", "bicycle")  # SHIFT order


@dataclass
class ExpertsCfg:
    img_h: int = 384  # network input size used for geometry and evaluation
    img_w: int = 640
    # detector: "rfdetr" (frozen RF-DETR, DINOv2 backbone) or "simulated" (synthetic stand-in)
    detector: str = "rfdetr"
    rfdetr_size: str = "medium"  # nano | small | medium | large
    rfdetr_weights: str | None = None  # local .pth (from scripts/download.py); None = package default
    det_threshold: float = 0.05  # keep low-score boxes: fusion decides, not the detector
    max_dets: int = 100
    # depth: "da3" (frozen Depth Anything 3) or "simulated"
    depth: str = "da3"
    da3_model: str = "depth-anything/DA3METRIC-LARGE"  # Hugging Face id
    da3_path: str | None = None  # local snapshot (from scripts/download.py); None = download by id
    da3_metric_scale: bool = True  # DA3METRIC: metres = focal * output / 300 (README FAQ)
    depth_stride: int = 4  # depth map resolution = image / stride
    max_depth: float = 80.0  # sky and beyond are clamped here
    # bottom share of the image covered by the ego car's own hood (SHIFT front camera: ~6%).
    # Boxes inside that band are dropped and its depth is ignored, so the hood is not seen as an obstacle.
    hood_frac: float = 0.0


@dataclass
class BEVCfg:
    x_min: float = 0.0  # forward (m)
    x_max: float = 50.0
    y_min: float = -25.0  # left (m)
    y_max: float = 25.0
    res: float = 0.5
    cam_height: float = 1.6  # camera height above ground (m); zero pitch/roll assumed
    z_ground: float = 0.3  # points below this height are ground -> free
    z_max: float = 2.5  # points above this height are ignored
    max_range: float = 60.0  # must stay below experts.max_depth
    flying_tol: float = 0.1  # drop pixels interpolated between foreground and background
    free_samples: int = 24  # unused (kept so older checkpoints load): free space is carved per image column

    @property
    def nx(self) -> int:
        return int(round((self.x_max - self.x_min) / self.res))

    @property
    def ny(self) -> int:
        return int(round((self.y_max - self.y_min) / self.res))


@dataclass
class TrackCfg:
    max_tracks: int = 64  # M track tokens (padded); fixed so the model never grows
    birth_score: float = 0.4  # unmatched detections above this start a track
    gate_m: float = 3.0  # association gate in BEV (m), scaled up with range
    gate_per_m: float = 0.05
    max_misses: int = 8  # frames a track may coast before it is dropped
    # one object, one track: the detector often fires several overlapping boxes on one object
    birth_iou: float = 0.5  # no new track from a box overlapping an existing track's box this much
    birth_sep_m: float = 1.5  # ... or lying this close to it in BEV
    merge_iou: float = 0.6  # two tracks this overlapping and this close are merged (the newer one goes)
    merge_m: float = 1.5
    pos_score: float = 0.5  # detections above this are confident evidence (existence = 1)
    # position filter: pos = predicted + alpha * (measured - predicted). Depth of small far objects
    # jitters by metres from frame to frame; 1.0 = no filtering. Learning targets stay unfiltered.
    pos_alpha: float = 0.7  # confident detections
    pos_alpha_weak: float = 0.4  # detections below pos_score
    # fusion
    boost: float = 0.5  # matched detection: s' = 1 - (1 - s)(1 - boost * existence)
    min_age: int = 2  # tracks younger than this neither boost nor coast
    coast_min: float = 0.3  # coasting tracks output a box only above this existence
    coast_decay: float = 0.85  # per missed frame
    cv_existence: float = 0.6  # constant existence used by the constant-velocity baseline


@dataclass
class CoreCfg:
    d: int = 256
    n_slots: int = 8  # K
    core_budget: int = 2_000_000  # parameters of the shared core, constant forever
    n_heads: int = 4
    n_state: int = 16
    state_attn_dim: int = 128
    grid_stride: int = 4  # BEV raster -> core grid tokens
    ops: tuple[str, ...] = OPERATORS
    init_genome: tuple[str, ...] = (
        "token_attn", "lowrank_mlp", "temporal_attn", "dwconv",
        "token_attn", "lowrank_mlp", "proto_read", "lowrank_mlp",
    )
    max_core_gflops: float = 8.0


@dataclass
class ForecastCfg:
    horizon: int = 5  # H steps (0.5 s at 10 Hz)
    hidden: int = 64
    feat_dim: int = 48
    latent_attn_dim: int = 128
    latent_mlp_rank: int = 256
    prior_occ: float = 3.0
    prior_free: float = -3.0
    prior_unknown: float = -2.0
    pos_weight: float = 2.0


@dataclass
class OnlineCfg:
    method: str = "ours"  # raw | cv | frozen | fixed | ours
    lr: float = 1e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    ema: float = 0.999
    horizons: tuple[int, ...] = (1,)  # horizons trained (delayed targets); pretraining uses all
    w_latent: float = 0.5
    w_occ: float = 1.0
    w_motion: float = 1.0
    w_exist: float = 0.5
    w_var: float = 0.1
    memory: bool = True
    memory_size: int = 256
    store_all: bool = False  # pretraining: every frame goes to memory (experience replay)
    replay_k: int = 4
    surprise_z: float = 2.0
    surprise_beta: float = 0.01
    train_all: bool = False  # pretraining: input projections are trained too
    sync: bool = True
    publish_every: int = 1
    max_queue: int = 4


@dataclass
class EvoCfg:
    enabled: bool = True
    n_variants: int = 2
    window: int = 200
    burn_in: float = 0.25
    delta: float = 0.01
    z: float = 2.0
    shadow_every: int = 1
    trial_lr: float = 3e-4
    p_op_swap: float = 0.3  # op swaps start from an empty slot and rarely win short trials
    p_reroute: float = 0.35
    p_mask: float = 0.35
    mask_flip_frac: float = 1 / 16
    min_active_frac: float = 0.25
    monitor_window: int = 200
    anchor_frames: int = 8


@dataclass
class GuardCfg:
    enabled: bool = True
    check_every: int = 200
    frames: int = 8  # recent frames on which the online model is compared with the source model
    worse_tol: float = 0.10  # online loss may exceed source loss by at most 10% on recent frames
    var_min: float = 0.05
    max_failures: int = 3
    pause_frames: int = 50
    lr_backoff: float = 0.5


@dataclass
class PretrainCfg:
    frames: int = 6000  # self-supervised frames on the source domain
    lr: float = 1e-3
    replay_k: int = 15
    memory_size: int = 600
    horizons: tuple[int, ...] = (1, 2, 3, 4, 5)
    log_every: int = 200
    ckpt_every: int = 2000


@dataclass
class Config:
    experts: ExpertsCfg = field(default_factory=ExpertsCfg)
    bev: BEVCfg = field(default_factory=BEVCfg)
    track: TrackCfg = field(default_factory=TrackCfg)
    core: CoreCfg = field(default_factory=CoreCfg)
    forecast: ForecastCfg = field(default_factory=ForecastCfg)
    online: OnlineCfg = field(default_factory=OnlineCfg)
    evo: EvoCfg = field(default_factory=EvoCfg)
    guard: GuardCfg = field(default_factory=GuardCfg)
    pretrain: PretrainCfg = field(default_factory=PretrainCfg)
    seed: int = 0
    device: str = "cpu"

    # ------------------------------------------------------------------ helpers
    @property
    def num_classes(self) -> int:
        return len(CLASSES)

    @property
    def raster_channels(self) -> int:
        return 4 + self.num_classes  # occ, free, unknown, log-count, per-class detection score

    @property
    def track_feat_dim(self) -> int:
        return 14 + self.num_classes

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Config":
        cfg = Config()
        for section, values in d.items():
            if not hasattr(cfg, section):
                raise KeyError(f"unknown config section {section!r}")
            cur = getattr(cfg, section)
            if dataclasses.is_dataclass(cur):
                for k, v in values.items():
                    _set_field(cur, k, v)
            else:
                setattr(cfg, section, values)
        return cfg

    def override(self, assignments: list[str]) -> "Config":
        """Apply `section.key=value` strings (value parsed as JSON when possible)."""
        cfg = copy.deepcopy(self)
        for a in assignments:
            key, _, raw = a.partition("=")
            try:
                val = json.loads(raw)
            except json.JSONDecodeError:
                val = raw
            parts = key.split(".")
            if len(parts) == 1:
                setattr(cfg, parts[0], val)
            elif len(parts) == 2:
                _set_field(getattr(cfg, parts[0]), parts[1], val)
            else:
                raise KeyError(f"bad override {a!r}")
        return cfg


def _set_field(obj: Any, key: str, val: Any) -> None:
    if not hasattr(obj, key):
        raise KeyError(f"{type(obj).__name__} has no field {key!r}")
    cur = getattr(obj, key)
    if isinstance(cur, tuple) and isinstance(val, list):
        val = tuple(val)
    setattr(obj, key, val)


def preset(name: str) -> Config:
    """`paper`: design-doc sizes, RF-DETR + DA3 on GPU.
    `cpu_demo`: same structure, smaller sizes, simulated experts, runs on a laptop CPU.
    `test`: tiny sizes for unit tests."""
    cfg = Config()
    if name == "paper":
        return cfg
    if name == "cpu_demo":
        cfg.experts = ExpertsCfg(img_h=192, img_w=320, detector="simulated", depth="simulated")
        cfg.bev = BEVCfg(x_max=40.0, y_min=-20.0, y_max=20.0, res=0.5, free_samples=16)
        cfg.track = TrackCfg(max_tracks=32)
        cfg.core = CoreCfg(d=128, n_slots=6, core_budget=400_000, n_heads=4, n_state=8, state_attn_dim=64,
                           init_genome=("token_attn", "lowrank_mlp", "temporal_attn", "dwconv",
                                        "lowrank_mlp", "proto_read"), max_core_gflops=4.0)
        cfg.forecast = ForecastCfg(horizon=3, hidden=32, feat_dim=24, latent_attn_dim=64, latent_mlp_rank=128)
        cfg.online.memory_size = 128
        cfg.evo.window = 100
        cfg.evo.monitor_window = 100
        cfg.guard.check_every = 50
        cfg.pretrain = PretrainCfg(frames=6000, lr=1e-3, replay_k=15, memory_size=600, horizons=(1, 2, 3),
                                   log_every=200, ckpt_every=2000)
        return cfg
    if name == "test":
        cfg.experts = ExpertsCfg(img_h=64, img_w=96, detector="simulated", depth="simulated", max_dets=30)
        cfg.bev = BEVCfg(x_max=20.0, y_min=-10.0, y_max=10.0, res=1.0, free_samples=8)
        cfg.track = TrackCfg(max_tracks=8)
        cfg.core = CoreCfg(d=32, n_slots=4, core_budget=24_000, n_heads=2, n_state=4, state_attn_dim=16,
                           grid_stride=4,
                           init_genome=("token_attn", "temporal_attn", "dwconv", "proto_read"),
                           max_core_gflops=1.0)
        cfg.forecast = ForecastCfg(horizon=2, hidden=16, feat_dim=8, latent_attn_dim=16, latent_mlp_rank=32)
        cfg.online.memory_size = 16
        cfg.online.replay_k = 2
        cfg.evo.window = 6
        cfg.evo.monitor_window = 6
        cfg.evo.anchor_frames = 3
        cfg.guard.check_every = 5
        cfg.guard.frames = 3
        cfg.pretrain = PretrainCfg(frames=12, lr=1e-3, replay_k=3, memory_size=20, horizons=(1, 2),
                                   log_every=4, ckpt_every=1000)
        return cfg
    raise KeyError(f"unknown preset {name!r}")
