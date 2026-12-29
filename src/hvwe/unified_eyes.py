"""HVWE v0.3.0 — Unified 3D Eyes engine (pure CPU, zero per-class/scene hardcodes).

Architecture principles:
  1. Single universal loop & minimal config (`UnifiedEyesConfig`) — no scene-specific
     modes or per-class if-hacks.
  2. 3D WorldMap is primary; video frames refine it. Confirmed objects persist across
     brief occlusions and out-of-view transitions without single-frame jumps or dropouts.
  3. Universal probabilistic multi-frame confirmation gate: detections must pass
     positive metric geometry + `canonical_priors.metric_plausibility`, 3D spatial
     consistency across multiple frames, and Bayesian confirmation probability before
     entering the confirmed WorldMap or RightHemisphere.
  4. Always-on world-frame 3D structural occupancy & free-space layer (`StructuralMap`)
     so empty environments (e.g. an empty corridor with 0 objects) still build readable
     3D wall/floor/passage geometry.
"""
from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .anomaly_gate import aabb_iou_3d, is_same_3d_object
from .canonical_priors import (
    metric_plausibility,
    normalize_class_label,
)
from .contracts import PolarUncertainty, SensoryPulse
from .ego_motion import SceneStabilizer
from .staticness import SPRT_UP, StaticnessModel, phys_max, speed_llr
from .world_map import StructuralMap
from .world_state import (
    rest_segments,
    DEFAULT_SIGMA_V,
    DynamicTrack,
    imm_static_update,
    is_dynamic_p_stat,
    latest_rest_pose,
    robust_extent,
    robust_pose,
    mask_points_near_dynamics,
    pose_sigma_m,
)


_FURNITURE_GROUPS = (
    {"table", "desk", "coffee table", "dining table", "side table"},
    {"plant", "potted plant", "houseplant"},
    {"sofa", "couch"},
    {"cup", "mug"},
)


def _xz_footprint_gap(pos_a: np.ndarray, size_a: np.ndarray, pos_b: np.ndarray, size_b: np.ndarray) -> float:
    a = np.asarray(pos_a, dtype=np.float64).reshape(3)
    b = np.asarray(pos_b, dtype=np.float64).reshape(3)
    sa = np.asarray(size_a, dtype=np.float64).reshape(3)
    sb = np.asarray(size_b, dtype=np.float64).reshape(3)
    gap = np.maximum(0.0, np.abs(a[[0, 2]] - b[[0, 2]]) - 0.5 * (sa[[0, 2]] + sb[[0, 2]]))
    return float(np.linalg.norm(gap))


def _xz_iou_track(pos_a: np.ndarray, size_a: np.ndarray, pos_b: np.ndarray, size_b: np.ndarray) -> float:
    gap_free = _xz_footprint_gap(pos_a, size_a, pos_b, size_b)
    if gap_free > 0.0:
        return 0.0
    a = np.asarray(pos_a, dtype=np.float64).reshape(3)
    b = np.asarray(pos_b, dtype=np.float64).reshape(3)
    sa = np.asarray(size_a, dtype=np.float64).reshape(3)
    sb = np.asarray(size_b, dtype=np.float64).reshape(3)
    lo = np.maximum(a[[0, 2]] - 0.5 * sa[[0, 2]], b[[0, 2]] - 0.5 * sb[[0, 2]])
    hi = np.minimum(a[[0, 2]] + 0.5 * sa[[0, 2]], b[[0, 2]] + 0.5 * sb[[0, 2]])
    inter = float(np.prod(np.maximum(0.0, hi - lo)))
    area = float(sa[0] * sa[2] + sb[0] * sb[2] - inter)
    return 0.0 if area <= 1e-9 else inter / area


def _gap_had_motion(samples: Sequence[Tuple[float, np.ndarray]], early: Dict[str, Any], late: Dict[str, Any], tol: float) -> bool:
    mid = [np.asarray(p, dtype=np.float64).reshape(3) for t, p in samples if float(early["t1"]) < float(t) < float(late["t0"])]
    if len(mid) < 1:
        return False
    origin = np.asarray(early["xyz"], dtype=np.float64).reshape(3)
    return any(float(np.linalg.norm((p - origin)[[0, 2]])) >= 0.5 * float(tol) for p in mid)


def _cluster_appearance_ok(tr: WorldObjectTrack, early: Dict[str, Any], late: Dict[str, Any], thresh: float) -> bool:
    def _mean(seg: Dict[str, Any]) -> Optional[np.ndarray]:
        vecs = [
            np.asarray(v, dtype=np.float64).reshape(-1)
            for t, v in tr.obs_emb
            if float(seg["t0"]) - 1e-6 <= float(t) <= float(seg["t1"]) + 1e-6
        ]
        if not vecs:
            return None
        m = np.mean(np.stack(vecs, axis=0), axis=0)
        n = float(np.linalg.norm(m))
        return None if n < 1e-9 else m / n

    a, b = _mean(early), _mean(late)
    if a is None or b is None or a.shape != b.shape:
        return True
    return float(np.dot(a, b)) >= float(thresh)


def _trim_extent_outliers(extents: Sequence[np.ndarray], ratio: float) -> List[np.ndarray]:
    arr = [np.asarray(e, dtype=np.float64).reshape(3) for e in extents]
    if len(arr) < 3:
        return arr
    longest = np.asarray([float(np.max(e)) for e in arr], dtype=np.float64)
    med = float(np.median(longest))
    kept = [e for e, L in zip(arr, longest) if L <= float(ratio) * max(med, 1e-3)]
    return kept or arr


def _same_carry_class(a: Any, b: Any) -> bool:
    na, nb = normalize_class_label(str(a or "")), normalize_class_label(str(b or ""))
    return bool(na) and na == nb


def _appearance_ok(a: Any, b: Any, thresh: float) -> bool:
    if a is None or b is None:
        return True
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    if va.size == 0 or vb.size == 0 or va.shape != vb.shape:
        return True
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-9:
        return True
    return float(np.dot(va, vb) / denom) >= float(thresh)


def _same_furniture_group(a: str, b: str) -> bool:
    na, nb = normalize_class_label(a), normalize_class_label(b)
    return any(na in g and nb in g for g in _FURNITURE_GROUPS)


def _sigmoid(x: float) -> float:
    x = float(np.clip(x, -30.0, 30.0))
    return 1.0 / (1.0 + math.exp(-x))


def _logit(p: float) -> float:
    p = float(np.clip(p, 1e-4, 1.0 - 1e-4))
    return math.log(p / (1.0 - p))


def _yaw_from_r2(R: np.ndarray) -> float:
    return float(math.atan2(float(R[1, 0]), float(R[0, 0])))


@dataclass
class UnifiedEyesConfig:
    """Minimal unified configuration for HVWE v0.3.0 3D Eyes."""

    fps: float = 5.0
    fov_deg: float = 70.0
    voxel_size_m: float = 0.20
    confirm_frames: int = 3
    confirm_prob: float = 0.65
    min_det_conf: float = 0.18
    tentative_max_misses: int = 4
    max_miss_in_view: int = 10
    ghost_sigma_max: float = 3.0
    assoc_dist_m: float = 1.20
    assoc_iou_3d: float = 0.15
    assoc_maha_k: float = 3.0
    move_confirm_frames: int = 3
    size_outlier_ratio: float = 2.2
    fuse_maha_k: float = 3.0
    use_dino_tiebreak: bool = False
    extent_percentile: float = 50.0
    fuse_iou: float = 0.15
    fuse_max_m: float = 1.2
    fuse_gap_m: float = 0.45
    fuse_appear_cos: float = 0.55
    move_min_m: float = 0.32
    move_floor_m: float = 0.32
    move_size_frac: float = 0.55
    move_iou_static: float = 0.25
    move_p_stat_max: float = 0.85
    move_rest_min_s: float = 1.0
    move_rest_min_frames: int = 3
    move_appear_cos: float = 0.65
    move_static_p: float = 0.90
    carry_gap_s: float = 8.0
    carry_min_m: float = 0.30
    carry_max_m: float = 3.5
    carry_appear_cos: float = 0.55
    plausibility_min: float = 0.20
    max_depth_m: float = 40.0
    cam_height_m: float = 1.50
    cam_height_bounds: Tuple[float, float] = (0.40, 3.00)
    max_cam_speed_mps: float = 6.0
    max_cam_yaw_rad_s: float = 2.5
    min_struct_hits: int = 2
    reliable_frustum_range_m: float = 12.0
    moving_out_of_view_horizon_s: float = 20.0


@dataclass
class Detection3D:
    """Single 3D-lifted observation in camera coordinates (x right, y up, z forward)."""

    label: str
    center_cam: np.ndarray
    half_extents: np.ndarray
    confidence: float
    track_hint: Optional[int] = None
    uncertainty_m: float = 0.25
    essence_vector: Optional[np.ndarray] = None
    bbox_2d: Optional[Tuple[float, float, float, float]] = None


@dataclass
class FramePacket:
    """Sensor-agnostic frame packet fed into UnifiedEyes.step()."""

    timestamp: float
    detections: List[Detection3D] = field(default_factory=list)
    surface_points_cam: Optional[np.ndarray] = None
    surface_labels: Optional[Sequence[Optional[str]]] = None
    bg_flow: Optional[tuple] = None
    camera_pose_world: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None
    is_blur: bool = False


class _Kalman3D:
    """Lightweight 6-state constant-velocity 3D Kalman filter (x, y, z, vx, vy, vz)."""

    __slots__ = ("x", "P")

    def __init__(self, pos: np.ndarray, pos_sigma: float = 0.30) -> None:
        p = np.asarray(pos, dtype=np.float64).reshape(3)
        self.x = np.array([p[0], p[1], p[2], 0.0, 0.0, 0.0], dtype=np.float64)
        s2 = max(0.04, float(pos_sigma)) ** 2
        self.P = np.diag([s2, s2, s2, 0.5, 0.25, 0.5]).astype(np.float64)

    def predict(self, dt: float, q_acc: float = 1.0) -> np.ndarray:
        dt = max(0.0, float(dt))
        if dt <= 1e-6:
            return self.x[:3].copy()
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        dt2 = dt * dt
        dt3 = dt2 * dt
        Q = np.zeros((6, 6), dtype=np.float64)
        for i, j in ((0, 3), (1, 4), (2, 5)):
            q = q_acc * (0.25 if i == 1 else 1.0)
            Q[i, i] = q * dt3 / 3.0
            Q[i, j] = Q[j, i] = q * dt2 / 2.0
            Q[j, j] = q * dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return self.x[:3].copy()

    def update(self, z_pos: np.ndarray, meas_sigma: float = 0.25) -> np.ndarray:
        z = np.asarray(z_pos, dtype=np.float64).reshape(3)
        r2 = max(0.04, float(meas_sigma)) ** 2
        H = np.zeros((3, 6), dtype=np.float64)
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        innov = z - self.x[:3]
        S = self.P[:3, :3] + r2 * np.eye(3, dtype=np.float64)
        K = self.P[:, :3] @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        I_KH = np.eye(6, dtype=np.float64) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + r2 * (K @ K.T)
        return innov

    def reset_pos(self, pos: np.ndarray, meas_sigma: float = 0.25) -> None:
        p = np.asarray(pos, dtype=np.float64).reshape(3)
        s2 = max(0.04, float(meas_sigma)) ** 2
        self.x[:3] = p
        self.x[3:] = 0.0
        self.P = np.diag([s2, s2, s2, 0.5, 0.25, 0.5]).astype(np.float64)

    @property
    def pos(self) -> np.ndarray:
        return self.x[:3].copy()

    @property
    def vel(self) -> np.ndarray:
        return self.x[3:].copy()

    @property
    def pos_sigma(self) -> float:
        return float(math.sqrt(max(float(self.P[0, 0]), float(self.P[2, 2]), 1e-6)))

    @property
    def vel_sigma(self) -> float:
        return float(math.sqrt(max(float(self.P[3, 3]), float(self.P[5, 5]), 1e-6)))


@dataclass
class WorldObjectTrack:
    """Single 3D object entity owned by the primary WorldMap."""

    obj_id: int
    kf: _Kalman3D
    half_extents: np.ndarray
    label_votes: Dict[str, float]
    confirm_lo: float
    static_lo: float
    t_born: float
    t_last_seen: float
    t_last_step: float
    hits: int = 1
    confirmed: bool = False
    consecutive_misses: int = 0
    contradicted_misses: int = 0
    in_view: bool = True
    confidence_ema: float = 0.5
    plausibility_ema: float = 0.75
    essence_vector: Optional[np.ndarray] = None
    track_hints: Set[int] = field(default_factory=set)
    residuals: Deque[float] = field(default_factory=lambda: deque(maxlen=12))
    pos_history: Deque[Tuple[float, np.ndarray]] = field(default_factory=lambda: deque(maxlen=15))
    pending_anomalies: List[Tuple[float, np.ndarray, float]] = field(default_factory=list)
    last_predicted_flag: int = 0
    shift_streak: int = 0
    displaced_count: int = 0
    static_anchor_pos: Optional[np.ndarray] = None
    p_stat: float = 0.72
    imm_prev_pos: Optional[np.ndarray] = None
    imm_vel: Optional[np.ndarray] = None
    filt_history: List[Tuple[float, np.ndarray]] = field(default_factory=list)
    obs_emb: List[Tuple[float, np.ndarray]] = field(default_factory=list)
    old_empty_hits: int = 0
    watched_rest: Optional[np.ndarray] = None
    extent_hist: Deque[float] = field(default_factory=lambda: deque(maxlen=15))
    absence_hits: int = 0
    pending_move_from: Optional[np.ndarray] = None
    pending_move_t: float = -1.0
    absence_start_t: float = -1.0
    t_confirmed: float = -1.0
    recorded_moved: List[Dict[str, Any]] = field(default_factory=list)
    seen_frames: Set[int] = field(default_factory=set)
    obs_xyz: List[np.ndarray] = field(default_factory=list)
    obs_extent: List[np.ndarray] = field(default_factory=list)
    pending_lift: List[np.ndarray] = field(default_factory=list)

    @property
    def label(self) -> str:
        if not self.label_votes:
            return "object"
        return max(self.label_votes.items(), key=lambda kv: kv[1])[0]

    @property
    def confirm_prob(self) -> float:
        return _sigmoid(self.confirm_lo)

    @property
    def net_speed_xz(self) -> float:
        """Net ground-plane speed over the observation window (robust against oscillatory jitter)."""
        n = len(self.pos_history)
        if n < 3:
            return 0.0
        t0 = float(self.pos_history[0][0])
        t1 = float(self.pos_history[-1][0])
        span = t1 - t0
        if span < 0.35:
            return 0.0
        if n >= 4:
            p0 = 0.5 * (self.pos_history[0][1] + self.pos_history[1][1])
            p1 = 0.5 * (self.pos_history[-2][1] + self.pos_history[-1][1])
        else:
            p0 = self.pos_history[0][1]
            p1 = self.pos_history[-1][1]
        return float(math.hypot(float(p1[0] - p0[0]), float(p1[2] - p0[2])) / span)

    @property
    def history_span_s(self) -> float:
        if len(self.pos_history) < 2:
            return 0.0
        return max(0.0, float(self.pos_history[-1][0] - self.pos_history[0][0]))

    @property
    def is_static(self) -> bool:
        if self.hits >= 3 and self.static_lo >= SPRT_UP:
            return True
        if self.hits >= 4 and self.static_lo > 0.0:
            v_xz = math.hypot(float(self.kf.x[3]), float(self.kf.x[5]))
            if v_xz < 0.35:
                return True
        if self.hits >= 3 and self.history_span_s >= 0.35 and self.net_speed_xz < 0.25 and self.static_lo > -1.5:
            v_xz = math.hypot(float(self.kf.x[3]), float(self.kf.x[5]))
            if v_xz < 0.45:
                return True
        return False


class UnifiedEyes:
    """Unified HVWE v0.3.0 3D-eyes perception & world-mapping loop.

    Pure CPU (numpy-only). Can be driven either directly by synthetic `FramePacket`s
    in unit tests or by GPU perception adapters in `eyes_runner.py`.
    """

    def __init__(
        self,
        config: Optional[UnifiedEyesConfig] = None,
        hemisphere: Optional[Any] = None,
        staticness_model: Optional[StaticnessModel] = None,
    ) -> None:
        self.cfg = config or UnifiedEyesConfig()
        self.hemisphere = hemisphere
        self.staticness = staticness_model or StaticnessModel()
        fov_half_tan = math.tan(math.radians(self.cfg.fov_deg) * 0.5)
        self.stabilizer = SceneStabilizer(
            model=self.staticness,
            fov_half_tan=fov_half_tan,
            ghost_sigma_max=self.cfg.ghost_sigma_max,
        )
        self.stabilizer.confirm_n = max(1, int(self.cfg.confirm_frames))
        self.structure = StructuralMap(
            voxel_size_m=self.cfg.voxel_size_m,
            min_hits=self.cfg.min_struct_hits,
        )

        self.cam_R: np.ndarray = np.eye(2, dtype=np.float64)
        self.cam_T: np.ndarray = np.zeros(2, dtype=np.float64)
        self.cam_h: float = float(self.cfg.cam_height_m)
        self.cam_R3: Optional[np.ndarray] = None
        self.cam_T3: Optional[np.ndarray] = None
        self.fov_half_tan: float = fov_half_tan

        self.tracks: Dict[int, WorldObjectTrack] = {}
        self.dynamic_tracks: Dict[int, DynamicTrack] = {}
        self.retired_objects: List[Dict[str, Any]] = []
        self.camera_trajectory: List[Tuple[float, float, float, float, float]] = []
        self._pose_history: List[Tuple[float, np.ndarray, np.ndarray, float]] = []
        self._next_obj_id: int = 1
        self._t_prev: Optional[float] = None
        self._last_pose_jump_rejected: bool = False
        self._cam_jitter_m: float = 0.0
        self._prev_cam_vel: np.ndarray = np.zeros(2, dtype=np.float64)

        self.stats: Dict[str, int] = {
            "frames": 0,
            "blinks": 0,
            "raw_detections": 0,
            "rejected_low_conf": 0,
            "rejected_implausible": 0,
            "rejected_depth": 0,
            "intra_frame_dedup": 0,
            "tracks_deduped": 0,
            "pose_jumps_rejected": 0,
            "tentative_created": 0,
            "tentative_rejected": 0,
            "confirmed_promoted": 0,
            "glitches_rejected": 0,
            "surprises_accepted": 0,
            "static_unlatched": 0,
            "tracker_switches_absorbed": 0,
            "confirmed_retired": 0,
            "pruned_unsupported": 0,
        }

    # ------------------------------------------------------------------ pose & geometry
    def _update_camera_pose(self, packet: FramePacket, dt: float) -> None:
        prev_R = self.cam_R.copy()
        prev_T = self.cam_T.copy()
        self._last_pose_jump_rejected = False
        if packet.camera_pose_world is not None:
            R_in, T_in = packet.camera_pose_world
            R_arr = np.asarray(R_in, dtype=np.float64)
            if T_in is not None:
                T_arr = np.asarray(T_in, dtype=np.float64).reshape(-1)
                if R_arr.shape == (3, 3) and T_arr.size >= 3:
                    self.cam_R3 = R_arr.copy()
                    self.cam_T3 = T_arr[:3].copy()
                    # Extract XZ yaw matrix (camera x,z -> world x,z)
                    fw = R_arr @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    n = math.hypot(float(fw[0]), float(fw[2])) or 1.0
                    fx, fz = float(fw[0]) / n, float(fw[2]) / n
                    self.cam_R = np.array([[fz, fx], [-fx, fz]], dtype=np.float64)
                    self.cam_T = np.array([float(T_arr[0]), float(T_arr[2])], dtype=np.float64)
                    self.cam_h = float(T_arr[1])
                elif R_arr.shape == (2, 2) and T_arr.size >= 2:
                    self.cam_R3 = None
                    self.cam_T3 = None
                    self.cam_R = R_arr.copy()
                    self.cam_T = T_arr[:2].copy()
                    if T_arr.size >= 3:
                        self.cam_h = float(T_arr[2])
                self.stabilizer.pose_input = (self.cam_R.copy(), self.cam_T.copy())
                if packet.bg_flow is not None:
                    self.stabilizer.process([], packet.timestamp, bg=packet.bg_flow)
                if self._t_prev is not None and dt > 1e-3:
                    cur_vel = (self.cam_T - prev_T) / max(dt, 0.05)
                    accel_jump = float(np.linalg.norm(cur_vel - self._prev_cam_vel)) * dt
                    self._cam_jitter_m = 0.75 * self._cam_jitter_m + 0.25 * min(accel_jump, 1.5)
                    self._prev_cam_vel = cur_vel
                return

            # Rotation-only 3-DoF override (e.g. raw IMU): keep VO translation from bg_flow
            if R_arr.shape == (3, 3):
                fw = R_arr @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
                n = math.hypot(float(fw[0]), float(fw[2])) or 1.0
                fx, fz = float(fw[0]) / n, float(fw[2]) / n
                imu_R2 = np.array([[fz, fx], [-fx, fz]], dtype=np.float64)
            elif R_arr.shape == (2, 2):
                imu_R2 = R_arr.copy()
            else:
                imu_R2 = self.cam_R.copy()

            self.stabilizer.pose_input = None
            if packet.bg_flow is not None:
                anchor_pulses = []
                for tr in self.tracks.values():
                    if not tr.confirmed or not tr.is_static or not tr.in_view:
                        continue
                    c_pos = self.world_to_cam(tr.kf.pos)
                    if c_pos[2] <= 0.3:
                        continue
                    anchor_pulses.append(
                        SensoryPulse(
                            source_type_id=4,
                            external_ref=tr.obj_id,
                            timestamp=float(packet.timestamp),
                            coords=c_pos.astype(np.float32),
                            confidence=float(tr.confidence_ema),
                            frame_id="ego",
                            half_extents=tr.half_extents.astype(np.float32),
                            name=tr.label,
                        )
                    )
                self.stabilizer.process(anchor_pulses, packet.timestamp, bg=packet.bg_flow)
                prop_T = self.stabilizer.T.copy()
                step_dist = float(np.linalg.norm(prop_T - prev_T))
                dt_eff = max(0.05, float(dt))
                max_trans = max(0.80, float(self.cfg.max_cam_speed_mps) * dt_eff)
                if self._t_prev is not None and step_dist > max_trans:
                    self._last_pose_jump_rejected = True
                    self.stats["pose_jumps_rejected"] += 1
                    self.stabilizer.T = prev_T.copy()
                    self.stabilizer.map.v *= 0.25
                    self.stabilizer.last_trel *= 0.25
                    self.cam_T = prev_T
                    self._cam_jitter_m = min(1.5, max(self._cam_jitter_m, 0.45))
                else:
                    self.cam_T = prop_T
                    if self._t_prev is not None:
                        cur_vel = (self.cam_T - prev_T) / dt_eff
                        accel_jump = float(np.linalg.norm(cur_vel - self._prev_cam_vel)) * dt_eff
                        self._cam_jitter_m = 0.75 * self._cam_jitter_m + 0.25 * min(accel_jump, 1.5)
                        self._prev_cam_vel = cur_vel
                    h_lo, h_hi = float(self.cfg.cam_height_bounds[0]), float(self.cfg.cam_height_bounds[1])
                    h_raw = None
                    if self.stabilizer.map.H_now is not None and h_lo <= self.stabilizer.map.H_now <= h_hi:
                        h_raw = float(self.stabilizer.map.H_now)
                    elif self.stabilizer.map.H0 is not None and h_lo <= self.stabilizer.map.H0 <= h_hi:
                        h_raw = float(self.stabilizer.map.H0)
                    if h_raw is not None:
                        self.cam_h = float(np.clip(0.85 * self.cam_h + 0.15 * h_raw, h_lo, h_hi))

            self.cam_R = imu_R2
            self.stabilizer.R = imu_R2.copy()
            if R_arr.shape == (3, 3):
                self.cam_R3 = R_arr.copy()
                self.cam_T3 = np.array(
                    [float(self.cam_T[0]), float(self.cam_h), float(self.cam_T[1])],
                    dtype=np.float64,
                )
            else:
                self.cam_R3 = None
                self.cam_T3 = None
            return

        self.cam_R3 = None
        self.cam_T3 = None
        self.stabilizer.pose_input = None
        if packet.bg_flow is not None:
            # Let VectorMap + SceneStabilizer estimate drift-free camera pose from background flow
            # (with confirmed static tracks as additional anchors when present).
            anchor_pulses = []
            for tr in self.tracks.values():
                if not tr.confirmed or not tr.is_static or not tr.in_view:
                    continue
                c_pos = self.world_to_cam(tr.kf.pos)
                if c_pos[2] <= 0.3:
                    continue
                anchor_pulses.append(
                    SensoryPulse(
                        source_type_id=4,
                        external_ref=tr.obj_id,
                        timestamp=float(packet.timestamp),
                        coords=c_pos.astype(np.float32),
                        confidence=float(tr.confidence_ema),
                        frame_id="ego",
                        half_extents=tr.half_extents.astype(np.float32),
                        name=tr.label,
                    )
                )
            self.stabilizer.process(anchor_pulses, packet.timestamp, bg=packet.bg_flow)
            prop_R = self.stabilizer.R.copy()
            prop_T = self.stabilizer.T.copy()

            # Universal VO step-size gating: reject single-frame pose teleports (e.g. dark->bright transitions)
            step_dist = float(np.linalg.norm(prop_T - prev_T))
            step_yaw = abs(math.remainder(_yaw_from_r2(prop_R) - _yaw_from_r2(prev_R), 2.0 * math.pi))
            dt_eff = max(0.05, float(dt))
            max_trans = max(0.80, float(self.cfg.max_cam_speed_mps) * dt_eff)
            max_rot = max(0.35, float(self.cfg.max_cam_yaw_rad_s) * dt_eff)
            if self._t_prev is not None and (step_dist > max_trans or step_yaw > max_rot):
                self._last_pose_jump_rejected = True
                self.stats["pose_jumps_rejected"] += 1
                self.stabilizer.R = prev_R.copy()
                self.stabilizer.T = prev_T.copy()
                self.stabilizer.map.v *= 0.25
                self.stabilizer.last_trel *= 0.25
                self.cam_R = prev_R
                self.cam_T = prev_T
                self._cam_jitter_m = min(1.5, max(self._cam_jitter_m, 0.45))
                return

            self.cam_R = prop_R
            self.cam_T = prop_T
            if self._t_prev is not None:
                cur_vel = (self.cam_T - prev_T) / dt_eff
                accel_jump = float(np.linalg.norm(cur_vel - self._prev_cam_vel)) * dt_eff
                self._cam_jitter_m = 0.75 * self._cam_jitter_m + 0.25 * min(accel_jump, 1.5)
                self._prev_cam_vel = cur_vel

            h_lo, h_hi = float(self.cfg.cam_height_bounds[0]), float(self.cfg.cam_height_bounds[1])
            h_raw = None
            if self.stabilizer.map.H_now is not None and h_lo <= self.stabilizer.map.H_now <= h_hi:
                h_raw = float(self.stabilizer.map.H_now)
            elif self.stabilizer.map.H0 is not None and h_lo <= self.stabilizer.map.H0 <= h_hi:
                h_raw = float(self.stabilizer.map.H0)
            if h_raw is not None:
                self.cam_h = float(np.clip(0.85 * self.cam_h + 0.15 * h_raw, h_lo, h_hi))

    def cam_to_world(self, pts_cam: np.ndarray) -> np.ndarray:
        """Transform (..., 3) camera-frame points (x right, y up, z forward) to world (x, y up, z)."""
        arr = np.asarray(pts_cam, dtype=np.float64)
        single = arr.ndim == 1
        pts = arr.reshape(-1, 3)
        if self.cam_R3 is not None and self.cam_T3 is not None:
            out = pts @ self.cam_R3.T + self.cam_T3[None, :]
        else:
            xz = pts[:, [0, 2]] @ self.cam_R.T + self.cam_T[None, :]
            y = pts[:, 1] + self.cam_h
            out = np.stack([xz[:, 0], y, xz[:, 1]], axis=1)
        return out[0] if single else out

    def world_to_cam(self, pos_world: np.ndarray) -> np.ndarray:
        """Transform a single world 3D point into camera coordinates (x right, y up, z forward)."""
        p = np.asarray(pos_world, dtype=np.float64).reshape(3)
        if self.cam_R3 is not None and self.cam_T3 is not None:
            return self.cam_R3.T @ (p - self.cam_T3)
        xz_c = (p[[0, 2]] - self.cam_T) @ self.cam_R
        return np.array([xz_c[0], p[1] - self.cam_h, xz_c[1]], dtype=np.float64)

    def _in_camera_view(self, pos_world: np.ndarray) -> bool:
        c = self.world_to_cam(pos_world)
        z = float(c[2])
        if z <= 0.35 or z >= self.cfg.max_depth_m * 0.95:
            return False
        return abs(float(c[0])) / z < self.fov_half_tan * 0.95

    def _old_spot_in_view(self, pos_world: np.ndarray) -> bool:
        """True if the current camera still sees the old rest pose."""
        c = self.world_to_cam(pos_world)
        z = float(c[2])
        if z <= 0.35 or z >= self.cfg.max_depth_m * 0.95:
            return False
        return abs(float(c[0])) / z < self.fov_half_tan * 1.25

    def _in_reliable_frustum(self, pos_world: np.ndarray) -> bool:
        """Stricter frustum check (horizontal, vertical, and reliable depth range) for active free-space checks."""
        c = self.world_to_cam(pos_world)
        z = float(c[2])
        max_rel = min(float(self.cfg.reliable_frustum_range_m), float(self.cfg.max_depth_m) * 0.60)
        if z < 0.50 or z > max_rel:
            return False
        if abs(float(c[0])) / z >= self.fov_half_tan * 0.85:
            return False
        if abs(float(c[1])) / z >= self.fov_half_tan * 0.75:
            return False
        return True

    @property
    def camera_pos_world(self) -> np.ndarray:
        if self.cam_T3 is not None:
            return self.cam_T3.copy()
        return np.array([self.cam_T[0], self.cam_h, self.cam_T[1]], dtype=np.float64)

    # ------------------------------------------------------------------ detection pre-filter
    def _prepare_detections(self, detections: Sequence[Detection3D]) -> List[Dict[str, Any]]:
        valid: List[Dict[str, Any]] = []
        for det in detections or ():
            self.stats["raw_detections"] += 1
            conf = float(det.confidence)
            if not math.isfinite(conf) or conf < self.cfg.min_det_conf:
                self.stats["rejected_low_conf"] += 1
                continue
            c_cam = np.asarray(det.center_cam, dtype=np.float64).reshape(-1)
            he = np.asarray(det.half_extents, dtype=np.float64).reshape(-1)
            if c_cam.size < 3 or he.size < 3 or not (np.all(np.isfinite(c_cam[:3])) and np.all(np.isfinite(he[:3]))):
                self.stats["rejected_implausible"] += 1
                continue
            c_cam_v = c_cam[:3]
            he_v = np.abs(he[:3])
            z = float(c_cam_v[2])
            if z <= 0.20 or z > self.cfg.max_depth_m:
                self.stats["rejected_depth"] += 1
                continue

            norm_label = normalize_class_label(det.label)
            size_xyz = 2.0 * he_v
            plaus = metric_plausibility(norm_label, size_xyz)
            if not plaus["plausible"] or float(plaus["score"]) < self.cfg.plausibility_min:
                self.stats["rejected_implausible"] += 1
                continue

            pos_w = self.cam_to_world(c_cam_v)
            raw_sig = float(det.uncertainty_m) if math.isfinite(float(det.uncertainty_m)) else 0.25
            sigma = max(0.08, raw_sig)
            valid.append({
                "label": norm_label,
                "pos_w": pos_w,
                "half_extents": he_v.astype(np.float64),
                "size_xyz": size_xyz,
                "confidence": float(np.clip(conf, 0.0, 1.0)),
                "plausibility": float(plaus["score"]),
                "quality": float(np.clip(conf, 0.0, 1.0)) * float(plaus["score"]),
                "sigma": sigma,
                "track_hint": None if det.track_hint is None else int(det.track_hint),
                "essence_vector": det.essence_vector,
            })

        if len(valid) <= 1:
            return valid

        # Intra-frame 3D geometric deduplication (class-agnostic, highest quality wins)
        valid.sort(key=lambda d: d["quality"], reverse=True)
        kept: List[Dict[str, Any]] = []
        for item in valid:
            dup = False
            for ex in kept:
                rad = max(float(np.max(item["half_extents"])), float(np.max(ex["half_extents"])), 0.35)
                same_label = item["label"] == ex["label"]
                if same_label:
                    same = is_same_3d_object(
                        item["pos_w"], item["size_xyz"],
                        ex["pos_w"], ex["size_xyz"],
                        dist_thresh=min(self.cfg.assoc_dist_m, 0.85 * rad + 0.20),
                        iou_thresh=self.cfg.assoc_iou_3d,
                    )
                else:
                    # Different classes are different objects, even when boxes overlap.
                    same = False
                if same:
                    dup = True
                    self.stats["intra_frame_dedup"] += 1
                    break
            if not dup:
                kept.append(item)
        return kept

    # ------------------------------------------------------------------ 3D-primary matching & gating
    def _phys_limit(
        self,
        label: str,
        dt: float,
        pos_sigma: float,
        meas_sigma: float,
        vel_sigma: float = 0.5,
        after_gap: bool = False,
    ) -> float:
        ph = phys_max(label)
        vmax = ph[0] if ph is not None else 15.0
        amax = ph[1] if ph is not None else 15.0
        dt_eff = max(0.05, float(dt))
        if after_gap or dt_eff > 0.6:
            return vmax * dt_eff + 3.0 * math.hypot(pos_sigma, meas_sigma) + 0.40
        # Newtonian deviation from constant-velocity prediction x + v*dt: 0.5*a_max*dt^2 + 3*sigma
        sig_total = math.sqrt(pos_sigma ** 2 + (vel_sigma * dt_eff) ** 2 + meas_sigma ** 2)
        return 0.5 * amax * (dt_eff ** 2) + 3.0 * sig_total + 0.40

    def _associate(
        self,
        dets: List[Dict[str, Any]],
        t: float,
        dt: float,
    ) -> Tuple[Dict[int, int], List[int]]:
        """Identity comes from the 2D track ID. 3D distance does not create identity."""
        if not dets:
            return {}, []
        hint_owner: Dict[int, int] = {}
        for oid, tr in self.tracks.items():
            for hint in tr.track_hints:
                hint_owner[int(hint)] = int(oid)
        matched_tracks: Dict[int, int] = {}
        used_dets: Set[int] = set()
        for di, det in enumerate(dets):
            hint = det.get("track_hint")
            if hint is None:
                continue
            oid = hint_owner.get(int(hint))
            if oid is None or oid in matched_tracks:
                continue
            matched_tracks[oid] = di
            used_dets.add(di)
        unmatched = [i for i in range(len(dets)) if i not in used_dets]
        return matched_tracks, unmatched

    def _static_unlatch_gate(self, tr: WorldObjectTrack, det: Dict[str, Any], eff_sigma: float) -> float:
        """Universal displacement gate: sensor uncertainty and object size, never a class label."""
        hx = max(
            float(tr.half_extents[0]),
            float(tr.half_extents[2]),
            float(det["half_extents"][0]),
            float(det["half_extents"][2]),
        )
        return max(0.32, 3.0 * float(eff_sigma), 0.70 * hx)

    def _clustered_static_shift(
        self,
        tr: WorldObjectTrack,
        det_pos: np.ndarray,
        anchor: np.ndarray,
        gate: float,
        eff_sigma: float,
    ) -> bool:
        """True when the last 3 observations form a tight cluster displaced from the static anchor."""
        hist = [p for _, p in list(tr.pos_history)[-2:]]
        hist.append(np.asarray(det_pos, dtype=np.float64).reshape(3))
        if len(hist) < 3:
            return False
        arr = np.stack(hist[-3:], axis=0)
        med = np.median(arr, axis=0)
        disp = float(np.linalg.norm(med - anchor))
        spread = float(np.median(np.linalg.norm(arr - med[None, :], axis=1)))
        if disp < gate:
            return False
        return spread <= max(0.50 * disp, 2.0 * float(eff_sigma), 0.12)

    def _update_track(self, tr: WorldObjectTrack, det: Dict[str, Any], t: float) -> None:
        dt_seen = max(0.05, t - tr.t_last_seen)
        pred_pos = tr.kf.pos
        dist = float(np.linalg.norm(det["pos_w"] - pred_pos))
        phys_lim = self._phys_limit(
            tr.label, dt_seen, tr.kf.pos_sigma, det["sigma"],
            vel_sigma=tr.kf.vel_sigma, after_gap=(tr.consecutive_misses > 0),
        )

        # A continuous 2D track keeps its identity. A one-frame 3D spike is ignored
        # by the robust median; it does not hand the detection to another object.
        if False:
            self.stats["glitches_rejected"] += 1
            tr.pending_anomalies.append((t, det["pos_w"].copy(), det["sigma"]))
            tr.pending_anomalies = tr.pending_anomalies[-3:]
            # Accept surprise only if 2 consecutive anomalous observations are mutually consistent
            if len(tr.pending_anomalies) >= 2:
                (t1, p1, s1), (t2, p2, s2) = tr.pending_anomalies[-2], tr.pending_anomalies[-1]
                dt_a = max(0.05, t2 - t1)
                if float(np.linalg.norm(p2 - p1)) <= self._phys_limit(tr.label, dt_a, s1, s2):
                    self.stats["surprises_accepted"] += 1
                    anchor = tr.static_anchor_pos if tr.static_anchor_pos is not None else tr.kf.pos
                    gate = self._static_unlatch_gate(tr, det, math.hypot(s2, self._cam_jitter_m))
                    if tr.is_static and float(np.linalg.norm(p2 - anchor)) >= gate:
                        tr.static_lo = min(tr.static_lo, -2.5)
                        tr.static_anchor_pos = None
                        tr.displaced_count += 1
                        self.stats["static_unlatched"] += 1
                    tr.kf.reset_pos(p2, s2)
                    tr.shift_streak = 0
                    tr.pending_anomalies.clear()
                    tr.t_last_seen = t
                    tr.consecutive_misses = 0
                    tr.last_predicted_flag = 0
                    self._note_filtered_pose(tr, t, s2)
                    return
            # Otherwise reject glitch and keep track coasting on 3D prediction
            tr.last_predicted_flag = 1
            return

        # Tentative tracks must also be spatially coherent to accumulate confirmation evidence
        # (universally object-size-aware: large rigid hulls shift visible-surface centroids with viewpoint).
        obj_rad = max(float(np.max(tr.half_extents)), float(np.max(det["half_extents"])))
        base_tent = 0.85 if tr.hits <= 1 else self.cfg.assoc_dist_m
        tent_gate = max(
            base_tent,
            0.75 * obj_rad + 0.30,
            2.5 * math.hypot(tr.kf.pos_sigma, det["sigma"]),
        )
        if False and not tr.confirmed and dist > tent_gate:
            return

        tr.pending_anomalies.clear()
        if det["track_hint"] is not None:
            if tr.track_hints and det["track_hint"] not in tr.track_hints:
                self.stats["tracker_switches_absorbed"] += 1
            tr.track_hints.add(det["track_hint"])

        eff_sigma = float(math.hypot(det["sigma"], self._cam_jitter_m))
        # Sustained displacement detector for confirmed static objects.
        # Unlatch only when 3+ observations form a tight cluster beyond a
        # size- and uncertainty-aware gate, so bbox/depth jitter cannot flap furniture.
        if tr.confirmed and tr.is_static:
            if tr.static_anchor_pos is None:
                tr.static_anchor_pos = tr.kf.pos.copy()
            shift_gate = self._static_unlatch_gate(tr, det, eff_sigma)
            if float(np.linalg.norm(det["pos_w"] - tr.static_anchor_pos)) >= shift_gate:
                tr.shift_streak += 1
                if tr.shift_streak >= 3 and self._clustered_static_shift(
                    tr, det["pos_w"], tr.static_anchor_pos, shift_gate, eff_sigma
                ):
                    tr.static_lo = min(tr.static_lo, -2.5)
                    tr.static_anchor_pos = None
                    tr.displaced_count += 1
                    self.stats["static_unlatched"] += 1
                    tr.kf.reset_pos(det["pos_w"], eff_sigma)
                    tr.shift_streak = 0
            else:
                tr.shift_streak = 0
        else:
            tr.static_anchor_pos = None
            tr.shift_streak = 0
        if len(tr.obs_xyz) >= 3:
            med, sig = robust_pose(tr.obs_xyz)
            if float(np.linalg.norm(det["pos_w"] - med)) > 3.0 * max(sig, float(det["sigma"]), 0.05):
                tr.pending_lift.append(np.asarray(det["pos_w"], dtype=np.float64).reshape(3).copy())
                self.stats["glitches_rejected"] += 1
                if len(tr.pending_lift) < int(self.cfg.move_confirm_frames):
                    tr.t_last_seen = t
                    return
                cluster, _ = robust_pose(tr.pending_lift)
                if float(np.linalg.norm(cluster - med)) <= 3.0 * max(sig, 0.05):
                    tr.pending_lift.clear()
                    tr.t_last_seen = t
                    return
                for p in tr.pending_lift:
                    tr.obs_xyz.append(p)
                tr.pending_lift.clear()
            else:
                tr.pending_lift.clear()
        innov = tr.kf.update(det["pos_w"], eff_sigma)
        innov_norm = float(np.linalg.norm(innov))
        tr.residuals.append(innov_norm)
        tr.pos_history.append((t, det["pos_w"].copy()))
        self._note_filtered_pose(tr, t, eff_sigma)

        # Robust extent: reject a detection whose size jumps far past the recent median.
        det_ext = float(np.max(det["half_extents"]))
        if tr.extent_hist:
            med_ext = float(np.median(np.asarray(tr.extent_hist, dtype=np.float64)))
            if det_ext <= float(self.cfg.size_outlier_ratio) * max(med_ext, 1e-3):
                tr.extent_hist.append(det_ext)
                alpha_sz = 0.25 if tr.confirmed else 0.40
                tr.half_extents = (1.0 - alpha_sz) * tr.half_extents + alpha_sz * det["half_extents"]
        else:
            tr.extent_hist.append(det_ext)
            alpha_sz = 0.25 if tr.confirmed else 0.40
            tr.half_extents = (1.0 - alpha_sz) * tr.half_extents + alpha_sz * det["half_extents"]
        tr.confidence_ema = 0.7 * tr.confidence_ema + 0.3 * det["confidence"]
        tr.plausibility_ema = 0.7 * tr.plausibility_ema + 0.3 * det["plausibility"]
        if det["essence_vector"] is not None:
            tr.essence_vector = det["essence_vector"]
            tr.obs_emb.append((float(t), np.asarray(det["essence_vector"], dtype=np.float64).reshape(-1).copy()))

        tr.label_votes[det["label"]] = tr.label_votes.get(det["label"], 0.0) + det["quality"]
        tr.hits += 1
        tr.obs_xyz.append(np.asarray(det["pos_w"], dtype=np.float64).reshape(3).copy())
        tr.obs_extent.append(np.asarray(det["half_extents"], dtype=np.float64).reshape(3).copy())
        tr.seen_frames.add(int(self.stats["frames"]))
        tr.consecutive_misses = 0
        tr.contradicted_misses = 0
        tr.t_last_seen = t
        tr.in_view = True
        tr.last_predicted_flag = 0

        # Early velocity damping under camera jitter when static prior holds and net displacement is small
        if tr.hits <= 3 and tr.static_lo > 0.0:
            tr.kf.x[3:] *= 0.50

        # Staticness Bayesian update (ground-plane speed likelihood ratio, jitter & net-displacement aware)
        if tr.hits >= 3:
            vel = tr.kf.vel
            v_xz = math.hypot(float(vel[0]), float(vel[2]))
            v_net = tr.net_speed_xz
            if tr.history_span_s >= 0.40 and v_net < 0.35 and v_xz > 1e-6:
                scale_v = min(1.0, max(v_net, 0.35 * v_xz) / v_xz)
                vx_eff, vz_eff = float(vel[0]) * scale_v, float(vel[2]) * scale_v
            else:
                vx_eff, vz_eff = float(vel[0]), float(vel[2])
            eff_vel_sig = float(math.hypot(tr.kf.vel_sigma, self._cam_jitter_m / max(dt_seen, 0.1)))
            lr = float(np.clip(speed_llr(vx_eff, vz_eff, eff_vel_sig), -3.0, 3.0))
            tr.static_lo = float(np.clip(tr.static_lo + 0.45 * lr, -8.0, 8.0))
            if tr.is_static:
                # Damp residual velocity noise on confirmed static objects
                tr.kf.x[3:] *= 0.20
            elif tr.static_lo >= 0.0 and v_xz < 1.5 * eff_vel_sig and v_net < 0.35:
                # Suppress transient velocity blow-up when speed is within camera-jitter uncertainty
                tr.kf.x[3:] *= 0.35

        # Bayesian confirmation log-odds update (evidence weighted by quality * spatial coherence)
        coh_scale = max(0.35, eff_sigma, 0.35 * obj_rad)
        spatial_coh = math.exp(-0.5 * (innov_norm / coh_scale) ** 2)
        eff_q = math.sqrt(float(np.clip(det["quality"], 0.01, 1.0)))
        if spatial_coh >= 0.25:
            p_ev = float(np.clip(0.50 + 0.42 * eff_q * spatial_coh, 0.52, 0.94))
            tr.confirm_lo = float(np.clip(tr.confirm_lo + _logit(p_ev), -6.0, 10.0))
        else:
            tr.confirm_lo = float(np.clip(tr.confirm_lo - 0.30, -6.0, 10.0))

        # Promotion check: tentative -> confirmed (re-verify track-level metric plausibility)
        if not tr.confirmed and tr.hits >= self.cfg.confirm_frames and tr.confirm_prob >= self.cfg.confirm_prob:
            med_res = float(np.median(tr.residuals)) if tr.residuals else 0.0
            res_cap = max(0.85, 2.5 * max(eff_sigma, 0.25), 0.65 * float(np.max(tr.half_extents)))
            tr_plaus = metric_plausibility(tr.label, 2.0 * tr.half_extents)
            if med_res <= res_cap and tr_plaus["plausible"] and float(tr_plaus["score"]) >= self.cfg.plausibility_min:
                tr.confirmed = True
                tr.t_confirmed = float(t)
                self.stats["confirmed_promoted"] += 1

    def _create_tentative(self, det: Dict[str, Any], t: float) -> WorldObjectTrack:
        oid = self._next_obj_id
        self._next_obj_id += 1
        # Start from a skeptical prior + first observation log-likelihood ratio so 1 single frame
        # can never enter confirmed WorldMap (unless confirm_frames == 1), while legitimate
        # open-vocab detections (~0.18-0.30 conf) do not start below the rejection floor.
        eff_q = math.sqrt(float(np.clip(det["quality"], 0.01, 1.0)))
        p_ev0 = float(np.clip(0.50 + 0.42 * eff_q, 0.54, 0.94))
        prior_lo = -1.20 if self.cfg.confirm_frames > 1 else 0.0
        init_lo = float(np.clip(prior_lo + _logit(p_ev0), -3.0, 6.0))
        static_prior = float(det["confidence"]) * self.staticness.logodds(det["label"])
        tr = WorldObjectTrack(
            obj_id=oid,
            kf=_Kalman3D(det["pos_w"], det["sigma"]),
            half_extents=det["half_extents"].copy(),
            label_votes={det["label"]: det["quality"]},
            confirm_lo=float(init_lo),
            static_lo=static_prior,
            t_born=t,
            t_last_seen=t,
            t_last_step=t,
            hits=1,
            confirmed=False,
            consecutive_misses=0,
            in_view=True,
            confidence_ema=det["confidence"],
            plausibility_ema=det["plausibility"],
            essence_vector=det["essence_vector"],
            track_hints={det["track_hint"]} if det["track_hint"] is not None else set(),
        )
        tr.pos_history.append((t, det["pos_w"].copy()))
        tr.filt_history.append((float(t), tr.kf.pos.copy()))
        tr.extent_hist.append(float(np.max(tr.half_extents)))
        tr.obs_xyz.append(np.asarray(det["pos_w"], dtype=np.float64).reshape(3).copy())
        tr.obs_extent.append(np.asarray(det["half_extents"], dtype=np.float64).reshape(3).copy())
        tr.seen_frames.add(int(self.stats["frames"]))
        if self.cfg.confirm_frames <= 1 and tr.confirm_prob >= self.cfg.confirm_prob:
            tr.confirmed = True
            tr.t_confirmed = float(t)
            self.stats["confirmed_promoted"] += 1
        self.tracks[oid] = tr
        self.stats["tentative_created"] += 1
        return tr

    def _handle_unmatched_tracks(self, matched_ids: Set[int], t: float) -> None:
        to_remove: List[int] = []
        for oid, tr in self.tracks.items():
            if oid in matched_ids:
                continue
            in_v = self._in_camera_view(tr.kf.pos)
            tr.in_view = in_v
            if not tr.confirmed:
                # Tentative candidate: tolerate brief open-vocab detector flicker (1 missed frame on
                # a fresh 1-hit candidate, up to tentative_max_misses once >=2 coherent hits exist)
                # while still rejecting 1-frame noise that never receives a second hit.
                tr.consecutive_misses += 1
                tr.confirm_lo -= 0.30 if in_v else 0.12
                max_m = max(2, int(self.cfg.tentative_max_misses))
                miss_cap = 2 if tr.hits <= 1 else max_m
                if tr.consecutive_misses >= miss_cap or tr.confirm_lo < -3.5:
                    to_remove.append(oid)
                    self.stats["tentative_rejected"] += 1
                continue

            # Confirmed object: 3D map is primary!
            if in_v:
                tr.consecutive_misses += 1
                tr.last_predicted_flag = 1
                in_rel = self._in_reliable_frustum(tr.kf.pos)
                free_contradicted = in_rel and self.structure.is_free_at(
                    tr.kf.pos, radius_m=min(0.40, float(np.min(tr.half_extents)))
                )
                if free_contradicted:
                    tr.contradicted_misses += 1
                else:
                    tr.contradicted_misses = max(0, tr.contradicted_misses - 1)

                if tr.is_static:
                    # Confirmed static objects are NEVER retired on misses/occlusion alone;
                    # only if actively contradicted by observed free space inside reliable frustum.
                    if tr.contradicted_misses >= self.cfg.max_miss_in_view:
                        to_remove.append(oid)
                        self.stats["confirmed_retired"] += 1
                        self.retired_objects.append(self._serialize_track(tr))
                else:
                    # Moving confirmed object: retire on sustained free-space contradiction or
                    # sustained reliable-frustum absence with excessive uncertainty.
                    if tr.contradicted_misses >= self.cfg.max_miss_in_view or (
                        in_rel
                        and tr.consecutive_misses > self.cfg.max_miss_in_view
                        and tr.kf.pos_sigma > self.cfg.ghost_sigma_max
                    ):
                        to_remove.append(oid)
                        self.stats["confirmed_retired"] += 1
                        self.retired_objects.append(self._serialize_track(tr))
            else:
                # Out of view: confirmed static objects persist in the 3D WorldMap indefinitely!
                tr.last_predicted_flag = 2
                tr.contradicted_misses = 0
                if not tr.is_static:
                    dt_unseen = max(0.0, float(t) - float(tr.t_last_seen))
                    if (
                        dt_unseen >= float(self.cfg.moving_out_of_view_horizon_s)
                        and tr.kf.pos_sigma > self.cfg.ghost_sigma_max * 2.0
                    ):
                        to_remove.append(oid)
                        self.stats["confirmed_retired"] += 1
                        self.retired_objects.append(self._serialize_track(tr))

        for oid in to_remove:
            self.tracks.pop(oid, None)

    @staticmethod
    def _aabb_containment_3d(
        xyz_a: np.ndarray, size_a: np.ndarray, xyz_b: np.ndarray, size_b: np.ndarray
    ) -> float:
        """Intersection volume divided by the smaller AABB volume (in [0, 1])."""
        sa = np.maximum(np.asarray(size_a, dtype=np.float64), 0.0)
        sb = np.maximum(np.asarray(size_b, dtype=np.float64), 0.0)
        min_vol = min(float(np.prod(sa)), float(np.prod(sb)))
        if min_vol <= 1e-9:
            return 0.0
        lo = np.maximum(xyz_a - 0.5 * sa, xyz_b - 0.5 * sb)
        hi = np.minimum(xyz_a + 0.5 * sa, xyz_b + 0.5 * sb)
        inter = float(np.prod(np.maximum(0.0, hi - lo)))
        return float(inter / min_vol)

    def _deduplicate_tracks(self) -> None:
        """Fuse 2D tracks into one object only when class, place, and co-visibility agree."""
        if len(self.tracks) <= 1:
            return
        ordered = sorted(
            self.tracks.values(),
            key=lambda tr: (int(tr.confirmed), tr.hits, tr.confirm_prob),
            reverse=True,
        )
        kept: List[WorldObjectTrack] = []
        drop_ids: List[int] = []
        for cand in ordered:
            merged = False
            c_pos, c_sig = robust_pose(cand.obs_xyz or [cand.kf.pos])
            for keep in kept:
                if normalize_class_label(keep.label) != normalize_class_label(cand.label) and not _same_furniture_group(keep.label, cand.label):
                    continue
                if keep.seen_frames & cand.seen_frames:
                    continue
                k_pos, k_sig = robust_pose(keep.obs_xyz or [keep.kf.pos])
                gap = _xz_footprint_gap(
                    k_pos, 2.0 * keep.half_extents, c_pos, 2.0 * cand.half_extents
                )
                close = gap <= float(self.cfg.fuse_gap_m)
                if keep.essence_vector is not None and cand.essence_vector is not None:
                    a = np.asarray(keep.essence_vector, dtype=np.float64).reshape(-1)
                    b = np.asarray(cand.essence_vector, dtype=np.float64).reshape(-1)
                    if a.shape == b.shape:
                        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
                        if denom > 1e-9 and float(np.dot(a, b) / denom) < float(self.cfg.fuse_appear_cos):
                            close = False
                if not close:
                    continue
                if cand.track_hints - keep.track_hints:
                    self.stats["tracker_switches_absorbed"] += 1
                keep.track_hints.update(cand.track_hints)
                keep.seen_frames.update(cand.seen_frames)
                keep.obs_xyz.extend(cand.obs_xyz)
                keep.obs_extent.extend(cand.obs_extent)
                drop_ids.append(cand.obj_id)
                self.stats["tracks_deduped"] += 1
                merged = True
                break
            if not merged:
                kept.append(cand)
        for oid in drop_ids:
            self.tracks.pop(oid, None)

    # ------------------------------------------------------------------ main universal step
    def step(self, packet: FramePacket) -> Dict[str, Any]:
        """Execute ONE unified 3D-eyes cycle for the incoming frame packet."""
        t = float(packet.timestamp)
        dt = (1.0 / max(1.0, self.cfg.fps)) if self._t_prev is None else max(1e-3, t - self._t_prev)
        self.stats["frames"] += 1

        # 1. Predict primary 3D WorldMap forward before integrating new measurements
        for tr in self.tracks.values():
            tr.imm_prev_pos = tr.kf.pos.copy()
            d_tr = max(0.0, t - tr.t_last_step)
            if d_tr > 0.0:
                if tr.confirmed and tr.is_static:
                    # Static confirmed anchors stay rock-solid (tiny process noise, zero drift)
                    tr.kf.x[3:] = 0.0
                    tr.kf.predict(d_tr, q_acc=0.002)
                else:
                    tr.kf.predict(d_tr, q_acc=1.2)
                tr.t_last_step = t

        if packet.is_blur:
            self.stats["blinks"] += 1
            self.stabilizer.blink(t)
            for tr in self.tracks.values():
                if tr.confirmed:
                    tr.in_view = self._in_camera_view(tr.kf.pos)
                    tr.last_predicted_flag = 1 if tr.in_view else 2
            self._t_prev = t
            world_pulses = self._build_confirmed_pulses(t)
            hemi_out = self._step_hemisphere(world_pulses, dt)
            return {
                "timestamp": t,
                "is_blur": True,
                "confirmed_pulses": world_pulses,
                "confirmed_count": len(world_pulses),
                "tentative_count": sum(1 for tr in self.tracks.values() if not tr.confirmed),
                "camera_pos_world": self.camera_pos_world.tolist(),
                "hemisphere": hemi_out,
            }

        # 2. Update camera pose (3D map / ego-motion)
        self._update_camera_pose(packet, dt)
        cam_p = self.camera_pos_world
        self.camera_trajectory.append(
            (round(t, 3), round(float(cam_p[0]), 3), round(float(cam_p[1]), 3), round(float(cam_p[2]), 3), round(_yaw_from_r2(self.cam_R), 4))
        )
        self._pose_history.append((float(t), self.cam_R.copy(), self.cam_T.copy(), float(self.cam_h)))

        # 3. Pre-filter detections, associate, then refresh kinematic p_stat / DynamicTrack
        dets = self._prepare_detections(packet.detections)
        matched, unmatched = self._associate(dets, t, dt)
        for oid, di in matched.items():
            self._update_track(self.tracks[oid], dets[di], t)
        created_ids: Set[int] = set()
        for di in unmatched:
            created_ids.add(self._create_tentative(dets[di], t).obj_id)
        self._handle_unmatched_tracks(set(matched.keys()) | created_ids, t)
        self._deduplicate_tracks()
        self._note_absence_for_moves(dets, t)
        self._adopt_confirmed_moves(t)
        self._refresh_dynamic_tracks(t, dt)

        # 4. Integrate structural geometry, excluding surface hits on dynamic tracks
        struct_upd = {"occupied_updates": 0, "free_updates": 0}
        if not self._last_pose_jump_rejected and packet.surface_points_cam is not None and len(packet.surface_points_cam) > 0:
            pts_cam = np.asarray(packet.surface_points_cam, dtype=np.float64).reshape(-1, 3)
            finite = np.all(np.isfinite(pts_cam), axis=1)
            depth_ok = finite & (pts_cam[:, 2] >= 0.25) & (pts_cam[:, 2] <= self.cfg.max_depth_m)
            if np.any(depth_ok):
                pts_w = self.cam_to_world(pts_cam[depth_ok])
                s_lbls = None
                if packet.surface_labels is not None:
                    s_lbls = [packet.surface_labels[i] for i, ok in enumerate(depth_ok) if ok]
                if len(pts_w) > 0:
                    struct_upd = self.structure.integrate_points(cam_p, pts_w, surface_labels=s_lbls)

        # 5. Emit ONLY confirmed 3D world objects to RightHemisphere
        world_pulses = self._build_confirmed_pulses(t)
        hemi_out = self._step_hemisphere(world_pulses, dt)
        self._t_prev = t

        return {
            "timestamp": t,
            "is_blur": False,
            "confirmed_pulses": world_pulses,
            "confirmed_count": len(world_pulses),
            "tentative_count": sum(1 for tr in self.tracks.values() if not tr.confirmed),
            "camera_pos_world": cam_p.tolist(),
            "structure_update": struct_upd,
            "hemisphere": hemi_out,
        }

    # ------------------------------------------------------------------ hemisphere & export
    def _build_confirmed_pulses(self, t: float) -> List[SensoryPulse]:
        pulses: List[SensoryPulse] = []
        for oid in sorted(self.tracks):
            tr = self.tracks[oid]
            if not tr.confirmed:
                continue
            if not self._confirmed_track_supported(tr.kf.pos):
                continue
            pos = tr.kf.pos
            vel = np.zeros(3, dtype=np.float64) if tr.is_static else tr.kf.vel
            sig = max(0.08, tr.kf.pos_sigma)
            kind = self.staticness.kind(tr.label)
            is_ag = (kind == "agent") and not tr.is_static
            pulses.append(
                SensoryPulse(
                    source_type_id=4,
                    external_ref=int(oid),
                    timestamp=float(t),
                    coords=pos.astype(np.float32),
                    velocity=vel.astype(np.float32),
                    essence_vector=tr.essence_vector,
                    confidence=float(np.clip(tr.confidence_ema * tr.confirm_prob, 0.05, 1.0)),
                    frame_id="world",
                    modality="vision",
                    uncertainty=PolarUncertainty("cartesian", (sig, sig, sig)),
                    half_extents=tr.half_extents.astype(np.float32),
                    name=tr.label,
                    is_agent=bool(is_ag),
                    predicted=int(tr.last_predicted_flag),
                )
            )
        return pulses

    def _step_hemisphere(self, world_pulses: List[SensoryPulse], dt: float) -> Optional[dict]:
        if self.hemisphere is None:
            return None
        me = self.hemisphere.core.instances.get(self.hemisphere.self_id)
        if me is not None:
            cam_p = self.camera_pos_world
            if dt > 1e-4:
                me.velocity[0] = float(0.5 * me.velocity[0] + 0.5 * (cam_p[0] - float(me.coords[0])) / dt)
                me.velocity[2] = float(0.5 * me.velocity[2] + 0.5 * (cam_p[2] - float(me.coords[2])) / dt)
            me.coords[0], me.coords[1], me.coords[2] = float(cam_p[0]), 0.0, float(cam_p[2])
        return self.hemisphere.step(world_pulses, dt=dt)

    def rescale(self, k: float) -> None:
        """Uniformly rescale world map, camera pose, tracks, and structural voxels by factor k."""
        k = float(k)
        if not math.isfinite(k) or k <= 0.0 or abs(k - 1.0) < 1e-6:
            return
        self.cam_T = self.cam_T * k
        self.cam_h *= k
        if self.cam_T3 is not None:
            self.cam_T3 = self.cam_T3 * k
        self.stabilizer._rescale(k)
        self.structure.rescale(k)
        for tr in self.tracks.values():
            tr.kf.x = tr.kf.x * k
            tr.kf.P = tr.kf.P * (k * k)
            tr.half_extents = tr.half_extents * k
            tr.pos_history = deque(
                ((t, np.asarray(p, dtype=np.float64) * k) for t, p in tr.pos_history),
                maxlen=tr.pos_history.maxlen,
            )
            if tr.static_anchor_pos is not None:
                tr.static_anchor_pos = np.asarray(tr.static_anchor_pos, dtype=np.float64) * k
            if tr.imm_prev_pos is not None:
                tr.imm_prev_pos = np.asarray(tr.imm_prev_pos, dtype=np.float64) * k
            tr.filt_history = [(t, np.asarray(p, dtype=np.float64) * k) for t, p in tr.filt_history]
        for dyn in self.dynamic_tracks.values():
            dyn.x = dyn.x * k
            dyn.P = dyn.P * (k * k)
            dyn.half_extents = dyn.half_extents * k
            for sample in dyn.samples:
                sample["xyz"] = [float(v) * k for v in sample.get("xyz") or [0.0, 0.0, 0.0]]
                sample["vel"] = [float(v) * k for v in sample.get("vel") or [0.0, 0.0, 0.0]]

    def _confirmed_track_supported(self, pos_world: np.ndarray) -> bool:
        """Keep confirmed objects near the walked trajectory or mapped structure."""
        p = np.asarray(pos_world, dtype=np.float64).reshape(3)
        radius = float(self.cfg.reliable_frustum_range_m)
        has_context = False
        if self.camera_trajectory:
            has_context = True
            cams = np.asarray([[c[1], c[2], c[3]] for c in self.camera_trajectory], dtype=np.float64)
            if float(np.min(np.linalg.norm(cams - p[None, :], axis=1))) <= radius:
                return True
        walls = self.structure.wall_footprint()
        floors = self.structure.traversable_footprint()
        parts = [arr for arr in (walls, floors) if len(arr) > 0]
        if parts:
            has_context = True
            cov = np.vstack(parts)
            if float(np.min(np.linalg.norm(cov - p[[0, 2]][None, :], axis=1))) <= radius:
                return True
        return not has_context

    def _note_absence_for_moves(self, dets: List[Dict[str, Any]], t: float) -> None:
        """Arm a MOVED candidate only when the previous rest pose is in view and empty."""
        for tr in self.tracks.values():
            if not tr.confirmed or not tr.filt_history:
                continue
            pose, resting, _segs, _events = latest_rest_pose(tr.filt_history)
            anchor = tr.pending_move_from if tr.pending_move_from is not None else pose
            if anchor is None:
                continue
            # Detections are accepted by depth, not by the tighter display frustum.
            if float(self.world_to_cam(anchor)[2]) <= 0.35:
                continue
            occupied = any(
                float(np.linalg.norm(np.asarray(det["pos_w"]) - anchor)) <= max(0.35, 3.0 * float(det["sigma"]))
                for det in dets
            )
            if occupied:
                if tr.pending_move_from is None:
                    tr.absence_hits = 0
                    tr.absence_start_t = -1.0
                continue
            if tr.absence_hits == 0:
                tr.absence_start_t = float(t)
            tr.absence_hits += 1
            if tr.absence_hits >= int(self.cfg.move_confirm_frames):
                if tr.pending_move_from is None:
                    tr.pending_move_t = float(tr.t_last_seen)
                tr.pending_move_from = np.asarray(anchor, dtype=np.float64).reshape(3).copy()
            segs = rest_segments(tr.filt_history)
            if segs:
                old = np.asarray(segs[0]["xyz"], dtype=np.float64).reshape(3)
                if tr.watched_rest is None or float(np.linalg.norm(old - tr.watched_rest)) > 0.05:
                    tr.watched_rest = old.copy()
                    tr.old_empty_hits = 0
                if self._old_spot_in_view(old):
                    occupied_old = any(
                        normalize_class_label(str(det.get("label", ""))) == normalize_class_label(tr.label)
                        and float(np.linalg.norm(np.asarray(det["pos_w"]) - old)) <= max(0.35, 3.0 * float(det["sigma"]))
                        for det in dets
                    )
                    if not occupied_old and float(np.linalg.norm((np.asarray(tr.kf.pos) - old)[[0, 2]])) >= float(self.cfg.move_floor_m):
                        tr.old_empty_hits += 1

    def _adopt_confirmed_moves(self, t: float) -> None:
        """Move a static track only after its old pose stayed empty and a new pose persisted."""
        claimed: Set[int] = set()
        for tr in list(self.tracks.values()):
            if tr.pending_move_from is None or not tr.confirmed:
                continue
            cands = []
            for oid, cand in self.tracks.items():
                if oid == tr.obj_id or oid in claimed or cand.hits < int(self.cfg.move_confirm_frames):
                    continue
                if cand.label != tr.label:
                    continue
                # The new pose must appear after the old pose went empty.
                born_after = tr.absence_start_t if tr.absence_start_t >= 0.0 else tr.pending_move_t
                if cand.t_confirmed >= 0.0 and float(cand.t_confirmed) + 1e-6 < float(born_after):
                    continue
                shift = float(np.linalg.norm(cand.kf.pos - tr.pending_move_from))
                if shift < 0.40 or shift > float(self.cfg.fuse_max_m):
                    continue
                cands.append(cand)
            if len(cands) != 1:
                continue
            cand = cands[0]
            tr.kf.reset_pos(cand.kf.pos, max(0.08, cand.kf.pos_sigma))
            tr.half_extents = cand.half_extents.copy()
            tr.t_last_seen = t
            tr.absence_hits = 0
            tr.static_lo = min(tr.static_lo, -2.5)
            tr.static_anchor_pos = None
            tr.displaced_count += 1
            self.stats["static_unlatched"] += 1
            self._note_filtered_pose(tr, t, max(0.08, cand.kf.pos_sigma))
            claimed.add(cand.obj_id)
            self.tracks.pop(cand.obj_id, None)
            self.stats["tracks_deduped"] += 1

    def _note_filtered_pose(self, tr: WorldObjectTrack, t: float, sigma_m: float) -> None:
        """Update the motion posterior from the filtered pose, then the rest mode."""
        z = tr.kf.pos.copy()
        prev_pos = tr.imm_prev_pos if tr.imm_prev_pos is not None else z
        prev_vel = tr.imm_vel if tr.imm_vel is not None else np.zeros(3)
        dt_imm = max(1e-3, t - tr.t_last_seen) if tr.filt_history else max(1e-3, t - tr.t_born)
        if tr.filt_history:
            dt_imm = max(1e-3, t - float(tr.filt_history[-1][0]))
        tr.p_stat = imm_static_update(
            tr.p_stat,
            z - prev_pos,
            z - (prev_pos + prev_vel * dt_imm),
            pose_sigma_m(sigma_m, tr.kf.pos_sigma),
            hits=max(tr.hits, 3),
        )
        tr.imm_vel = (z - prev_pos) / dt_imm
        tr.imm_prev_pos = z.copy()
        tr.filt_history.append((float(t), z.copy()))
        if len(tr.filt_history) > 480:
            tr.filt_history = tr.filt_history[-480:]
        _pose, resting, _segs, _events = latest_rest_pose(tr.filt_history)
        if resting:
            # Current mode is rest. A finished move is an event, not a dynamic object.
            tr.p_stat = max(float(tr.p_stat), 0.96)
            if tr.pending_move_from is not None and _pose is not None:
                shift = float(np.linalg.norm(np.asarray(_pose) - tr.pending_move_from))
                if shift >= 0.40:
                    tr.recorded_moved.append({
                        "kind": "MOVED",
                        "from_xyz": tr.pending_move_from.copy(),
                        "to_xyz": np.asarray(_pose, dtype=np.float64).reshape(3),
                        "shift_m": shift,
                        "t": float(t),
                    })
                tr.pending_move_from = None

    def _refresh_dynamic_tracks(self, t: float, dt: float) -> None:
        live: Set[int] = set()
        for oid, tr in self.tracks.items():
            if not tr.confirmed or not is_dynamic_p_stat(tr.p_stat):
                continue
            live.add(int(oid))
            dyn = self.dynamic_tracks.get(int(oid))
            if dyn is None:
                dyn = DynamicTrack(
                    oid, tr.kf.pos, label=tr.label, pos_sigma=tr.kf.pos_sigma,
                    sigma_v=DEFAULT_SIGMA_V, timestamp=t, half_extents=tr.half_extents,
                )
                self.dynamic_tracks[int(oid)] = dyn
            else:
                dyn.coast(max(1e-3, t - dyn.t), timestamp=t)
                dyn.update(tr.kf.pos, meas_sigma=max(0.08, tr.kf.pos_sigma), timestamp=t)
            dyn.p_stat = float(tr.p_stat)
            dyn.label = tr.label
        for oid in list(self.dynamic_tracks):
            if oid not in live:
                self.dynamic_tracks.pop(oid, None)

    def _mask_dynamic_surface(
        self,
        pts_w: np.ndarray,
        labels: Optional[List[Optional[str]]],
    ) -> Tuple[np.ndarray, Optional[List[Optional[str]]]]:
        centers, radii = [], []
        for dyn in self.dynamic_tracks.values():
            centers.append(dyn.pos)
            radii.append(float(np.max(dyn.half_extents)) + 0.20)
        if not centers:
            return pts_w, labels
        keep = mask_points_near_dynamics(pts_w, centers, radii)
        pts = pts_w[keep]
        if labels is None:
            return pts, None
        return pts, [lb for lb, ok in zip(labels, keep) if ok]

    def confirmed_objects(self) -> List[Dict[str, Any]]:
        """All currently confirmed 3D objects in the primary WorldMap."""
        out: List[Dict[str, Any]] = []
        pruned = 0
        for oid in sorted(self.tracks):
            tr = self.tracks[oid]
            if not tr.confirmed:
                continue
            support_pos, _sig = robust_pose(tr.obs_xyz or [tr.kf.pos])
            if not self._confirmed_track_supported(support_pos):
                pruned += 1
                continue
            out.append(self._serialize_track(tr))
        self._attach_carry_moves(out)
        self.stats["pruned_unsupported"] = int(pruned)
        return out

    def _attach_carry_moves(self, objects: List[Dict[str, Any]]) -> None:
        """MOVED across a track break: class C leaves an emptied place and reappears after a gap."""
        pool = list(objects) + [o for o in self.retired_objects if o.get("label")]
        used = set()
        for later in objects:
            if later.get("moved_events"):
                continue
            best = None
            for earlier in pool:
                if earlier is later or id(earlier) in used or earlier.get("moved_events"):
                    continue
                if not _same_carry_class(earlier.get("label"), later.get("label")):
                    continue
                if float(earlier.get("t_last_seen", 0.0)) >= float(later.get("t_born", 0.0)) - 1e-6:
                    continue
                gap = float(later.get("t_born", 0.0)) - float(earlier.get("t_last_seen", 0.0))
                if gap < 0.0 or gap > float(self.cfg.carry_gap_s):
                    continue
                a = np.asarray(earlier.get("xyz") or earlier.get("held_xyz"), dtype=np.float64)
                b = np.asarray(later.get("xyz") or later.get("held_xyz"), dtype=np.float64)
                shift = float(np.linalg.norm(b - a))
                gate = max(float(self.cfg.carry_min_m), 3.0 * max(float(earlier.get("sigma_m", 0.08)), float(later.get("sigma_m", 0.08))))
                if shift < gate or shift > float(self.cfg.fuse_max_m):
                    continue
                if not _appearance_ok(earlier.get("essence_vector"), later.get("essence_vector"), self.cfg.carry_appear_cos):
                    continue
                occupied = False
                for other in objects:
                    if other is later or other is earlier:
                        continue
                    if not _same_carry_class(other.get("label"), earlier.get("label")):
                        continue
                    op = np.asarray(other.get("xyz") or other.get("held_xyz"), dtype=np.float64)
                    if float(np.linalg.norm(op - a)) <= gate:
                        occupied = True
                        break
                if occupied:
                    continue
                if best is None or shift < best[0]:
                    best = (shift, earlier, a, b)
            if best is None:
                continue
            shift, earlier, a, b = best
            used.add(id(earlier))
            later["moved_events"] = [{
                "kind": "MOVED",
                "from_xyz": [round(float(x), 4) for x in a],
                "to_xyz": [round(float(x), 4) for x in b],
                "shift_m": round(float(shift), 4),
                "t": round(float(later.get("t_born", 0.0)), 3),
                "carry": True,
            }]

    def _track_moved_event(self, tr: WorldObjectTrack, sigma_m: float) -> Optional[Dict[str, Any]]:
        """MOVED only between two held rest poses. Carry frames do not set the gate."""
        samples = list(tr.filt_history) if len(tr.filt_history) >= 2 * int(self.cfg.move_confirm_frames) else []
        if not samples:
            return None
        segs = [
            seg for seg in rest_segments(samples)
            if int(seg.get("n", 0)) >= int(self.cfg.move_rest_min_frames)
            or (float(seg["t1"]) - float(seg["t0"])) >= float(self.cfg.move_rest_min_s)
        ]
        if len(segs) < 2:
            return None
        early = np.asarray(segs[0]["xyz"], dtype=np.float64).reshape(3)
        late = np.asarray(segs[-1]["xyz"], dtype=np.float64).reshape(3)
        shift = float(np.linalg.norm(late - early))
        shift_xz = float(np.linalg.norm((late - early)[[0, 2]]))
        size = 2.0 * np.asarray(tr.half_extents, dtype=np.float64).reshape(3)
        width = float(max(size[0], size[2], 0.05))
        static_tol = max(float(self.cfg.move_floor_m), float(self.cfg.move_size_frac) * width)
        iou = _xz_iou_track(early, size, late, size)
        if shift_xz < static_tol:
            return None
        if not _cluster_appearance_ok(tr, segs[0], segs[-1], float(self.cfg.move_appear_cos)):
            return None
        if int(tr.old_empty_hits) < int(self.cfg.move_confirm_frames):
            return None
        gap_s = float(segs[-1]["t0"]) - float(segs[0]["t1"])
        if (
            float(tr.p_stat) >= float(self.cfg.move_p_stat_max)
            and not _gap_had_motion(samples, segs[0], segs[-1], static_tol)
            and gap_s < 0.30
        ):
            return None
        early_pts = [p for t, p in samples if float(segs[0]["t0"]) - 1e-6 <= float(t) <= float(segs[0]["t1"]) + 1e-6]
        late_pts = [p for t, p in samples if float(segs[-1]["t0"]) - 1e-6 <= float(t) <= float(segs[-1]["t1"]) + 1e-6]
        _e, early_sig = robust_pose(early_pts or [early])
        _l, late_sig = robust_pose(late_pts or [late])
        if max(early_sig, late_sig) > float(self.cfg.move_min_m):
            return None
        for other in self.tracks.values():
            if other.obj_id == tr.obj_id or not other.obs_xyz:
                continue
            if normalize_class_label(other.label) != normalize_class_label(tr.label):
                continue
            op, _ = robust_pose(other.obs_xyz)
            if float(np.linalg.norm((op - early)[[0, 2]])) <= static_tol:
                return None
        shift = float(np.linalg.norm(late - early))
        return {
            "kind": "MOVED",
            "from_xyz": [round(float(x), 4) for x in early],
            "to_xyz": [round(float(x), 4) for x in late],
            "shift_m": round(shift, 4),
            "t": round(float(tr.t_last_seen), 3),
        }

    def _serialize_track(self, tr: WorldObjectTrack) -> Dict[str, Any]:
        pos, sig = robust_pose(tr.obs_xyz or [tr.kf.pos])
        vel = np.zeros(3, dtype=np.float64) if tr.is_static else tr.kf.vel
        half = robust_extent(_trim_extent_outliers(tr.obs_extent or [tr.half_extents], self.cfg.size_outlier_ratio), self.cfg.extent_percentile)
        size = 2.0 * half
        pose, resting, segs, events = latest_rest_pose(tr.filt_history)
        moved = self._track_moved_event(tr, sig)
        return {
            "id": str(tr.obj_id),
            "obj_id": int(tr.obj_id),
            "label": tr.label,
            "xyz": [round(float(x), 3) for x in pos],
            "size": [round(float(x), 3) for x in size],
            "velocity": [round(float(x), 3) for x in vel],
            "confidence": round(float(tr.confidence_ema), 3),
            "confirm_prob": round(float(tr.confirm_prob), 3),
            "hits": int(tr.hits),
            "static": bool(tr.is_static),
            "p_stat": round(float(tr.p_stat), 4),
            "in_view": bool(tr.in_view),
            "predicted": int(tr.last_predicted_flag),
            "tracker_hints": sorted(tr.track_hints),
            "t_born": round(float(tr.t_born), 3),
            "t_last_seen": round(float(tr.t_last_seen), 3),
            "resting": bool(resting),
            "rest_xyz": None if pose is None else [round(float(x), 4) for x in pose],
            "held_xyz": [round(float(x), 4) for x in (pose if pose is not None else pos)],
            "rest_segments": len(segs),
            "sigma_m": round(float(sig), 4),
            "moved_events": [] if moved is None else [moved],
            "extent_flag": bool(float(np.max(size)) > 1.2 and normalize_class_label(tr.label) not in {"sofa", "bed", "dining table", "couch"}),
            "essence_vector": None if tr.essence_vector is None else [round(float(x), 5) for x in np.asarray(tr.essence_vector, dtype=np.float64).reshape(-1)],
        }

    def _export_motion_tracks(self) -> List[Dict[str, Any]]:
        """Motion samples for sigma_v, including tracks that later came to rest."""
        out = [dt.to_dict() for dt in self.dynamic_tracks.values()]
        live = {int(dt.track_id) for dt in self.dynamic_tracks.values()}
        for oid, tr in self.tracks.items():
            if int(oid) in live or not tr.confirmed:
                continue
            _pose, _resting, _segs, events = latest_rest_pose(tr.filt_history)
            if not events or len(tr.filt_history) < 4:
                continue
            samples = []
            prev = None
            for t, p in tr.filt_history:
                vel = np.zeros(3) if prev is None else (p - prev[1]) / max(1e-3, t - prev[0])
                samples.append({"t": float(t), "xyz": [float(x) for x in p], "vel": [float(x) for x in vel]})
                prev = (t, p)
            out.append({
                "track_id": int(oid),
                "label": tr.label,
                "p_stat": round(float(tr.p_stat), 4),
                "samples": samples,
            })
        return out

    def export_scene_graph(self, space_id: Optional[int] = None) -> Dict[str, Any]:
        """Export unified 3D WorldMap (confirmed objects + structural boxes + free space)."""
        sid = int(space_id) if space_id is not None else int(getattr(self.hemisphere, "current_space_id", 1) or 1)
        confirmed = self.confirmed_objects()
        structural = self.structure.export_structural_boxes()
        struct_summary = self.structure.summary()
        return {
            "version": "0.3.0",
            "space_id": sid,
            "objects": structural + confirmed,
            "confirmed_objects": confirmed,
            "structural_objects": structural,
            "structure": struct_summary,
            "dynamic_tracks": self._export_motion_tracks(),
            "camera_trajectory": [list(p) for p in self.camera_trajectory],
            "camera_centers_xyz": [[p[1], p[2], p[3]] for p in self.camera_trajectory],
            "stats": dict(self.stats),
        }

    def sync_to_workspace(self, hemisphere: Optional[Any] = None, space_id: Optional[int] = None) -> Optional[dict]:
        """Load the unified 3D WorldMap (structural walls + confirmed objects) into MentalWorkspace."""
        hemi = hemisphere or self.hemisphere
        if hemi is None or not hasattr(hemi, "load_scene_graph_to_workspace"):
            return None
        sg = self.export_scene_graph(space_id=space_id)
        if not sg["objects"]:
            return {"loaded": 0, "space_id": sg["space_id"]}
        return hemi.load_scene_graph_to_workspace(sg, space_id=sg["space_id"], scale_m=1.0)

    def summary(self) -> Dict[str, Any]:
        confirmed = self.confirmed_objects()
        by_label = Counter(o["label"] for o in confirmed)
        return {
            "version": "0.3.0",
            "confirmed_objects": len(confirmed),
            "confirmed_by_label": dict(by_label),
            "tentative_active": sum(1 for tr in self.tracks.values() if not tr.confirmed),
            "structure": self.structure.summary(),
            "stats": dict(self.stats),
            "camera_frames": len(self.camera_trajectory),
        }
