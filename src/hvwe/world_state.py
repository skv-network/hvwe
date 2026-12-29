"""HVWE v0.4.0 Gate #1: kinematic static/dynamic world state (NumPy + SQLite).

``p_stat`` comes from world-frame residual vs camera-pose uncertainty. Class names
never decide static vs dynamic. Moving tracks live in ``DynamicTrack`` and never
become SE(2) anchors or static landmarks. Between-visit ``MOVED_LANDMARK`` stays a
rigid landmark with lower ``place_persistence``.
"""
from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

P_STAT_ANCHOR = 0.95
P_STAT_DYNAMIC = 0.50
P_STAT_PRIOR = 0.72
SIGMA_POSE_FLOOR_M = 0.06
DISP_SIGMA_K = 3.0
DISP_FLOOR_M = 0.40
FRAME_JUMP_M = 0.80
IMM_OUTLIER_K = 8.0
REST_DISP_M = 0.12
REST_MIN_S = 0.40
MOVE_EVENT_M = 0.40
DEFAULT_SIGMA_V = 1.25
MIN_SIGMA_V, MAX_SIGMA_V = 0.08, 4.0
FORECAST_HORIZON_S = 0.50


def pose_sigma_m(*sigmas: float) -> float:
    vals = [SIGMA_POSE_FLOOR_M]
    for s in sigmas:
        try:
            v = float(s)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v) and v > 0.0:
            vals.append(v)
    return float(max(vals))


def displacement_gate_m(sigma_pose: float) -> float:
    return float(max(DISP_FLOOR_M, DISP_SIGMA_K * pose_sigma_m(sigma_pose)))


def world_displacement_m(positions: Sequence[np.ndarray]) -> float:
    if positions is None or len(positions) < 2:
        return 0.0
    arr = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    span = arr.max(axis=0) - arr.min(axis=0)
    return float(max(float(np.linalg.norm(arr[-1] - arr[0])), float(np.linalg.norm(span))))


def current_alignment_epoch(
    positions: Sequence[np.ndarray],
    jump_m: float = FRAME_JUMP_M,
) -> List[np.ndarray]:
    """Keep only the latest contiguous epoch; a >jump_m step starts a new frame."""
    if positions is None or len(positions) == 0:
        return []
    arr = [np.asarray(p, dtype=np.float64).reshape(3) for p in positions]
    start = 0
    gate = max(0.25, float(jump_m))
    for i in range(1, len(arr)):
        if float(np.linalg.norm(arr[i] - arr[i - 1])) > gate:
            start = i
    return arr[start:]


def robust_displacement_m(positions: Sequence[np.ndarray]) -> float:
    """Median-to-median displacement, resistant to a single depth outlier."""
    if positions is None or len(positions) < 2:
        return 0.0
    arr = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    k = 1 if len(arr) < 4 else min(3, len(arr) // 2)
    p0 = np.median(arr[:k], axis=0)
    p1 = np.median(arr[-k:], axis=0)
    return float(np.linalg.norm(p1 - p0))


def frame_consistent_displacement_m(positions: Sequence[np.ndarray]) -> float:
    """Motion evidence inside the current alignment epoch only."""
    epoch = current_alignment_epoch(positions)
    if len(epoch) < 2:
        return 0.0
    return robust_displacement_m(epoch)


def transform_positions(positions: Sequence[np.ndarray], scale: float = 1.0) -> List[np.ndarray]:
    k = float(scale)
    return [np.asarray(p, dtype=np.float64).reshape(3) * k for p in positions]


def imm_static_update(
    p_prev: float,
    innov_static: np.ndarray,
    innov_cv: np.ndarray,
    sigma_m: float,
    hits: int = 3,
) -> float:
    """IMM-lite posterior of the static model from static vs CV innovations.

    Young tracks stay near ``P_STAT_PRIOR``. If neither model explains the
    measurement, the previous posterior is kept so a frame jump is not motion.
    """
    p = float(np.clip(p_prev if p_prev is not None else P_STAT_PRIOR, 1e-3, 1.0 - 1e-3))
    if int(hits) < 3:
        return float(P_STAT_PRIOR)
    sig = max(0.05, float(sigma_m))
    ins = np.asarray(innov_static, dtype=np.float64).reshape(3)
    inc = np.asarray(innov_cv, dtype=np.float64).reshape(3)
    ns = float(np.linalg.norm(ins))
    nc = float(np.linalg.norm(inc))
    # An unexplained jump is not motion by itself. The next frames decide:
    # if the static model then explains the new pose, the posterior recovers.
    if min(ns, nc) > IMM_OUTLIER_K * sig:
        return p
    s2 = sig * sig
    ls = math.exp(-0.5 * float(np.dot(ins, ins)) / s2)
    lc = math.exp(-0.5 * float(np.dot(inc, inc)) / s2)
    if abs(ns - nc) <= 0.5 * sig:
        lc *= 0.45
    den = p * ls + (1.0 - p) * lc
    if den <= 1e-18:
        return p
    return float(np.clip((p * ls) / den, 1e-3, 1.0 - 1e-3))


def stationarity_probability(displacement_m: float, sigma_pose: float, n_obs: int = 2) -> float:
    if int(n_obs) < 2:
        return 0.72
    gate = displacement_gate_m(sigma_pose)
    disp = max(0.0, float(displacement_m))
    if disp > gate:
        return 0.0
    x = disp / max(gate, 1e-6)
    # Within the 3*sigma_pose gate, stay above the 0.95 SE(2) anchor threshold.
    return float(np.clip(1.0 - 0.04 * (x ** 2), 0.96, 1.0))


def robust_pose(points: Sequence[np.ndarray]) -> Tuple[np.ndarray, float]:
    """Median position and a robust sigma from the median absolute deviation."""
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(arr) == 0:
        return np.zeros(3), 0.25
    med = np.median(arr, axis=0)
    mad = float(np.median(np.linalg.norm(arr - med[None, :], axis=1)))
    return med, float(max(0.04, 1.4826 * mad))


def robust_extent(extents: Sequence[np.ndarray], percentile: float = 50.0) -> np.ndarray:
    arr = np.asarray(extents, dtype=np.float64).reshape(-1, 3)
    if len(arr) == 0:
        return np.array([0.2, 0.2, 0.2])
    return np.percentile(arr, float(percentile), axis=0)


def hungarian(cost: np.ndarray) -> List[Tuple[int, int]]:
    """Minimum-cost assignment. Rectangular inputs are allowed."""
    c = np.asarray(cost, dtype=np.float64)
    if c.size == 0:
        return []
    n, m = c.shape
    dim = max(n, m)
    pad = np.full((dim, dim), 1e6, dtype=np.float64)
    pad[:n, :m] = c
    u = np.zeros(dim + 1)
    v = np.zeros(dim + 1)
    p = np.zeros(dim + 1, dtype=int)
    way = np.zeros(dim + 1, dtype=int)
    for i in range(1, dim + 1):
        p[0] = i
        j0 = 0
        minv = np.full(dim + 1, np.inf)
        used = np.zeros(dim + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, dim + 1):
                if used[j]:
                    continue
                cur = pad[i0 - 1, j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(dim + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out = []
    for j in range(1, dim + 1):
        i = p[j] - 1
        jj = j - 1
        if i < n and jj < m and pad[i, jj] < 1e5:
            out.append((i, jj))
    return out


def rest_segments(
    samples: Sequence[Tuple[float, np.ndarray]],
    rest_disp_m: float = REST_DISP_M,
    rest_min_s: float = REST_MIN_S,
) -> List[Dict[str, Any]]:
    """Split a filtered pose trace into rest segments.

    A rest segment is a run whose poses stay within ``rest_disp_m`` for at
    least ``rest_min_s``. The pose of a segment is the mean of its samples.
    """
    pts = [(float(t), np.asarray(p, dtype=np.float64).reshape(3)) for t, p in samples]
    if len(pts) < 2:
        return []
    out: List[Dict[str, Any]] = []
    i = 0
    n = len(pts)
    while i < n:
        j = i
        origin = pts[i][1]
        while j + 1 < n and float(np.linalg.norm(pts[j + 1][1] - origin)) <= float(rest_disp_m):
            j += 1
        dur = pts[j][0] - pts[i][0]
        if j > i and dur >= float(rest_min_s):
            chunk = np.stack([pts[k][1] for k in range(i, j + 1)], axis=0)
            pose = chunk.mean(axis=0)
            out.append({
                "t0": pts[i][0],
                "t1": pts[j][0],
                "xyz": pose,
                "n": int(j - i + 1),
            })
            i = j + 1
        else:
            i += 1
    return out


def moved_events(
    segments: Sequence[Dict[str, Any]],
    move_m: float = MOVE_EVENT_M,
) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for a, b in zip(segments, segments[1:]):
        pa = np.asarray(a["xyz"], dtype=np.float64).reshape(3)
        pb = np.asarray(b["xyz"], dtype=np.float64).reshape(3)
        shift = float(np.linalg.norm(pb - pa))
        if shift >= float(move_m):
            events.append({
                "kind": "MOVED",
                "from_xyz": pa,
                "to_xyz": pb,
                "shift_m": shift,
                "t": float(b["t0"]),
            })
    return events


def latest_rest_pose(
    samples: Sequence[Tuple[float, np.ndarray]],
) -> Tuple[Optional[np.ndarray], bool, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (rest pose, resting_at_end, segments, moved events)."""
    segs = rest_segments(samples)
    events = moved_events(segs)
    if not segs or not samples:
        return None, False, segs, events
    t_end = float(samples[-1][0])
    resting = (t_end - float(segs[-1]["t1"])) <= 1e-6
    pose = np.asarray(segs[-1]["xyz"], dtype=np.float64).reshape(3)
    return pose, resting, segs, events


def is_dynamic_p_stat(p_stat: float) -> bool:
    return float(p_stat) < P_STAT_DYNAMIC


def object_p_stat(obj: Any, default: float = 1.0) -> float:
    if obj is None:
        return float(default)
    if isinstance(obj, dict):
        if obj.get("p_stat") is not None:
            return float(np.clip(obj["p_stat"], 0.0, 1.0))
        meta = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
        if meta.get("p_stat") is not None:
            return float(np.clip(meta["p_stat"], 0.0, 1.0))
        return 0.0 if obj.get("dynamic") is True else float(default)
    meta = getattr(obj, "metadata", None)
    if isinstance(meta, dict) and meta.get("p_stat") is not None:
        return float(np.clip(meta["p_stat"], 0.0, 1.0))
    p = getattr(obj, "p_stat", None)
    return float(default) if p is None else float(np.clip(p, 0.0, 1.0))


def place_persistence(p_stat: float, visits_seen: int = 1, moved_count: int = 0) -> float:
    base = float(np.clip(p_stat, 0.0, 1.0))
    if int(moved_count) > 0:
        base *= 0.5 ** min(int(moved_count), 4)
    if int(visits_seen) < 2:
        base *= 0.90
    return float(np.clip(base, 0.0, 1.0))


def is_static_anchor(
    p_stat: float, visits_seen: int = 1, *, first_reloc: bool = False,
    confidence: float = 1.0, moved_count: int = 0,
) -> bool:
    if place_persistence(p_stat, visits_seen, moved_count) < 0.50 or float(p_stat) <= P_STAT_ANCHOR:
        return False
    if int(visits_seen) >= 2:
        return True
    return bool(first_reloc and float(confidence) >= 0.70)


def filter_static_objects(objects: Sequence[Any]) -> List[Any]:
    return [o for o in objects if not is_dynamic_p_stat(object_p_stat(o))]


def mask_points_near_dynamics(points_world: np.ndarray, centers: Sequence[np.ndarray], radii: Sequence[float]) -> np.ndarray:
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    keep = np.ones(len(pts), dtype=bool)
    for c, r in zip(centers, radii):
        keep &= np.linalg.norm(pts - np.asarray(c, dtype=np.float64).reshape(3)[None, :], axis=1) > max(0.25, float(r))
    return keep


def _cv_FQ(dt: float, sigma_v: float) -> Tuple[np.ndarray, np.ndarray]:
    F = np.eye(6, dtype=np.float64)
    F[0, 3] = F[1, 4] = F[2, 5] = dt
    q, dt2, dt3 = sigma_v ** 2, dt * dt, dt ** 3
    Q = np.zeros((6, 6), dtype=np.float64)
    for i, j in ((0, 3), (1, 4), (2, 5)):
        Q[i, i], Q[j, j], Q[i, j] = q * dt3 / 3.0, q * dt, q * dt2 / 2.0
        Q[j, i] = Q[i, j]
    return F, Q


class DynamicTrack:
    """6-state constant-velocity 3D Kalman track with short-horizon forecast."""

    __slots__ = ("track_id", "label", "x", "P", "sigma_v", "t", "hits", "misses", "p_stat", "samples", "half_extents")

    def __init__(self, track_id: Any, pos: np.ndarray, *, label: str = "object", pos_sigma: float = 0.25,
                 sigma_v: float = DEFAULT_SIGMA_V, timestamp: float = 0.0, half_extents: Optional[np.ndarray] = None) -> None:
        p = np.asarray(pos, dtype=np.float64).reshape(3)
        self.track_id, self.label = track_id, str(label)
        self.x = np.array([p[0], p[1], p[2], 0.0, 0.0, 0.0], dtype=np.float64)
        s2 = max(0.04, float(pos_sigma)) ** 2
        self.P = np.diag([s2, s2, s2, 0.6, 0.35, 0.6]).astype(np.float64)
        self.sigma_v = float(np.clip(sigma_v, MIN_SIGMA_V, MAX_SIGMA_V))
        self.t, self.hits, self.misses, self.p_stat = float(timestamp), 1, 0, 0.72
        he = np.array([0.25, 0.45, 0.25]) if half_extents is None else np.asarray(half_extents, dtype=np.float64).reshape(3)
        self.half_extents = np.maximum(0.05, he)
        self.samples: List[Dict[str, Any]] = [{"t": self.t, "xyz": p.tolist(), "vel": [0.0, 0.0, 0.0]}]

    @property
    def pos(self) -> np.ndarray:
        return self.x[:3].copy()

    @property
    def vel(self) -> np.ndarray:
        return self.x[3:].copy()

    @property
    def pos_sigma(self) -> float:
        return float(math.sqrt(max(float(np.max(np.diag(self.P)[:3])), 1e-6)))

    def predict(self, dt_s: float) -> Tuple[np.ndarray, float]:
        dt = max(0.0, float(dt_s))
        if dt <= 1e-9:
            return self.pos, self.pos_sigma
        F, Q = _cv_FQ(dt, self.sigma_v)
        P = F @ self.P @ F.T + Q
        return (F @ self.x)[:3].copy(), float(math.sqrt(max(float(np.max(np.diag(P)[:3])), 1e-6)))

    def coast(self, dt_s: float, timestamp: Optional[float] = None) -> Tuple[np.ndarray, float]:
        dt = max(0.0, float(dt_s))
        F, Q = _cv_FQ(dt, self.sigma_v)
        self.x, self.P = F @ self.x, F @ self.P @ F.T + Q
        self.misses += 1
        if timestamp is not None:
            self.t = float(timestamp)
        return self.pos, self.pos_sigma

    def update(self, z_pos: np.ndarray, meas_sigma: float = 0.25, timestamp: Optional[float] = None) -> np.ndarray:
        z = np.asarray(z_pos, dtype=np.float64).reshape(3)
        r2 = max(0.04, float(meas_sigma)) ** 2
        H = np.zeros((3, 6), dtype=np.float64)
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        innov = z - self.x[:3]
        S = self.P[:3, :3] + r2 * np.eye(3)
        K = self.P[:, :3] @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + r2 * (K @ K.T)
        self.hits, self.misses = self.hits + 1, 0
        if timestamp is not None:
            self.t = float(timestamp)
        self.samples.append({"t": float(self.t), "xyz": self.pos.tolist(), "vel": self.vel.tolist()})
        self.samples = self.samples[-64:]
        return innov

    def to_dict(self) -> Dict[str, Any]:
        pred, sig = self.predict(FORECAST_HORIZON_S)
        return {
            "track_id": self.track_id, "label": self.label, "p_stat": round(float(self.p_stat), 4),
            "xyz": [round(float(v), 4) for v in self.pos], "velocity": [round(float(v), 4) for v in self.vel],
            "sigma_m": round(float(self.pos_sigma), 4), "sigma_v": round(float(self.sigma_v), 4),
            "forecast_xyz": [round(float(v), 4) for v in pred], "sigma_pred": round(float(sig), 4),
            "hits": int(self.hits), "misses": int(self.misses), "samples": list(self.samples),
        }


def forecast_pairs(samples: Sequence[Dict[str, Any]], horizon_s: float = FORECAST_HORIZON_S):
    rows = sorted(samples, key=lambda s: float(s.get("t", 0.0)))
    h = float(np.clip(horizon_s, 0.5, 1.0))
    out = []
    for i, s in enumerate(rows):
        t0 = float(s.get("t", 0.0))
        best, best_err = None, None
        for u in rows[i + 1:]:
            dt = float(u.get("t", 0.0)) - t0
            if dt < 0.45:
                continue
            if dt > 1.05:
                break
            err = abs(dt - h)
            if best is None or err < best_err:
                best, best_err = u, err
        if best is None:
            continue
        dt = float(best["t"]) - t0
        out.append((
            np.asarray(s.get("xyz") or [0, 0, 0], dtype=np.float64).reshape(3),
            np.asarray(s.get("vel") or [0, 0, 0], dtype=np.float64).reshape(3),
            np.asarray(best.get("xyz") or [0, 0, 0], dtype=np.float64).reshape(3),
            dt,
        ))
    return out


def forecast_nll(tracks: Sequence[Dict[str, Any]], sigma_v: float, horizon_s: float = FORECAST_HORIZON_S,
                 meas_sigma: float = 0.12) -> Tuple[float, float, int]:
    from .bayesian_sleep import gaussian_pos_nll
    nlls, errs = [], []
    sv = float(np.clip(sigma_v, MIN_SIGMA_V, MAX_SIGMA_V))
    for tr in tracks:
        for p0, v0, fut, dt in forecast_pairs(tr.get("samples") or [], horizon_s=horizon_s):
            err = fut - (p0 + v0 * dt)
            sig = math.sqrt(meas_sigma ** 2 + (sv * dt) ** 2 + 0.04 ** 2)
            nlls.append(gaussian_pos_nll(err, sig))
            errs.append(float(np.linalg.norm(err)))
    if not nlls:
        return 0.0, 0.0, 0
    return float(np.mean(nlls)), float(np.mean(errs)), int(len(nlls))


def fit_sigma_v(tracks: Sequence[Dict[str, Any]], horizon_s: float = FORECAST_HORIZON_S) -> float:
    acc = []
    for tr in tracks:
        for p0, v0, fut, dt in forecast_pairs(tr.get("samples") or [], horizon_s=horizon_s):
            acc.append(float(np.linalg.norm(fut - (p0 + v0 * dt))) / max(dt, 1e-3))
    if not acc:
        return DEFAULT_SIGMA_V
    return float(np.clip(math.sqrt(float(np.mean(np.square(acc)))), MIN_SIGMA_V, MAX_SIGMA_V))


def split_held_out_tracks(tracks: Sequence[Dict[str, Any]], hold_frac: float = 0.40):
    train, held = [], []
    for tr in tracks:
        samples = list(tr.get("samples") or [])
        item = dict(tr)
        if len(samples) < 6:
            train.append(item)
            continue
        cut = max(3, int(round(len(samples) * (1.0 - hold_frac))))
        a, b = dict(tr), dict(tr)
        a["samples"], b["samples"] = samples[:cut], samples[cut - 1:]
        train.append(a)
        held.append(b)
    return train, held


@dataclass
class MotionPrior:
    context_key: str
    sigma_v: float = DEFAULT_SIGMA_V
    speed_mean: float = 0.0
    speed_std: float = 0.0
    n_obs: int = 0


class WorldStateStore:
    """SQLite persistence for dynamic tracks and compact motion priors."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        conn.execute("""CREATE TABLE IF NOT EXISTS dynamic_tracks (
            track_id TEXT NOT NULL, episode_id TEXT NOT NULL, space_id INTEGER NOT NULL,
            label TEXT NOT NULL, p_stat REAL NOT NULL, samples_json TEXT NOT NULL,
            speed_mean REAL NOT NULL, speed_std REAL NOT NULL, PRIMARY KEY (track_id, episode_id))""")
        conn.execute("""CREATE TABLE IF NOT EXISTS motion_priors (
            context_key TEXT PRIMARY KEY, sigma_v REAL NOT NULL, speed_mean REAL NOT NULL,
            speed_std REAL NOT NULL, n_obs INTEGER NOT NULL)""")
        conn.commit()

    def save_tracks(self, episode_id: str, space_id: int, tracks: Sequence[Dict[str, Any]]) -> int:
        n = 0
        for tr in tracks:
            samples = tr.get("samples") or []
            speeds = [float(np.linalg.norm(s.get("vel") or [0, 0, 0])) for s in samples]
            self.conn.execute(
                "INSERT OR REPLACE INTO dynamic_tracks VALUES (?,?,?,?,?,?,?,?)",
                (str(tr.get("track_id")), str(episode_id), int(space_id), str(tr.get("label") or "object"),
                 float(tr.get("p_stat", 0.0) or 0.0), json.dumps(samples),
                 float(np.mean(speeds) if speeds else 0.0), float(np.std(speeds) if speeds else 0.0)),
            )
            n += 1
        self.conn.commit()
        return n

    def load_tracks(self, space_id: Optional[int] = None) -> List[Dict[str, Any]]:
        q = "SELECT track_id, episode_id, space_id, label, p_stat, samples_json FROM dynamic_tracks"
        rows = self.conn.execute(q if space_id is None else q + " WHERE space_id = ?",
                                 () if space_id is None else (int(space_id),))
        return [{"track_id": a, "episode_id": b, "space_id": int(c), "label": d, "p_stat": float(e),
                 "samples": json.loads(f or "[]")} for a, b, c, d, e, f in rows]

    def save_prior(self, prior: MotionPrior) -> None:
        self.conn.execute("INSERT OR REPLACE INTO motion_priors VALUES (?,?,?,?,?)",
                          (prior.context_key, float(prior.sigma_v), float(prior.speed_mean),
                           float(prior.speed_std), int(prior.n_obs)))
        self.conn.commit()

    def load_prior(self, context_key: str = "global") -> MotionPrior:
        row = self.conn.execute("SELECT context_key, sigma_v, speed_mean, speed_std, n_obs FROM motion_priors WHERE context_key=?",
                                (str(context_key),)).fetchone()
        if row is None:
            return MotionPrior(context_key=str(context_key))
        return MotionPrior(row[0], float(row[1]), float(row[2]), float(row[3]), int(row[4]))


def transform_dynamic_tracks(tracks: Sequence[Dict[str, Any]], R: np.ndarray, t_xz: np.ndarray, dy: float) -> List[Dict[str, Any]]:
    R = np.asarray(R, dtype=np.float64).reshape(2, 2)
    t_xz = np.asarray(t_xz, dtype=np.float64).reshape(2)
    out = []
    for tr in tracks or []:
        item = dict(tr)
        samples = []
        for s in tr.get("samples") or []:
            xyz = np.asarray(s.get("xyz") or [0, 0, 0], dtype=np.float64).reshape(3)
            vel = np.asarray(s.get("vel") or [0, 0, 0], dtype=np.float64).reshape(3)
            xz, vxz = R @ xyz[[0, 2]] + t_xz, R @ vel[[0, 2]]
            samples.append({"t": float(s.get("t", 0.0)),
                            "xyz": [float(xz[0]), float(xyz[1]) + float(dy), float(xz[1])],
                            "vel": [float(vxz[0]), float(vel[1]), float(vxz[1])]})
        item["samples"] = samples
        out.append(item)
    return out
