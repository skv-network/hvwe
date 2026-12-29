"""8-cm voxel object footprints, ray-through emptiness, and support graph.

Pure NumPy. One config. Object identity is an accumulated voxel set, not a
centroid plus width. A within-session or cross-session move needs both new
occupied space and a verified empty old spot.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

Voxel = Tuple[int, int, int]


@dataclass(frozen=True)
class VoxelWorldConfig:
    """Single shared config for voxel footprints and move scoring."""

    voxel_size_m: float = 0.08
    max_voxels_object: int = 512
    max_voxels_obs: int = 256
    thumb_wh: Tuple[int, int] = (64, 48)
    gap_cells: int = 2
    dino_min_cos: float = 0.50
    dino_ema: float = 0.35
    clearance_m: float = 0.15
    min_seen_frac: float = 0.15
    min_seen_abs: int = 3
    min_depth_m: float = 0.10
    y_tol_m: float = 0.09
    p_moved_min: float = 0.35
    dilate_cells: int = 1
    jump_sigma_k: float = 3.0
    carry_gap_s: float = 8.0


CFG = VoxelWorldConfig()


def _as_ijk(vox: Any) -> np.ndarray:
    arr = np.asarray(vox if vox is not None else np.zeros((0, 3)), dtype=np.int32)
    if arr.size == 0:
        return np.zeros((0, 3), dtype=np.int32)
    return arr.reshape(-1, 3)


def _voxel_set(vox: Any) -> Set[Voxel]:
    return {(int(a), int(b), int(c)) for a, b, c in _as_ijk(vox)}


def _l2(vec: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if vec is None:
        return None
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        return v
    return v / n


def cosine_sim(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 1.0
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    if va.size == 0 or vb.size == 0 or va.shape != vb.shape:
        return 1.0
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))


def points_to_voxels(pts_world: np.ndarray, voxel_size: float = CFG.voxel_size_m) -> np.ndarray:
    pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.int16)
    vs = max(1e-6, float(voxel_size))
    ijk = np.floor(pts / vs).astype(np.int32)
    # Unique rows, stable order.
    _, idx = np.unique(ijk, axis=0, return_index=True)
    return ijk[np.sort(idx)].astype(np.int16)


def invert_se3(T: np.ndarray) -> np.ndarray:
    M = np.asarray(T, dtype=np.float64).reshape(4, 4)
    R = M[:3, :3]
    t = M[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def pose_to_T_world_cam(
    cam_R3: Optional[np.ndarray] = None,
    cam_T3: Optional[np.ndarray] = None,
    cam_R: Optional[np.ndarray] = None,
    cam_T: Optional[np.ndarray] = None,
    cam_h: float = 1.5,
) -> np.ndarray:
    """Camera-to-world 4x4. Camera frame is x right, y up, z forward."""
    T = np.eye(4, dtype=np.float64)
    if cam_R3 is not None and cam_T3 is not None:
        T[:3, :3] = np.asarray(cam_R3, dtype=np.float64).reshape(3, 3)
        T[:3, 3] = np.asarray(cam_T3, dtype=np.float64).reshape(3)
        return T
    R2 = np.eye(2, dtype=np.float64) if cam_R is None else np.asarray(cam_R, dtype=np.float64).reshape(2, 2)
    t2 = np.zeros(2, dtype=np.float64) if cam_T is None else np.asarray(cam_T, dtype=np.float64).reshape(-1)[:2]
    # world xz = R2 @ cam xz + t2; y_world = y_cam + cam_h
    T[0, 0] = float(R2[0, 0])
    T[0, 2] = float(R2[0, 1])
    T[2, 0] = float(R2[1, 0])
    T[2, 2] = float(R2[1, 1])
    T[0, 3] = float(t2[0])
    T[1, 3] = float(cam_h)
    T[2, 3] = float(t2[1])
    return T


def se2_dy_matrix(R: np.ndarray, t_xz: np.ndarray, dy: float) -> np.ndarray:
    """4x4 for xz_new = R @ xz + t, y_new = y + dy. R is the HVWE 2x2 yaw."""
    Rm = np.asarray(R, dtype=np.float64).reshape(2, 2)
    t = np.asarray(t_xz, dtype=np.float64).reshape(2)
    T = np.eye(4, dtype=np.float64)
    T[0, 0] = float(Rm[0, 0])
    T[0, 2] = float(Rm[0, 1])
    T[2, 0] = float(Rm[1, 0])
    T[2, 2] = float(Rm[1, 1])
    T[0, 3] = float(t[0])
    T[1, 3] = float(dy)
    T[2, 3] = float(t[1])
    return T


def apply_se3(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    M = np.asarray(T, dtype=np.float64).reshape(4, 4)
    return p @ M[:3, :3].T + M[:3, 3][None, :]


def parse_map_to_visit2(T_map_to_visit2: Any) -> Optional[np.ndarray]:
    """Accept a 4x4, a visit2-to-map SE(2)+dy dict, or None (already aligned)."""
    if T_map_to_visit2 is None:
        return None
    if isinstance(T_map_to_visit2, dict):
        if T_map_to_visit2.get("T_map_to_visit2") is not None:
            return np.asarray(T_map_to_visit2["T_map_to_visit2"], dtype=np.float64).reshape(4, 4)
        # AlignmentInfo / visit2->map: invert into map->visit2.
        yaw = float(T_map_to_visit2.get("yaw_deg", 0.0) or 0.0)
        c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
        R = np.array([[c, s], [-s, c]], dtype=np.float64)
        if T_map_to_visit2.get("R") is not None:
            R = np.asarray(T_map_to_visit2["R"], dtype=np.float64).reshape(2, 2)
        t = np.array(
            [float(T_map_to_visit2.get("tx", 0.0) or 0.0), float(T_map_to_visit2.get("tz", 0.0) or 0.0)],
            dtype=np.float64,
        )
        dy = float(T_map_to_visit2.get("dy", 0.0) or 0.0)
        return invert_se3(se2_dy_matrix(R, t, dy))
    arr = np.asarray(T_map_to_visit2, dtype=np.float64)
    if arr.size == 16:
        return arr.reshape(4, 4)
    return None


def transform_voxels(
    vox: Any,
    T: Optional[np.ndarray],
    voxel_size: float = CFG.voxel_size_m,
) -> Set[Voxel]:
    keys = _voxel_set(vox)
    if not keys or T is None:
        return keys
    pts = (np.asarray(sorted(keys), dtype=np.float64) + 0.5) * float(voxel_size)
    moved = apply_se3(pts, T)
    return _voxel_set(points_to_voxels(moved, voxel_size))


def scale_intrinsics(K: np.ndarray, src_wh: Tuple[int, int], dst_wh: Tuple[int, int]) -> np.ndarray:
    Ks = np.asarray(K, dtype=np.float64).reshape(3, 3).copy()
    sw, sh = float(src_wh[0]), float(src_wh[1])
    dw, dh = float(dst_wh[0]), float(dst_wh[1])
    sx = dw / max(sw, 1.0)
    sy = dh / max(sh, 1.0)
    Ks[0, 0] *= sx
    Ks[1, 1] *= sy
    Ks[0, 2] *= sx
    Ks[1, 2] *= sy
    return Ks


def downsample_depth(depth_hw: np.ndarray, thumb_wh: Tuple[int, int] = CFG.thumb_wh) -> np.ndarray:
    depth = np.asarray(depth_hw, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError("depth_hw must be HxW")
    tw, th = int(thumb_wh[0]), int(thumb_wh[1])
    h, w = depth.shape
    if (w, h) == (tw, th):
        return depth.astype(np.float32)
    ys = np.clip((((np.arange(th) + 0.5) * (h / float(th)) - 0.5).round()).astype(np.int32), 0, h - 1)
    xs = np.clip((((np.arange(tw) + 0.5) * (w / float(tw)) - 0.5).round()).astype(np.int32), 0, w - 1)
    return depth[ys][:, xs].astype(np.float32)


def _finite_depths(vals: np.ndarray) -> np.ndarray:
    z = np.asarray(vals, dtype=np.float64).reshape(-1)
    return z[np.isfinite(z) & (z > CFG.min_depth_m)]


def foreground_depth_ref(depth_hw: np.ndarray, bbox: Sequence[float], mask: Optional[np.ndarray] = None) -> Optional[float]:
    """Robust foreground depth from the inner core of a box, optionally masked."""
    depth = np.asarray(depth_hw, dtype=np.float64)
    h, w = depth.shape
    x1, y1, x2, y2 = [float(v) for v in bbox]
    u0 = int(np.clip(np.floor(min(x1, x2)), 0, w - 1))
    u1 = int(np.clip(np.ceil(max(x1, x2)), 0, w - 1))
    v0 = int(np.clip(np.floor(min(y1, y2)), 0, h - 1))
    v1 = int(np.clip(np.ceil(max(y1, y2)), 0, h - 1))
    if u1 <= u0 or v1 <= v0:
        return None
    bw = max(1, u1 - u0)
    bh = max(1, v1 - v0)
    iu0 = int(np.clip(round(u0 + 0.225 * bw), 0, w - 1))
    iu1 = int(np.clip(round(u1 - 0.225 * bw), 0, w - 1))
    iv0 = int(np.clip(round(v0 + 0.225 * bh), 0, h - 1))
    iv1 = int(np.clip(round(v1 - 0.225 * bh), 0, h - 1))
    if iu1 <= iu0:
        iu0, iu1 = u0, u1
    if iv1 <= iv0:
        iv0, iv1 = v0, v1
    core = depth[iv0 : iv1 + 1, iu0 : iu1 + 1]
    if mask is not None:
        m = np.asarray(mask)
        if m.shape[:2] == depth.shape:
            core_m = m[iv0 : iv1 + 1, iu0 : iu1 + 1].astype(bool)
            core = np.where(core_m, core, np.nan)
    vals = _finite_depths(core)
    if vals.size == 0:
        box = depth[v0 : v1 + 1, u0 : u1 + 1]
        if mask is not None and np.asarray(mask).shape[:2] == depth.shape:
            box = np.where(np.asarray(mask)[v0 : v1 + 1, u0 : u1 + 1].astype(bool), box, np.nan)
        vals = _finite_depths(box)
    if vals.size == 0:
        return None
    return float(np.percentile(vals, 35.0))


def foreground_depth_band(z_ref: float) -> Tuple[float, float]:
    """Scale-aware near/far gates around the foreground reference depth."""
    z = max(CFG.min_depth_m, float(z_ref))
    near = max(0.20, 0.15 * z)
    far = min(1.20, max(0.35, 0.25 * z))
    return float(z - near), float(z + far)


def lift_bbox_points(
    depth_hw: np.ndarray,
    bbox: Sequence[float],
    K: np.ndarray,
    T_world_cam: np.ndarray,
    stride: int = 2,
    max_points: int = 2048,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Depth-masked 3D points of a 2D box, in world coordinates (y up).

    Background pixels inside the box are dropped by an optional mask and by a
    foreground depth band around the inner-core reference depth.
    """
    depth = np.asarray(depth_hw, dtype=np.float64)
    h, w = depth.shape
    x1, y1, x2, y2 = [float(v) for v in bbox]
    u0 = int(np.clip(np.floor(min(x1, x2)), 0, w - 1))
    u1 = int(np.clip(np.ceil(max(x1, x2)), 0, w - 1))
    v0 = int(np.clip(np.floor(min(y1, y2)), 0, h - 1))
    v1 = int(np.clip(np.ceil(max(y1, y2)), 0, h - 1))
    if u1 <= u0 or v1 <= v0:
        return np.zeros((0, 3), dtype=np.float64)
    step = max(1, int(stride))
    us = np.arange(u0, u1 + 1, step)
    vs = np.arange(v0, v1 + 1, step)
    uu, vv = np.meshgrid(us, vs)
    z = depth[vv, uu]
    ok = np.isfinite(z) & (z > CFG.min_depth_m)
    if mask is not None:
        m = np.asarray(mask)
        if m.shape[:2] == depth.shape:
            ok &= m[vv, uu].astype(bool)
    z_ref = foreground_depth_ref(depth, bbox, mask=mask)
    if z_ref is not None:
        z_lo, z_hi = foreground_depth_band(z_ref)
        ok &= (z >= z_lo) & (z <= z_hi)
    if not np.any(ok):
        return np.zeros((0, 3), dtype=np.float64)
    uu = uu[ok].astype(np.float64)
    vv = vv[ok].astype(np.float64)
    z = z[ok]
    Km = np.asarray(K, dtype=np.float64).reshape(3, 3)
    fx, fy = float(Km[0, 0]), float(Km[1, 1])
    cx, cy = float(Km[0, 2]), float(Km[1, 2])
    x = (uu - cx) * z / max(fx, 1e-6)
    y = (cy - vv) * z / max(fy, 1e-6)
    pts_cam = np.stack([x, y, z], axis=1)
    pts_w = apply_se3(pts_cam, T_world_cam)
    if len(pts_w) > int(max_points):
        sel = np.linspace(0, len(pts_w) - 1, int(max_points)).astype(np.int32)
        pts_w = pts_w[sel]
    return pts_w


@dataclass
class VoxelObject:
    obj_id: int
    cls_name: str
    dinov2: Optional[np.ndarray]
    voxels: Set[Voxel]
    voxel_hits: Dict[Voxel, int]
    support_id: int = 0
    p_stat: float = 0.95
    obs_frames: int = 0
    frame_ids: Set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.obj_id = int(self.obj_id)
        self.cls_name = str(self.cls_name)
        self.dinov2 = _l2(self.dinov2)
        self.voxels = set(self.voxels or [])
        self.voxel_hits = {tuple(k): int(v) for k, v in dict(self.voxel_hits or {}).items()}
        self.support_id = int(self.support_id)
        self.p_stat = float(self.p_stat)
        self.obs_frames = int(self.obs_frames)
        self.frame_ids = set(int(x) for x in (self.frame_ids or []))

    def add_voxels(
        self,
        vox_ijk: Any,
        dino_vec: Optional[np.ndarray] = None,
        max_voxels: int = CFG.max_voxels_object,
        frame_id: Optional[int] = None,
    ) -> None:
        keys = _as_ijk(vox_ijk)
        for row in keys:
            key = (int(row[0]), int(row[1]), int(row[2]))
            self.voxel_hits[key] = int(self.voxel_hits.get(key, 0)) + 1
            self.voxels.add(key)
        cap = max(1, int(max_voxels))
        if len(self.voxels) > cap:
            ranked = sorted(self.voxels, key=lambda k: (-int(self.voxel_hits.get(k, 0)), k))
            keep = set(ranked[:cap])
            self.voxels = keep
            self.voxel_hits = {k: self.voxel_hits[k] for k in keep if k in self.voxel_hits}
        if dino_vec is not None:
            incoming = _l2(dino_vec)
            if incoming is not None and incoming.size:
                if self.dinov2 is None or self.dinov2.size != incoming.size:
                    self.dinov2 = incoming
                else:
                    mixed = (1.0 - CFG.dino_ema) * self.dinov2 + CFG.dino_ema * incoming
                    self.dinov2 = _l2(mixed)
        self.obs_frames += 1
        if frame_id is not None:
            self.frame_ids.add(int(frame_id))

    def world_points(self, voxel_size: float = CFG.voxel_size_m) -> np.ndarray:
        if not self.voxels:
            return np.zeros((0, 3), dtype=np.float64)
        ijk = np.asarray(sorted(self.voxels), dtype=np.float64)
        return (ijk + 0.5) * float(voxel_size)

    def aabb(self, voxel_size: float = CFG.voxel_size_m) -> Tuple[np.ndarray, np.ndarray]:
        pts = self.world_points(voxel_size)
        if len(pts) == 0:
            z = np.zeros(3, dtype=np.float64)
            return z, z
        half = 0.5 * float(voxel_size)
        return pts.min(axis=0) - half, pts.max(axis=0) + half

    def centroid(self, voxel_size: float = CFG.voxel_size_m) -> np.ndarray:
        pts = self.world_points(voxel_size)
        if len(pts) == 0:
            return np.zeros(3, dtype=np.float64)
        return pts.mean(axis=0)

    def summary(self, voxel_size: float = CFG.voxel_size_m) -> Dict[str, Any]:
        lo, hi = self.aabb(voxel_size)
        ijk = np.asarray(sorted(self.voxels), dtype=np.int16) if self.voxels else np.zeros((0, 3), dtype=np.int16)
        return {
            "obj_id": int(self.obj_id),
            "label": self.cls_name,
            "n_voxels": int(len(self.voxels)),
            "voxel_ijk": ijk.tolist(),
            "support_id": int(self.support_id),
            "p_stat": round(float(self.p_stat), 4),
            "obs_frames": int(self.obs_frames),
            "aabb_min": [round(float(x), 4) for x in lo],
            "aabb_max": [round(float(x), 4) for x in hi],
        }


def pack_observation_for_npz(
    pts_world: np.ndarray,
    depth_hw: np.ndarray,
    T_world_cam: np.ndarray,
    K_3x3: np.ndarray,
    voxel_size: float = CFG.voxel_size_m,
    max_voxels: int = CFG.max_voxels_obs,
    thumb_wh: Tuple[int, int] = CFG.thumb_wh,
) -> Dict[str, np.ndarray]:
    """Pack one observation: object voxels plus a compact per-frame depth thumbnail."""
    vox = points_to_voxels(pts_world, voxel_size)
    if len(vox) > int(max_voxels):
        sel = np.linspace(0, len(vox) - 1, int(max_voxels)).astype(np.int32)
        vox = vox[sel]
    depth = np.asarray(depth_hw, dtype=np.float32)
    src_wh = (int(depth.shape[1]), int(depth.shape[0]))
    depth_th = downsample_depth(depth, thumb_wh).astype(np.float16)
    K_th = scale_intrinsics(K_3x3, src_wh, thumb_wh).astype(np.float32)
    T_cam_w = invert_se3(T_world_cam).astype(np.float32)
    return {
        "vox_ijk": np.asarray(vox, dtype=np.int16).reshape(-1, 3),
        "depth_th": depth_th,
        "T_cam_w": T_cam_w,
        "K_th": K_th,
    }


def voxels_touch_or_overlap(vox_a: Any, vox_b: Any, gap_cells: int = CFG.gap_cells) -> bool:
    a = _as_ijk(vox_a)
    b = _as_ijk(vox_b)
    if len(a) == 0 or len(b) == 0:
        return False
    gap = max(0, int(gap_cells))
    # Chunk to keep the pairwise check cheap for 512-voxel objects.
    for i in range(0, len(a), 64):
        chunk = a[i : i + 64]
        delta = np.abs(chunk[:, None, :] - b[None, :, :])
        if np.any(np.max(delta, axis=2) <= gap):
            return True
    return False


def _same_class(a: str, b: str) -> bool:
    return str(a or "").strip().lower() == str(b or "").strip().lower()


def merge_fragmented_objects(
    objects: Sequence[VoxelObject],
    dino_min_cos: float = CFG.dino_min_cos,
    gap_cells: int = CFG.gap_cells,
) -> List[VoxelObject]:
    """Merge same-class pieces whose 8-cm voxels touch and appearance agrees."""
    objs = list(objects)
    n = len(objs)
    if n <= 1:
        return objs
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        for j in range(i + 1, n):
            a, b = objs[i], objs[j]
            if not _same_class(a.cls_name, b.cls_name):
                continue
            if a.frame_ids and b.frame_ids and (a.frame_ids & b.frame_ids):
                continue
            if cosine_sim(a.dinov2, b.dinov2) < float(dino_min_cos):
                continue
            if voxels_touch_or_overlap(list(a.voxels), list(b.voxels), gap_cells=gap_cells):
                union(i, j)

    groups: Dict[int, List[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    merged: List[VoxelObject] = []
    for members in groups.values():
        root = objs[members[0]]
        acc = VoxelObject(
            obj_id=min(objs[k].obj_id for k in members),
            cls_name=root.cls_name,
            dinov2=None if root.dinov2 is None else root.dinov2.copy(),
            voxels=set(),
            voxel_hits={},
            support_id=root.support_id,
            p_stat=root.p_stat,
            obs_frames=0,
        )
        for k in members:
            src = objs[k]
            for key, hits in src.voxel_hits.items():
                acc.voxel_hits[key] = int(acc.voxel_hits.get(key, 0)) + int(hits)
                acc.voxels.add(key)
            acc.voxels |= set(src.voxels)
            acc.obs_frames += int(src.obs_frames)
            acc.frame_ids |= set(src.frame_ids)
            acc.p_stat = max(float(acc.p_stat), float(src.p_stat))
            if src.dinov2 is not None:
                incoming = _l2(src.dinov2)
                if acc.dinov2 is None:
                    acc.dinov2 = incoming
                elif incoming is not None and acc.dinov2.size == incoming.size:
                    acc.dinov2 = _l2((1.0 - CFG.dino_ema) * acc.dinov2 + CFG.dino_ema * incoming)
        if len(acc.voxels) > CFG.max_voxels_object:
            ranked = sorted(acc.voxels, key=lambda key: (-int(acc.voxel_hits.get(key, 0)), key))
            keep = set(ranked[: CFG.max_voxels_object])
            acc.voxels = keep
            acc.voxel_hits = {k: acc.voxel_hits.get(k, 1) for k in keep}
        merged.append(acc)
    merged.sort(key=lambda o: o.obj_id)
    return merged


def _project_points(
    pts_world: np.ndarray,
    T_cam_w: np.ndarray,
    K: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts_c = apply_se3(pts_world, T_cam_w)
    z = pts_c[:, 2]
    Km = np.asarray(K, dtype=np.float64).reshape(3, 3)
    fx, fy = float(Km[0, 0]), float(Km[1, 1])
    cx, cy = float(Km[0, 2]), float(Km[1, 2])
    u = fx * pts_c[:, 0] / np.maximum(z, 1e-6) + cx
    v = cy - fy * pts_c[:, 1] / np.maximum(z, 1e-6)
    return u, v, z


def _frame_get(frame: Any, key: str) -> Any:
    if isinstance(frame, dict):
        return frame.get(key)
    return getattr(frame, key, None)


def compute_vacated_fraction(
    old_obj: Union[VoxelObject, Any],
    visit2_frames: Sequence[Any],
    voxel_size: float = CFG.voxel_size_m,
    clearance_m: float = CFG.clearance_m,
    T_map_to_visit2: Any = None,
) -> float:
    """Fraction of seen old-object pixels whose Visit-2 depth lies behind the old surface."""
    if isinstance(old_obj, VoxelObject):
        pts = old_obj.world_points(voxel_size)
    else:
        vox = getattr(old_obj, "voxels", None)
        if vox is None and isinstance(old_obj, dict):
            vox = old_obj.get("voxels") or old_obj.get("voxel_ijk")
        pts = (np.asarray(sorted(_voxel_set(vox)), dtype=np.float64) + 0.5) * float(voxel_size) if vox is not None else np.zeros((0, 3))
    n = int(len(pts))
    if n == 0 or not visit2_frames:
        return 0.0
    T_align = parse_map_to_visit2(T_map_to_visit2)
    if T_align is not None:
        pts = apply_se3(pts, T_align)

    seen = np.zeros(n, dtype=bool)
    empty = np.zeros(n, dtype=bool)
    for frame in visit2_frames:
        depth = _frame_get(frame, "depth_th")
        T_cam_w = _frame_get(frame, "T_cam_w")
        K_th = _frame_get(frame, "K_th")
        if depth is None or T_cam_w is None or K_th is None:
            continue
        depth_th = np.asarray(depth, dtype=np.float64)
        if depth_th.ndim != 2:
            continue
        h, w = depth_th.shape
        u, v, z_old = _project_points(pts, np.asarray(T_cam_w, dtype=np.float64), np.asarray(K_th, dtype=np.float64))
        ui = np.rint(u).astype(np.int32)
        vi = np.rint(v).astype(np.int32)
        inside = (z_old > CFG.min_depth_m) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        if not np.any(inside):
            continue
        idx = np.nonzero(inside)[0]
        z_meas = depth_th[vi[idx], ui[idx]]
        valid = np.isfinite(z_meas) & (z_meas > CFG.min_depth_m)
        if not np.any(valid):
            continue
        hit = idx[valid]
        seen[hit] = True
        empty[hit] |= z_meas[valid] > (z_old[hit] + float(clearance_m))

    n_seen = int(seen.sum())
    if n_seen < max(int(CFG.min_seen_abs), int(CFG.min_seen_frac * n)):
        return 0.0
    return float(empty[seen].sum()) / float(n_seen)


def _dilate(voxels: Set[Voxel], cells: int) -> Set[Voxel]:
    if not voxels or cells <= 0:
        return set(voxels)
    out: Set[Voxel] = set()
    r = int(cells)
    for x, y, z in voxels:
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                for dz in range(-r, r + 1):
                    out.add((x + dx, y + dy, z + dz))
    return out


def score_moved_probability(
    old_obj: VoxelObject,
    new_obj: VoxelObject,
    visit2_frames: Sequence[Any],
    voxel_size: float = CFG.voxel_size_m,
    T_map_to_visit2: Any = None,
) -> Dict[str, float]:
    T_align = parse_map_to_visit2(T_map_to_visit2)
    old_vox = set(old_obj.voxels)
    new_vox = set(new_obj.voxels)
    if T_align is not None:
        # Bring map-frame footprints into the Visit-2 frame used by the depth thumbnails.
        old_vox = transform_voxels(old_vox, T_align, voxel_size)
        new_vox = transform_voxels(new_vox, T_align, voxel_size)
    dilated = _dilate(old_vox, CFG.dilate_cells)
    if not new_vox:
        f_new = 0.0
    else:
        outside = sum(1 for k in new_vox if k not in dilated)
        f_new = float(outside) / float(len(new_vox))
    aligned_old = VoxelObject(
        obj_id=old_obj.obj_id,
        cls_name=old_obj.cls_name,
        dinov2=old_obj.dinov2,
        voxels=old_vox,
        voxel_hits={k: 1 for k in old_vox},
    )
    f_vac = compute_vacated_fraction(
        aligned_old,
        visit2_frames,
        voxel_size=voxel_size,
        T_map_to_visit2=None,
    )
    dino = cosine_sim(old_obj.dinov2, new_obj.dinov2)
    p_moved = float(np.clip(f_new * f_vac * max(0.0, dino), 0.0, 1.0))
    return {
        "p_moved": p_moved,
        "f_new_space": float(f_new),
        "f_vacated": float(f_vac),
        "dino_cos": float(dino),
    }


def assign_support_graph(
    objects: Sequence[VoxelObject],
    voxel_size: float = CFG.voxel_size_m,
    y_tol_m: float = CFG.y_tol_m,
) -> List[VoxelObject]:
    """support_id 0 is the floor; otherwise the smallest footprint underneath."""
    objs = list(objects)
    boxes = []
    for obj in objs:
        lo, hi = obj.aabb(voxel_size)
        boxes.append((lo, hi, float(max(hi[0] - lo[0], 0.0) * max(hi[2] - lo[2], 0.0))))
    for i, obj in enumerate(objs):
        lo, hi, _ = boxes[i]
        cx = 0.5 * (lo[0] + hi[0])
        cz = 0.5 * (lo[2] + hi[2])
        bottom = float(lo[1])
        best_id = 0
        best_area = float("inf")
        for j, cand in enumerate(objs):
            if i == j:
                continue
            clo, chi, area = boxes[j]
            if abs(float(chi[1]) - bottom) > float(y_tol_m):
                continue
            if float(clo[1]) >= bottom - 0.5 * float(y_tol_m):
                continue
            if not (clo[0] - 1e-6 <= cx <= chi[0] + 1e-6 and clo[2] - 1e-6 <= cz <= chi[2] + 1e-6):
                continue
            if area < best_area or (abs(area - best_area) <= 1e-12 and cand.obj_id < best_id):
                best_area = area
                best_id = int(cand.obj_id)
        obj.support_id = int(best_id)
    return objs


def inherit_support_moves(
    objects: Sequence[VoxelObject],
    moved_ids: Iterable[int],
    displacements: Dict[int, np.ndarray],
    voxel_size: float = CFG.voxel_size_m,
) -> Dict[int, np.ndarray]:
    """Children of a moved support inherit its displacement."""
    moved = set(int(x) for x in moved_ids)
    out = {int(k): np.asarray(v, dtype=np.float64).reshape(3) for k, v in displacements.items()}
    by_id = {int(o.obj_id): o for o in objects}
    changed = True
    while changed:
        changed = False
        for obj in objects:
            sid = int(obj.support_id)
            if sid <= 0 or sid not in moved:
                continue
            if int(obj.obj_id) in moved and int(obj.obj_id) in out:
                continue
            parent_disp = out.get(sid)
            if parent_disp is None:
                continue
            child_disp = obj.centroid(voxel_size) - by_id[sid].centroid(voxel_size)
            # Independent motion is only the residual after the support moves.
            observed = out.get(int(obj.obj_id), np.zeros(3))
            residual = observed - parent_disp
            if float(np.linalg.norm(residual)) < 0.5 * float(np.linalg.norm(parent_disp) + 1e-6):
                out[int(obj.obj_id)] = parent_disp.copy()
                moved.discard(int(obj.obj_id))
                changed = True
            _ = child_disp
    return out


def suppress_supported_moves(
    objects: Sequence[VoxelObject],
    moved_ids: Iterable[int],
) -> Set[int]:
    """Drop independent child moves when their support already moved."""
    moved = set(int(x) for x in moved_ids)
    by_id = {int(o.obj_id): o for o in objects}
    keep = set(moved)
    for oid in list(moved):
        obj = by_id.get(int(oid))
        if obj is None:
            continue
        sid = int(obj.support_id)
        if sid > 0 and sid in moved:
            keep.discard(int(oid))
    return keep


def _jump_limit(steps: np.ndarray) -> float:
    if len(steps) == 0:
        return 0.0
    med = float(np.median(steps))
    mad = float(np.median(np.abs(steps - med)))
    sigma = max(0.02, 1.4826 * mad)
    return med + float(CFG.jump_sigma_k) * sigma


def single_judge_within_session(
    tracks: Dict[int, Dict[str, Any]],
    visit_frames: Sequence[Any],
    voxel_size: float = CFG.voxel_size_m,
) -> List[Dict[str, Any]]:
    """MOVED only after verified departure+arrival or a verified carry-gap.

    Continuous observation with slow drift appends voxels to the same object.
    """
    events: List[Dict[str, Any]] = []
    items = list(tracks.values())
    for tr in items:
        samples = list(tr.get("samples") or [])
        if len(samples) < 2:
            continue
        times = np.asarray([float(s["t"]) for s in samples], dtype=np.float64)
        xyz = np.asarray([s["xyz"] for s in samples], dtype=np.float64).reshape(-1, 3)
        steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        gaps = np.diff(times)
        continuous = bool(np.all(gaps <= 0.45))
        slow = bool(len(steps) == 0 or float(np.max(steps)) <= max(0.12, _jump_limit(steps)))
        if continuous and slow:
            continue
        # Split into rest-like halves around the largest gap or jump.
        split = int(np.argmax(gaps)) if len(gaps) else 0
        if continuous and len(steps):
            split = int(np.argmax(steps))
        old_vox = VoxelObject(
            obj_id=int(tr["obj_id"]),
            cls_name=str(tr["label"]),
            dinov2=tr.get("dino_early"),
            voxels=set(tr.get("voxels_early") or []),
            voxel_hits={},
        )
        new_vox = VoxelObject(
            obj_id=int(tr["obj_id"]),
            cls_name=str(tr["label"]),
            dinov2=tr.get("dino_late"),
            voxels=set(tr.get("voxels_late") or tr.get("voxels") or []),
            voxel_hits={},
        )
        if not old_vox.voxels or not new_vox.voxels:
            continue
        score = score_moved_probability(old_vox, new_vox, visit_frames, voxel_size=voxel_size)
        gap_s = float(gaps[split]) if len(gaps) else 0.0
        carry = (not continuous) and (0.0 < gap_s <= float(CFG.carry_gap_s))
        verified = score["p_moved"] >= float(CFG.p_moved_min)
        if not verified and not (carry and score["f_new_space"] > 0.5 and score["dino_cos"] >= CFG.dino_min_cos):
            continue
        shift = float(np.linalg.norm(xyz[-1] - xyz[0]))
        events.append({
            "obj_id": int(tr["obj_id"]),
            "label": str(tr["label"]),
            "kind": "MOVED",
            "from_xyz": [round(float(x), 4) for x in xyz[0]],
            "to_xyz": [round(float(x), 4) for x in xyz[-1]],
            "shift_m": round(shift, 4),
            "t": round(float(times[-1]), 3),
            "p_moved": round(float(score["p_moved"]), 4),
            "f_vacated": round(float(score["f_vacated"]), 4),
            "f_new_space": round(float(score["f_new_space"]), 4),
            "carry": bool(carry),
        })
    return events


def voxel_object_from_summary(obj_id: int, label: str, summary: Dict[str, Any], dinov2: Optional[np.ndarray] = None) -> VoxelObject:
    ijk = summary.get("voxel_ijk") or summary.get("voxels") or []
    voxels = _voxel_set(ijk)
    return VoxelObject(
        obj_id=int(obj_id),
        cls_name=str(label),
        dinov2=dinov2,
        voxels=voxels,
        voxel_hits={k: 1 for k in voxels},
        support_id=int(summary.get("support_id", 0) or 0),
        p_stat=float(summary.get("p_stat", 0.95) or 0.95),
        obs_frames=int(summary.get("obs_frames", 0) or 0),
    )
