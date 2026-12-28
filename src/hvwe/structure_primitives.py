"""Compact vector primitives for structural wall/floor geometry.

Raw confirmed voxels stay inside StructuralMap. Serialized scene graphs store
wall segments (2D line + vertical span) and floor polygons (2D contour + height).
Loaders accept either the compact form or legacy raw ``wall_xyz`` / ``floor_xyz``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _as_xyz(points: Any) -> np.ndarray:
    if points is None:
        return np.zeros((0, 3), dtype=np.float64)
    if isinstance(points, list) and points and isinstance(points[0], dict):
        return np.zeros((0, 3), dtype=np.float64)
    arr = np.asarray(points, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if arr.ndim == 1:
        if arr.size < 3:
            return np.zeros((0, 3), dtype=np.float64)
        arr = arr.reshape(1, -1)
    arr = arr.reshape(-1, arr.shape[-1])
    if arr.shape[1] < 3:
        return np.zeros((0, 3), dtype=np.float64)
    return arr[:, :3]


def _round3(v: float) -> float:
    return round(float(v), 3)


def _voxel(vs: float) -> float:
    return max(0.05, float(vs or 0.2))


def looks_like_xyz_list(points: Any) -> bool:
    """True when ``points`` is a legacy raw [x, y, z] voxel list."""
    if points is None:
        return False
    if isinstance(points, np.ndarray):
        return points.size == 0 or (points.ndim >= 1 and points.shape[-1] >= 3)
    if not isinstance(points, (list, tuple)) or len(points) == 0:
        return isinstance(points, (list, tuple))
    first = points[0]
    if isinstance(first, dict):
        return False
    if isinstance(first, (list, tuple, np.ndarray)):
        return len(first) >= 3
    return False


def structure_source(st: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(st, dict):
        return None
    nested = st.get("structure")
    if isinstance(nested, dict) and not any(
        k in st for k in ("wall_xyz", "floor_xyz", "wall_segments", "floor_polygons", "wall_xz", "floor_xz")
    ):
        return nested
    return st


def _cluster_by_y(pts: np.ndarray, gap_m: float) -> List[np.ndarray]:
    if len(pts) == 0:
        return []
    order = np.argsort(pts[:, 1])
    ordered = pts[order]
    clusters: List[List[np.ndarray]] = [[ordered[0]]]
    for p in ordered[1:]:
        if float(p[1] - clusters[-1][-1][1]) > gap_m:
            clusters.append([p])
        else:
            clusters[-1].append(p)
    return [np.vstack(c) for c in clusters]


def _column_y_bands(pts: np.ndarray, vs: float, gap_m: float) -> List[Dict[Tuple[int, int], Tuple[float, float]]]:
    """Split wall columns into storey bands whose Y intervals overlap across neighbors."""
    raw: Dict[Tuple[int, int], List[float]] = {}
    q = np.rint(pts / vs).astype(np.int64)
    for (ix, _iy, iz), y in zip(q, pts[:, 1]):
        raw.setdefault((int(ix), int(iz)), []).append(float(y))

    intervals: List[Tuple[int, int, float, float]] = []
    for (ix, iz), ys in raw.items():
        ys_sorted = sorted(ys)
        y0 = y1 = ys_sorted[0]
        for y in ys_sorted[1:]:
            if y - y1 > gap_m:
                intervals.append((ix, iz, y0, y1))
                y0 = y1 = y
            else:
                y1 = y
        intervals.append((ix, iz, y0, y1))

    parent = list(range(len(intervals)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_cell: Dict[Tuple[int, int], List[int]] = {}
    for i, (ix, iz, _y0, _y1) in enumerate(intervals):
        by_cell.setdefault((ix, iz), []).append(i)

    nbrs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    for i, (ix, iz, y0, y1) in enumerate(intervals):
        for dx, dz in nbrs:
            for j in by_cell.get((ix + dx, iz + dz), ()):
                _jx, _jz, b0, b1 = intervals[j]
                if y0 <= b1 + vs and b0 <= y1 + vs:
                    union(i, j)

    groups: Dict[int, Dict[Tuple[int, int], Tuple[float, float]]] = {}
    for i, (ix, iz, y0, y1) in enumerate(intervals):
        cols = groups.setdefault(find(i), {})
        prev = cols.get((ix, iz))
        if prev is None:
            cols[(ix, iz)] = (y0, y1)
        else:
            cols[(ix, iz)] = (min(prev[0], y0), max(prev[1], y1))
    return list(groups.values())


def _grow_run(
    seed: Tuple[int, int],
    direction: Tuple[int, int],
    remaining: set,
) -> List[Tuple[int, int]]:
    dx, dz = direction
    cells = [seed]
    for sign in (1, -1):
        cur = seed
        while True:
            nxt = (cur[0] + sign * dx, cur[1] + sign * dz)
            if nxt not in remaining:
                break
            if sign > 0:
                cells.append(nxt)
            else:
                cells.insert(0, nxt)
            cur = nxt
    return cells


def _dist_point_to_segment_xz(px: float, pz: float, x1: float, z1: float, x2: float, z2: float) -> float:
    vx, vz = x2 - x1, z2 - z1
    ll = vx * vx + vz * vz
    if ll <= 1e-18:
        return float(np.hypot(px - x1, pz - z1))
    t = max(0.0, min(1.0, ((px - x1) * vx + (pz - z1) * vz) / ll))
    return float(np.hypot(px - (x1 + t * vx), pz - (z1 + t * vz)))


def extract_wall_segments(wall_xyz: Any, voxel_size_m: float = 0.2) -> List[Dict[str, Any]]:
    """Fit horizontal wall segments with vertical ``y_min``..``y_max`` spans."""
    pts = _as_xyz(wall_xyz)
    vs = _voxel(voxel_size_m)
    if len(pts) == 0:
        return []
    gap = max(0.30, 1.5 * vs)
    segments: List[Dict[str, Any]] = []
    dirs = ((1, 0), (0, 1), (1, 1), (1, -1))
    for cols in _column_y_bands(pts, vs, gap):
        remaining = set(cols)
        cluster_start = len(segments)
        while remaining:
            best: List[Tuple[int, int]] = []
            for seed in remaining:
                for d in dirs:
                    run = _grow_run(seed, d, remaining)
                    if len(run) > len(best):
                        best = run
            if not best:
                break
            if len(best) == 1:
                ix, iz = best[0]
                y0, y1 = cols[(ix, iz)]
                x, z = ix * vs, iz * vs
                segments.append(
                    {
                        "x1": _round3(x),
                        "z1": _round3(z),
                        "x2": _round3(x),
                        "z2": _round3(z),
                        "y_min": _round3(y0),
                        "y_max": _round3(y1),
                    }
                )
                remaining.remove((ix, iz))
                continue
            (ix1, iz1), (ix2, iz2) = best[0], best[-1]
            x1, z1, x2, z2 = ix1 * vs, iz1 * vs, ix2 * vs, iz2 * vs
            ys = [cols[c] for c in best]
            y_min = min(v[0] for v in ys)
            y_max = max(v[1] for v in ys)
            segments.append(
                {
                    "x1": _round3(x1),
                    "z1": _round3(z1),
                    "x2": _round3(x2),
                    "z2": _round3(z2),
                    "y_min": _round3(y_min),
                    "y_max": _round3(y_max),
                }
            )
            drop = []
            for cell in remaining:
                cx, cz = cell[0] * vs, cell[1] * vs
                if _dist_point_to_segment_xz(cx, cz, x1, z1, x2, z2) <= vs * 1.15:
                    drop.append(cell)
                    y0, y1 = cols[cell]
                    y_min = min(y_min, y0)
                    y_max = max(y_max, y1)
            segments[-1]["y_min"] = _round3(y_min)
            segments[-1]["y_max"] = _round3(y_max)
            for cell in drop:
                remaining.discard(cell)
        # Restore corners absorbed by earlier orthogonal runs.
        for seg in segments[cluster_start:]:
            x1, z1, x2, z2 = float(seg["x1"]), float(seg["z1"]), float(seg["x2"]), float(seg["z2"])
            vx, vz = x2 - x1, z2 - z1
            ll = vx * vx + vz * vz
            if ll <= 1e-18:
                continue
            length = float(np.sqrt(ll))
            ts = [0.0, 1.0]
            y_min, y_max = float(seg["y_min"]), float(seg["y_max"])
            for (ix, iz), (y0, y1) in cols.items():
                cx, cz = ix * vs, iz * vs
                t = ((cx - x1) * vx + (cz - z1) * vz) / ll
                proj_x, proj_z = x1 + t * vx, z1 + t * vz
                if float(np.hypot(cx - proj_x, cz - proj_z)) > vs * 1.15:
                    continue
                # Only grow a short distance past the current ends (corner capture).
                if t < -(2.6 * vs / length) or t > 1.0 + (2.6 * vs / length):
                    continue
                ts.append(float(t))
                y_min = min(y_min, y0)
                y_max = max(y_max, y1)
            t0, t1 = min(ts), max(ts)
            seg["x1"] = _round3(x1 + t0 * vx)
            seg["z1"] = _round3(z1 + t0 * vz)
            seg["x2"] = _round3(x1 + t1 * vx)
            seg["z2"] = _round3(z1 + t1 * vz)
            seg["y_min"] = _round3(y_min)
            seg["y_max"] = _round3(y_max)
    segments.sort(key=lambda s: (s["y_min"], s["x1"], s["z1"], s["x2"], s["z2"]))
    return segments


def _moore_contour(cells: set) -> List[Tuple[int, int]]:
    if not cells:
        return []
    start = min(cells, key=lambda c: (c[1], c[0]))
    # Clockwise Moore neighborhood, starting from west.
    nbrs = ((-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1))
    contour = [start]
    prev_dir = 0
    cur = start
    for _ in range(max(8, 8 * len(cells) + 8)):
        found = False
        for k in range(8):
            di = (prev_dir + k) % 8
            dx, dz = nbrs[di]
            nxt = (cur[0] + dx, cur[1] + dz)
            if nxt in cells:
                if nxt == start and len(contour) > 2:
                    return contour
                contour.append(nxt)
                prev_dir = (di + 6) % 8  # turn left-ish for next search
                cur = nxt
                found = True
                break
        if not found:
            break
        if cur == start and len(contour) > 2:
            break
    # Unique consecutive cells; drop closure duplicate.
    cleaned: List[Tuple[int, int]] = []
    for c in contour:
        if not cleaned or cleaned[-1] != c:
            cleaned.append(c)
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned


def _rdp(points: np.ndarray, epsilon: float) -> np.ndarray:
    if len(points) <= 2:
        return points
    start, end = points[0], points[-1]
    dmax, idx = -1.0, 0
    for i in range(1, len(points) - 1):
        d = _dist_point_to_segment_xz(
            float(points[i, 0]), float(points[i, 1]),
            float(start[0]), float(start[1]),
            float(end[0]), float(end[1]),
        )
        if d > dmax:
            dmax, idx = d, i
    if dmax > epsilon:
        left = _rdp(points[: idx + 1], epsilon)
        right = _rdp(points[idx:], epsilon)
        return np.vstack([left[:-1], right])
    return np.vstack([start, end])


def _point_in_poly(x: float, z: float, poly: np.ndarray) -> bool:
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, zi = float(poly[i, 0]), float(poly[i, 1])
        xj, zj = float(poly[j, 0]), float(poly[j, 1])
        if ((zi > z) != (zj > z)) and (x < (xj - xi) * (z - zi) / ((zj - zi) + 1e-18) + xi):
            inside = not inside
        j = i
    return inside


def extract_floor_polygons(floor_xyz: Any, voxel_size_m: float = 0.2) -> List[Dict[str, Any]]:
    """Trace compact 2D floor contours with height bounds."""
    pts = _as_xyz(floor_xyz)
    vs = _voxel(voxel_size_m)
    if len(pts) == 0:
        return []
    gap = max(0.35, 2.0 * vs)
    polygons: List[Dict[str, Any]] = []
    for cluster in _cluster_by_y(pts, gap):
        q = np.rint(cluster[:, [0, 2]] / vs).astype(np.int64)
        cells = {(int(ix), int(iz)) for ix, iz in q}
        remaining = set(cells)
        y_min = float(np.min(cluster[:, 1]))
        y_max = float(np.max(cluster[:, 1]))
        y = float(np.median(cluster[:, 1]))
        while remaining:
            contour_cells = _moore_contour(remaining)
            if not contour_cells:
                # Isolated leftovers: emit a tiny square around the cell.
                ix, iz = next(iter(remaining))
                contour_cells = [(ix, iz)]
            raw = np.asarray([[c[0] * vs, c[1] * vs] for c in contour_cells], dtype=np.float64)
            if len(raw) >= 3:
                closed = np.vstack([raw, raw[0]])
                simp = _rdp(closed, epsilon=0.55 * vs)
                if len(simp) >= 2 and np.allclose(simp[0], simp[-1]):
                    simp = simp[:-1]
            else:
                simp = raw
            if len(simp) == 0:
                remaining.clear()
                break
            contour = [[_round3(x), _round3(z)] for x, z in simp]
            polygons.append(
                {
                    "contour": contour,
                    "y": _round3(y),
                    "y_min": _round3(y_min),
                    "y_max": _round3(y_max),
                }
            )
            # Remove cells covered by this component (flood fill from contour).
            seed = contour_cells[0]
            stack = [seed]
            seen = set()
            while stack:
                cur = stack.pop()
                if cur in seen or cur not in remaining:
                    continue
                seen.add(cur)
                remaining.discard(cur)
                for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    stack.append((cur[0] + dx, cur[1] + dz))
            if not seen:
                remaining.pop()
    return polygons


def resample_wall_xyz(segments: Sequence[Dict[str, Any]], voxel_size_m: float = 0.2) -> np.ndarray:
    vs = _voxel(voxel_size_m)
    pts: List[List[float]] = []
    for seg in segments or ():
        x1, z1 = float(seg["x1"]), float(seg["z1"])
        x2, z2 = float(seg["x2"]), float(seg["z2"])
        y0, y1 = float(seg.get("y_min", 0.0)), float(seg.get("y_max", seg.get("y_min", 0.0)))
        length = float(np.hypot(x2 - x1, z2 - z1))
        n_h = max(1, int(np.ceil(length / vs)))
        n_v = max(1, int(np.ceil(max(0.0, y1 - y0) / vs)))
        for i in range(n_h + 1):
            t = 0.0 if n_h == 0 else i / n_h
            x = x1 + t * (x2 - x1)
            z = z1 + t * (z2 - z1)
            for j in range(n_v + 1):
                s = 0.0 if n_v == 0 else j / n_v
                y = y0 + s * (y1 - y0)
                pts.append([x, y, z])
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    arr = np.asarray(pts, dtype=np.float64)
    q = np.rint(arr / vs).astype(np.int64)
    _, idx = np.unique(q, axis=0, return_index=True)
    return arr[np.sort(idx)]


def resample_floor_xyz(polygons: Sequence[Dict[str, Any]], voxel_size_m: float = 0.2) -> np.ndarray:
    vs = _voxel(voxel_size_m)
    pts: List[List[float]] = []
    for poly in polygons or ():
        contour = np.asarray(poly.get("contour") or [], dtype=np.float64)
        if contour.size == 0:
            continue
        contour = contour.reshape(-1, 2)
        y = float(poly.get("y", poly.get("y_min", 0.0)))
        if len(contour) == 1:
            pts.append([float(contour[0, 0]), y, float(contour[0, 1])])
            continue
        xmin, zmin = contour.min(axis=0) - vs
        xmax, zmax = contour.max(axis=0) + vs
        xs = np.arange(xmin, xmax + 0.5 * vs, vs)
        zs = np.arange(zmin, zmax + 0.5 * vs, vs)
        for x in xs:
            for z in zs:
                if len(contour) < 3 or _point_in_poly(float(x), float(z), contour):
                    pts.append([float(x), y, float(z)])
                else:
                    # Keep near-boundary samples so thin contours stay occupied.
                    dmin = min(
                        _dist_point_to_segment_xz(
                            float(x), float(z),
                            float(contour[i, 0]), float(contour[i, 1]),
                            float(contour[(i + 1) % len(contour), 0]),
                            float(contour[(i + 1) % len(contour), 1]),
                        )
                        for i in range(len(contour))
                    )
                    if dmin <= 0.55 * vs:
                        pts.append([float(x), y, float(z)])
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    arr = np.asarray(pts, dtype=np.float64)
    q = np.rint(arr / vs).astype(np.int64)
    _, idx = np.unique(q, axis=0, return_index=True)
    return arr[np.sort(idx)]


def resample_wall_xz(segments: Sequence[Dict[str, Any]], voxel_size_m: float = 0.2) -> np.ndarray:
    xyz = resample_wall_xyz(segments, voxel_size_m)
    if len(xyz) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    xz = xyz[:, [0, 2]]
    vs = _voxel(voxel_size_m)
    q = np.rint(xz / vs).astype(np.int64)
    _, idx = np.unique(q, axis=0, return_index=True)
    return xz[np.sort(idx)]


def resample_floor_xz(polygons: Sequence[Dict[str, Any]], voxel_size_m: float = 0.2) -> np.ndarray:
    xyz = resample_floor_xyz(polygons, voxel_size_m)
    if len(xyz) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    xz = xyz[:, [0, 2]]
    vs = _voxel(voxel_size_m)
    q = np.rint(xz / vs).astype(np.int64)
    _, idx = np.unique(q, axis=0, return_index=True)
    return xz[np.sort(idx)]


def compact_structure_fields(
    wall_xyz: Any,
    floor_xyz: Any,
    voxel_size_m: float = 0.2,
) -> Dict[str, Any]:
    return {
        "wall_segments": extract_wall_segments(wall_xyz, voxel_size_m),
        "floor_polygons": extract_floor_polygons(floor_xyz, voxel_size_m),
    }


def xyz_from_structure_dict(src: Optional[Dict[str, Any]], voxel_size_m: float = 0.2) -> Tuple[np.ndarray, np.ndarray]:
    """Load wall/floor XYZ from either raw voxel lists or compact primitives."""
    if not isinstance(src, dict):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    vs = _voxel(src.get("voxel_size_m", voxel_size_m))
    if looks_like_xyz_list(src.get("wall_xyz")):
        wall = _as_xyz(src.get("wall_xyz"))
    elif src.get("wall_segments"):
        wall = resample_wall_xyz(src.get("wall_segments") or [], vs)
    else:
        wall = np.zeros((0, 3), dtype=np.float64)
    if looks_like_xyz_list(src.get("floor_xyz")):
        floor = _as_xyz(src.get("floor_xyz"))
    elif src.get("floor_polygons"):
        floor = resample_floor_xyz(src.get("floor_polygons") or [], vs)
    else:
        floor = np.zeros((0, 3), dtype=np.float64)
    return wall, floor


def xz_from_structure_dict(
    src: Optional[Dict[str, Any]],
    voxel_size_m: float = 0.2,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Return wall/floor XZ, deriving them from primitives when 2D layers are absent."""
    if not isinstance(src, dict):
        return None, None
    vs = _voxel(src.get("voxel_size_m", voxel_size_m))
    wall_xz = None if src.get("wall_xz") is None else np.asarray(src.get("wall_xz"), dtype=np.float64)
    floor_xz = None if src.get("floor_xz") is None else np.asarray(src.get("floor_xz"), dtype=np.float64)
    if wall_xz is None and src.get("wall_segments"):
        wall_xz = resample_wall_xz(src.get("wall_segments") or [], vs)
    if floor_xz is None and src.get("floor_polygons"):
        floor_xz = resample_floor_xz(src.get("floor_polygons") or [], vs)
    if wall_xz is None and looks_like_xyz_list(src.get("wall_xyz")):
        xyz = _as_xyz(src.get("wall_xyz"))
        wall_xz = xyz[:, [0, 2]] if len(xyz) else np.zeros((0, 2), dtype=np.float64)
    if floor_xz is None and looks_like_xyz_list(src.get("floor_xyz")):
        xyz = _as_xyz(src.get("floor_xyz"))
        floor_xz = xyz[:, [0, 2]] if len(xyz) else np.zeros((0, 2), dtype=np.float64)
    return wall_xz, floor_xz


def transform_structure_geometry(
    target: Dict[str, Any],
    R: np.ndarray,
    t_xz: np.ndarray,
    dy: float,
) -> None:
    """Apply SE(2)+dy to raw voxels and/or compact primitives in-place."""
    R = np.asarray(R, dtype=np.float64).reshape(2, 2)
    t_xz = np.asarray(t_xz, dtype=np.float64).reshape(2)
    dy = float(dy)

    def _rot_xz(x: float, z: float) -> Tuple[float, float]:
        xz = np.array([x, z], dtype=np.float64) @ R.T + t_xz
        return float(xz[0]), float(xz[1])

    for key in ("wall_xyz", "floor_xyz"):
        if not looks_like_xyz_list(target.get(key)):
            continue
        pts = _as_xyz(target.get(key))
        if len(pts) == 0:
            continue
        xz = pts[:, [0, 2]] @ R.T + t_xz[None, :]
        target[key] = np.stack([xz[:, 0], pts[:, 1] + dy, xz[:, 1]], axis=1)

    segs = target.get("wall_segments")
    if isinstance(segs, list):
        new_segs = []
        for seg in segs:
            x1, z1 = _rot_xz(float(seg["x1"]), float(seg["z1"]))
            x2, z2 = _rot_xz(float(seg["x2"]), float(seg["z2"]))
            new_segs.append(
                {
                    "x1": _round3(x1),
                    "z1": _round3(z1),
                    "x2": _round3(x2),
                    "z2": _round3(z2),
                    "y_min": _round3(float(seg.get("y_min", 0.0)) + dy),
                    "y_max": _round3(float(seg.get("y_max", 0.0)) + dy),
                }
            )
        target["wall_segments"] = new_segs

    polys = target.get("floor_polygons")
    if isinstance(polys, list):
        new_polys = []
        for poly in polys:
            contour = []
            for pt in poly.get("contour") or []:
                x, z = _rot_xz(float(pt[0]), float(pt[1]))
                contour.append([_round3(x), _round3(z)])
            new_polys.append(
                {
                    "contour": contour,
                    "y": _round3(float(poly.get("y", 0.0)) + dy),
                    "y_min": _round3(float(poly.get("y_min", poly.get("y", 0.0))) + dy),
                    "y_max": _round3(float(poly.get("y_max", poly.get("y", 0.0))) + dy),
                }
            )
        target["floor_polygons"] = new_polys
