"""Compact per-frame observation dumps for offline replay."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

_SURF = {"floor": 0, "wall": 1, "ceiling": 2, "structure": 3}


def write_observation_dump(
    path: str,
    rows: List[Dict[str, Any]],
    surfaces: Optional[Sequence[Dict[str, Any]]] = None,
    structure: Optional[Dict[str, Any]] = None,
) -> None:
    n = len(rows)
    labels = np.asarray([r["label"] for r in rows], dtype=object)
    emb_dim = 0
    for r in rows:
        if r.get("embedding") is not None:
            emb_dim = int(np.asarray(r["embedding"]).size)
            break
    embeddings = np.zeros((n, emb_dim), dtype=np.float32)
    if emb_dim:
        for i, r in enumerate(rows):
            if r.get("embedding") is not None:
                embeddings[i] = np.asarray(r["embedding"], dtype=np.float32).reshape(-1)[:emb_dim]

    def _pose3(key: str, width: int) -> np.ndarray:
        out = np.zeros((n, width), dtype=np.float64)
        for i, r in enumerate(rows):
            if r.get(key) is not None:
                out[i] = np.asarray(r[key], dtype=np.float64).reshape(-1)[:width]
        return out

    surf_t, surf_count, pts, lbls = [], [], [], []
    for fr in surfaces or []:
        p = np.asarray(fr.get("points"), dtype=np.float32).reshape(-1, 3)
        names = list(fr.get("labels") or [])
        surf_t.append(float(fr["t"]))
        surf_count.append(int(len(p)))
        if len(p):
            pts.append(p)
            lbls.extend(_SURF.get(str(x), 3) for x in names[: len(p)])
    structure = structure or {}
    np.savez_compressed(
        path,
        t=np.asarray([r["t"] for r in rows], dtype=np.float64),
        cam_R=np.asarray([r["cam_R"] for r in rows], dtype=np.float64) if n else np.zeros((0, 4)),
        cam_T=np.asarray([r["cam_T"] for r in rows], dtype=np.float64) if n else np.zeros((0, 2)),
        cam_h=np.asarray([r["cam_h"] for r in rows], dtype=np.float64),
        cam_R3=_pose3("cam_R3", 9),
        cam_T3=_pose3("cam_T3", 3),
        has_pose3=np.asarray([1 if r.get("cam_R3") is not None else 0 for r in rows], dtype=np.int8),
        label=labels,
        conf=np.asarray([r["conf"] for r in rows], dtype=np.float32),
        track_id=np.asarray([r["track_id"] for r in rows], dtype=np.int32),
        bbox=np.asarray([r["bbox"] for r in rows], dtype=np.float32) if n else np.zeros((0, 4), dtype=np.float32),
        center_cam=np.asarray([r["center_cam"] for r in rows], dtype=np.float32) if n else np.zeros((0, 3), dtype=np.float32),
        xyz=np.asarray([r["xyz"] for r in rows], dtype=np.float32) if n else np.zeros((0, 3), dtype=np.float32),
        extent=np.asarray([r["extent"] for r in rows], dtype=np.float32) if n else np.zeros((0, 3), dtype=np.float32),
        sigma=np.asarray([r["sigma"] for r in rows], dtype=np.float32),
        embedding=embeddings,
        surf_t=np.asarray(surf_t, dtype=np.float64),
        surf_count=np.asarray(surf_count, dtype=np.int32),
        surf_xyz=np.concatenate(pts, axis=0) if pts else np.zeros((0, 3), dtype=np.float32),
        surf_label=np.asarray(lbls, dtype=np.int8),
        wall_xz=np.asarray(structure.get("wall_xz") or np.zeros((0, 2)), dtype=np.float64).reshape(-1, 2),
        floor_xz=np.asarray(structure.get("floor_xz") or np.zeros((0, 2)), dtype=np.float64).reshape(-1, 2),
        voxel_size_m=np.asarray([float(structure.get("voxel_size_m", 0.2) or 0.2)], dtype=np.float64),
        floor_y_world=np.asarray([float(structure["floor_y_world"]) if structure.get("floor_y_world") is not None else np.nan], dtype=np.float64),
        structure_json=np.asarray(json.dumps({
            "wall_segments": structure.get("wall_segments") or [],
            "floor_polygons": structure.get("floor_polygons") or [],
            "voxel_size_m": structure.get("voxel_size_m", 0.2),
            "floor_y_world": structure.get("floor_y_world"),
        })),
    )


def read_observation_dump(path: str) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        return {k: data[k] for k in data.files}


def surfaces_by_time(dump: Dict[str, np.ndarray]) -> Dict[float, Dict[str, Any]]:
    if "surf_t" not in dump or len(dump["surf_t"]) == 0:
        return {}
    inv = {v: k for k, v in _SURF.items()}
    out: Dict[float, Dict[str, Any]] = {}
    offset = 0
    labels = np.asarray(dump.get("surf_label", []), dtype=np.int8)
    xyz = np.asarray(dump.get("surf_xyz", np.zeros((0, 3))), dtype=np.float64)
    for t, count in zip(dump["surf_t"], dump["surf_count"]):
        n = int(count)
        sl = slice(offset, offset + n)
        out[round(float(t), 6)] = {
            "points": xyz[sl],
            "labels": [inv.get(int(v), "structure") for v in labels[sl]],
        }
        offset += n
    return out


def dumped_structure(dump: Dict[str, np.ndarray]) -> Optional[Dict[str, Any]]:
    if "wall_xz" not in dump:
        return None
    extra = {}
    if "structure_json" in dump:
        raw = dump["structure_json"]
        text = str(raw.item() if getattr(raw, "shape", ()) == () else raw)
        try:
            extra = json.loads(text)
        except Exception:
            extra = {}
    floor_y = None
    if "floor_y_world" in dump and len(np.asarray(dump["floor_y_world"]).reshape(-1)):
        val = float(np.asarray(dump["floor_y_world"]).reshape(-1)[0])
        if np.isfinite(val):
            floor_y = val
    return {
        "wall_xz": np.asarray(dump["wall_xz"], dtype=np.float64).reshape(-1, 2).tolist(),
        "floor_xz": np.asarray(dump.get("floor_xz", np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2).tolist(),
        "voxel_size_m": float(np.asarray(dump.get("voxel_size_m", [0.2])).reshape(-1)[0]),
        "floor_y_world": floor_y,
        "wall_segments": extra.get("wall_segments") or [],
        "floor_polygons": extra.get("floor_polygons") or [],
    }
