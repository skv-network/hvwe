"""Compact per-frame observation dumps for offline replay."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


def write_observation_dump(path: str, rows: List[Dict[str, Any]]) -> None:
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
    )


def read_observation_dump(path: str) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        return {k: data[k] for k in data.files}
