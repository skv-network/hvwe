"""v0.4.0: compact structural primitives, backward-compatible loads, outlier pruning."""
from __future__ import annotations

import json
import math
import sqlite3

import numpy as np

from hvwe.deep_sleep import (
    DeepSleepConfig,
    DeepSleepConsolidator,
    EpisodeData,
    EpisodeObject,
    episode_from_scene_graph,
    extract_xyz_structure,
)
from hvwe.structure_primitives import (
    compact_structure_fields,
    extract_floor_polygons,
    extract_wall_segments,
    resample_floor_xyz,
    resample_wall_xyz,
    xyz_from_structure_dict,
)
from hvwe.unified_eyes import Detection3D, FramePacket, UnifiedEyes, UnifiedEyesConfig
from hvwe.world_map import StructuralMap


def _rect_room_xyz(vs: float = 0.20, size: float = 3.0, height: float = 2.4):
    xs = np.arange(0.0, size + 1e-9, vs)
    zs = np.arange(0.0, size + 1e-9, vs)
    ys = np.arange(0.0, height + 1e-9, vs)
    walls = []
    for y in ys:
        for x in xs:
            walls.append([x, y, 0.0])
            walls.append([x, y, size])
        for z in zs:
            walls.append([0.0, y, z])
            walls.append([size, y, z])
    walls = np.unique(np.round(np.asarray(walls, dtype=np.float64), 5), axis=0)
    floors = np.asarray([[x, 0.0, z] for x in xs for z in zs], dtype=np.float64)
    return walls, floors


def test_wall_segments_and_floor_polygons_compress_and_roundtrip():
    vs = 0.20
    walls, floors = _rect_room_xyz(vs=vs)
    segs = extract_wall_segments(walls, vs)
    polys = extract_floor_polygons(floors, vs)

    assert 4 <= len(segs) <= 8
    assert all({"x1", "z1", "x2", "z2", "y_min", "y_max"} <= set(s) for s in segs)
    assert max(s["y_max"] for s in segs) >= 2.3
    assert len(polys) == 1
    assert len(polys[0]["contour"]) >= 4
    assert math.isclose(polys[0]["y"], 0.0, abs_tol=1e-6)

    raw = {"wall_xyz": walls.tolist(), "floor_xyz": floors.tolist()}
    compact = compact_structure_fields(walls, floors, vs)
    raw_n = len(json.dumps(raw))
    compact_n = len(json.dumps(compact))
    assert compact_n * 8 < raw_n, f"compression too weak: {raw_n} -> {compact_n}"

    rw = resample_wall_xyz(segs, vs)
    rf = resample_floor_xyz(polys, vs)
    ow = {tuple(p) for p in np.rint(walls[:, [0, 2]] / vs).astype(int)}
    nw = {tuple(p) for p in np.rint(rw[:, [0, 2]] / vs).astype(int)}
    of = {tuple(p) for p in np.rint(floors[:, [0, 2]] / vs).astype(int)}
    nf = {tuple(p) for p in np.rint(rf[:, [0, 2]] / vs).astype(int)}
    assert len(ow & nw) / len(ow) >= 0.95
    assert len(of & nf) / len(of) >= 0.95


def test_legacy_raw_xyz_scene_graph_still_loads():
    walls, floors = _rect_room_xyz()
    legacy = {
        "space_id": 1,
        "objects": [{"label": "chair", "xyz": [1.2, 0.4, 1.4], "size": [0.4, 0.8, 0.4]}],
        "structure": {
            "voxel_size_m": 0.2,
            "floor_y_world": 0.0,
            "wall_xyz": walls.tolist(),
            "floor_xyz": floors.tolist(),
            "wall_xz": walls[:, [0, 2]].tolist(),
            "floor_xz": floors[:, [0, 2]].tolist(),
        },
    }
    ep = episode_from_scene_graph(legacy, episode_id="legacy", timestamp=1.0)
    wall_xyz, floor_xyz = extract_xyz_structure(ep)
    assert len(wall_xyz) == len(walls)
    assert len(floor_xyz) == len(floors)

    compact_only = {
        "voxel_size_m": 0.2,
        "wall_segments": extract_wall_segments(walls, 0.2),
        "floor_polygons": extract_floor_polygons(floors, 0.2),
    }
    w2, f2 = xyz_from_structure_dict(compact_only, 0.2)
    assert len(w2) > 0 and len(f2) > 0


def test_structural_map_export_uses_compact_primitives():
    walls, floors = _rect_room_xyz()
    smap = StructuralMap(voxel_size_m=0.20, min_hits=1, ground_y=0.0)
    cam = np.array([1.5, 1.5, 1.5], dtype=np.float64)
    labels = ["wall"] * len(walls) + ["floor"] * len(floors)
    pts = np.vstack([walls, floors])
    smap.integrate_points(cam, pts, surface_labels=labels, carve_free=False)
    summary = smap.summary()
    assert "wall_xyz" not in summary and "floor_xyz" not in summary
    assert len(summary["wall_segments"]) >= 4
    assert len(summary["floor_polygons"]) >= 1
    raw_bytes = len(json.dumps({
        "wall_xyz": smap._round_xyz(smap.wall_voxels_xyz()),
        "floor_xyz": smap._round_xyz(smap.floor_voxels_xyz()),
    }))
    compact_bytes = len(json.dumps({
        "wall_segments": summary["wall_segments"],
        "floor_polygons": summary["floor_polygons"],
    }))
    assert compact_bytes * 5 < raw_bytes


def test_structural_se2_alignment_on_compressed_primitives(tmp_path):
    vs = 0.20
    walls, floors = _rect_room_xyz(vs=vs, size=3.4, height=2.2)
    compact = compact_structure_fields(walls, floors, vs)
    wall_xz = resample_wall_xyz(compact["wall_segments"], vs)[:, [0, 2]]
    floor_xz = resample_floor_xyz(compact["floor_polygons"], vs)[:, [0, 2]]

    conn = sqlite3.connect(str(tmp_path / "align_compact.db"))
    ds = DeepSleepConsolidator(conn, config=DeepSleepConfig())
    table = np.array([1.6, 0.75, 1.7], dtype=np.float64)
    ep1 = EpisodeData(
        episode_id="c1",
        space_id=4,
        timestamp=0.0,
        objects=[EpisodeObject("table", table.copy())],
        structure={"voxel_size_m": vs, "floor_y_world": 0.0, **compact},
        voxel_size_m=vs,
        floor_y_world=0.0,
    )
    rep1 = ds.consolidate_episode(ep1)
    assert rep1.alignment.status == "first_episode"

    yaw = 127.0
    rad = math.radians(yaw)
    c, s = math.cos(rad), math.sin(rad)
    R_b2a = np.array([[c, s], [-s, c]], dtype=np.float64)
    t_b2a = np.array([2.3, -1.7], dtype=np.float64)
    dy = -0.42

    def to_v2_xz(pts):
        return (pts - t_b2a[None, :]) @ R_b2a

    v2_wall = to_v2_xz(wall_xz)
    v2_floor = to_v2_xz(floor_xz)
    table_xz = to_v2_xz(table[[0, 2]].reshape(1, 2))[0]
    table_v2 = np.array([table_xz[0], table[1] - dy, table_xz[1]], dtype=np.float64)
    ep2 = EpisodeData(
        episode_id="c2",
        space_id=4,
        timestamp=10.0,
        objects=[EpisodeObject("table", table_v2)],
        wall_xz=v2_wall,
        floor_xz=v2_floor,
        voxel_size_m=vs,
        floor_y_world=-dy,
        structure={
            "voxel_size_m": vs,
            "floor_y_world": -dy,
            "wall_segments": compact["wall_segments"],
            "floor_polygons": compact["floor_polygons"],
        },
    )
    # Visit-2 structure is still in visit-1 coordinates; alignment uses wall_xz/floor_xz.
    rep2 = ds.consolidate_episode(ep2)
    al = rep2.alignment
    assert al.status == "aligned"
    assert al.method == "structural_se2"
    yaw_err = abs(((al.yaw_deg - yaw + 180.0) % 360.0) - 180.0)
    assert yaw_err <= 4.0, f"yaw_deg={al.yaw_deg}"
    assert abs(al.tx - t_b2a[0]) < 0.30
    assert abs(al.tz - t_b2a[1]) < 0.30
    assert al.wall_overlap >= 0.65
    conn.close()


def test_distant_unsupported_landmark_is_pruned(tmp_path):
    vs = 0.20
    walls, floors = _rect_room_xyz(vs=vs, size=3.0)
    wall_xz = walls[:, [0, 2]]
    floor_xz = floors[:, [0, 2]]
    traj = np.asarray(
        [(float(i) * 0.2, 0.6 + 0.1 * i, 1.5, 0.7 + 0.05 * i, 0.0) for i in range(12)],
        dtype=np.float64,
    )
    conn = sqlite3.connect(str(tmp_path / "prune.db"))
    ds = DeepSleepConsolidator(conn, config=DeepSleepConfig(enable_alignment=False))
    ep = EpisodeData(
        episode_id="room",
        space_id=1,
        timestamp=1.0,
        objects=[
            EpisodeObject("chair", np.array([1.2, 0.4, 1.3])),
            EpisodeObject("table", np.array([2.0, 0.5, 1.8])),
            EpisodeObject("cabinet", np.array([23.2953, -0.8447, -4.2795])),
        ],
        wall_xz=wall_xz,
        floor_xz=floor_xz,
        camera_trajectory=traj,
        voxel_size_m=vs,
        floor_y_world=0.0,
        structure={
            "voxel_size_m": vs,
            "wall_xyz": walls.tolist(),
            "floor_xyz": floors.tolist(),
        },
    )
    rep = ds.consolidate_episode(ep)
    labels = {lm.label for lm in ds.get_landmarks(1)}
    assert "chair" in labels and "table" in labels
    assert "cabinet" not in labels
    assert rep.pruned_noise >= 1
    assert rep.created_count == 2
    conn.close()


def test_unified_eyes_drops_distant_confirmed_outlier():
    eyes = UnifiedEyes(UnifiedEyesConfig(confirm_frames=1, confirm_prob=0.5, min_det_conf=0.1))
    R = np.eye(2, dtype=np.float64)
    # Walk a ~3 m room and confirm an in-room chair plus a 23 m cabinet.
    for i in range(4):
        eyes.step(
            FramePacket(
                timestamp=0.2 * i,
                detections=[
                    Detection3D(
                        label="chair",
                        center_cam=np.array([0.2, -0.4, 1.6]),
                        half_extents=np.array([0.25, 0.40, 0.25]),
                        confidence=0.9,
                    ),
                    Detection3D(
                        label="cabinet",
                        center_cam=np.array([0.0, -0.2, 23.0]),
                        half_extents=np.array([0.40, 0.80, 0.30]),
                        confidence=0.9,
                    ),
                ],
                camera_pose_world=(R, np.array([0.3 * i, 0.2, 1.5], dtype=np.float64)),
            )
        )
    labels = {o["label"] for o in eyes.confirmed_objects()}
    assert "chair" in labels
    assert "cabinet" not in labels
    assert eyes.stats["pruned_unsupported"] >= 1
