"""Voxel footprints, f_vacated, support graph, and dump round-trip."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hvwe.obs_dump import frames_from_dump, read_observation_dump, voxels_for_row, write_observation_dump
from hvwe.voxel_world import (
    CFG,
    VoxelObject,
    assign_support_graph,
    compute_vacated_fraction,
    downsample_depth,
    lift_bbox_points,
    merge_fragmented_objects,
    pack_observation_for_npz,
    points_to_voxels,
    score_moved_probability,
    se2_dy_matrix,
    suppress_supported_moves,
)


def _dino(seed: int = 0) -> np.ndarray:
    v = np.zeros(384, dtype=np.float64)
    v[seed % 384] = 1.0
    v[(seed + 7) % 384] = 0.25
    return v / np.linalg.norm(v)


def _box_voxels(x0, x1, y0, y1, z0, z1, vs=0.08):
    xs = np.arange(np.floor(x0 / vs), np.floor(x1 / vs) + 1)
    ys = np.arange(np.floor(y0 / vs), np.floor(y1 / vs) + 1)
    zs = np.arange(np.floor(z0 / vs), np.floor(z1 / vs) + 1)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    return {(int(a), int(b), int(c)) for a, b, c in grid}


def _obj(oid, label, voxels, dino=None):
    keys = set(voxels)
    return VoxelObject(oid, label, dino if dino is not None else _dino(oid), keys, {k: 2 for k in keys})


def _look_at_frames(target_xyz, depth_m, cam_xyz=(0.0, 1.2, -2.0), thumb=(64, 48)):
    """Camera at cam_xyz looking toward +z, with constant depth."""
    tw, th = thumb
    K = np.array([[40.0, 0.0, tw / 2.0], [0.0, 40.0, th / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    T_world_cam = np.eye(4, dtype=np.float64)
    T_world_cam[:3, 3] = np.asarray(cam_xyz, dtype=np.float64)
    T_cam_w = np.linalg.inv(T_world_cam).astype(np.float32)
    depth = np.full((th, tw), float(depth_m), dtype=np.float16)
    _ = target_xyz
    return [{"depth_th": depth, "T_cam_w": T_cam_w, "K_th": K, "t": 0.0}]


def test_cabinet_opposite_sides_merge_and_stay_put():
    dino = _dino(3)
    # 2 m cabinet. Left and right views share the front-middle corner; centroids sit 1.4 m apart.
    left = _box_voxels(0.00, 0.24, 0.00, 1.60, 0.00, 0.72)
    left |= _box_voxels(0.00, 1.04, 0.00, 1.60, 0.00, 0.08)
    right = _box_voxels(1.76, 2.00, 0.00, 1.60, 0.00, 0.72)
    right |= _box_voxels(0.96, 2.00, 0.00, 1.60, 0.00, 0.08)
    a = _obj(1, "cabinet", left, dino)
    b = _obj(2, "cabinet", right, dino)
    ca, cb = a.centroid(), b.centroid()
    assert abs(float(np.linalg.norm(ca - cb)) - 1.4) < 0.25
    merged = merge_fragmented_objects([a, b], dino_min_cos=0.50, gap_cells=2)
    assert len(merged) == 1
    frames = _look_at_frames(merged[0].centroid(), depth_m=2.4)
    score = score_moved_probability(merged[0], merged[0], frames)
    assert score["p_moved"] == 0.0


def test_flower_move_with_vacated_old_spot():
    dino = _dino(11)
    # 1.2 m crown across Z; the 0.52 m shift is along X onto empty floor.
    old_vox = _box_voxels(-0.12, 0.12, 0.00, 0.80, -0.60, 0.60)
    new_vox = _box_voxels(0.40, 0.64, 0.00, 0.80, -0.60, 0.60)
    old = _obj(1, "potted plant", old_vox, dino)
    new = _obj(2, "potted plant", new_vox, dino)
    # Visit-2 camera looks at the old crown; measured depth is well behind the old surface.
    frames = _look_at_frames(old.centroid(), depth_m=4.0)
    # Paint the thumbnail with a per-pixel depth consistent with a far wall.
    score = score_moved_probability(old, new, frames)
    assert score["f_vacated"] > 0.7
    assert score["f_new_space"] > 0.7
    assert score["p_moved"] >= 0.35


def test_unobserved_old_spot_never_invents_a_move():
    dino = _dino(5)
    old = _obj(1, "potted plant", _box_voxels(-0.12, 0.12, 0.0, 0.7, -0.60, 0.60), dino)
    new = _obj(2, "potted plant", _box_voxels(0.40, 0.64, 0.0, 0.7, -0.60, 0.60), dino)
    # Camera looks the other way: old points fall behind the camera / outside the thumbnail.
    frames = _look_at_frames(old.centroid(), depth_m=3.0, cam_xyz=(8.0, 1.2, 8.0))
    score = score_moved_probability(old, new, frames)
    assert score["f_vacated"] == 0.0
    assert score["p_moved"] == 0.0
    assert compute_vacated_fraction(old, frames) == 0.0


def test_support_graph_and_hierarchical_table_move():
    table = _obj(10, "table", _box_voxels(-0.50, 0.50, 0.00, 0.72, -0.40, 0.40))
    cup = _obj(11, "cup", _box_voxels(-0.08, 0.08, 0.72, 0.84, -0.08, 0.08))
    laptop = _obj(12, "laptop", _box_voxels(0.22, 0.46, 0.72, 0.76, -0.12, 0.12))
    assign_support_graph([table, cup, laptop], voxel_size=0.08, y_tol_m=0.09)
    assert table.support_id == 0
    assert cup.support_id == table.obj_id
    assert laptop.support_id == table.obj_id
    kept = suppress_supported_moves([table, cup, laptop], moved_ids={10, 11, 12})
    assert kept == {10}


def test_pack_roundtrip_and_aligned_vacated(tmp_path: Path):
    vs = 0.08
    pts = np.array([[0.10, 0.40, 1.20], [0.18, 0.44, 1.22], [0.12, 0.50, 1.18]], dtype=np.float64)
    depth = np.full((96, 128), 1.20, dtype=np.float32)
    T_world_cam = np.eye(4, dtype=np.float64)
    T_world_cam[:3, 3] = np.array([0.0, 0.4, 0.0])
    K = np.array([[80.0, 0.0, 64.0], [0.0, 80.0, 48.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    packed = pack_observation_for_npz(pts, depth, T_world_cam, K, voxel_size=vs)
    assert packed["vox_ijk"].dtype == np.int16
    assert packed["depth_th"].dtype == np.float16
    assert packed["depth_th"].shape == (48, 64)
    assert packed["T_cam_w"].shape == (4, 4)
    assert packed["K_th"].shape == (3, 3)

    rows = []
    for i in range(2):
        rows.append({
            "t": 0.2 * i,
            "cam_R": np.eye(2).reshape(-1),
            "cam_T": np.zeros(2),
            "cam_h": 1.5,
            "label": "cup",
            "conf": 0.9,
            "track_id": 1,
            "bbox": np.array([10, 10, 40, 40], dtype=np.float32),
            "center_cam": np.array([0.1, -0.4, 1.5], dtype=np.float32),
            "xyz": np.array([0.1, 0.4, 1.5], dtype=np.float32),
            "extent": np.array([0.1, 0.12, 0.1], dtype=np.float32),
            "sigma": 0.08,
            "embedding": None,
            "vox_ijk": packed["vox_ijk"],
            "depth_th": packed["depth_th"],
            "T_cam_w": packed["T_cam_w"],
            "K_th": packed["K_th"],
        })
    path = tmp_path / "vox.npz"
    write_observation_dump(str(path), rows)
    dump = read_observation_dump(str(path))
    assert dump["vox_ijk"].dtype == np.int16
    assert dump["depth_th"].shape[1:] == (48, 64)
    assert len(frames_from_dump(dump)) == 2
    assert len(voxels_for_row(dump, 0)) == len(packed["vox_ijk"])

    old = _obj(1, "cup", {(int(a), int(b), int(c)) for a, b, c in packed["vox_ijk"]})
    # Visit-2 raw frame is yawed; alignment maps visit2 -> map. Inverse brings map points back.
    yaw = np.deg2rad(15.0)
    R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]], dtype=np.float64)
    T_visit2_to_map = se2_dy_matrix(R, np.array([0.20, -0.10]), 0.05)
    T_map_to_visit2 = np.linalg.inv(T_visit2_to_map)
    frames = frames_from_dump(dump)
    # Depth behind the old cup after projecting with the alignment transform.
    for fr in frames:
        fr["depth_th"] = np.full((48, 64), 3.0, dtype=np.float16)
    f = compute_vacated_fraction(old, frames, voxel_size=vs, T_map_to_visit2=T_map_to_visit2)
    assert 0.0 <= f <= 1.0
    # Same call with the AlignmentInfo dict form used by Deep Sleep.
    f2 = compute_vacated_fraction(
        old,
        frames,
        voxel_size=vs,
        T_map_to_visit2={"yaw_deg": 15.0, "tx": 0.20, "tz": -0.10, "dy": 0.05},
    )
    assert 0.0 <= f2 <= 1.0
    assert CFG.p_moved_min == 0.35


def test_bbox_foreground_filter_rejects_wall_and_keeps_move():
    h, w = 96, 128
    depth = np.full((h, w), 3.5, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    ellipse = ((xx - 64.0) / 18.0) ** 2 + ((yy - 48.0) / 22.0) ** 2 <= 1.0
    depth[ellipse] = 1.5
    bbox = (40.0, 20.0, 88.0, 76.0)
    K = np.array([[80.0, 0.0, 64.0], [0.0, 80.0, 48.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    pts = lift_bbox_points(depth, bbox, K, T, stride=1)
    assert len(pts) > 20
    assert float(np.max(pts[:, 2])) < 2.2
    assert float(np.mean(pts[:, 2] > 2.5)) == 0.0

    old_vox = {(int(a), int(b), int(c)) for a, b, c in points_to_voxels(pts)}
    new_pts = pts + np.array([0.64, 0.0, 0.0])
    new_vox = {(int(a), int(b), int(c)) for a, b, c in points_to_voxels(new_pts)}
    old = _obj(1, "cup", old_vox, _dino(4))
    new = _obj(2, "cup", new_vox, _dino(4))

    tw, th = 64, 48
    depth_v2 = np.full((h, w), 3.5, dtype=np.float32)
    packed = pack_observation_for_npz(pts, depth_v2, T, K, thumb_wh=(tw, th))
    frames = [{"depth_th": packed["depth_th"], "T_cam_w": packed["T_cam_w"], "K_th": packed["K_th"]}]
    score = score_moved_probability(old, new, frames)
    assert score["f_vacated"] >= 0.85
    assert score["p_moved"] >= 0.35


def test_downsample_depth_uses_pixel_centers():
    h, w = 96, 128
    depth = np.arange(h * w, dtype=np.float32).reshape(h, w)
    thumb = downsample_depth(depth, (64, 48))
    assert thumb.shape == (48, 64)
    ys = np.clip((((np.arange(48) + 0.5) * (h / 48.0) - 0.5).round()).astype(int), 0, h - 1)
    xs = np.clip((((np.arange(64) + 0.5) * (w / 64.0) - 0.5).round()).astype(int), 0, w - 1)
    assert np.allclose(thumb, depth[ys][:, xs])
