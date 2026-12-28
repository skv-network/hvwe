"""Unit tests for semantic room naming, LLM room queries, and multi-floor/stairway topology."""
from __future__ import annotations

import numpy as np

from hvwe.deep_sleep import DeepSleepConfig, EpisodeData, EpisodeObject
from hvwe.room_topology import detect_floor_levels, infer_room_name
from hvwe.sdk import RightHemisphere
from tests.test_multi_room_memory import _make_two_room_grid


def test_infer_room_name_semantic_signatures_and_safe_none():
    assert infer_room_name(["kettle", "cup", "cup", "microwave"]) == "kitchen"
    assert infer_room_name(["sofa", "tv", "potted plant"]) == "living_room"
    assert infer_room_name(["bed", "nightstand", "pillow"]) == "bedroom"
    assert infer_room_name(["desk", "monitor", "laptop"]) == "office"
    assert infer_room_name(["toilet", "sink", "mirror"]) == "bathroom"
    assert infer_room_name([], kind="corridor") == "corridor"
    # Generic single object must NOT hallucinate a room type
    assert infer_room_name(["chair", "box"]) is None


def test_auto_naming_rename_room_and_llm_queries_with_changes():
    """Auto-names kitchen & living_room, preserves user rename_room, and answers query_room + what_changed_in_room."""
    hemi = RightHemisphere(memory_path=":memory:", lightweight=True)
    hemi.deep_sleep.config = DeepSleepConfig(enable_alignment=False, moved_max_geom_dist_m=5.5)
    try:
        w, f, tr = _make_two_room_grid()
        ep1 = EpisodeData(
            episode_id="ep1", space_id=1, timestamp=1.0,
            objects=[
                EpisodeObject(label="kettle", xyz=np.array([1.2, -0.5, 1.6])),
                EpisodeObject(label="cup", xyz=np.array([1.8, -0.5, 1.6])),
                EpisodeObject(label="microwave", xyz=np.array([2.4, -0.5, 1.6])),
                EpisodeObject(label="sofa", xyz=np.array([5.4, -0.5, 1.6])),
                EpisodeObject(label="tv", xyz=np.array([6.2, -0.5, 1.6])),
            ],
            wall_xz=w, floor_xz=f, camera_trajectory=tr,
        )
        hemi.sleep_consolidate(episodes=[ep1])

        q_k = hemi.query_room("kitchen")
        q_l = hemi.query_room("living_room")
        assert q_k["found"] is True
        assert q_l["found"] is True
        assert q_k["room"]["room_id"] != q_l["room"]["room_id"]
        assert {lm["label"] for lm in q_k["landmarks"]} == {"kettle", "cup", "microwave"}
        assert {lm["label"] for lm in q_l["landmarks"]} == {"sofa", "tv"}

        # User renames kitchen -> "My Kitchen"; subsequent sleep must NOT overwrite it
        k_rid = q_k["room"]["room_id"]
        assert hemi.rename_room(k_rid, "My Kitchen") is True

        # Visit 2: kettle moved from kitchen into living room + new potted plant in living room
        ep2 = EpisodeData(
            episode_id="ep2", space_id=1, timestamp=2.0,
            objects=[
                EpisodeObject(label="kettle", xyz=np.array([5.8, -0.5, 1.6])),
                EpisodeObject(label="cup", xyz=np.array([1.8, -0.5, 1.6])),
                EpisodeObject(label="microwave", xyz=np.array([2.4, -0.5, 1.6])),
                EpisodeObject(label="sofa", xyz=np.array([5.4, -0.5, 1.6])),
                EpisodeObject(label="tv", xyz=np.array([6.2, -0.5, 1.6])),
                EpisodeObject(label="potted plant", xyz=np.array([6.6, -0.5, 2.2])),
            ],
            wall_xz=w, floor_xz=f, camera_trajectory=tr,
        )
        hemi.sleep_consolidate(episodes=[ep2])

        q_custom = hemi.query_room("My Kitchen")
        assert q_custom["found"] is True
        assert q_custom["room"]["room_id"] == k_rid
        assert q_custom["room"]["name"] == "My Kitchen"

        # what_changed_in_room sees the kettle leaving "My Kitchen" and arriving + new plant in "living_room"
        ch_k = hemi.what_changed_in_room("My Kitchen")
        ch_l = hemi.what_changed_in_room("living_room")
        assert ch_k["found"] is True and ch_k["n_changes"] >= 1
        assert any(c["kind"] == "MOVED_LANDMARK" and c["label"] == "kettle" for c in ch_k["changes"])
        assert ch_l["found"] is True and ch_l["n_changes"] >= 2
        assert any(c["kind"] == "NEW_LANDMARK" and c["label"] == "potted plant" for c in ch_l["changes"])
    finally:
        hemi.close()


def test_detect_floor_levels_single_vs_two_story_staircase():
    # Single-floor walk (y noise +/- 0.15m) -> 1 level, 0 stairways
    t = np.linspace(0.0, 10.0, 30)
    tr1 = np.column_stack([t, np.linspace(0, 4, 30), np.sin(t) * 0.12, np.zeros(30), np.zeros(30)])
    info1 = detect_floor_levels(tr1)
    assert info1["n_levels"] == 1
    assert info1["stairways"] == []

    # Two-story walk: Floor 0 (y=0.0m, 15 frames) -> stairs (5 frames) -> Floor 1 (y=2.8m, 15 frames)
    f0 = np.column_stack([np.arange(15, dtype=float), np.linspace(0, 3, 15), np.zeros(15), np.full(15, 1.6), np.zeros(15)])
    st = np.column_stack([np.arange(15, 20, dtype=float), np.full(5, 3.0), np.linspace(0.5, 2.3, 5), np.full(5, 1.6), np.zeros(5)])
    f1 = np.column_stack([np.arange(20, 35, dtype=float), np.linspace(3, 0, 15), np.full(15, 2.8), np.full(15, 1.6), np.zeros(15)])
    tr2 = np.vstack([f0, st, f1])
    info2 = detect_floor_levels(tr2)
    assert info2["n_levels"] == 2
    assert len(info2["stairways"]) == 1
    assert info2["stairways"][0]["from_level"] == 0
    assert info2["stairways"][0]["to_level"] == 1
    assert info2["stairways"][0]["delta_y_m"] >= 2.4


def test_multifloor_two_story_rooms_do_not_collapse_and_connect_via_stairway():
    """Two stacked rooms at identical XZ on Floor 0 (y=0m) and Floor 1 (y=2.8m) stay separate & link via stairway."""
    hemi = RightHemisphere(memory_path=":memory:", lightweight=True)
    hemi.deep_sleep.config = DeepSleepConfig(enable_alignment=False)
    try:
        # Build a single 3.6m x 3.2m room footprint reused on both floors (exact same XZ!)
        vs = 0.2
        w_pts, f_pts = [], []
        for x in np.arange(-0.2, 3.81, vs):
            for z in np.arange(-0.2, 3.41, vs):
                if x < 0.0 or x > 3.6 or z < 0.0 or z > 3.2:
                    w_pts.append([round(float(x), 3), round(float(z), 3)])
                else:
                    f_pts.append([round(float(x), 3), round(float(z), 3)])
        w_arr = np.array(w_pts)
        f_arr = np.array(f_pts)

        # Trajectory: Floor 0 (y=0.0) -> stairs at x=3.2 -> Floor 1 (y=2.8)
        f0 = np.column_stack([np.arange(15, dtype=float), np.linspace(0.6, 3.2, 15), np.zeros(15), np.full(15, 1.6), np.zeros(15)])
        st = np.column_stack([np.arange(15, 20, dtype=float), np.full(5, 3.2), np.linspace(0.5, 2.3, 5), np.full(5, 1.6), np.zeros(5)])
        f1 = np.column_stack([np.arange(20, 35, dtype=float), np.linspace(3.2, 0.6, 15), np.full(15, 2.8), np.full(15, 1.6), np.zeros(15)])
        traj = np.vstack([f0, st, f1])

        ep = EpisodeData(
            episode_id="house_2floor",
            space_id=1,
            timestamp=1.0,
            objects=[
                # Ground floor (y ~ 0.0): kitchen
                EpisodeObject(label="kettle", xyz=np.array([1.2, 0.1, 1.6])),
                EpisodeObject(label="microwave", xyz=np.array([1.8, 0.1, 1.6])),
                # Upper floor (y ~ 2.8) directly above at identical XZ: bedroom
                EpisodeObject(label="bed", xyz=np.array([1.5, 2.9, 1.6])),
                EpisodeObject(label="nightstand", xyz=np.array([2.2, 2.9, 1.6])),
            ],
            wall_xz=w_arr,
            floor_xz=f_arr,
            camera_trajectory=traj,
        )
        res = hemi.sleep_consolidate(episodes=[ep])
        topo = res["room_topology"]
        assert topo["n_rooms"] == 2
        levels = {rm["floor_level"] for rm in topo["rooms"]}
        assert levels == {0, 1}
        by_lvl = {rm["floor_level"]: rm for rm in topo["rooms"]}
        assert by_lvl[0]["name"] == "kitchen"
        assert by_lvl[1]["name"] == "bedroom"
        assert len(topo["stairways"]) == 1
        assert topo["stairways"][0]["span_m"] >= 2.4

        # Querying each room returns ONLY that floor's landmarks
        q0 = hemi.query_room("kitchen")
        q1 = hemi.query_room("bedroom")
        assert {lm["label"] for lm in q0["landmarks"]} == {"kettle", "microwave"}
        assert {lm["label"] for lm in q1["landmarks"]} == {"bed", "nightstand"}
    finally:
        hemi.close()


def _rect_room_grid(x0, x1, z0, z1, vs=0.2):
    w_pts, f_pts = [], []
    for x in np.arange(x0 - vs, x1 + vs + 1e-6, vs):
        for z in np.arange(z0 - vs, z1 + vs + 1e-6, vs):
            if x < x0 or x > x1 or z < z0 or z > z1:
                w_pts.append([round(float(x), 3), round(float(z), 3)])
            else:
                f_pts.append([round(float(x), 3), round(float(z), 3)])
    return w_pts, f_pts


def _two_room_along_x(vs=0.2):
    w, f = [], []
    for x0, x1 in ((0.0, 3.6), (4.0, 7.6)):
        ww, ff = _rect_room_grid(x0, x1, 0.0, 3.2, vs=vs)
        w.extend(ww)
        f.extend(ff)
    return w, f


def _two_room_along_z(vs=0.2):
    w, f = [], []
    for z0, z1 in ((0.0, 3.6), (4.0, 7.6)):
        ww, ff = _rect_room_grid(0.0, 3.2, z0, z1, vs=vs)
        w.extend(ww)
        f.extend(ff)
    return w, f


def test_multifloor_overlapping_xz_layouts_use_per_floor_slices():
    """Two storeys with distinct overlapping XZ plans must not share one mixed 2D grid."""
    from hvwe.deep_sleep import slice_structure_for_floor_levels
    from hvwe.room_topology import detect_floor_levels, segment_rooms_from_structure

    w0, f0 = _two_room_along_x()
    w1, f1 = _two_room_along_z()
    wall = np.array(w0 + w1, dtype=np.float64)
    floor = np.array(f0 + f1, dtype=np.float64)
    wall_xyz = np.array([[x, 0.0, z] for x, z in w0] + [[x, 2.8, z] for x, z in w1], dtype=np.float64)
    floor_xyz = np.array([[x, 0.0, z] for x, z in f0] + [[x, 2.8, z] for x, z in f1], dtype=np.float64)

    f0_tr = np.column_stack([
        np.arange(18, dtype=float),
        np.linspace(0.8, 6.8, 18),
        np.zeros(18),
        np.full(18, 1.6),
        np.zeros(18),
    ])
    stairs = np.column_stack([
        np.arange(18, 23, dtype=float),
        np.full(5, 1.6),
        np.linspace(0.5, 2.3, 5),
        np.full(5, 1.6),
        np.zeros(5),
    ])
    f1_tr = np.column_stack([
        np.arange(23, 41, dtype=float),
        np.full(18, 1.6),
        np.full(18, 2.8),
        np.linspace(0.8, 6.8, 18),
        np.zeros(18),
    ])
    traj = np.vstack([f0_tr, stairs, f1_tr])
    info = detect_floor_levels(traj)
    assert info["n_levels"] == 2

    mixed = segment_rooms_from_structure(wall, floor, 0.2, traj)
    from hvwe.deep_sleep import slice_xyz_structure_for_floor_levels
    slices = slice_xyz_structure_for_floor_levels(wall_xyz, floor_xyz, info["levels"], 0.2)
    rooms_f0 = segment_rooms_from_structure(slices[0][0], slices[0][1], 0.2, f0_tr)
    rooms_f1 = segment_rooms_from_structure(slices[1][0], slices[1][1], 0.2, f1_tr)
    assert len(rooms_f0.rooms) == 2
    assert len(rooms_f1.rooms) == 2
    # A shared union grid mixes the two plans; per-floor 3D slices recover each layout.
    assert len(mixed.rooms) != 4

    hemi = RightHemisphere(memory_path=":memory:", lightweight=True)
    hemi.deep_sleep.config = DeepSleepConfig(enable_alignment=False)
    try:
        ep = EpisodeData(
            episode_id="overlap_2floor",
            space_id=1,
            timestamp=1.0,
            objects=[
                EpisodeObject(label="kettle", xyz=np.array([1.4, 0.1, 1.6])),
                EpisodeObject(label="tv", xyz=np.array([5.8, 0.1, 1.6])),
                EpisodeObject(label="bed", xyz=np.array([1.6, 2.9, 1.6])),
                EpisodeObject(label="desk", xyz=np.array([1.6, 2.9, 5.8])),
            ],
            wall_xz=wall,
            floor_xz=floor,
            camera_trajectory=traj,
            structure={"wall_xyz": wall_xyz, "floor_xyz": floor_xyz},
        )
        res = hemi.sleep_consolidate(episodes=[ep])
        topo = res["room_topology"]
        assert topo["n_rooms"] == 4
        by_lvl = {}
        for rm in topo["rooms"]:
            by_lvl.setdefault(rm["floor_level"], []).append(rm)
        assert set(by_lvl) == {0, 1}
        assert len(by_lvl[0]) == 2
        assert len(by_lvl[1]) == 2
        assert len(topo["stairways"]) == 1
        q_k = hemi.query_room("kitchen")
        assert q_k["found"] is True
        assert "kettle" in {lm["label"] for lm in q_k["landmarks"]}
    finally:
        hemi.close()


def _stamp_structural_map(smap, wall_xz, floor_xz, y_floor, y_wall, hits=3):
    cam = np.array([1.6, y_floor + 1.5, 1.6], dtype=np.float64)
    walls = np.array([[x, y_wall, z] for x, z in wall_xz], dtype=np.float64)
    floors = np.array([[x, y_floor, z] for x, z in floor_xz], dtype=np.float64)
    labels = ["wall"] * len(walls) + ["floor"] * len(floors)
    pts = np.vstack([walls, floors]) if len(walls) and len(floors) else (walls if len(walls) else floors)
    for _ in range(hits):
        smap.integrate_points(cam, pts, surface_labels=labels, carve_free=False)


def test_multifloor_scene_graph_export_recovers_overlapping_floors():
    """Honest path: StructuralMap/UnifiedEyes export -> scene_graph -> EpisodeData -> sleep."""
    from hvwe.deep_sleep import episode_from_scene_graph, extract_xyz_structure
    from hvwe.unified_eyes import UnifiedEyes, UnifiedEyesConfig
    from hvwe.world_map import StructuralMap

    w0, f0 = _two_room_along_x()
    w1, f1 = _two_room_along_z()
    smap = StructuralMap(voxel_size_m=0.20, min_hits=2, ground_y=0.0)
    _stamp_structural_map(smap, w0, f0, y_floor=0.0, y_wall=1.0)
    _stamp_structural_map(smap, w1, f1, y_floor=2.8, y_wall=3.8)

    f0_tr = [
        (float(i) * 0.2, float(x), 1.5, 1.6, 0.0)
        for i, x in enumerate(np.linspace(0.8, 6.8, 18))
    ]
    stairs = [
        (3.6 + i * 0.2, 1.6, float(y), 1.6, 0.0)
        for i, y in enumerate(np.linspace(1.9, 3.9, 5))
    ]
    f1_tr = [
        (4.6 + i * 0.2, 1.6, 4.3, float(z), 0.0)
        for i, z in enumerate(np.linspace(0.8, 6.8, 18))
    ]
    eyes = UnifiedEyes(UnifiedEyesConfig(confirm_frames=3))
    eyes.structure = smap
    eyes.camera_trajectory = f0_tr + stairs + f1_tr
    sg = eyes.export_scene_graph(space_id=1)

    assert "wall_xz" in sg["structure"] and "floor_xz" in sg["structure"]
    assert len(sg["structure"]["wall_segments"]) > 0
    assert len(sg["structure"]["floor_polygons"]) > 0
    assert "wall_xyz" not in sg["structure"]
    assert "floor_xyz" not in sg["structure"]

    ep = episode_from_scene_graph(sg, episode_id="export_2floor", timestamp=1.0)
    wall_xyz, floor_xyz = extract_xyz_structure(ep)
    assert len(wall_xyz) > 0 and len(floor_xyz) > 0
    assert ep.structure == sg["structure"]

    hemi = RightHemisphere(memory_path=":memory:", lightweight=True)
    hemi.deep_sleep.config = DeepSleepConfig(enable_alignment=False)
    try:
        res = hemi.sleep_consolidate(episodes=[ep])
        topo = res["room_topology"]
        assert topo["n_rooms"] == 4
        by_lvl = {}
        for rm in topo["rooms"]:
            by_lvl.setdefault(rm["floor_level"], []).append(rm)
        assert set(by_lvl) == {0, 1}
        assert len(by_lvl[0]) == 2
        assert len(by_lvl[1]) == 2
        assert len(topo["stairways"]) == 1
    finally:
        hemi.close()
