"""v0.4.0 Gate #1: static vs dynamic separation, 3D tracks, SE(2) immunity, sigma_v sleep."""
from __future__ import annotations

import math
import sqlite3

import numpy as np

from hvwe.bayesian_sleep import BayesianSleepCalibrator
from hvwe.deep_sleep import (
    DeepSleepConsolidator,
    EpisodeData,
    EpisodeObject,
    episode_from_scene_graph,
)
from hvwe.unified_eyes import Detection3D, FramePacket, UnifiedEyes, UnifiedEyesConfig
from hvwe.world_state import (
    DEFAULT_SIGMA_V,
    P_STAT_PRIOR,
    DynamicTrack,
    displacement_gate_m,
    imm_static_update,
    is_dynamic_p_stat,
    place_persistence,
    stationarity_probability,
    world_displacement_m,
)


def _rot2(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _world_to_cam(pts_w: np.ndarray, R: np.ndarray, T: np.ndarray, cam_h: float) -> np.ndarray:
    xz_c = (pts_w[:, [0, 2]] - T[None, :]) @ R
    y_c = pts_w[:, 1] - cam_h
    return np.stack([xz_c[:, 0], y_c, xz_c[:, 1]], axis=1)


def _rect_room_surfaces(size: float = 3.2, vs: float = 0.20):
    xs = np.arange(0.0, size + 1e-9, vs)
    zs = np.arange(0.0, size + 1e-9, vs)
    ys = np.arange(0.4, 2.21, 0.40)
    walls, floors = [], []
    for y in ys:
        for x in xs:
            walls.append([x, y, 0.0])
            walls.append([x, y, size])
        for z in zs:
            walls.append([0.0, y, z])
            walls.append([size, y, z])
    for x in xs:
        for z in zs:
            floors.append([x, 0.0, z])
    return np.asarray(walls, dtype=np.float64), np.asarray(floors, dtype=np.float64)


def test_p_stat_drops_on_motion_and_holds_under_camera_jitter():
    rng = np.random.default_rng(7)
    sigma_pose = 0.08
    gate = displacement_gate_m(sigma_pose)
    jitter = [np.array([1.0, 0.4, 1.2]) + rng.normal(0.0, 0.025, size=3) for _ in range(12)]
    disp_j = world_displacement_m(jitter)
    p_j = stationarity_probability(disp_j, sigma_pose, n_obs=len(jitter))
    assert disp_j < gate
    assert p_j > 0.95

    walk = [np.array([0.4 + 0.18 * i, 0.9, 1.0]) for i in range(12)]
    disp_w = world_displacement_m(walk)
    p_w = stationarity_probability(disp_w, sigma_pose, n_obs=len(walk))
    assert disp_w > gate
    assert p_w == 0.0
    assert is_dynamic_p_stat(p_w)


def test_dynamic_track_kalman_predict_and_occlusion_coast():
    tr = DynamicTrack("w1", np.array([0.0, 0.9, 0.0]), sigma_v=0.35, timestamp=0.0)
    t = 0.0
    for i in range(1, 8):
        t = i * 0.2
        z = np.array([0.24 * i, 0.9, 0.02 * i])
        tr.coast(0.2, timestamp=t)
        tr.update(z, meas_sigma=0.05, timestamp=t)
    pred, sig = tr.predict(0.5)
    truth = np.array([0.24 * 7 + 1.2 * 0.5, 0.9, 0.02 * 7 + 0.1 * 0.5])
    assert float(np.linalg.norm(pred - truth)) < 0.35
    assert 0.05 < sig < 1.5

    coast_pos, coast_sig = tr.coast(0.6, timestamp=t + 0.6)
    assert coast_sig > sig
    assert float(np.linalg.norm(coast_pos - pred)) < 0.45
    assert tr.misses >= 1


def test_moved_landmark_is_not_a_dynamic_track():
    # Zero within-visit velocity: rigid object relocated between visits.
    still = [np.array([1.2, 0.4, 1.1]) + np.array([0.01, 0.0, -0.01]) for _ in range(8)]
    p_stat = stationarity_probability(world_displacement_m(still), 0.07, n_obs=8)
    assert p_stat > 0.95
    persist_before = place_persistence(p_stat, visits_seen=2, moved_count=0)
    persist_after = place_persistence(p_stat, visits_seen=2, moved_count=1)
    assert persist_after < persist_before
    assert persist_after <= 0.50

    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(conn)
    ep1 = EpisodeData(
        episode_id="m1",
        space_id=3,
        timestamp=0.0,
        objects=[
            EpisodeObject("chair", np.array([1.2, 0.4, 1.1]), sigma_m=0.12, metadata={"p_stat": 0.99}),
            EpisodeObject("desk", np.array([2.2, 0.5, 1.8]), sigma_m=0.12, metadata={"p_stat": 0.99}),
            EpisodeObject("shelf", np.array([0.4, 0.6, 2.2]), sigma_m=0.12, metadata={"p_stat": 0.99}),
            EpisodeObject("lamp", np.array([1.8, 0.7, 0.5]), sigma_m=0.12, metadata={"p_stat": 0.99}),
        ],
        observed_bounds=([0.0, 0.0, 0.0], [3.0, 2.0, 3.0]),
    )
    ds.consolidate_episode(ep1)
    ep2 = EpisodeData(
        episode_id="m2",
        space_id=3,
        timestamp=60.0,
        observed_bounds=([0.0, 0.0, 0.0], [3.0, 2.0, 3.0]),
        objects=[
            EpisodeObject("chair", np.array([2.4, 0.4, 1.1]), sigma_m=0.12, metadata={"p_stat": 0.99}),
            EpisodeObject("desk", np.array([2.2, 0.5, 1.8]), sigma_m=0.12, metadata={"p_stat": 0.99}),
            EpisodeObject("shelf", np.array([0.4, 0.6, 2.2]), sigma_m=0.12, metadata={"p_stat": 0.99}),
            EpisodeObject("lamp", np.array([1.8, 0.7, 0.5]), sigma_m=0.12, metadata={"p_stat": 0.99}),
        ],
        dynamic_tracks=[],
    )
    rep = ds.consolidate_episode(ep2)
    kinds = {a["kind"] for a in rep.preserved_anomalies}
    assert "MOVED_LANDMARK" in kinds
    lms = ds.get_landmarks(space_id=3)
    chairs = [lm for lm in lms if lm.label == "chair"]
    assert chairs, "moved chair must remain a rigid landmark"
    assert chairs[0].moved_count >= 1
    dyn_n = conn.execute("SELECT COUNT(*) FROM dynamic_tracks").fetchone()[0]
    assert int(dyn_n) == 0


def _run_room_visit(yaw: float, T: np.ndarray, walkers: bool, seed: int, world_state: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    walls, floors = _rect_room_surfaces()
    cfg = UnifiedEyesConfig(fps=5.0, voxel_size_m=0.20, confirm_frames=3, confirm_prob=0.60, min_det_conf=0.20)
    eyes = UnifiedEyes(config=cfg)
    if not world_state:
        eyes._refresh_dynamic_tracks = lambda t, dt: None  # type: ignore[method-assign]
    R = _rot2(yaw)
    cam_h = 1.45
    n = 22
    for i in range(n):
        t = i * 0.2
        cam_T = T + np.array([1.4 + 0.02 * math.sin(i * 0.3), 1.3 + 0.015 * i], dtype=np.float64)
        pts_w = np.vstack([walls, floors])
        lbls = ["wall"] * len(walls) + ["floor"] * len(floors)
        dets = []
        if walkers:
            p1 = np.array([0.55 + 0.09 * i, 0.90, 0.70 + 0.04 * i], dtype=np.float64)
            p2 = np.array([2.55 - 0.08 * i, 0.88, 2.40 - 0.05 * i], dtype=np.float64)
            for p, hint, half in (
                (p1, 11, np.array([0.22, 0.45, 0.18])),
                (p2, 12, np.array([0.20, 0.42, 0.18])),
            ):
                blob = p[None, :] + rng.normal(0.0, 0.04, size=(18, 3))
                pts_w = np.vstack([pts_w, blob])
                lbls.extend(["wall"] * len(blob))
                pc = _world_to_cam(p.reshape(1, 3), R, cam_T, cam_h)[0]
                dets.append(
                    Detection3D(
                        label="walker",
                        center_cam=pc,
                        half_extents=half,
                        confidence=0.92,
                        track_hint=hint,
                        uncertainty_m=0.08,
                    )
                )
        pts_c = _world_to_cam(pts_w, R, cam_T, cam_h)
        vis = pts_c[:, 2] > 0.35
        eyes.step(
            FramePacket(
                timestamp=t,
                detections=dets,
                surface_points_cam=pts_c[vis],
                surface_labels=[lb for lb, ok in zip(lbls, vis) if ok],
                camera_pose_world=(R, np.array([cam_T[0], cam_T[1], cam_h])),
            )
        )
    return eyes.export_scene_graph(space_id=4)


def test_gate1_empty_then_walking_agents_se2_no_phantoms_and_sigma_v():
    sg1 = _run_room_visit(yaw=0.0, T=np.zeros(2), walkers=False, seed=1)
    yaw2 = math.radians(18.0)
    T2 = np.array([0.35, -0.22], dtype=np.float64)
    sg2 = _run_room_visit(yaw=yaw2, T=T2, walkers=True, seed=2)

    assert sg2.get("dynamic_tracks"), "walking agents must export dynamic_tracks"
    for obj in sg2.get("confirmed_objects") or []:
        if is_dynamic_p_stat(float(obj.get("p_stat", 1.0))):
            assert obj["label"] == "walker"

    ep1 = episode_from_scene_graph(sg1, episode_id="g1_v1", timestamp=1.0, space_id=4)
    ep2 = episode_from_scene_graph(sg2, episode_id="g1_v2", timestamp=80.0, space_id=4)
    assert ep1.objects == []
    assert all(obj.label != "walker" for obj in ep2.objects)
    assert ep2.dynamic_tracks

    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(conn)
    rep1 = ds.consolidate_episode(ep1)
    assert rep1.alignment.status == "first_episode"
    rep2 = ds.consolidate_episode(ep2)
    assert rep2.alignment.status == "aligned", rep2.alignment.reason
    assert float(rep2.alignment.residual_m) <= 0.07

    labels = [r[0] for r in conn.execute("SELECT label FROM deep_sleep_landmarks WHERE space_id = 4")]
    assert labels.count("walker") == 0
    n_lm = conn.execute("SELECT COUNT(*) FROM deep_sleep_landmarks WHERE space_id = 4").fetchone()[0]
    assert int(n_lm) == 0

    cal = BayesianSleepCalibrator()
    gate = cal.calibrate_and_gate([ep1, ep2], conn)
    assert gate.forecast_nll_candidate < gate.forecast_nll_baseline
    assert gate.sigma_v_accepted is True
    assert gate.sigma_v < DEFAULT_SIGMA_V
    if gate.forecast_err_baseline > 0.0:
        assert gate.forecast_err_candidate <= gate.forecast_err_baseline + 1e-6


def _step_static_then(eyes, xyz, t, R, T, cam_h, jump=None):
    pos = np.asarray(xyz if jump is None else jump, dtype=np.float64)
    pc = _world_to_cam(pos.reshape(1, 3), R, T, cam_h)[0]
    eyes.step(
        FramePacket(
            timestamp=t,
            detections=[
                Detection3D(
                    label="cabinet",
                    center_cam=pc,
                    half_extents=np.array([0.30, 0.40, 0.25]),
                    confidence=0.93,
                    track_hint=21,
                    uncertainty_m=0.08,
                )
            ],
            camera_pose_world=(R, np.array([T[0], T[1], cam_h])),
        )
    )


def test_frame_jump_does_not_mark_static_object_dynamic():
    eyes = UnifiedEyes(config=UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.60, min_det_conf=0.20))
    R = _rot2(0.0)
    T = np.array([1.4, 1.2], dtype=np.float64)
    cam_h = 1.45
    home = np.array([0.8, 0.7, 1.6], dtype=np.float64)
    for i in range(10):
        _step_static_then(eyes, home, i * 0.2, R, T, cam_h)
    # A frame jump moves the camera and the detection together. The object
    # itself stays at the same world pose.
    shift = np.array([4.5, -3.2], dtype=np.float64)
    for i in range(10, 18):
        _step_static_then(eyes, home, i * 0.2, R, T + shift, cam_h)
    confirmed = eyes.confirmed_objects()
    assert confirmed, "static cabinet should stay confirmed across the frame jump"
    cab = confirmed[0]
    assert float(cab["p_stat"]) > 0.95
    assert eyes.dynamic_tracks == {}
    assert float(cab["p_stat"]) >= P_STAT_PRIOR - 0.05


def test_true_motion_still_flips_to_dynamic_and_can_recover():
    eyes = UnifiedEyes(config=UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.60, min_det_conf=0.20))
    R = _rot2(0.0)
    T = np.array([1.4, 1.2], dtype=np.float64)
    cam_h = 1.45
    for i in range(8):
        pos = np.array([0.6 + 0.16 * i, 0.85, 2.2], dtype=np.float64)
        pc = _world_to_cam(pos.reshape(1, 3), R, T, cam_h)[0]
        eyes.step(
            FramePacket(
                timestamp=i * 0.2,
                detections=[
                    Detection3D(
                        label="walker",
                        center_cam=pc,
                        half_extents=np.array([0.22, 0.45, 0.18]),
                        confidence=0.94,
                        track_hint=7,
                        uncertainty_m=0.07,
                    )
                ],
                camera_pose_world=(R, np.array([T[0], T[1], cam_h])),
            )
        )
    confirmed = eyes.confirmed_objects()
    assert confirmed
    assert float(confirmed[0]["p_stat"]) < 0.5
    assert len(eyes.dynamic_tracks) == 1

    rest = np.array([0.6 + 0.16 * 7, 0.85, 2.2], dtype=np.float64)
    for i in range(8, 28):
        pc = _world_to_cam(rest.reshape(1, 3), R, T, cam_h)[0]
        eyes.step(
            FramePacket(
                timestamp=i * 0.2,
                detections=[
                    Detection3D(
                        label="walker",
                        center_cam=pc,
                        half_extents=np.array([0.22, 0.45, 0.18]),
                        confidence=0.94,
                        track_hint=7,
                        uncertainty_m=0.07,
                    )
                ],
                camera_pose_world=(R, np.array([T[0], T[1], cam_h])),
            )
        )
    confirmed = eyes.confirmed_objects()
    assert confirmed
    assert float(confirmed[0]["p_stat"]) > 0.95
    assert eyes.dynamic_tracks == {}


def test_p_stat_is_read_only_and_cannot_change_object_ids():
    cfg = UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.60, min_det_conf=0.20)
    R = _rot2(0.0)
    T = np.array([1.4, 1.2], dtype=np.float64)
    cam_h = 1.45
    home = np.array([0.9, 0.75, 2.1], dtype=np.float64)

    def run(disable_refresh: bool):
        eyes = UnifiedEyes(config=cfg)
        if disable_refresh:
            eyes._refresh_dynamic_tracks = lambda t, dt: None  # type: ignore[method-assign]
        for i in range(10):
            pc = _world_to_cam(home.reshape(1, 3), R, T, cam_h)[0]
            eyes.step(
                FramePacket(
                    timestamp=i * 0.2,
                    detections=[
                        Detection3D(
                            label="cabinet",
                            center_cam=pc,
                            half_extents=np.array([0.30, 0.40, 0.25]),
                            confidence=0.93,
                            track_hint=21,
                            uncertainty_m=0.08,
                        )
                    ],
                    camera_pose_world=(R, np.array([T[0], T[1], cam_h])),
                )
            )
        objs = eyes.confirmed_objects()
        return [(o["obj_id"], o["label"], tuple(o["xyz"])) for o in objs], sorted(eyes.tracks)

    a, ids_a = run(False)
    b, ids_b = run(True)
    assert a == b
    assert ids_a == ids_b


def test_young_track_stays_near_prior():
    p = imm_static_update(P_STAT_PRIOR, np.array([0.4, 0.0, 0.0]), np.array([0.4, 0.0, 0.0]), 0.08, hits=2)
    assert abs(p - P_STAT_PRIOR) < 1e-9
    eyes = UnifiedEyes(config=UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.60, min_det_conf=0.20))
    R = _rot2(0.0)
    T = np.array([1.4, 1.2], dtype=np.float64)
    cam_h = 1.45
    home = np.array([0.9, 0.75, 2.1], dtype=np.float64)
    pc = _world_to_cam(home.reshape(1, 3), R, T, cam_h)[0]
    eyes.step(
        FramePacket(
            timestamp=0.0,
            detections=[
                Detection3D(
                    label="cup",
                    center_cam=pc,
                    half_extents=np.array([0.06, 0.08, 0.06]),
                    confidence=0.9,
                    track_hint=3,
                    uncertainty_m=0.08,
                )
            ],
            camera_pose_world=(R, np.array([T[0], T[1], cam_h])),
        )
    )
    tr = next(iter(eyes.tracks.values()))
    assert abs(float(tr.p_stat) - P_STAT_PRIOR) < 1e-6


def test_hand_moved_object_goes_dynamic_neighbours_stay_static():
    eyes = UnifiedEyes(config=UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.60, min_det_conf=0.20))
    R = _rot2(0.0)
    T = np.array([1.4, 1.2], dtype=np.float64)
    cam_h = 1.45
    kettle = np.array([0.7, 0.85, 2.2], dtype=np.float64)
    cup = np.array([1.3, 0.80, 2.3], dtype=np.float64)
    for i in range(14):
        kpos = kettle + np.array([0.18 * max(0, i - 5), 0.0, 0.0])
        dets = []
        for pos, hint, half, label in (
            (kpos, 1, np.array([0.10, 0.14, 0.10]), "kettle"),
            (cup, 2, np.array([0.06, 0.08, 0.06]), "cup"),
        ):
            dets.append(
                Detection3D(
                    label=label,
                    center_cam=_world_to_cam(pos.reshape(1, 3), R, T, cam_h)[0],
                    half_extents=half,
                    confidence=0.93,
                    track_hint=hint,
                    uncertainty_m=0.07,
                )
            )
        eyes.step(FramePacket(timestamp=i * 0.2, detections=dets, camera_pose_world=(R, np.array([T[0], T[1], cam_h]))))
    by_label = {o["label"]: o for o in eyes.confirmed_objects()}
    assert "kettle" in by_label and "cup" in by_label
    assert by_label["kettle"]["resting"] is False
    assert by_label["cup"]["resting"] is True
    assert float(by_label["cup"]["p_stat"]) > 0.5
    assert all(tr.label != "cup" for tr in eyes.dynamic_tracks.values())


def _drive(eyes, xyz, t, R, T, cam_h, label="kettle", hint=1):
    pc = _world_to_cam(np.asarray(xyz, dtype=np.float64).reshape(1, 3), R, T, cam_h)[0]
    eyes.step(
        FramePacket(
            timestamp=t,
            detections=[
                Detection3D(
                    label=label,
                    center_cam=pc,
                    half_extents=np.array([0.10, 0.14, 0.10]),
                    confidence=0.93,
                    track_hint=hint,
                    uncertainty_m=0.07,
                )
            ],
            camera_pose_world=(R, np.array([T[0], T[1], cam_h])),
        )
    )


def test_moved_then_rest_is_static_at_new_pose_with_moved_event():
    eyes = UnifiedEyes(config=UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.60, min_det_conf=0.20))
    R = _rot2(0.0)
    T = np.array([1.4, 1.2], dtype=np.float64)
    cam_h = 1.45
    home = np.array([0.7, 0.85, 2.2], dtype=np.float64)
    for i in range(8):
        _drive(eyes, home, i * 0.2, R, T, cam_h)
    for i in range(8, 14):
        _drive(eyes, home + np.array([0.18 * (i - 7), 0.0, 0.0]), i * 0.2, R, T, cam_h)
    rest = home + np.array([0.18 * 6, 0.0, 0.0])
    for i in range(14, 24):
        _drive(eyes, rest, i * 0.2, R, T, cam_h)
    obj = eyes.confirmed_objects()[0]
    assert obj["resting"] is True
    assert float(obj["p_stat"]) > 0.5
    assert obj["moved_events"], "a finished move must leave a MOVED event"
    assert float(np.linalg.norm(np.asarray(obj["rest_xyz"]) - rest)) < 0.25
    ep = episode_from_scene_graph(eyes.export_scene_graph(), episode_id="moved", timestamp=1.0)
    assert any(o.label == "kettle" for o in ep.objects)


def test_track_still_moving_at_end_is_excluded_from_sleep():
    eyes = UnifiedEyes(config=UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.60, min_det_conf=0.20))
    R = _rot2(0.0)
    T = np.array([1.4, 1.2], dtype=np.float64)
    cam_h = 1.45
    for i in range(10):
        _drive(eyes, np.array([0.5 + 0.18 * i, 0.85, 2.2]), i * 0.2, R, T, cam_h, label="walker", hint=7)
    obj = eyes.confirmed_objects()[0]
    assert obj["resting"] is False
    ep = episode_from_scene_graph(eyes.export_scene_graph(), episode_id="walk", timestamp=1.0)
    assert all(o.label != "walker" for o in ep.objects)


def test_non_resting_furniture_is_stored_at_last_held_pose():
    sg = {
        "confirmed_objects": [{
            "label": "cabinet",
            "xyz": [1.0, 0.8, 2.0],
            "held_xyz": [1.0, 0.8, 2.0],
            "size": [0.6, 1.2, 0.4],
            "resting": False,
            "p_stat": 0.2,
            "hits": 8,
        }]
    }
    ep = episode_from_scene_graph(sg, episode_id="held", timestamp=1.0)
    assert len(ep.objects) == 1
    assert ep.objects[0].label == "cabinet"


def test_posterior_recovers_after_a_jump_when_static_model_fits():
    eyes = UnifiedEyes(config=UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.60, min_det_conf=0.20))
    R = _rot2(0.0)
    T = np.array([1.4, 1.2], dtype=np.float64)
    cam_h = 1.45
    home = np.array([0.8, 0.7, 1.6], dtype=np.float64)
    for i in range(8):
        _step_static_then(eyes, home, i * 0.2, R, T, cam_h)
    shift = np.array([1.6, -1.1], dtype=np.float64)
    for i in range(8, 20):
        _step_static_then(eyes, home, i * 0.2, R, T + shift, cam_h)
    cab = eyes.confirmed_objects()[0]
    assert float(cab["p_stat"]) > 0.5
    assert cab["resting"] is True


def test_room_partition_ignores_p_stat():
    from hvwe.room_topology import segment_rooms_from_structure

    sg_on = _run_room_visit(yaw=0.0, T=np.zeros(2), walkers=True, seed=3, world_state=True)
    sg_off = _run_room_visit(yaw=0.0, T=np.zeros(2), walkers=True, seed=3, world_state=False)
    assert sg_on["structure"].get("wall_xz") == sg_off["structure"].get("wall_xz")
    assert sg_on["structure"].get("floor_xz") == sg_off["structure"].get("floor_xz")
    rooms_on = segment_rooms_from_structure(
        np.asarray(sg_on["structure"]["wall_xz"]),
        np.asarray(sg_on["structure"]["floor_xz"]),
        float(sg_on["structure"].get("voxel_size_m", 0.2)),
        np.asarray(sg_on["camera_trajectory"]),
    )
    rooms_off = segment_rooms_from_structure(
        np.asarray(sg_off["structure"]["wall_xz"]),
        np.asarray(sg_off["structure"]["floor_xz"]),
        float(sg_off["structure"].get("voxel_size_m", 0.2)),
        np.asarray(sg_off["camera_trajectory"]),
    )
    assert [r.area_m2 for r in rooms_on.rooms] == [r.area_m2 for r in rooms_off.rooms]


def test_unrelated_detection_1_8m_away_spawns_track_and_no_moved():
    eyes = UnifiedEyes(config=UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.60, min_det_conf=0.20))
    R = _rot2(0.0)
    T = np.array([1.4, 1.2], dtype=np.float64)
    cam_h = 1.45
    home = np.array([0.8, 0.75, 2.0], dtype=np.float64)
    other = home + np.array([1.8, 0.0, 0.0])
    for i in range(8):
        _step_static_then(eyes, home, i * 0.2, R, T, cam_h)
    home_id = eyes.confirmed_objects()[0]["obj_id"]
    for i in range(8, 14):
        dets = []
        for pos, hint in ((home, 21), (other, 99)):
            dets.append(
                Detection3D(
                    label="cabinet",
                    center_cam=_world_to_cam(pos.reshape(1, 3), R, T, cam_h)[0],
                    half_extents=np.array([0.30, 0.40, 0.25]),
                    confidence=0.93,
                    track_hint=hint,
                    uncertainty_m=0.08,
                )
            )
        eyes.step(FramePacket(timestamp=i * 0.2, detections=dets, camera_pose_world=(R, np.array([T[0], T[1], cam_h]))))
    ids = sorted(eyes.tracks)
    assert home_id in eyes.tracks
    assert len(ids) >= 2
    home_tr = eyes.tracks[home_id]
    assert float(np.linalg.norm(home_tr.kf.pos - home)) < 0.25
    assert home_tr.recorded_moved == []


def test_real_move_requires_absence_and_persistence():
    eyes = UnifiedEyes(config=UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.60, min_det_conf=0.20))
    R = _rot2(0.0)
    T = np.array([1.4, 1.2], dtype=np.float64)
    cam_h = 1.45
    home = np.array([0.7, 0.85, 2.2], dtype=np.float64)
    for i in range(8):
        _drive(eyes, home, i * 0.2, R, T, cam_h)
    for i in range(8, 14):
        _drive(eyes, home + np.array([0.12 * (i - 7), 0.0, 0.0]), i * 0.2, R, T, cam_h)
    rest = home + np.array([0.72, 0.0, 0.0])
    for i in range(14, 26):
        _drive(eyes, rest, i * 0.2, R, T, cam_h)
    moved = [ev for tr in eyes.tracks.values() for ev in tr.recorded_moved]
    assert moved, "absence at the old pose plus a persistent new pose must emit MOVED"


def test_object_ids_are_deterministic():
    def run():
        eyes = UnifiedEyes(config=UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.60, min_det_conf=0.20))
        R = _rot2(0.0)
        T = np.array([1.4, 1.2], dtype=np.float64)
        cam_h = 1.45
        home = np.array([0.9, 0.75, 2.1], dtype=np.float64)
        for i in range(8):
            _step_static_then(eyes, home, i * 0.2, R, T, cam_h)
        return [(o["obj_id"], o["label"]) for o in eyes.confirmed_objects()]
    assert run() == run()


def test_static_laptop_from_many_angles_stays_one_object():
    eyes = UnifiedEyes(config=UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.60, min_det_conf=0.20))
    home = np.array([0.8, 0.75, 2.0], dtype=np.float64)
    cam_h = 1.45
    for i in range(12):
        yaw = 0.15 * math.sin(i * 0.4)
        R = _rot2(yaw)
        T = np.array([1.4 + 0.05 * i, 1.2], dtype=np.float64)
        pc = _world_to_cam(home.reshape(1, 3), R, T, cam_h)[0]
        eyes.step(FramePacket(
            timestamp=i * 0.2,
            detections=[Detection3D(
                label="laptop", center_cam=pc, half_extents=np.array([0.18, 0.12, 0.16]),
                confidence=0.93, track_hint=7, uncertainty_m=0.06,
            )],
            camera_pose_world=(R, np.array([T[0], T[1], cam_h])),
        ))
    objs = eyes.confirmed_objects()
    assert len(objs) == 1
    assert objs[0]["label"] == "laptop"
    assert objs[0]["moved_events"] == []
    assert float(np.max(objs[0]["size"])) < 0.6


def test_hand_moved_kettle_emits_one_moved_near_0_6m():
    eyes = UnifiedEyes(config=UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.60, min_det_conf=0.20))
    R = _rot2(0.0)
    T = np.array([1.4, 1.2], dtype=np.float64)
    cam_h = 1.45
    home = np.array([0.6, 0.85, 2.2], dtype=np.float64)
    for i in range(8):
        _drive(eyes, home, i * 0.2, R, T, cam_h)
    for i in range(8, 12):
        _drive(eyes, home + np.array([0.15 * (i - 7), 0.0, 0.0]), i * 0.2, R, T, cam_h)
    rest = home + np.array([0.60, 0.0, 0.0])
    for i in range(12, 22):
        _drive(eyes, rest, i * 0.2, R, T, cam_h)
    events = [ev for obj in eyes.confirmed_objects() for ev in obj.get("moved_events") or []]
    assert len(events) == 1
    assert abs(float(events[0]["shift_m"]) - 0.60) < 0.15


def test_two_identical_chairs_swapped_are_not_a_move():
    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(conn)
    chairs_a = [
        EpisodeObject("chair", np.array([0.0, 0.4, 1.0]), size=np.array([0.5, 0.8, 0.5]), sigma_m=0.08, metadata={"p_stat": 0.99}),
        EpisodeObject("chair", np.array([1.6, 0.4, 1.0]), size=np.array([0.5, 0.8, 0.5]), sigma_m=0.08, metadata={"p_stat": 0.99}),
        EpisodeObject("table", np.array([0.8, 0.4, 2.0]), size=np.array([0.8, 0.7, 0.8]), sigma_m=0.08, metadata={"p_stat": 0.99}),
    ]
    # Same places on the second visit: identical chairs are matched by place, not by identity.
    ep1 = EpisodeData("swap_a", 1, 1.0, chairs_a, observed_bounds=([-1, -1, -1], [3, 2, 3]))
    ep2 = EpisodeData("swap_b", 1, 2.0, chairs_a, observed_bounds=([-1, -1, -1], [3, 2, 3]))
    ds.consolidate_episode(ep1)
    rep = ds.consolidate_episode(ep2)
    moved = [a for a in rep.preserved_anomalies if a.get("kind") == "MOVED_LANDMARK"]
    assert moved == []


def test_raw_detection_spike_does_not_flip_static_track():
    """A sub-epoch detector / ID-switch spike must not enter p_stat history."""
    eyes = UnifiedEyes(config=UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.60, min_det_conf=0.20))
    R = _rot2(0.0)
    T = np.array([1.4, 1.2], dtype=np.float64)
    cam_h = 1.45
    home = np.array([0.9, 0.75, 2.1], dtype=np.float64)
    for i in range(12):
        pos = home.copy()
        if i == 7:
            pos = home + np.array([0.55, 0.0, 0.10])  # below the 0.80 m epoch split
        pc = _world_to_cam(pos.reshape(1, 3), R, T, cam_h)[0]
        eyes.step(
            FramePacket(
                timestamp=i * 0.2,
                detections=[
                    Detection3D(
                        label="bottle",
                        center_cam=pc,
                        half_extents=np.array([0.06, 0.09, 0.06]),
                        confidence=0.90,
                        track_hint=19,
                        uncertainty_m=0.08,
                    )
                ],
                camera_pose_world=(R, np.array([T[0], T[1], cam_h])),
            )
        )
    confirmed = eyes.confirmed_objects()
    assert confirmed
    assert float(confirmed[0]["p_stat"]) > 0.95
    assert eyes.dynamic_tracks == {}


def test_short_dynamic_track_cannot_form_held_out_forecast_pairs():
    from hvwe.world_state import forecast_pairs, split_held_out_tracks

    short = {"samples": [{"t": 0.0, "xyz": [0, 0, 0], "vel": [0, 0, 0]}, {"t": 0.2, "xyz": [0.01, 0, 0], "vel": [0, 0, 0]}]}
    assert forecast_pairs(short["samples"]) == []
    long = {
        "samples": [
            {"t": i * 0.2, "xyz": [0.2 * i, 0.0, 0.0], "vel": [1.0, 0.0, 0.0]}
            for i in range(12)
        ]
    }
    train, held = split_held_out_tracks([long])
    assert held and forecast_pairs(held[0]["samples"])
