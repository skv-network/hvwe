"""Offline dump, replay, and ground-truth gate checks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hvwe.cli import main
from hvwe.eval_gate import evaluate_report, load_truth
from hvwe.eyes import UNIVERSAL_VOCAB
from hvwe.obs_dump import read_observation_dump, write_observation_dump
from hvwe.replay import replay_dump
from hvwe.unified_eyes import Detection3D, FramePacket, UnifiedEyes, UnifiedEyesConfig
from hvwe.visual_embed import embed_crop


def _row(t, label, track, xyz_cam, extent=(0.3, 0.4, 0.3)):
    return {
        "t": t,
        "cam_R": np.eye(2).reshape(-1),
        "cam_T": np.zeros(2),
        "cam_h": 1.5,
        "label": label,
        "conf": 0.9,
        "track_id": track,
        "bbox": np.array([10, 10, 40, 40], dtype=np.float32),
        "center_cam": np.asarray(xyz_cam, dtype=np.float32),
        "xyz": np.asarray(xyz_cam, dtype=np.float32),
        "extent": np.asarray(extent, dtype=np.float32),
        "sigma": 0.08,
        "embedding": None,
    }


def test_replay_fuses_non_overlapping_fragments(tmp_path: Path):
    rows = []
    for i in range(6):
        rows.append(_row(i * 0.2, "laptop", 1, [0.2, -0.4, 1.6]))
    for i in range(6, 12):
        rows.append(_row(i * 0.2, "laptop", 2, [0.22, -0.4, 1.62]))
    path = tmp_path / "frag.npz"
    write_observation_dump(str(path), rows)
    graph = replay_dump(str(path))
    laptops = [o for o in graph["confirmed_objects"] if o["label"] == "laptop"]
    assert len(laptops) == 1


def test_eval_reads_ground_truth_and_flags_extent():
    truth = load_truth(str(Path(__file__).resolve().parents[1] / "eval" / "ground_truth.yaml"))
    assert "sc_k1_to_sc_k2" in truth["visits"]
    report = {
        "visits": [{
            "graph": {
                "confirmed_objects": [
                    {"label": "laptop", "size": [0.4, 0.3, 0.4], "moved_events": []},
                    {"label": "chair", "size": [1.5, 0.9, 0.6], "moved_events": []},
                ]
            }
        }],
        "sleep": [{"preserved_anomalies": [
            {"kind": "MOVED_LANDMARK", "label": "dining table"},
            {"kind": "MOVED_LANDMARK", "label": "potted plant"},
        ]}],
    }
    result = evaluate_report(report, truth, "sc_k1_to_sc_k2")
    assert not result["passed"]
    assert "chair" in result["oversized"]
    ok = evaluate_report({
        "visits": [{"graph": {"confirmed_objects": [
            {"label": "chair", "size": [0.6, 1.229, 0.6], "moved_events": []},
            {"label": "laptop", "size": [0.4, 0.3, 0.4], "moved_events": []},
        ]}}],
        "sleep": [{"preserved_anomalies": [
            {"kind": "MOVED_LANDMARK", "label": "dining table"},
            {"kind": "MOVED_LANDMARK", "label": "potted plant"},
        ]}],
    }, truth, "sc_k1_to_sc_k2")
    assert ok["passed"]
    assert ok["oversized"] == []


def test_cli_replay_and_eval(tmp_path: Path):
    rows = [_row(i * 0.2, "cup", 4, [0.1, -0.5, 1.4], extent=(0.1, 0.12, 0.1)) for i in range(8)]
    dump = tmp_path / "cup.npz"
    write_observation_dump(str(dump), rows)
    out = tmp_path / "out"
    assert main(["replay", "--dump", str(dump), "--out", str(out)]) == 0
    report = json.loads((out / "replay.json").read_text())
    assert report["visits"][0]["graph"]["confirmed_objects"]


def test_non_person_dump_rows_have_nonzero_embeddings(tmp_path: Path):
    crop = np.zeros((24, 24, 3), dtype=np.uint8)
    crop[4:20, 4:20] = (40, 90, 180)
    emb = embed_crop(crop, (2, 2, 22, 22))
    assert float(np.linalg.norm(emb)) > 0.5
    rows = []
    for i in range(4):
        row = _row(i * 0.2, "kettle", 3, [0.1, -0.4, 1.5], extent=(0.16, 0.2, 0.16))
        row["embedding"] = emb
        rows.append(row)
    path = tmp_path / "emb.npz"
    write_observation_dump(str(path), rows, structure={"wall_xz": [[0.0, 1.0]], "floor_xz": [[0.2, 0.4]], "wall_segments": [], "floor_polygons": []})
    dump = read_observation_dump(str(path))
    assert dump["embedding"].shape[1] > 0
    assert np.all(np.linalg.norm(dump["embedding"], axis=1) > 0.5)
    assert len(dump["wall_xz"]) == 1
    assert "kettle base" in UNIVERSAL_VOCAB


def test_mixed_person_and_object_embeddings(tmp_path: Path):
    from hvwe.hippocampus_map import HippocampusMap

    person = np.linspace(0.1, 1.3, 13, dtype=np.float32)
    obj = np.zeros(384, dtype=np.float32)
    obj[0] = 1.0
    rows = []
    for i, (label, emb, sig) in enumerate((
        ("person", person, person),
        ("kettle", obj, None),
    )):
        row = _row(0.2 * i, label, i + 1, [0.1, -0.4, 1.5])
        row["embedding"] = emb
        row["person_signature"] = sig
        rows.append(row)
    path = tmp_path / "mixed.npz"
    write_observation_dump(str(path), rows)
    dump = read_observation_dump(str(path))
    assert dump["embedding"].shape == (2, 384)
    assert float(np.linalg.norm(dump["embedding"][1])) > 0.5
    assert dump["person_signature"].shape[1] == 13
    assert float(np.linalg.norm(dump["person_signature"][0])) > 0.5

    fp = HippocampusMap.__new__(HippocampusMap)
    out = HippocampusMap.compute_scene_fingerprint(fp, [person, obj, obj])
    assert out is not None and out.shape == (384,)


def _emb(cos_to_first: float) -> np.ndarray:
    v = np.zeros(8, dtype=np.float64)
    v[0] = float(cos_to_first)
    v[1] = float(np.sqrt(max(0.0, 1.0 - cos_to_first ** 2)))
    return v


def test_cross_session_092m_high_cosine_is_moved():
    import sqlite3
    from hvwe.deep_sleep import DeepSleepConsolidator, EpisodeData, EpisodeObject

    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(conn)
    base = _emb(1.0)
    near = _emb(0.78)
    ep1 = EpisodeData("w1", 1, 1.0, [
        EpisodeObject("kettle", np.array([0.0, 0.8, 1.0]), sigma_m=0.06, visual_emb=base),
        EpisodeObject("table", np.array([1.5, 0.7, 1.2]), sigma_m=0.06, visual_emb=_emb(0.2)),
    ], observed_bounds=([-1, 0, -1], [3, 2, 3]))
    ep2 = EpisodeData("w2", 1, 2.0, [
        EpisodeObject("kettle", np.array([0.92, 0.8, 1.0]), sigma_m=0.06, visual_emb=near),
        EpisodeObject("table", np.array([1.5, 0.7, 1.2]), sigma_m=0.06, visual_emb=_emb(0.2)),
    ], observed_bounds=([-1, 0, -1], [3, 2, 3]))
    ds.consolidate_episode(ep1)
    rep = ds.consolidate_episode(ep2)
    moved = [a for a in rep.preserved_anomalies if a.get("kind") == "MOVED_LANDMARK"]
    assert len(moved) == 1
    assert moved[0]["label"] == "kettle"
    assert abs(float(moved[0]["shift_m"]) - 0.92) < 0.02


def test_cross_session_fallback_low_cosine_is_not_moved():
    import sqlite3
    from hvwe.deep_sleep import DeepSleepConsolidator, EpisodeData, EpisodeObject

    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(conn)
    ep1 = EpisodeData("d1", 1, 1.0, [
        EpisodeObject("desk", np.array([0.0, 0.7, 1.0]), sigma_m=0.06, visual_emb=_emb(1.0)),
    ], observed_bounds=([-1, 0, -1], [3, 2, 3]))
    ep2 = EpisodeData("d2", 1, 2.0, [
        EpisodeObject("desk", np.array([1.2, 0.7, 1.0]), sigma_m=0.06, visual_emb=_emb(0.33)),
    ], observed_bounds=([-1, 0, -1], [3, 2, 3]))
    ds.consolidate_episode(ep1)
    rep = ds.consolidate_episode(ep2)
    assert not any(a.get("kind") == "MOVED_LANDMARK" for a in rep.preserved_anomalies)


def test_rest_carry_rest_emits_moved_and_jitter_does_not():
    R = np.eye(2)
    T = np.array([0.0, 0.0, 1.5])

    def run(path):
        eyes = UnifiedEyes(config=UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.60, min_det_conf=0.20))
        for i, xyz in enumerate(path):
            eyes.step(FramePacket(
                timestamp=i * 0.2,
                detections=[Detection3D("kettle", np.asarray(xyz, dtype=np.float64), np.array([0.08, 0.10, 0.08]), 0.95, track_hint=1, uncertainty_m=0.05)],
                camera_pose_world=(R, T),
            ))
        return [ev for obj in eyes.confirmed_objects() for ev in obj.get("moved_events") or []]

    home = np.array([0.4, -0.3, 1.8])
    carry = [home + np.array([0.47 * k / 4.0, 0.0, 0.0]) for k in range(1, 4)]
    end = home + np.array([0.47, 0.0, 0.0])
    moved = run([home] * 8 + carry + [end] * 8)
    assert len(moved) == 1
    assert float(moved[0]["shift_m"]) >= 0.35

    jitter = [home + np.array([0.15 if i % 2 else 0.0, 0.0, 0.0]) for i in range(16)]
    assert run(jitter) == []


def test_vertical_offset_is_not_a_cross_session_move():
    import sqlite3
    from hvwe.deep_sleep import DeepSleepConsolidator, EpisodeData, EpisodeObject

    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(conn)
    ep1 = EpisodeData("t1", 1, 1.0, [
        EpisodeObject("trash can", np.array([0.0, 0.4, 1.0]), sigma_m=0.40),
    ], observed_bounds=([-1, 0, -1], [3, 2, 3]))
    ep2 = EpisodeData("t2", 1, 2.0, [
        EpisodeObject("trash can", np.array([0.05, 0.68, 1.0]), sigma_m=0.40),
    ], observed_bounds=([-1, 0, -1], [3, 2, 3]))
    ds.consolidate_episode(ep1)
    rep = ds.consolidate_episode(ep2)
    assert not any(a.get("kind") == "MOVED_LANDMARK" for a in rep.preserved_anomalies)


def test_large_sigma_does_not_swallow_a_real_move():
    import sqlite3
    from hvwe.deep_sleep import DeepSleepConsolidator, EpisodeData, EpisodeObject

    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(conn)
    emb = _emb(1.0)
    ep1 = EpisodeData("k1", 1, 1.0, [
        EpisodeObject("kettle", np.array([0.0, 0.8, 1.0]), sigma_m=0.70, visual_emb=emb),
    ], observed_bounds=([-1, 0, -1], [3, 2, 3]))
    ep2 = EpisodeData("k2", 1, 2.0, [
        EpisodeObject("kettle", np.array([0.92, 0.8, 1.0]), sigma_m=0.70, visual_emb=_emb(0.78)),
    ], observed_bounds=([-1, 0, -1], [3, 2, 3]))
    ds.consolidate_episode(ep1)
    rep = ds.consolidate_episode(ep2)
    moved = [a for a in rep.preserved_anomalies if a.get("kind") == "MOVED_LANDMARK"]
    assert len(moved) == 1 and moved[0]["label"] == "kettle"


def test_low_cosine_one_to_one_is_not_a_move():
    import sqlite3
    from hvwe.deep_sleep import DeepSleepConsolidator, EpisodeData, EpisodeObject

    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(conn)
    size = np.array([0.4, 1.3, 0.4])
    ep1 = EpisodeData("p1", 1, 1.0, [
        EpisodeObject("potted plant", np.array([0.0, 0.7, 1.0]), size=size, sigma_m=0.08, visual_emb=_emb(1.0)),
        EpisodeObject("table", np.array([2.2, 0.7, 1.4]), sigma_m=0.08, visual_emb=_emb(0.1)),
        EpisodeObject("chair", np.array([2.6, 0.5, 0.6]), sigma_m=0.08, visual_emb=_emb(0.2)),
        EpisodeObject("sofa", np.array([-0.8, 0.5, 2.0]), sigma_m=0.08, visual_emb=_emb(0.3)),
    ], observed_bounds=([-2, 0, -1], [4, 2, 3]))
    ep2 = EpisodeData("p2", 1, 2.0, [
        EpisodeObject("potted plant", np.array([1.57, 0.7, 1.0]), size=size, sigma_m=0.08, visual_emb=_emb(0.35)),
        EpisodeObject("table", np.array([2.2, 0.7, 1.4]), sigma_m=0.08, visual_emb=_emb(0.1)),
        EpisodeObject("chair", np.array([2.6, 0.5, 0.6]), sigma_m=0.08, visual_emb=_emb(0.2)),
        EpisodeObject("sofa", np.array([-0.8, 0.5, 2.0]), sigma_m=0.08, visual_emb=_emb(0.3)),
    ], observed_bounds=([-2, 0, -1], [4, 2, 3]))
    ds.consolidate_episode(ep1)
    rep = ds.consolidate_episode(ep2)
    assert not any(a.get("kind") == "MOVED_LANDMARK" and a.get("label") == "potted plant" for a in rep.preserved_anomalies)


def test_footprint_gate_moves_small_objects_and_holds_large_ones():
    import sqlite3
    from hvwe.deep_sleep import DeepSleepConsolidator, EpisodeData, EpisodeObject

    def run(label, size, shift, cosine):
        conn = sqlite3.connect(":memory:")
        ds = DeepSleepConsolidator(conn)
        anchors = [
            EpisodeObject("table", np.array([2.4, 0.7, 1.6]), size=np.array([0.8, 0.7, 0.8]), sigma_m=0.06, visual_emb=_emb(0.1)),
            EpisodeObject("chair", np.array([2.8, 0.5, 0.5]), sigma_m=0.06, visual_emb=_emb(0.2)),
            EpisodeObject("lamp", np.array([-1.0, 0.6, 1.8]), sigma_m=0.06, visual_emb=_emb(0.3)),
        ]
        ep1 = EpisodeData("a", 1, 1.0, [EpisodeObject(label, np.array([0.0, 0.6, 1.0]), size=np.asarray(size), sigma_m=0.06, visual_emb=_emb(1.0)), *anchors], observed_bounds=([-2, 0, -1], [4, 2, 3]))
        ep2 = EpisodeData("b", 1, 2.0, [EpisodeObject(label, np.array([shift, 0.6, 1.0]), size=np.asarray(size), sigma_m=0.06, visual_emb=_emb(cosine)), *anchors], observed_bounds=([-2, 0, -1], [4, 2, 3]))
        ds.consolidate_episode(ep1)
        rep = ds.consolidate_episode(ep2)
        return any(a.get("kind") == "MOVED_LANDMARK" and a.get("label") == label for a in rep.preserved_anomalies)

    assert run("box", [0.65, 0.45, 0.65], 0.50, 0.79)
    assert run("kettle", [0.25, 0.28, 0.25], 0.887, 0.78)
    assert not run("sofa", [1.57, 0.8, 0.9], 0.492, 0.80)
    assert not run("cabinet", [1.30, 1.8, 0.6], 0.56, 0.80)


def test_far_fragments_are_not_fused():
    eyes = UnifiedEyes(config=UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.60, min_det_conf=0.20))
    R = np.eye(2)
    T = np.array([0.0, 0.0, 1.5])
    for i in range(6):
        eyes.step(FramePacket(timestamp=i * 0.2, detections=[
            Detection3D("tv", np.array([0.2, -0.2, 1.6]), np.array([0.3, 0.2, 0.1]), 0.95, track_hint=1, uncertainty_m=0.05),
        ], camera_pose_world=(R, T)))
    for i in range(6, 12):
        eyes.step(FramePacket(timestamp=i * 0.2, detections=[
            Detection3D("tv", np.array([3.4, -0.2, 1.6]), np.array([0.3, 0.2, 0.1]), 0.95, track_hint=2, uncertainty_m=0.05),
        ], camera_pose_world=(R, T)))
    tvs = [o for o in eyes.confirmed_objects() if o["label"] == "tv"]
    assert len(tvs) == 2
    assert all(not o.get("moved_events") for o in tvs)


def test_cabinet_under_large_furniture_bound_is_not_oversized():
    truth = load_truth(str(Path(__file__).resolve().parents[1] / "eval" / "ground_truth.yaml"))
    report = {
        "visits": [{"graph": {"confirmed_objects": [
            {"label": "cabinet", "size": [1.1, 2.0, 0.6], "moved_events": []},
            {"label": "laptop", "size": [0.4, 0.3, 0.4], "moved_events": []},
        ]}}],
        "sleep": [{"preserved_anomalies": [
            {"kind": "MOVED_LANDMARK", "label": "dining table"},
            {"kind": "MOVED_LANDMARK", "label": "potted plant"},
        ]}],
    }
    result = evaluate_report(report, truth, "sc_k1_to_sc_k2")
    assert result["passed"]
    assert result["oversized"] == []


def test_carry_gap_emits_within_session_moved():
    eyes = UnifiedEyes(config=UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.60, min_det_conf=0.20))
    R = np.eye(2)
    T = np.array([0.0, 0.0, 1.5])
    home = np.array([0.4, -0.3, 1.8])
    moved = home + np.array([0.60, 0.0, 0.0])
    emb = np.ones(8, dtype=np.float64)
    for i in range(8):
        eyes.step(FramePacket(
            timestamp=i * 0.2,
            detections=[Detection3D("kettle", home, np.array([0.08, 0.10, 0.08]), 0.95, track_hint=1, uncertainty_m=0.05, essence_vector=emb)],
            camera_pose_world=(R, T),
        ))
    for i in range(8, 12):
        eyes.step(FramePacket(timestamp=i * 0.2, detections=[], camera_pose_world=(R, T)))
    for i in range(12, 22):
        eyes.step(FramePacket(
            timestamp=i * 0.2,
            detections=[Detection3D("kettle", moved, np.array([0.08, 0.10, 0.08]), 0.95, track_hint=2, uncertainty_m=0.05, essence_vector=emb)],
            camera_pose_world=(R, T),
        ))
    events = [ev for obj in eyes.confirmed_objects() for ev in obj.get("moved_events") or []]
    assert len(events) == 1
    assert 0.35 <= float(events[0]["shift_m"]) <= 0.90
