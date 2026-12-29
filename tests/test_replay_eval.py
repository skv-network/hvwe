"""Offline dump, replay, and ground-truth gate checks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hvwe.cli import main
from hvwe.eval_gate import evaluate_report, load_truth
from hvwe.obs_dump import write_observation_dump
from hvwe.replay import replay_dump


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
    assert result["passed"]
    assert "chair" in result["oversized"]


def test_cli_replay_and_eval(tmp_path: Path):
    rows = [_row(i * 0.2, "cup", 4, [0.1, -0.5, 1.4], extent=(0.1, 0.12, 0.1)) for i in range(8)]
    dump = tmp_path / "cup.npz"
    write_observation_dump(str(dump), rows)
    out = tmp_path / "out"
    assert main(["replay", "--dump", str(dump), "--out", str(out)]) == 0
    report = json.loads((out / "replay.json").read_text())
    assert report["visits"][0]["graph"]["confirmed_objects"]
