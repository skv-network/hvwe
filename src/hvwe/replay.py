"""CPU replay of world-state logic from an observation dump."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .deep_sleep import DeepSleepConsolidator, episode_from_scene_graph
from .obs_dump import dumped_structure, read_observation_dump, surfaces_by_time
from .unified_eyes import Detection3D, FramePacket, UnifiedEyes, UnifiedEyesConfig


def replay_dump(path: str, space_id: int = 1) -> Dict[str, Any]:
    dump = read_observation_dump(path)
    eyes = UnifiedEyes(config=UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.65, min_det_conf=0.18))
    saved_early = dumped_structure(dump)
    if saved_early is not None and saved_early.get("floor_y_world") is not None:
        eyes.structure.ground_y = float(saved_early["floor_y_world"])
    surfaces = surfaces_by_time(dump)
    n = int(len(dump["t"]))
    order = np.argsort(dump["t"], kind="stable")
    i = 0
    while i < n:
        t = float(dump["t"][order[i]])
        dets: List[Detection3D] = []
        cam_R = np.asarray(dump["cam_R"][order[i]], dtype=np.float64)
        cam_T = np.asarray(dump["cam_T"][order[i]], dtype=np.float64)
        cam_h = float(dump["cam_h"][order[i]])
        frame_j = int(order[i])
        use_pose3 = "has_pose3" in dump and int(dump["has_pose3"][frame_j]) == 1
        while i < n and abs(float(dump["t"][order[i]]) - t) < 1e-6:
            j = int(order[i])
            if not str(dump["label"][j]):
                i += 1
                continue
            half = 0.5 * np.asarray(dump["extent"][j], dtype=np.float64).reshape(3)
            emb = None
            if str(dump["label"][j]) == "person" and "person_signature" in dump and dump["person_signature"].ndim == 2 and dump["person_signature"].shape[1] > 0:
                sig = np.asarray(dump["person_signature"][j], dtype=np.float64)
                if float(np.linalg.norm(sig)) > 1e-6:
                    emb = sig
            if emb is None and dump["embedding"].ndim == 2 and dump["embedding"].shape[1] > 0:
                emb = np.asarray(dump["embedding"][j], dtype=np.float64)
            dets.append(
                Detection3D(
                    label=str(dump["label"][j]),
                    center_cam=np.asarray(dump["center_cam"][j], dtype=np.float64),
                    half_extents=half,
                    confidence=float(dump["conf"][j]),
                    track_hint=int(dump["track_id"][j]),
                    uncertainty_m=float(dump["sigma"][j]),
                    essence_vector=emb,
                    bbox_2d=tuple(float(x) for x in np.asarray(dump["bbox"][j]).reshape(-1)[:4]),
                )
            )
            i += 1
        if use_pose3:
            pose = (
                np.asarray(dump["cam_R3"][frame_j], dtype=np.float64).reshape(3, 3),
                np.asarray(dump["cam_T3"][frame_j], dtype=np.float64).reshape(3),
            )
        else:
            pose_R = cam_R.reshape(2, 2) if cam_R.size == 4 else np.eye(2)
            pose = (pose_R, np.array([float(cam_T[0]), float(cam_T[1]), cam_h]))
        surf = surfaces.get(round(float(t), 6))
        if surf is None and surfaces:
            nearest = min(surfaces, key=lambda st: abs(float(st) - float(t)))
            if abs(float(nearest) - float(t)) <= 1e-3:
                surf = surfaces[nearest]
        eyes.step(FramePacket(
            timestamp=t,
            detections=dets,
            camera_pose_world=pose,
            surface_points_cam=None if surf is None else surf["points"],
            surface_labels=None if surf is None else surf["labels"],
        ))
    graph = eyes.export_scene_graph(space_id=space_id)
    saved = dumped_structure(dump)
    if saved is not None and (saved.get("wall_xz") or saved.get("floor_xz")):
        structure = dict(graph.get("structure") or {})
        structure.update(saved)
        graph["structure"] = structure
    graph["within_session_moved"] = [
        {"label": obj.get("label"), "events": obj.get("moved_events") or []}
        for obj in graph.get("confirmed_objects") or []
        if obj.get("moved_events")
    ]
    return graph


def replay_visits(dumps: List[str], out_dir: Optional[str] = None) -> Dict[str, Any]:
    import sqlite3

    conn = sqlite3.connect(":memory:")
    sleep = DeepSleepConsolidator(conn)
    visits = []
    reports = []
    for i, path in enumerate(dumps):
        graph = replay_dump(path, space_id=1)
        visits.append({"dump": path, "graph": graph})
        ep = episode_from_scene_graph(graph, episode_id=Path(path).stem, timestamp=float(i + 1), space_id=1)
        rep = sleep.consolidate_episode(ep)
        reports.append(rep.to_dict())
    result = {"visits": visits, "sleep": reports}
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "replay.json").write_text(json.dumps(result, default=str), encoding="utf-8")
    return result
