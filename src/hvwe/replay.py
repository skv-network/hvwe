"""CPU replay of world-state logic from an observation dump."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .deep_sleep import DeepSleepConsolidator, episode_from_scene_graph
from .obs_dump import dumped_structure, dump_has_voxels, frames_from_dump, read_observation_dump, surfaces_by_time, voxels_for_row
from .unified_eyes import Detection3D, FramePacket, UnifiedEyes, UnifiedEyesConfig
from .voxel_world import (
    CFG,
    VoxelObject,
    assign_support_graph,
    merge_fragmented_objects,
    single_judge_within_session,
    suppress_supported_moves,
)


def _apply_voxel_world(graph: Dict[str, Any], dump: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Accumulate voxel footprints, merge fragments, assign supports, rejudge moves."""
    n = int(len(dump["t"]))
    tracks: Dict[int, VoxelObject] = {}
    samples: Dict[int, List[Dict[str, Any]]] = {}
    early_vox: Dict[int, set] = {}
    late_vox: Dict[int, set] = {}
    dino_early: Dict[int, Optional[np.ndarray]] = {}
    dino_late: Dict[int, Optional[np.ndarray]] = {}
    labels: Dict[int, str] = {}
    order = np.argsort(dump["t"], kind="stable")
    t0 = float(dump["t"][order[0]]) if n else 0.0
    t1 = float(dump["t"][order[-1]]) if n else 0.0
    mid = 0.5 * (t0 + t1)
    for rank, j in enumerate(order):
        label = str(dump["label"][j])
        if not label:
            continue
        tid = int(dump["track_id"][j])
        if tid < 0:
            continue
        vox = voxels_for_row(dump, int(j))
        emb = None
        if dump["embedding"].ndim == 2 and dump["embedding"].shape[1] > 0:
            emb = np.asarray(dump["embedding"][j], dtype=np.float64)
        if tid not in tracks:
            tracks[tid] = VoxelObject(tid, label, None, set(), {}, obs_frames=0)
            samples[tid] = []
            early_vox[tid] = set()
            late_vox[tid] = set()
            labels[tid] = label
        tracks[tid].add_voxels(vox, dino_vec=emb, frame_id=int(rank))
        xyz = np.asarray(dump["xyz"][j], dtype=np.float64).reshape(3)
        samples[tid].append({"t": float(dump["t"][j]), "xyz": xyz})
        keys = {(int(a), int(b), int(c)) for a, b, c in np.asarray(vox).reshape(-1, 3)}
        if float(dump["t"][j]) <= mid:
            early_vox[tid] |= keys
            if emb is not None:
                dino_early[tid] = emb
        else:
            late_vox[tid] |= keys
            if emb is not None:
                dino_late[tid] = emb

    merged = merge_fragmented_objects(list(tracks.values()), dino_min_cos=CFG.dino_min_cos, gap_cells=CFG.gap_cells)
    assign_support_graph(merged, voxel_size=CFG.voxel_size_m, y_tol_m=CFG.y_tol_m)
    frames = frames_from_dump(dump)

    judge_tracks = {}
    for tid, obj in tracks.items():
        judge_tracks[tid] = {
            "obj_id": tid,
            "label": labels.get(tid, obj.cls_name),
            "samples": samples.get(tid) or [],
            "voxels": obj.voxels,
            "voxels_early": early_vox.get(tid) or obj.voxels,
            "voxels_late": late_vox.get(tid) or obj.voxels,
            "dino_early": dino_early.get(tid, obj.dinov2),
            "dino_late": dino_late.get(tid, obj.dinov2),
        }
    events = single_judge_within_session(judge_tracks, frames, voxel_size=CFG.voxel_size_m)
    moved_ids = suppress_supported_moves(merged, [e["obj_id"] for e in events])
    events = [e for e in events if int(e["obj_id"]) in moved_ids]

    by_hint: Dict[int, VoxelObject] = {}
    for obj in merged:
        by_hint[int(obj.obj_id)] = obj
        for src in tracks.values():
            if src.obj_id == obj.obj_id or (src.voxels and src.voxels <= obj.voxels):
                by_hint[int(src.obj_id)] = obj

    confirmed = []
    for obj in graph.get("confirmed_objects") or []:
        hints = [int(h) for h in (obj.get("tracker_hints") or [])]
        vo = None
        for h in hints:
            if h in by_hint:
                vo = by_hint[h]
                break
        if vo is None:
            confirmed.append(obj)
            continue
        summary = vo.summary(CFG.voxel_size_m)
        obj = dict(obj)
        obj["support_id"] = int(vo.support_id)
        obj["voxel_ijk"] = summary["voxel_ijk"]
        obj["n_voxels"] = summary["n_voxels"]
        obj["aabb_min"] = summary["aabb_min"]
        obj["aabb_max"] = summary["aabb_max"]
        obj_events = [e for e in events if int(e["obj_id"]) in set(hints) | {int(vo.obj_id)}]
        obj["moved_events"] = [
            {k: v for k, v in ev.items() if k != "obj_id"}
            for ev in obj_events
        ]
        confirmed.append(obj)

    graph = dict(graph)
    graph["confirmed_objects"] = confirmed
    graph["objects"] = [o for o in (graph.get("objects") or []) if o.get("structural")] + confirmed
    graph["voxel_objects"] = [o.summary(CFG.voxel_size_m) for o in merged]
    graph["visit_frames"] = [
        {
            "t": fr["t"],
            "depth_th": np.asarray(fr["depth_th"]),
            "T_cam_w": np.asarray(fr["T_cam_w"]),
            "K_th": np.asarray(fr["K_th"]),
        }
        for fr in frames
    ]
    graph["within_session_moved"] = [
        {"label": obj.get("label"), "events": obj.get("moved_events") or []}
        for obj in confirmed
        if obj.get("moved_events")
    ]
    return graph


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
    if dump_has_voxels(dump):
        graph = _apply_voxel_world(graph, dump)
    graph["visit_frames_available"] = bool(frames_from_dump(dump))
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
        if graph.get("visit_frames"):
            ep.visit_frames = list(graph["visit_frames"])
        # Keep visit_frames out of the JSON dump of the graph (ndarrays).
        graph_json = dict(graph)
        graph_json.pop("visit_frames", None)
        visits[-1]["graph"] = graph_json
        rep = sleep.consolidate_episode(ep)
        reports.append(rep.to_dict())
    result = {"visits": visits, "sleep": reports}
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "replay.json").write_text(json.dumps(result, default=str), encoding="utf-8")
    return result
