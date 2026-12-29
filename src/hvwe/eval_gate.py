"""Gate checker for replay reports against eval/ground_truth.yaml."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

_GROUPS = {
    "table": {"table", "desk", "coffee table", "dining table", "side table"},
    "potted plant": {"plant", "potted plant", "houseplant", "flower"},
    "cup": {"cup", "mug"},
    "kettle": {"kettle"},
    "kettle base": {"kettle base"},
}


def _group(label: str) -> str:
    n = str(label or "").strip().lower()
    for key, aliases in _GROUPS.items():
        if n in aliases:
            return key
    return n


def load_truth(path: str) -> Dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml
        return yaml.safe_load(text)
    except Exception:
        return _tiny_yaml(text)


def _tiny_yaml(text: str) -> Dict[str, Any]:
    """Read the checked-in ground-truth subset without requiring PyYAML."""
    root: Dict[str, Any] = {"visits": {}}
    visit = None
    section = None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        s = line.strip()
        if indent == 0 and s.endswith(":") and s[:-1] != "visits":
            key = s[:-1]
            root[key] = [] if key == "extent_exempt" else None
            section = key
            visit = None
            continue
        if indent == 0 and ":" in s and not s.endswith(":"):
            k, v = s.split(":", 1)
            root[k.strip()] = _scalar(v.strip())
            continue
        if indent == 0 and s == "visits:":
            section = "visits"
            continue
        if section == "extent_exempt" and s.startswith("- "):
            root["extent_exempt"].append(s[2:].strip())
            continue
        if section == "visits" and indent == 2 and s.endswith(":"):
            visit = s[:-1]
            root["visits"][visit] = {}
            continue
        if visit and indent == 4 and s.endswith(":"):
            root["visits"][visit][s[:-1]] = []
            section = s[:-1]
            continue
        if visit and indent == 4 and ":" in s:
            k, v = s.split(":", 1)
            root["visits"][visit][k.strip()] = _scalar(v.strip())
            continue
        if visit and indent >= 6 and s.startswith("- ") and ":" not in s:
            root["visits"][visit].setdefault(section, []).append(s[2:].strip())
            continue
        if visit and indent == 6 and s.startswith("- "):
            item: Dict[str, Any] = {}
            rest = s[2:]
            if ":" in rest:
                k, v = rest.split(":", 1)
                item[k.strip()] = _scalar(v.strip())
            root["visits"][visit].setdefault(section, []).append(item)
            continue
        if visit and indent >= 8 and ":" in s:
            k, v = s.split(":", 1)
            root["visits"][visit][section][-1][k.strip()] = _scalar(v.strip())
    return root


def _scalar(v: str) -> Any:
    if v in ("true", "True"):
        return True
    if v in ("false", "False"):
        return False
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1].strip()
        return [] if not inner else [x.strip() for x in inner.split(",")]
    try:
        return float(v) if "." in v else int(v)
    except ValueError:
        return v


def _events(report: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    within: List[Dict[str, Any]] = []
    seen = []
    oversized = []
    for visit in report.get("visits") or []:
        graph = visit.get("graph") or visit
        for obj in graph.get("confirmed_objects") or []:
            seen.append(_group(obj.get("label")))
            for ev in obj.get("moved_events") or []:
                within.append({"label": _group(obj.get("label")), "shift_m": float(ev.get("shift_m", 0.0))})
            size = obj.get("size") or [0, 0, 0]
            obj["_size"] = size
    return within, seen, oversized


def evaluate_report(report: Dict[str, Any], truth: Dict[str, Any], visit_key: str) -> Dict[str, Any]:
    spec = truth["visits"][visit_key]
    within, seen, _ = _events(report)
    oversized = []
    limit = float(truth.get("extent_flag_m", 1.35))
    large_limit = float(truth.get("extent_large_m", 3.2))
    large = {str(x).lower() for x in truth.get("extent_large") or []}
    for visit in report.get("visits") or []:
        graph = visit.get("graph") or visit
        for obj in graph.get("confirmed_objects") or []:
            size = obj.get("size") or [0, 0, 0]
            label = str(obj.get("label", "")).lower()
            cap = large_limit if label in large or _group(label) in large else limit
            if max(float(x) for x in size) > cap:
                oversized.append(obj.get("label"))
    cross = []
    for rep in report.get("sleep") or []:
        for anom in rep.get("preserved_anomalies") or []:
            if anom.get("kind") == "MOVED_LANDMARK":
                cross.append(_group(anom.get("label")))
    expected_cross = [_group(x) for x in spec.get("cross_session_moved") or []]
    expected_within = spec.get("within_session_moved") or []
    optional = {_group(x) for x in spec.get("optional_unseen") or []}
    failures: List[str] = []

    if sorted(cross) != sorted(expected_cross):
        failures.append(f"cross-session MOVED {cross} != {expected_cross}")

    allowed_within = {_group(item["label"] if isinstance(item, dict) else item) for item in expected_within}
    unexpected = [ev["label"] for ev in within if ev["label"] not in allowed_within]
    if unexpected:
        failures.append(f"within-session false MOVED {unexpected}")

    for item in expected_within:
        want = _group(item["label"] if isinstance(item, dict) else item)
        hits = [ev for ev in within if ev["label"] == want]
        if len(hits) != 1:
            failures.append(f"expected one within-session MOVED for {want}, got {len(hits)}")
            continue
        if isinstance(item, dict):
            lo = float(item.get("shift_min_m", float(item.get("shift_m", 0.0)) - float(item.get("tol_m", 0.25))))
            hi = float(item.get("shift_max_m", float(item.get("shift_m", 0.0)) + float(item.get("tol_m", 0.25))))
            if not (lo <= hits[0]["shift_m"] <= hi):
                failures.append(f"{want} shift {hits[0]['shift_m']} outside {lo}-{hi}")

    moved_labels = set(cross) | {ev["label"] for ev in within}
    for label in spec.get("static") or []:
        g = _group(label)
        if g in optional and g not in seen:
            continue
        if g in moved_labels:
            failures.append(f"static object moved: {g}")

    if oversized:
        failures.append(f"oversized {oversized}")

    return {
        "visit": visit_key,
        "within_session_moved": [ev["label"] for ev in within],
        "cross_session_moved": cross,
        "oversized": oversized,
        "false_moved": len(unexpected),
        "passed": not failures,
        "failures": failures,
    }


def evaluate_file(report_path: str, truth_path: str, visit_key: str) -> Dict[str, Any]:
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    if truth_path.endswith(".json"):
        truth = json.loads(Path(truth_path).read_text(encoding="utf-8"))
    else:
        truth = load_truth(truth_path)
    return evaluate_report(report, truth, visit_key)
