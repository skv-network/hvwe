"""Live hvwe.mcp_server JSON-RPC protocol, existing tools, and room query tools."""
from __future__ import annotations

import io
import json

import numpy as np

from hvwe.deep_sleep import DeepSleepConfig, EpisodeData, EpisodeObject
from hvwe.mcp_server import HVWEMCPServer
from tests.test_multi_room_memory import _make_two_room_grid


def rpc(srv, method, params=None, req_id=1):
    req = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        req["params"] = params
    return srv.handle_request(req)


def call(srv, name, args, req_id=1):
    return rpc(srv, "tools/call", {"name": name, "arguments": args}, req_id=req_id)


def payload(resp):
    return json.loads(resp["result"]["content"][0]["text"])


def test_initialize_ping_and_tool_list():
    srv = HVWEMCPServer(memory_path=":memory:", lightweight=True)
    try:
        init = rpc(srv, "initialize", {"protocolVersion": "2024-11-05"})
        assert init["result"]["serverInfo"]["name"] == "hvwe-mcp"
        assert init["result"]["serverInfo"]["version"] == "0.3.0"
        assert rpc(srv, "ping")["result"] == {}
        names = [t["name"] for t in rpc(srv, "tools/list")["result"]["tools"]]
        assert names == [
            "hvwe_world_state",
            "hvwe_recognize_room",
            "hvwe_imagine_walk",
            "hvwe_imagine_carry",
            "hvwe_world_diff",
            "hvwe_checkout_at",
            "hvwe_get_rooms",
            "hvwe_query_room",
            "hvwe_rename_room",
            "hvwe_what_changed_in_room",
        ]
    finally:
        srv.close()


def test_notifications_and_invalid_requests():
    srv = HVWEMCPServer(memory_path=":memory:", lightweight=True)
    try:
        assert srv.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
        for bad in ([1, 2], "str", 5, None, []):
            resp = srv.handle_request(bad)
            assert resp["error"]["code"] == -32600
        missing = rpc(srv, "does/not/exist")
        assert missing["error"]["code"] == -32601
        unknown = call(srv, "nope", {})
        assert unknown["result"]["isError"] is True
        for tool, args in (
            ("hvwe_query_room", {}),
            ("hvwe_rename_room", {"room_id": "rm_1_00"}),
            ("hvwe_what_changed_in_room", {}),
            ("hvwe_recognize_room", {}),
            ("hvwe_imagine_walk", {"start_xyz": [0, 0, 0]}),
            ("hvwe_checkout_at", {}),
        ):
            resp = call(srv, tool, args)
            assert resp["result"]["isError"] is True
        assert rpc(srv, "ping", req_id="abc")["id"] == "abc"
    finally:
        srv.close()


def test_stdio_survives_garbage_and_echoes_id():
    srv = HVWEMCPServer(memory_path=":memory:", lightweight=True)
    try:
        lines = [
            "{not json",
            "",
            "[1,2,3]",
            '{"jsonrpc":"2.0","method":"notifications/initialized"}',
            '{"jsonrpc":"2.0","id":"abc","method":"ping"}',
        ]
        out = io.StringIO()
        srv.serve_stdio(stdin=io.StringIO("\n".join(lines) + "\n"), stdout=out)
        resp = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
        assert resp[0]["error"]["code"] == -32700
        assert resp[1]["error"]["code"] == -32600
        assert resp[2]["id"] == "abc" and resp[2]["result"] == {}
        assert len(resp) == 3
    finally:
        srv.close()


def test_world_state_tool_runs():
    srv = HVWEMCPServer(memory_path=":memory:", lightweight=True)
    try:
        resp = call(srv, "hvwe_world_state", {"include_objects": True})
        assert resp["result"]["isError"] is False
        state = payload(resp)
        assert "rooms" in state
        assert "tick" in state
    finally:
        srv.close()


def _seed_two_rooms(srv: HVWEMCPServer) -> None:
    srv.brain.deep_sleep.config = DeepSleepConfig(enable_alignment=False, moved_max_geom_dist_m=5.5)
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
    srv.brain.sleep_consolidate(episodes=[ep1])
    ep2 = EpisodeData(
        episode_id="ep2", space_id=1, timestamp=2.0,
        objects=[
            EpisodeObject(label="kettle", xyz=np.array([5.8, -0.5, 1.6])),
            EpisodeObject(label="cup", xyz=np.array([1.8, -0.5, 1.6])),
            EpisodeObject(label="microwave", xyz=np.array([2.4, -0.5, 1.6])),
            EpisodeObject(label="sofa", xyz=np.array([5.4, -0.5, 1.6])),
            EpisodeObject(label="tv", xyz=np.array([6.2, -0.5, 1.6])),
        ],
        wall_xz=w, floor_xz=f, camera_trajectory=tr,
    )
    srv.brain.sleep_consolidate(episodes=[ep2])


def test_room_query_tools_on_live_mcp_server():
    srv = HVWEMCPServer(memory_path=":memory:", lightweight=True)
    try:
        _seed_two_rooms(srv)
        rooms = payload(call(srv, "hvwe_get_rooms", {"space_id": 1}))
        assert rooms["n_rooms"] == 2
        names = {rm["name"] for rm in rooms["rooms"]}
        assert "kitchen" in names and "living_room" in names

        kitchen = payload(call(srv, "hvwe_query_room", {"name_or_id": "kitchen"}))
        assert kitchen["found"] is True
        assert {lm["label"] for lm in kitchen["landmarks"]} >= {"cup", "microwave"}

        kid = kitchen["room"]["room_id"]
        renamed = payload(call(srv, "hvwe_rename_room", {"room_id": kid, "name": "My Kitchen"}))
        assert renamed["renamed"] is True
        queried = payload(call(srv, "hvwe_query_room", {"name_or_id": "My Kitchen"}))
        assert queried["found"] is True
        assert queried["room"]["room_id"] == kid

        changed = payload(call(srv, "hvwe_what_changed_in_room", {"name_or_id": "living_room"}))
        assert changed["found"] is True
        assert changed["n_changes"] >= 1
        assert any(c.get("kind") == "MOVED_LANDMARK" and c.get("label") == "kettle" for c in changed["changes"])

        missing = payload(call(srv, "hvwe_query_room", {"name_or_id": "no-such-room"}))
        assert missing["found"] is False
    finally:
        srv.close()
