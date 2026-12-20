"""Strict HRD Iter8 B2 contract, rotation-only gaze, exposure-FK, zero-wrapper, and SuperSONIC tests."""

from __future__ import annotations

import copy
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from harness.broker import RobotBroker, build_codex_system_prompt
from harness.mcp_server import MCPServerHandler, UnixHTTPBrokerClient, tools_for_gaze
from s0_dev.b2_audit import (
    _canonical_sha,
    audit_exposure_fk,
    audit_hrd_iter8_b2,
    audit_tool_schemas,
    audit_transport_witness,
    decompose_supersonic_errors,
)
from s0_dev.live_capture import LiveCaptureSession
from web.drivers import DriverRunConfig, OpenAICompatDriver, audit_turns_zero_leakage
from web.recording import replay_episode_headless
from web.registry import ROOT
from web.session import WebSimSession

ROBOT = "unitree_g1_plus"
POLICY = Path(
    os.environ.get("T9")
    or str(ROOT / "outputs/deploy/unitree_g1_plus_s2_v1/policy_s2.yaml")
)
STRICT_ENV = os.environ.get("S0_GATE_A_STRICT", "0") == "1"


def _require_t9():
    if not POLICY.is_file() or not POLICY.with_suffix(".onnx").is_file():
        if STRICT_ENV:
            pytest.fail(f"T9 G1+ policy required in strict Gate A mode: {POLICY}")
        pytest.skip(f"T9 G1+ policy unavailable at {POLICY}")


def _require_module(name: str):
    if STRICT_ENV:
        return __import__(name)
    return pytest.importorskip(name)


def _strict_b2_session(**kwargs):
    _require_t9()
    defaults = dict(
        robot=ROBOT,
        hand_id="dex3_1",
        scene="empty_sandbox",
        seed=60001,
        policy_yaml=POLICY,
        paused=True,
        feedback_mode="b2",
        gaze_capability="stabilize",
        neck_mode="neutral_pd",
        pd_source="robot",
        effort_source="robot",
        strict_b2_contract=True,
    )
    defaults.update(kwargs)
    return WebSimSession(**defaults)


def test_tools_for_gaze_schema_and_prompt_alignment():
    strict_tools = tools_for_gaze(
        "stabilize",
        measurement_refs=False,
        grip_modes=("open", "closed", "power", "pinch", "lateral"),
        waypoint_release=False,
        yaw_limits_deg=(-110, 110),
        gaze_only_duration=True,
    )
    exec_tool = next(t for t in strict_tools if t["name"] == "robot_execute")
    cmd_props = exec_tool["inputSchema"]["properties"]["command"]["properties"]
    assert cmd_props["gaze"]["properties"]["yaw_deg"] == {"type": "number", "minimum": -110.0, "maximum": 110.0}
    assert cmd_props["hands"]["properties"]["right"]["properties"]["grip_at"]["enum"] == ["start", "end"]
    assert "measurement_id" not in json.dumps(strict_tools)
    assert "cmd-vs-measured" not in exec_tool["description"]
    assert cmd_props["duration_s"]["minimum"] == 0.1

    wp_tools = tools_for_gaze(
        "stabilize",
        measurement_refs=False,
        grip_modes=("open", "closed", "power", "pinch", "lateral"),
        waypoint_release=True,
        yaw_limits_deg=(-110, 110),
        gaze_only_duration=True,
    )
    wp_exec = next(t for t in wp_tools if t["name"] == "robot_execute")
    wp_enum = wp_exec["inputSchema"]["properties"]["command"]["properties"]["hands"]["properties"]["right"]["properties"]["grip_at"]["enum"]
    assert wp_enum == ["start", "end", *(f"waypoint_{i}" for i in range(1, 13))]

    prompt = build_codex_system_prompt(
        "Place item",
        20,
        robot=ROBOT,
        hand_id="dex3_1",
        dex3_pocket=True,
        gaze_capability="stabilize",
        measurement_refs=False,
        waypoint_release=False,
        yaw_limits_deg=(-110, 110),
        strict_b2_contract=True,
    )
    assert "[-110, 110]" in prompt
    assert "[0.1, 10.0]" in prompt
    assert "proprioceptive receipt" in prompt
    assert "waypoint_N" not in prompt


def test_p0_rotation_only_gaze_translation_invariance_and_truthful_runtime_meta(tmp_path):
    """P0 verification: strict B2 latches a rotation-only ray and never compensates torso translation."""
    _require_t9()
    with _strict_b2_session() as s:
        assert s.neck_rotation_only is True
        assert s.runtime_meta == {
            "obs_audit_mode": "B2",
            "governor_drift_feedback": False,
            "neck_world_stabilize": False,
            "privileged_receipt_fields_stripped": True,
        }
        point = np.array([1.0, -0.3, 0.9], dtype=float)
        t0 = s._call(lambda: s._gaze_target(point, first=True))
        # Translate estimated torso by +20 cm in X, -15 cm in Y, +10 cm in Z without rotating:
        # rotation-only stabilization MUST be strictly invariant to torso translation!
        def probe_translated():
            orig = s._estimated.copy()
            try:
                s._estimated[:, :3] += np.array([0.20, -0.15, 0.10])
                return s._gaze_target(point, first=False)
            finally:
                s._estimated[:] = orig

        t1 = s._call(probe_translated)
        np.testing.assert_allclose(t1, t0, atol=1e-12)

        # Replay persists neck_rotation_only
        obs = s.observe()
        res = s.execute(
            {"duration_s": 0.6, "gaze": {"target_O": [0.8, 0.2, 0.9], "stabilize": True}},
            obs["observation_id"],
        )
        assert res["status"] == "ok"
        rdir = s.save_episode(tmp_path / "rot_only")
    assert json.loads((rdir / "manifest.json").read_text())["neck_rotation_only"] is True
    assert replay_episode_headless(rdir, policy_yaml=POLICY)["max_qpos_diff"] == 0.0

    # Non-strict default WebSimSession with stabilize=True translates -> MUST truthfully report neck_world_stabilize=True!
    with WebSimSession(
        robot=ROBOT,
        hand_id="dex3_1",
        scene="empty_sandbox",
        seed=0,
        policy_yaml=POLICY,
        paused=True,
        feedback_mode="b2",
        gaze_capability="stabilize",
        neck_mode="neutral_pd",
        pd_source="robot",
        effort_source="robot",
        governor_drift_feedback=False,
        neck_rotation_only=False,
    ) as s_world:
        assert s_world.runtime_meta["neck_world_stabilize"] is True


def test_p1_fail_closed_strict_config_and_command_validation(monkeypatch):
    """P1 #1 and #2: reject permissive configs and all frozen-audit-incompatible commands before budget/depth."""
    _require_t9()
    # P1 #1: fail-closed strict configurations
    with pytest.raises(ValueError, match="governor_drift_feedback=False"):
        _strict_b2_session(governor_drift_feedback=True)
    with pytest.raises(ValueError, match="neck_rotation_only=True"):
        _strict_b2_session(neck_rotation_only=False)
    with pytest.raises(ValueError, match="waypoint_release=False"):
        _strict_b2_session(waypoint_release=True)
    with pytest.raises(ValueError, match="waypoint_release=False"):
        _strict_b2_session(waypoint_release=1)
    with pytest.raises(ValueError, match="gaze_capability='full'"):
        _strict_b2_session(gaze_capability="full")
    with pytest.raises(ValueError, match="dex3_1"):
        _strict_b2_session(hand_id="none")

    # Default gaze_capability under strict_b2_contract=True safely defaults to "stabilize" (never "full")
    with WebSimSession(
        robot=ROBOT,
        hand_id="dex3_1",
        scene="empty_sandbox",
        seed=0,
        policy_yaml=POLICY,
        paused=True,
        feedback_mode="b2",
        neck_mode="neutral_pd",
        pd_source="robot",
        effort_source="robot",
        strict_b2_contract=True,
    ) as s:
        assert s.gaze_capability == "stabilize"
        obs = s.observe()
        oid = obs["observation_id"]

        # P1 #2: commands that previously slipped past validation MUST be rejected
        bad_commands = [
            {"gaze": {"yaw_deg": 112}, "duration_s": 0.4},
            {"gaze": {"target_O": [9.0, 0.0, 1.0]}, "duration_s": 0.4},
            {"gaze": {"target_O": [0.02, 0.0, 0.02]}, "duration_s": 0.4},
            {"gaze": {"yaw_deg": 10}, "wait_s": 0.5},
            {"duration_s": 0.6, "hands": {}},
            {"duration_s": 0.6, "arm_mode": "hold", "pelvis_z": 0.72},
            {"duration_s": 0.6, "pause_after_observe": False, "gaze": {"yaw_deg": 10}},
            {"duration_s": 0.6, "observe_at": [], "gaze": {"yaw_deg": 10}},
            {"duration_s": True, "pelvis_z": 0.72},
            {"duration_s": 0.6, "hands": {"right": {"grip": "open", "grip_at": "waypoint_1", "waypoints": [{"pos": [0.3, -0.2, 0.9]}]}}},
            {"duration_s": 0.6, "hands": {"right": {"waypoints": [{"pos": {"norm_xy": [500, 500], "offset_O": [0, 0, 0]}}]}}},
        ]
        # Ensure measurement ref is rejected BEFORE any depth resolution is called!
        resolve_called = []
        orig_resolve = s._resolve
        def spy_resolve(*args, **kwargs):
            resolve_called.append(True)
            return orig_resolve(*args, **kwargs)
        monkeypatch.setattr(s, "_resolve", spy_resolve)

        for cmd in bad_commands:
            r = s.execute(cmd, oid)
            assert r["status"] == "rejected", (cmd, r)
            assert s.preview_command(cmd, oid)["status"] == "rejected", cmd
        assert not resolve_called, "Strict validation must reject before _resolve/depth unprojection"
        assert not s.frames

        # Post-budget exhaustion: invalid body/gaze commands MUST still return 'rejected', NOT 'stopped'
        monkeypatch.setattr(s, "_budget_exhausted", lambda: True)
        for bad_post in (
            {"gaze": {"yaw_deg": 112}, "duration_s": 0.4},
            {"duration_s": 2.0, "base_move": {"target_xy": [7.0, 0.0]}},
            {"duration_s": 1.0, "torso_rpy_deg": [0.0, 50.0, 0.0]},
            {"duration_s": 8.0, "wait_s": 4.0, "pelvis_z": 0.72},
        ):
            post_bad = s.execute(bad_post, oid)
            assert post_bad["status"] == "rejected", (bad_post, post_bad)
        post_ok = s.execute({"gaze": {"yaw_deg": 10}, "duration_s": 0.4}, oid)
        assert post_ok["status"] == "stopped" and post_ok["stop_reason"] == "step_budget_exhausted"


def test_p1_exposure_fk_tamper_detection_and_zero_wrapper_witness(tmp_path):
    """P1 #3 & #4 + P2: Full end-to-end strict B2 OpenAI-compat 5-tool + tamper checks + SuperSONIC."""
    _require_module("hrd.verify.obs_audit")
    _require_module("jsonschema")
    _require_t9()

    state = {"step": 0, "oid": None}

    def next_reply(messages):
        for m in reversed(messages):
            if m.get("role") == "tool":
                payload = json.loads(m["content"])
                if "observation_id" in payload:
                    state["oid"] = payload["observation_id"]
                    break
                if isinstance(payload.get("observation"), dict) and "observation_id" in payload["observation"]:
                    state["oid"] = payload["observation"]["observation_id"]
                    break
        step = state["step"]
        state["step"] += 1
        if step == 0:
            name, args = "robot_observe", {}
        elif step == 1:
            name, args = "robot_perceive_region", {
                "observation_id": state["oid"],
                "boxes": [{"label": "desk", "x1": 400, "y1": 500, "x2": 600, "y2": 700}],
            }
        elif step == 2:
            name, args = "robot_perceive", {
                "observation_id": state["oid"],
                "points": [
                    {"label": "pt_a", "x": 420, "y": 580},
                    {"label": "pt_b", "x": 580, "y": 640},
                ],
            }
        elif step == 3:
            name, args = "robot_execute", {
                "observation_id": state["oid"],
                "command": {
                    "duration_s": 0.8,
                    "hands": {
                        "right": {
                            "frame": "O",
                            "waypoints": [{"pos": [0.32, -0.22, 0.92], "orientation": "inward"}],
                        }
                    },
                    "gaze": {"yaw_deg": -10},
                },
            }
        else:
            name, args = "robot_finish", {"status": "failed", "summary": "Gate A strict probe."}
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call_{step}",
                                "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)},
                            }
                        ],
                    }
                }
            ]
        }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            resp = json.dumps(next_reply(body["messages"])).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        record_dir = tmp_path / "run_strict"
        with _strict_b2_session(seed=42) as s:
            expected_tools = tools_for_gaze(
                s.gaze_capability,
                measurement_refs=False,
                grip_modes=s.grip_modes,
                waypoint_release=False,
                yaw_limits_deg=(-110, 110),
                gaze_only_duration=True,
            )
            cfg = DriverRunConfig(
                task_prompt="Gate A strict probe.",
                record_dir=record_dir,
                model="mock-vlm",
                max_calls=10,
                wall_clock_budget_s=120.0,
                api_base_url=f"http://127.0.0.1:{port}",
            )
            res = OpenAICompatDriver().run(s, cfg)
            runtime_meta = s.runtime_meta
            replay_dir = s.save_episode(tmp_path / "replay_strict")
    finally:
        server.shutdown()
        server.server_close()

    assert res.status == "completed", res.error
    assert res.leakage_violations == 0
    turns = [json.loads(line) for line in res.turns_path.read_text().splitlines() if line.strip()]
    assert [t["op"] for t in turns] == ["observe", "perceive_region", "perceive", "execute", "finish"]

    # 1. Frozen HRD Iter8 joint audit MUST PASS with require_runtime_meta=True
    hrd_res = audit_hrd_iter8_b2(turns, runtime_meta)
    assert hrd_res["passed"] is True, hrd_res

    # 2. Schema & transport witness (positive verification + fail-closed negative tests!)
    schema_res = audit_tool_schemas(record_dir)
    assert schema_res["passed"] is True, schema_res
    witness = audit_transport_witness(record_dir, expected_tools=expected_tools, driver_kind="openai_compat")
    assert witness["passed"] is True and witness["unwrapped"] is True and witness["wrappers"] == 0, witness
    assert witness["matched_calls"] == 5 and witness["images_verified"] == 4

    # Negative transport witness tests (empty stream, missing images, reversed order, Codex wrapper, Agy without RPC / with builtin)
    empty_ev = tmp_path / "empty_events.jsonl"
    empty_ev.write_text("")
    w_empty = audit_transport_witness(record_dir, expected_tools=expected_tools, driver_kind="openai_compat", events_path=empty_ev)
    assert w_empty["passed"] is False and w_empty["unwrapped"] is False

    # Removing image_rel_path from turns MUST fail!
    no_img_dir = tmp_path / "no_img_run"
    no_img_dir.mkdir()
    (no_img_dir / "tools.json").write_bytes((record_dir / "tools.json").read_bytes())
    (no_img_dir / "openai_compat_events.jsonl").write_bytes((record_dir / "openai_compat_events.jsonl").read_bytes())
    stripped_turns = [{**t, "image_rel_path": None} for t in turns]
    (no_img_dir / "agent_turns.jsonl").write_text("".join(json.dumps(t) + "\n" for t in stripped_turns))
    w_no_img = audit_transport_witness(no_img_dir, expected_tools=expected_tools, driver_kind="openai_compat")
    assert w_no_img["passed"] is False and w_no_img["unwrapped"] is False

    # Reversing tool_result before tool_call MUST fail!
    rev_ev = tmp_path / "rev_events.jsonl"
    ev_rows = [json.loads(l) for l in (record_dir / "openai_compat_events.jsonl").read_text().splitlines() if l.strip()]
    first_call_i = next(i for i, r in enumerate(ev_rows) if r.get("kind") == "tool_call")
    first_res_i = next(i for i, r in enumerate(ev_rows) if r.get("kind") == "tool_result")
    ev_rows[first_call_i], ev_rows[first_res_i] = ev_rows[first_res_i], ev_rows[first_call_i]
    rev_ev.write_text("".join(json.dumps(r) + "\n" for r in ev_rows))
    w_rev = audit_transport_witness(record_dir, expected_tools=expected_tools, driver_kind="openai_compat", events_path=rev_ev)
    assert w_rev["passed"] is False and w_rev["unwrapped"] is False

    codex_ev = tmp_path / "codex_events.jsonl"
    codex_lines = [{"type": "thread.started"}, {"type": "turn.started"}]
    for t in turns:
        resp_clean = {k: v for k, v in t["response"].items() if k != "image_mime"}
        codex_lines.append({"type": "item.completed", "item": {"type": "tool_call", "tool": "exec"}})
        codex_lines.append({
            "type": "item.completed",
            "item": {
                "type": "mcp_tool_call",
                "server": "s0_robot",
                "tool": f"robot_{t['op']}",
                "arguments": t["request"],
                "result": {"content": [{"type": "text", "text": json.dumps(resp_clean)}]},
            },
        })
    codex_ev.write_text("\n".join(json.dumps(x) for x in codex_lines) + "\n")
    w_codex = audit_transport_witness(record_dir, expected_tools=expected_tools, driver_kind="codex", events_path=codex_ev)
    assert w_codex["passed"] is True and w_codex["wrappers"] == 5 and w_codex["unwrapped"] is False

    # AGY with unrelated MCP calls (no rpc.jsonl witness!) MUST fail even with matching count!
    agy_ev = tmp_path / "agy_events.jsonl"
    agy_lines_only = [
        {"event": "init"},
        *[{"event": "step_update", "step_update": {"step_type": "tool", "state": "DONE", "tool_name": "call_mcp_tool"}} for _ in turns],
    ]
    agy_ev.write_text("\n".join(json.dumps(x) for x in agy_lines_only) + "\n")
    w_agy_no_rpc = audit_transport_witness(record_dir, expected_tools=expected_tools, driver_kind="agy", events_path=agy_ev)
    assert w_agy_no_rpc["passed"] is False and w_agy_no_rpc["unwrapped"] is False

    # AGY with builtin read_file tool MUST fail!
    agy_ev_builtin = tmp_path / "agy_events_builtin.jsonl"
    agy_lines = [
        {"event": "init"},
        {"event": "step_update", "step_update": {"step_type": "tool", "state": "DONE", "tool_name": "read_file"}},
        *[{"event": "step_update", "step_update": {"step_type": "tool", "state": "DONE", "tool_name": "call_mcp_tool"}} for _ in turns],
    ]
    agy_ev_builtin.write_text("\n".join(json.dumps(x) for x in agy_lines) + "\n")
    w_agy = audit_transport_witness(record_dir, expected_tools=expected_tools, driver_kind="agy", events_path=agy_ev_builtin)
    assert w_agy["passed"] is False and "read_file" in w_agy["forbidden_tools"]

    # Truncated JPEG MUST fail!
    trunc_img_dir = tmp_path / "trunc_img_run"
    trunc_img_dir.mkdir()
    (trunc_img_dir / "tools.json").write_bytes((record_dir / "tools.json").read_bytes())
    (trunc_img_dir / "openai_compat_events.jsonl").write_bytes((record_dir / "openai_compat_events.jsonl").read_bytes())
    (trunc_img_dir / "agent_turns.jsonl").write_bytes((record_dir / "agent_turns.jsonl").read_bytes())
    (trunc_img_dir / "turn_images").mkdir()
    for jp in (record_dir / "turn_images").glob("*.jpg"):
        raw = jp.read_bytes()
        (trunc_img_dir / "turn_images" / jp.name).write_bytes(raw[: len(raw) // 2])
    w_trunc_jpg = audit_transport_witness(trunc_img_dir, expected_tools=expected_tools, driver_kind="openai_compat")
    assert w_trunc_jpg["passed"] is False and w_trunc_jpg["unwrapped"] is False

    # Dropping execute observation + JPEG from turn & event MUST fail BOTH transport and FK audits!
    drop_exec_dir = tmp_path / "drop_exec_obs"
    drop_exec_dir.mkdir()
    (drop_exec_dir / "tools.json").write_bytes((record_dir / "tools.json").read_bytes())
    (drop_exec_dir / "turn_images").mkdir()
    for jp in (record_dir / "turn_images").glob("*.jpg"):
        (drop_exec_dir / "turn_images" / jp.name).write_bytes(jp.read_bytes())
    dropped_turns = copy.deepcopy(turns)
    dropped_turns[3]["response"].pop("observation", None)
    dropped_turns[3]["image_rel_path"] = None
    (drop_exec_dir / "agent_turns.jsonl").write_text("".join(json.dumps(t) + "\n" for t in dropped_turns))
    ev_dropped = [json.loads(l) for l in (record_dir / "openai_compat_events.jsonl").read_text().splitlines() if l.strip()]
    for ev in ev_dropped:
        if ev.get("kind") == "tool_result" and (ev.get("payload") or {}).get("op") == "execute":
            ev["payload"]["response"].pop("observation", None)
    (drop_exec_dir / "openai_compat_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev_dropped))
    assert audit_transport_witness(drop_exec_dir, expected_tools=expected_tools, driver_kind="openai_compat")["passed"] is False
    assert audit_exposure_fk(dropped_turns, replay_dir)["passed"] is False

    # 3. Exposure-FK verification (positive + tick-25, swapped points, & 3D perceive tamper detection!)
    fk_res = audit_exposure_fk(turns, replay_dir)
    assert fk_res["passed"] is True and fk_res["fk_checked"] == 2 and fk_res["perceive_checked"] == 2, fk_res

    # Swapping returned points 0 and 1 in perceive MUST fail!
    swapped = copy.deepcopy(turns)
    swapped[2]["response"]["points"] = list(reversed(swapped[2]["response"]["points"]))
    assert audit_exposure_fk(swapped, replay_dir)["passed"] is False

    # valid: true with pos_O: null (NaN trap!) MUST fail and NOT increment perceive_checked!
    null_pos = copy.deepcopy(turns)
    null_pos[2]["response"]["points"][0]["pos_O"] = None
    null_res = audit_exposure_fk(null_pos, replay_dir)
    assert null_res["passed"] is False and null_res["perceive_checked"] == 1

    # Empty turns MUST fail
    assert audit_exposure_fk([], replay_dir)["passed"] is False

    # Tick-25 spoofed camera pos [99, 99, 99] MUST fail
    spoof_cam = copy.deepcopy(turns)
    spoof_cam[0]["response"]["cam_pose_O"]["pos"] = [99.0, 99.0, 99.0]
    assert audit_exposure_fk(spoof_cam, replay_dir)["passed"] is False

    # Tick-25 fabricated initial palm pos [99, 99, 99] MUST fail
    spoof_palm = copy.deepcopy(turns)
    spoof_palm[0]["response"]["hands"]["right"]["palm_pos_O"] = [99.0, 99.0, 99.0]
    assert audit_exposure_fk(spoof_palm, replay_dir)["passed"] is False

    # Tick-25 coordinated 30 deg neck + camera spoof MUST fail (checked against initial_qpos!)
    from scipy.spatial.transform import Rotation as _Rot
    spoof_coord = copy.deepcopy(turns)
    spoof_coord[0]["response"]["neck_state"]["yaw_deg"] += 30.0
    fwd = np.asarray(spoof_coord[0]["response"]["cam_pose_O"]["forward"], dtype=float)
    spoof_coord[0]["response"]["cam_pose_O"]["forward"] = _Rot.from_euler("z", 30.0, degrees=True).apply(fwd).tolist()
    assert audit_exposure_fk(spoof_coord, replay_dir)["passed"] is False

    # Lateral 3D perceive point displacement (preserving axial dot product!) MUST fail!
    spoof_lat = copy.deepcopy(turns)
    cfwd = np.asarray(spoof_lat[0]["response"]["cam_pose_O"]["forward"], dtype=float)
    perp = np.cross(cfwd, [0.0, 0.0, 1.0])
    perp /= np.linalg.norm(perp)
    p0 = np.asarray(spoof_lat[2]["response"]["points"][0]["pos_O"], dtype=float)
    spoof_lat[2]["response"]["points"][0]["pos_O"] = (p0 + 0.71 * perp).tolist()
    assert audit_exposure_fk(spoof_lat, replay_dir)["passed"] is False

    # Spoofed neck angle at post-execute exposure MUST fail
    spoof_neck = copy.deepcopy(turns)
    spoof_neck[3]["response"]["observation"]["neck_state"]["yaw_deg"] += 12.0
    assert audit_exposure_fk(spoof_neck, replay_dir)["passed"] is False

    # Reused observation_id MUST fail
    reused_oid = copy.deepcopy(turns)
    reused_oid[3]["response"]["observation"]["observation_id"] = reused_oid[0]["response"]["observation_id"]
    assert audit_exposure_fk(reused_oid, replay_dir)["passed"] is False

    # 4. SuperSONIC 3-layer audit + incomplete / missing planned_steps separation (P2)
    supersonic = decompose_supersonic_errors(replay_dir)
    assert supersonic["commands_analyzed"] == 1
    assert supersonic["incomplete_command_count"] == 0
    assert supersonic["skipped_command_count"] == 0
    assert supersonic["commands"][0]["hands"]["right"]["compile_dev_mm"] < 5.0

    # Truncated command with status="ok" and missing planned_steps MUST NOT count as completed!
    bad_replay = tmp_path / "bad_replay"
    bad_replay.mkdir()
    for name in ("manifest.json", "trajectory.npz"):
        (bad_replay / name).write_bytes((replay_dir / name).read_bytes())
    orig_cmd = json.loads((replay_dir / "commands.jsonl").read_text().splitlines()[0])
    trunc_cmd = {**orig_cmd, "status": "cancelled", "steps_executed": 10}
    missing_planned = {k: v for k, v in orig_cmd.items() if k != "planned_steps"}
    missing_planned["steps_executed"] = 10
    no_judge = {k: v for k, v in orig_cmd.items() if k != "judge_frame"}
    (bad_replay / "commands.jsonl").write_text(
        json.dumps(trunc_cmd) + "\n" + json.dumps(missing_planned) + "\n" + json.dumps(no_judge) + "\n"
    )
    sup_bad = decompose_supersonic_errors(bad_replay)
    assert sup_bad["commands_analyzed"] == 0
    assert sup_bad["incomplete_command_count"] == 2
    assert sup_bad["skipped_command_count"] == 1

    # 5. Exact cold replay
    assert replay_episode_headless(replay_dir, policy_yaml=POLICY)["max_qpos_diff"] <= 1e-12


def test_live_capture_strict_b2_and_false_pause_rejection(tmp_path):
    _require_module("hrd.verify.obs_audit")
    _require_t9()
    with LiveCaptureSession(
        robot=ROBOT,
        hand_id="dex3_1",
        scene="empty_sandbox",
        seed=7,
        policy_yaml=POLICY,
        paused=True,
        feedback_mode="b2",
        gaze_capability="stabilize",
        neck_mode="neutral_pd",
        pd_source="robot",
        effort_source="robot",
        strict_b2_contract=True,
    ) as s:
        broker = RobotBroker(s, tmp_path / "live_strict")
        obs = broker.handle_request("observe", {})
        assert obs["status"] == "ok"
        # pause_after_observe=False MUST be rejected!
        bad = s.execute({"duration_s": 0.4, "gaze": {"yaw_deg": 5}, "pause_after_observe": False}, obs["observation_id"])
        assert bad["status"] == "rejected"
        res = broker.handle_request(
            "execute",
            {"observation_id": obs["observation_id"], "command": {"gaze": {"yaw_deg": 10}, "duration_s": 0.4}},
        )
        assert res["status"] == "ok"
        fin = broker.handle_request("finish", {"status": "failed", "summary": "Live capture strict B2 test."})
        assert fin["finished"] is True
        runtime_meta = s.runtime_meta
        replay_dir = s.save_episode(tmp_path / "live_replay")
    turns = [json.loads(l) for l in (tmp_path / "live_strict" / "agent_turns.jsonl").read_text().splitlines()]
    assert audit_turns_zero_leakage(tmp_path / "live_strict" / "agent_turns.jsonl", tmp_path / "live_strict", feedback_mode="b2") == []
    hrd_res = audit_hrd_iter8_b2(turns, runtime_meta)
    assert hrd_res["passed"] is True, hrd_res
    assert audit_exposure_fk(turns, replay_dir)["passed"] is True
    assert replay_episode_headless(replay_dir, policy_yaml=POLICY)["max_qpos_diff"] == 0.0
