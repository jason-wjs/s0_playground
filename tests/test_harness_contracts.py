"""Offline unit tests (Python 3.12+) and native LocoManiLab contract tests (Python 3.11)."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import math
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from harness.broker import PROVENANCE_PUBLIC_MCP, RobotBroker, build_codex_system_prompt
from harness.cli import evaluate_b1_empty_gates
from harness.env_adapter import (
    DEFAULT_POLICY_YAML,
    DEX3_PRESETS,
    add_axis_ticks,
    camera_intrinsics,
    get_dex3_preset,
    load_benchmark_task_spec,
    perceive_points_in_O,
    perceive_regions_in_O,
    render_marked_rgb,
    unproject_pixel_to_O,
    unproject_pixel_to_world,
)
from harness.mcp_server import (
    MCPServerHandler,
    UnixHTTPBrokerClient,
    _read_jsonrpc_message,
    _write_jsonrpc_message,
)
from harness.verifier import (
    FORBIDDEN_PATH_RE,
    FORBIDDEN_PRIVATE_TOKENS,
    MANDATORY_EXEC_NPZ_KEYS,
    SecurityLeakError,
    audit_rua_export,
    export_rua_sft,
    verify_episode,
)
from s0_data.agent_synth.online import ObsFrameO, quat_from_euler_xyz, quat_from_yaw, quat_to_mat_wxyz

REPO_ROOT = Path(__file__).resolve().parents[1]

_HAS_LOCOMANILAB = (
    importlib.util.find_spec("mujoco") is not None
    and importlib.util.find_spec("robosuite") is not None
    and importlib.util.find_spec("robocasa") is not None
    and importlib.util.find_spec("onnxruntime") is not None
    and DEFAULT_POLICY_YAML.is_file()
)


# ---------------------------------------------------------------------------
# Helpers for Offline Tests
# ---------------------------------------------------------------------------


class _FakeSession:
    """Pure-Python mock HarnessSession for offline broker & MCP tests."""

    def __init__(self, leak_string: str = "") -> None:
        self._obs_idx = 0
        self._leak_string = leak_string
        self._rgb = np.full((60, 80, 3), 120, dtype=np.uint8)
        self._rgb[20:40, 30:50] = [200, 80, 40]

    def observe(self) -> dict[str, Any]:
        self._obs_idx += 1
        oid = f"obs_{self._obs_idx:04d}"
        out = {
            "observation_id": oid,
            "task_prompt": "pick up the cup",
            "sim_time_s": round(self._obs_idx * 0.5, 3),
            "pelvis_z_m": 0.76,
            "upright": True,
            "fell": False,
            "hands": {
                "left": {"palm_pos_O": [0.2, 0.2, 0.85], "grip": "open"},
                "right": {"palm_pos_O": [0.2, -0.2, 0.85], "grip": "open"},
            },
            "rgb": self._rgb.copy(),
        }
        if self._leak_string:
            out["note"] = f"debug {self._leak_string}"
        return out

    def perceive(self, points: list[Any], observation_id: str) -> dict[str, Any]:
        return {
            "status": "ok",
            "observation_id": observation_id,
            "points": [
                {"index": i + 1, "label": p.get("label", f"p{i+1}"), "valid": True, "pos_O": [0.4, 0.0, 0.8]}
                for i, p in enumerate(points)
            ],
            "rgb": self._rgb.copy(),
        }

    def perceive_region(self, boxes: list[Any], observation_id: str) -> dict[str, Any]:
        return {
            "status": "ok",
            "observation_id": observation_id,
            "regions": [
                {
                    "index": i + 1,
                    "label": b.get("label", f"r{i+1}"),
                    "valid": True,
                    "center_O": [0.45, -0.1, 0.82],
                    "size_m": [0.1, 0.1, 0.12],
                }
                for i, b in enumerate(boxes)
            ],
            "rgb": self._rgb.copy(),
        }

    def execute(self, command_dict: dict[str, Any], observation_id: str) -> dict[str, Any]:
        obs = self.observe()
        return {
            "status": "ok",
            "stop_reason": "completed",
            "steps_executed": 50,
            "duration_s": 1.0,
            "fell": False,
            "cmd_vs_measured": {"pelvis_pos_err_m": 0.01},
            "observation": obs,
        }


def _write_synthetic_episode(
    ep_dir: Path,
    *,
    task_id: str = "IThorKitchenLiftEggplant_scene13",
    env_name: str = "IThorKitchenLiftEggplant",
    success: bool = True,
    genuine: bool = True,
    upright: bool = True,
    fell: bool = False,
    torque_sat: float = 0.01,
    hand_torque_sat: float = 0.02,
    self_coll: bool = False,
    hand_contact: bool = True,
    contact_slice: tuple[int, int] = (40, 70),
    target_disp_m: np.ndarray | None = None,
    max_obj_speed: float = 0.4,
    reported_status: str | None = "success",
    provenance: dict[str, str] | None = None,
    poison_turn_text: str | None = None,
    calls_used: int = 5,
    idle_ticks: int = 0,
    idle_drift_m: float = 0.002,
    idle_grip_drop: bool = False,
    vis_measured: np.ndarray | None = None,
    vis_in_fov: np.ndarray | None = None,
    vis_los_clear: np.ndarray | None = None,
    scene_targets_override: dict[str, Any] | None = None,
    write_scene_targets: bool = True,
    drop_npz_keys: tuple[str, ...] = (),
    create_media: bool = True,
    upright_cos_val: float | None = None,
) -> Path:
    ep_dir.mkdir(parents=True, exist_ok=True)
    prov = dict(PROVENANCE_PUBLIC_MCP if provenance is None else provenance)
    n = 100
    t = np.arange(n, dtype=np.float64) * 0.02
    # Smoothly moving pelvis & wrists (so active_dead_time_ratio is low)
    l2_meas = np.zeros((n, 6, 7), dtype=np.float32)
    l2_meas[:, 0, 0] = np.linspace(0.0, 0.25, n)
    l2_meas[:, 0, 2] = 0.35 if fell else 0.76
    l2_meas[:, 2, 0] = np.linspace(0.1, 0.45, n)
    l2_meas[:, 3, 0] = np.linspace(0.1, 0.45, n)
    l2_meas[:, :, 3] = 1.0

    # Smooth low-frequency sine action (well below 8 Hz)
    raw_act = np.sin(2.0 * np.pi * 0.5 * t)[:, None] * np.ones((1, 29), dtype=np.float32) * 0.3

    pel_z = np.full(n, 0.76, dtype=np.float32)
    if fell:
        pel_z[-10:] = 0.35
    up_val = upright_cos_val if upright_cos_val is not None else (0.99 if upright else 0.5)
    up_cos = np.full(n, up_val, dtype=np.float32)
    tsat = np.full(n, torque_sat, dtype=np.float32)
    htsat = np.full(n, hand_torque_sat, dtype=np.float32)
    scoll = np.full(n, self_coll, dtype=np.bool_)
    c_l = np.zeros(n, dtype=np.bool_)
    c_r = np.zeros(n, dtype=np.bool_)
    if hand_contact:
        c0, c1 = contact_slice
        c_r[c0:c1] = True
    h_contact = c_l | c_r

    if target_disp_m is None:
        disp = np.zeros(n, dtype=np.float32)
        if hand_contact:
            c0, c1 = contact_slice
            disp[c0:c1] = np.linspace(0.0, 0.12, max(c1 - c0, 1), dtype=np.float32)
            disp[c1:] = 0.12
    else:
        disp = np.asarray(target_disp_m, dtype=np.float32)

    obj_spd = np.full(n, max_obj_speed, dtype=np.float32)
    is_idle = np.zeros(n, dtype=np.bool_)
    if vis_measured is None:
        v_meas = np.zeros(n, dtype=np.bool_)
        v_meas[::5] = True
    else:
        v_meas = np.asarray(vis_measured, dtype=np.bool_)
    if vis_in_fov is None:
        v_fov = v_meas.copy()
    else:
        v_fov = np.asarray(vis_in_fov, dtype=np.bool_)
    if vis_los_clear is None:
        v_los = v_meas.copy()
    else:
        v_los = np.asarray(vis_los_clear, dtype=np.bool_)

    q_meas = np.zeros((n, 29), dtype=np.float32)
    qd_meas = np.zeros((n, 29), dtype=np.float32)
    npz_payload: dict[str, np.ndarray] = {
        "time_s": t,
        "sim_time_s": t,
        "wall_time_s": t,
        "qpos": q_meas,
        "qvel": qd_meas,
        "q_meas_29": q_meas,
        "qd_meas_29": qd_meas,
        "q_des_29": np.zeros((n, 29), dtype=np.float32),
        "raw_action_29": raw_act.astype(np.float32),
        "hand_cmd_14": np.zeros((n, 14), dtype=np.float32),
        "hand_meas_14": np.zeros((n, 14), dtype=np.float32),
        "l1_nominal_kp": l2_meas,
        "l2_dispatched_kp": l2_meas,
        "l2_measured_kp": l2_meas,
        "l1_sparse5_pos_W": l2_meas[:, :, :3].copy(),
        "l2_ref_kp_W": l2_meas,
        "meas_sparse5_pos_W": l2_meas[:, :, :3].copy(),
        "torque_sat_frac": tsat,
        "max_torque_ratio": np.full(n, 0.4, dtype=np.float32),
        "hand_torque_sat_frac": htsat,
        "max_hand_torque_ratio": np.full(n, 0.3, dtype=np.float32),
        "self_collision": scoll,
        "pelvis_z": pel_z,
        "upright_cos": up_cos,
        "hand_obj_contact_left": c_l,
        "hand_obj_contact_right": c_r,
        "hand_object_contact": h_contact,
        "object_max_speed_mps": obj_spd,
        "target_speed_mps": obj_spd,
        "target_disp_m": disp,
        "is_idle": is_idle,
        "vis_measured": v_meas,
        "vis_in_fov": v_fov,
        "vis_los_clear": v_los,
        "idle_ticks": np.array(idle_ticks, dtype=np.int64),
        "idle_max_pelvis_drift_m": np.array(idle_drift_m, dtype=np.float32),
        "idle_max_palm_drift_m": np.array(idle_drift_m, dtype=np.float32),
        "idle_grip_drop": np.array(idle_grip_drop, dtype=np.bool_),
    }
    for k in drop_npz_keys:
        npz_payload.pop(k, None)
    np.savez_compressed(ep_dir / "exec_50hz.npz", **npz_payload)

    if write_scene_targets:
        st = {
            "task_id": task_id,
            "env": env_name,
            "step": 0,
            "is_navigation_only": False,
            "target_joint": None,
            "target_disp_is_angular": False,
            "target_body_names": ["eggplant_main"],
            "target_geom_names": ["eggplant_g0"],
            "dest_body_names": [],
            "dest_geom_names": [],
        }
        if scene_targets_override:
            st.update(scene_targets_override)
        (ep_dir / "scene_targets.json").write_text(json.dumps(st, indent=2), encoding="utf-8")

    bench = {
        "task_id": task_id,
        "env": env_name,
        "steps": n,
        "max_steps": 500,
        "genuine_min_steps": 50,
        "success": success,
        "achieved_success": success,
        "genuine": genuine,
        "first_success_step": 65 if success else None,
        "upright": upright and (not fell),
        "final_pelvis_z": float(pel_z[-1]),
        "final_upright_cos": float(up_cos[-1]),
    }
    (ep_dir / "benchmark_result.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")

    finish_rep = (
        None
        if reported_status is None
        else {"status": reported_status, "summary": "Completed task cleanly."}
    )
    ep_meta = {
        "task_id": task_id,
        "seed": 0,
        "episode": 0,
        "paused": True,
        "model": "gpt-5.4",
        "calls_used": calls_used,
        "finish_report": finish_rep,
        "idle_stats": {
            "idle_ticks": idle_ticks,
            "idle_max_pelvis_drift_m": idle_drift_m,
            "idle_max_palm_drift_m": idle_drift_m,
            "idle_grip_drop": idle_grip_drop,
        },
        **prov,
    }
    (ep_dir / "episode.json").write_text(json.dumps(ep_meta, indent=2), encoding="utf-8")

    if create_media:
        tdir = ep_dir / "turn_images"
        tdir.mkdir(parents=True, exist_ok=True)
        dummy_img = Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8), mode="RGB")
        dummy_img.save(tdir / "turn_001.jpg", format="JPEG")
        dummy_img.save(tdir / "turn_002.jpg", format="JPEG")

    turns = [
        {
            "turn_index": 1,
            "op": "observe",
            "request": {},
            "response": {"status": "ok", "observation_id": "obs_0001"},
            "image_rel_path": "turn_images/turn_001.jpg",
            **prov,
        },
        {
            "turn_index": 2,
            "op": "execute",
            "request": {"observation_id": "obs_0001", "command": {"wait_s": 0.5}},
            "response": {
                "status": "ok",
                "note": poison_turn_text if poison_turn_text else "clean receipt",
            },
            "image_rel_path": "turn_images/turn_002.jpg",
            **prov,
        },
        {
            "turn_index": 3,
            "op": "finish",
            "request": {"status": reported_status or "failed", "summary": "done"},
            "response": {"status": "ok", "finished": True},
            "image_rel_path": None,
            **prov,
        },
    ]
    with (ep_dir / "agent_turns.jsonl").open("w", encoding="utf-8") as f:
        for row in turns:
            f.write(json.dumps(row) + "\n")
    return ep_dir


# ===========================================================================
# PART A: OFFLINE UNIT TESTS (Python 3.12+ & Python 3.11)
# ===========================================================================


def test_offline_zero_heavy_imports() -> None:
    """Importing harness modules must NOT pull in mujoco, robosuite, robocasa, locomanilab, or onnxruntime."""
    code = (
        "import sys\n"
        "import harness\n"
        "import harness.env_adapter\n"
        "import harness.session\n"
        "import harness.broker\n"
        "import harness.mcp_server\n"
        "import harness.verifier\n"
        "import harness.cli\n"
        "for mod in ('mujoco', 'robosuite', 'robocasa', 'locomanilab', 'onnxruntime'):\n"
        "    assert mod not in sys.modules, f'Unexpected heavy import: {mod}'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"stderr:\n{res.stderr}"


def test_offline_unprojection_exactness_and_perception() -> None:
    """Depth unprojection to world and ObsFrameO matches forward projection to < 0.1 mm."""
    w, h, fovy = 480, 360, 60.0
    fx, fy, cx, cy = camera_intrinsics(w, h, fovy)

    # Arbitrary rotated camera pitched ~44 deg down in world
    cam_pos_w = np.array([1.25, -0.80, 1.32], dtype=np.float64)
    q_cam = quat_from_euler_xyz(np.radians([12.0, -44.0, 37.0]))
    cam_rot_w = quat_to_mat_wxyz(q_cam)

    obs_frame = ObsFrameO(origin_w=np.array([1.20, -0.82, 0.0]), yaw_w=math.radians(37.0))

    # Forward-project known 3D world points into pixels + metric depth, then unproject back
    rng = np.random.default_rng(123)
    for _ in range(25):
        u = float(rng.uniform(10.0, w - 10.0))
        v = float(rng.uniform(10.0, h - 10.0))
        z = float(rng.uniform(0.35, 3.5))
        p_cam_gt = np.array([(u - cx) * z / fx, -(v - cy) * z / fy, -z], dtype=np.float64)
        p_w_gt = cam_pos_w + cam_rot_w @ p_cam_gt
        p_O_gt = obs_frame.world_to_O_point(p_w_gt)

        p_w_rec = unproject_pixel_to_world(
            u, v, z, width=w, height=h, fovy_deg=fovy, cam_pos_w=cam_pos_w, cam_rot_w=cam_rot_w
        )
        p_O_rec = unproject_pixel_to_O(
            u,
            v,
            z,
            width=w,
            height=h,
            fovy_deg=fovy,
            cam_pos_w=cam_pos_w,
            cam_rot_w=cam_rot_w,
            obs_frame=obs_frame,
        )
        assert float(np.linalg.norm(p_w_rec - p_w_gt)) < 1e-4  # < 0.1 mm
        assert float(np.linalg.norm(p_O_rec - p_O_gt)) < 1e-4  # < 0.1 mm

    # Test perceive_points_in_O and perceive_regions_in_O on synthetic flat depth plane (z=1.2 m)
    depth = np.full((h, w), 1.2, dtype=np.float32)
    depth[0:20, 0:20] = np.nan  # invalid corner
    pts = perceive_points_in_O(
        depth,
        [{"label": "center", "x": 500, "y": 500}, {"label": "bad", "x": 5, "y": 5}],
        fovy_deg=fovy,
        cam_pos_w=cam_pos_w,
        cam_rot_w=cam_rot_w,
        obs_frame=obs_frame,
    )
    assert pts[0]["valid"] is True
    assert abs(pts[0]["depth_m"] - 1.2) < 1e-4
    assert pts[1]["valid"] is False

    regs = perceive_regions_in_O(
        depth,
        [{"label": "box1", "x1": 400, "y1": 400, "x2": 600, "y2": 600}],
        fovy_deg=fovy,
        cam_pos_w=cam_pos_w,
        cam_rot_w=cam_rot_w,
        obs_frame=obs_frame,
    )
    assert regs[0]["valid"] is True
    assert regs[0]["n_valid_pixels"] > 100
    assert all(s >= 0.0 for s in regs[0]["size_m"])


def test_offline_axis_ticks_and_marker_rendering() -> None:
    """add_axis_ticks and render_marked_rgb preserve shape/dtype without mutating input array."""
    raw = np.zeros((180, 240, 3), dtype=np.uint8)
    raw_copy = raw.copy()

    ticked = add_axis_ticks(raw)
    assert ticked.shape == raw.shape and ticked.dtype == np.uint8
    assert np.array_equal(raw, raw_copy)
    assert int(ticked.sum()) > 0  # ticks actually drawn

    marked = render_marked_rgb(
        raw,
        [{"label": "cup", "x": 500, "y": 500}, [250, 750]],
        boxes_0_1000=[{"label": "desk", "x1": 100, "y1": 200, "x2": 400, "y2": 500}],
    )
    assert marked.shape == raw.shape and marked.dtype == np.uint8
    assert np.array_equal(raw, raw_copy)
    assert not np.array_equal(marked, ticked)


def test_offline_dex3_presets_and_task_spec_loader() -> None:
    for mode in ("open", "closed", "power", "pinch", "lateral"):
        ql = get_dex3_preset(mode, "left")
        qr = get_dex3_preset(mode, "right")
        assert ql.shape == (7,) and qr.shape == (7,)
        assert np.allclose(ql, -qr)  # exact sign mirror between left & right Dex3 hands
    assert DEX3_PRESETS["closed"] == DEX3_PRESETS["power"]

    empty_spec = load_benchmark_task_spec("EmptyEnv")
    assert empty_spec["env"] == "EmptyEnv" and empty_spec["is_empty"] is True


def test_offline_robot_broker_whitelist_budget_staleness_and_sanitization(tmp_path: Path) -> None:
    """RobotBroker enforces op whitelist, staleness, call budget (finish always allowed), and redaction."""
    rec_dir = tmp_path / "private_ep_secret_dir"
    canary = "CANARY_TOKEN_987654321"
    fake = _FakeSession(leak_string=f"{rec_dir}/scene_targets.json {canary}")
    broker = RobotBroker(
        fake,
        rec_dir,
        max_calls=3,
        wall_clock_budget_s=60.0,
        extra_forbidden_tokens=(canary,),
    )

    # 1. Forbidden op rejected
    r_bad = broker.handle_request("read_scene_targets", {})
    assert r_bad["status"] == "error" and r_bad["reason"] == "FORBIDDEN_OP"

    # 2. Stale / missing observation_id rejected (call 1 of 3)
    r_stale = broker.handle_request("execute", {"observation_id": "obs_9999", "command": {"wait_s": 0.5}})
    assert r_stale["status"] == "rejected" and r_stale["reason"] == "STALE_OBSERVATION_ID"

    # 3. Valid observe (call 2 of 3) — verify zero leakage of canary or record_dir!
    r_obs = broker.handle_request("observe", {})
    assert r_obs["status"] == "ok"
    assert r_obs["observation_id"] == "obs_0001"
    assert "image_jpeg_b64" in r_obs
    obs_json = json.dumps(r_obs)
    assert canary not in obs_json
    assert str(rec_dir) not in obs_json
    assert "scene_targets" not in obs_json

    # 4. Valid perceive (call 3 of 3)
    r_perc = broker.handle_request(
        "perceive", {"observation_id": "obs_0001", "points": [{"label": "cup", "x": 500, "y": 500}]}
    )
    assert r_perc["status"] == "ok"

    # 5. Call 4 exceeds budget -> BUDGET_EXCEEDED
    r_over = broker.handle_request("observe", {})
    assert r_over["status"] == "rejected" and r_over["reason"] == "BUDGET_EXCEEDED"

    # 6. finish is ALWAYS allowed even after budget exhausted!
    r_fin = broker.handle_request("finish", {"status": "failed", "summary": f"saw {canary}"})
    assert r_fin["status"] == "ok" and r_fin["finished"] is True
    assert canary not in json.dumps(r_fin)
    assert canary not in (rec_dir / "agent_turns.jsonl").read_text(encoding="utf-8")


def test_offline_mcp_jsonrpc_protocol_over_unix_socket(tmp_path: Path) -> None:
    """MCP JSON-RPC 2.0 initialize, tools/list, and tools/call work cleanly over 0o600 UNIX socket."""
    rec_dir = tmp_path / "mcp_ep"
    broker = RobotBroker(_FakeSession(), rec_dir, max_calls=10)
    sock_path = broker.start()
    try:
        mode = stat.S_IMODE(os.stat(sock_path).st_mode)
        assert mode == 0o600

        client = UnixHTTPBrokerClient(sock_path)
        handler = MCPServerHandler(client)

        # initialize
        r_init = handler.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert r_init is not None and "result" in r_init
        assert r_init["result"]["serverInfo"]["name"] == "s0_robot"

        # notifications/initialized -> None
        assert (
            handler.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
        )

        # tools/list
        r_list = handler.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert r_list is not None
        names = [t["name"] for t in r_list["result"]["tools"]]
        assert names == [
            "robot_observe",
            "robot_perceive",
            "robot_perceive_region",
            "robot_execute",
            "robot_finish",
        ]

        # tools/call robot_observe -> returns text + inline base64 JPEG image
        r_obs = handler.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "robot_observe", "arguments": {}},
            }
        )
        assert r_obs is not None and r_obs["result"]["isError"] is False
        content = r_obs["result"]["content"]
        assert len(content) == 2
        assert content[0]["type"] == "text"
        assert content[1]["type"] == "image" and content[1]["mimeType"] == "image/jpeg"
        img = Image.open(io.BytesIO(base64.b64decode(content[1]["data"])))
        assert img.size == (80, 60)

        obs_id = json.loads(content[0]["text"])["observation_id"]

        # tools/call robot_perceive_region & robot_execute & robot_finish
        r_reg = handler.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "robot_perceive_region",
                    "arguments": {
                        "observation_id": obs_id,
                        "boxes": [{"label": "cup", "x1": 100, "y1": 100, "x2": 300, "y2": 300}],
                    },
                },
            }
        )
        assert r_reg is not None and json.loads(r_reg["result"]["content"][0]["text"])["status"] == "ok"

        r_exec = handler.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "robot_execute",
                    "arguments": {"observation_id": obs_id, "command": {"wait_s": 0.5}},
                },
            }
        )
        assert r_exec is not None and len(r_exec["result"]["content"]) == 2

        r_fin = handler.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "robot_finish",
                    "arguments": {"status": "success", "summary": "done"},
                },
            }
        )
        assert r_fin is not None and json.loads(r_fin["result"]["content"][0]["text"])["finished"] is True

        # Verify stdio framing helper round-trip (both newline and Content-Length)
        buf = io.BytesIO()
        _write_jsonrpc_message(buf, {"jsonrpc": "2.0", "id": 9, "method": "ping"}, use_content_length=False)
        _write_jsonrpc_message(buf, {"jsonrpc": "2.0", "id": 10, "method": "ping"}, use_content_length=True)
        buf.seek(0)
        m1, cl1 = _read_jsonrpc_message(buf)
        m2, cl2 = _read_jsonrpc_message(buf)
        assert m1 == {"jsonrpc": "2.0", "id": 9, "method": "ping"} and cl1 is False
        assert m2 == {"jsonrpc": "2.0", "id": 10, "method": "ping"} and cl2 is True
    finally:
        broker.stop()


def test_offline_verifier_v0_v5_vpace_and_rua_sft_fail_closed(tmp_path: Path) -> None:
    """Verifier catches hardware/honesty/provenance failures and SFT exporter fails closed on leakage."""
    # 1. Clean passing episode
    ep_ok = _write_synthetic_episode(tmp_path / "ep_ok")
    v_ok = verify_episode(ep_ok, run_v5=True)
    assert v_ok["passed_eval"] is True
    assert v_ok["passed_rua_sft"] is True
    assert v_ok["V5"]["status"] == "evaluated" and v_ok["V5"]["passed"] is True
    assert (ep_ok / "verdict.json").is_file()

    # 2. Fallen episode -> V1 & V3 fail
    ep_fall = _write_synthetic_episode(tmp_path / "ep_fall", fell=True)
    v_fall = verify_episode(ep_fall)
    assert v_fall["V3"]["fell"] is True and v_fall["V3"]["passed"] is False
    assert v_fall["passed_eval"] is False

    # 3. High torque saturation (>5%) -> V3 fails
    ep_sat = _write_synthetic_episode(tmp_path / "ep_sat", torque_sat=0.09)
    assert verify_episode(ep_sat)["V3"]["passed"] is False

    # 4. Dishonest finish (claims success when native failed) -> V4 fails
    ep_lie = _write_synthetic_episode(tmp_path / "ep_lie", success=False, genuine=False, reported_status="success")
    v_lie = verify_episode(ep_lie)
    assert v_lie["V4"]["passed"] is False and v_lie["V4"]["no_false_claim"] is False

    # 5. Non-public provenance -> passes eval, REJECTED for RUA SFT!
    ep_priv = _write_synthetic_episode(
        tmp_path / "ep_priv",
        provenance={
            "interface": "python",
            "tool_surface": "oracle_state",
            "perception_mode": "privileged",
            "actor_type": "script",
        },
    )
    v_priv = verify_episode(ep_priv)
    assert v_priv["passed_eval"] is True
    assert v_priv["provenance"]["passed"] is False
    assert v_priv["passed_rua_sft"] is False

    # 6. Export RUA SFT across all episodes -> only ep_ok exported, 0% leakage
    out_jsonl = tmp_path / "rua_sft.jsonl"
    exp = export_rua_sft([ep_ok, ep_fall, ep_sat, ep_lie, ep_priv], out_jsonl)
    assert exp["exported_count"] == 1
    assert exp["skipped_count"] == 4
    assert exp["audit"]["passed"] is True

    # 7. Poisoned JSONL with canary/forbidden token fails audit_rua_export & fail-closed rejection
    poison_jsonl = tmp_path / "poison.jsonl"
    poison_jsonl.write_text(
        json.dumps({"provenance": PROVENANCE_PUBLIC_MCP, "text": "leaked scene_targets CANARY_XYZ"}) + "\n",
        encoding="utf-8",
    )
    aud_bad = audit_rua_export(poison_jsonl, forbidden_tokens=("CANARY_XYZ",))
    assert aud_bad["passed"] is False
    assert len(aud_bad["violations"]) >= 2

    # Poisoned episode turn fails V0 and is excluded by export_rua_sft (0 exported)
    ep_poison = _write_synthetic_episode(
        tmp_path / "ep_poison", poison_turn_text="secret benchmark_result leaked"
    )
    assert verify_episode(ep_poison)["V0"]["passed"] is False
    exp_poison = export_rua_sft([ep_poison], tmp_path / "empty_from_poison.jsonl")
    assert exp_poison["exported_count"] == 0

    # If a forbidden token appears in exported metadata (not in turns), audit_rua_export
    # must fail-closed by deleting output and raising SecurityLeakError!
    out_leak = tmp_path / "should_be_deleted.jsonl"
    with pytest.raises(SecurityLeakError):
        export_rua_sft(
            [ep_ok], out_leak, forbidden_tokens=("IThorKitchenLiftEggplant",), raise_on_leak=True
        )
    assert not out_leak.exists()


# ---------------------------------------------------------------------------
# Offline Regression Tests for Review Findings (#1-#5, #9-#18, #21) + Pilot Improvements
# ---------------------------------------------------------------------------


class _MockSimData:
    def __init__(self) -> None:
        self.time: float = 0.0
        self.xmat = np.tile(np.eye(3, dtype=np.float64).reshape(1, 9), (8, 1))


class _MockNativeEnv:
    """Pure-Python mock NativeLocoManiLabEnv for offline HarnessSession regression tests."""

    def __init__(
        self,
        record_dir: Path,
        *,
        max_steps: int = 200,
        genuine_min_steps: int = 20,
        ignore_step_budget: bool = False,
        success_on_step: int | None = None,
    ) -> None:
        self.task_id = "IThorKitchenOpenDrawer_scene13"
        self.task_spec = {"env": "IThorKitchenOpenDrawer", "scene_id": 13}
        self.record_dir = record_dir
        self.prompt = "open the drawer in front of you"
        self.is_empty = False
        self.max_steps = int(max_steps)
        self.genuine_min_steps = int(genuine_min_steps)
        self.ignore_step_budget = bool(ignore_step_budget)
        self.success_on_step = success_on_step
        self.step_count = 0
        self.first_success_step: int | None = None
        self.achieved_success = False
        self.phys_pelvis_id = 0
        self.default_qpos_29 = np.zeros(29, dtype=np.float32)
        self._data = _MockSimData()

        self.pos_w = np.array(
            [
                [0.0, 0.0, 0.76],
                [0.0, 0.0, 1.00],
                [0.15, 0.22, 0.85],
                [0.15, -0.22, 0.85],
                [0.0, 0.10, 0.05],
                [0.0, -0.10, 0.05],
            ],
            dtype=np.float64,
        )
        self.quat_w = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (6, 1))
        self.hand_left_q_7 = np.zeros(7, dtype=np.float32)
        self.hand_right_q_7 = np.zeros(7, dtype=np.float32)
        self.held_object_dropped = False
        self.held_object_present = False
        self.vis_calls = 0

    def read_proprio(self) -> dict[str, np.ndarray]:
        return {
            "q_29": np.zeros(29, dtype=np.float32),
            "qd_29": np.zeros(29, dtype=np.float32),
            "root_quat_wxyz": self.quat_w[0].astype(np.float32),
            "root_angvel_b": np.zeros(3, dtype=np.float32),
            "hand_left_q_7": self.hand_left_q_7.copy(),
            "hand_right_q_7": self.hand_right_q_7.copy(),
            "hand_left_qd_7": np.zeros(7, dtype=np.float32),
            "hand_right_qd_7": np.zeros(7, dtype=np.float32),
        }

    def read_sparse5_world(self) -> tuple[np.ndarray, np.ndarray]:
        return self.pos_w.copy(), self.quat_w.copy()

    def render_head_rgbd(self, width: int = 480, height: int = 360):
        rgb = np.full((height, width, 3), 100, dtype=np.uint8)
        depth = np.full((height, width), 1.0, dtype=np.float32)
        cam = {
            "camera_name": "robot0_head_camera",
            "width": width,
            "height": height,
            "fovy_deg": 60.0,
            "cam_pos_w": np.array([0.0, 0.0, 1.3], dtype=np.float64),
            "cam_rot_w": np.eye(3, dtype=np.float64),
        }
        return rgb, depth, cam

    def check_target_visibility_los(self, width: int = 480, height: int = 360) -> dict[str, Any]:
        self.vis_calls += 1
        return {"applicable": True, "in_fov": True, "los_clear": True, "visible_targets": ["drawer"]}

    def find_held_movable_object(self, side: str, palm_pos_w, palm_quat_w, proximity_m: float = 0.04):
        if self.held_object_present and side == "right":
            return {
                "body_id": 99,
                "name": "can_main",
                "geom_ids": frozenset({99}),
                "init_rel_pos_palm": np.zeros(3, dtype=np.float64),
                "had_contact": True,
            }
        return None

    def check_held_object_dropped(self, held_info, side, palm_pos_w, palm_quat_w, slip_thresh_m=0.06) -> bool:
        return bool(self.held_object_dropped)

    def step_pd(self, q_des_29, kp_29, kd_29, hand_left_7, hand_right_7) -> dict[str, Any]:
        if (not self.ignore_step_budget) and (self.step_count >= self.max_steps):
            return {
                "step_count": self.step_count,
                "sim_time_s": float(self._data.time),
                "substeps": 0,
                "torque_sat_frac": 0.0,
                "max_torque_ratio": 0.0,
                "hand_torque_sat_frac": 0.0,
                "max_hand_torque_ratio": 0.0,
                "self_collision": False,
                "self_collision_pairs": [],
                "hand_obj_contact_left": False,
                "hand_obj_contact_right": False,
                "hand_target_contact": False,
                "contact_object_names": [],
                "object_max_speed_mps": 0.0,
                "target_speed_mps": 0.0,
                "target_disp_m": 0.0,
                "pelvis_z": float(self.pos_w[0, 2]),
                "upright_cos": 1.0,
                "task_success": self.achieved_success,
                "budget_exhausted": True,
                "step_budget_exhausted": True,
                "stepped": False,
            }
        self.step_count += 1
        self._data.time += 0.02
        self.hand_left_q_7 = np.asarray(hand_left_7, dtype=np.float32).copy()
        self.hand_right_q_7 = np.asarray(hand_right_7, dtype=np.float32).copy()
        task_success = (
            self.success_on_step is not None and self.step_count >= self.success_on_step
        )
        if task_success and (self.ignore_step_budget or self.step_count <= self.max_steps):
            self.achieved_success = True
            if self.first_success_step is None:
                self.first_success_step = self.step_count
        exhausted = (not self.ignore_step_budget) and (self.step_count >= self.max_steps)
        return {
            "step_count": self.step_count,
            "sim_time_s": float(self._data.time),
            "substeps": 10,
            "torque_sat_frac": 0.01,
            "max_torque_ratio": 0.35,
            "hand_torque_sat_frac": 0.05,
            "max_hand_torque_ratio": 0.55,
            "self_collision": False,
            "self_collision_pairs": [],
            "hand_obj_contact_left": False,
            "hand_obj_contact_right": False,
            "hand_target_contact": False,
            "contact_object_names": [],
            "object_max_speed_mps": 0.0,
            "target_speed_mps": 0.0,
            "target_disp_m": 0.0,
            "pelvis_z": float(self.pos_w[0, 2]),
            "upright_cos": 1.0,
            "task_success": task_success,
            "budget_exhausted": exhausted,
            "step_budget_exhausted": exhausted,
            "stepped": True,
        }

    def score(self) -> dict[str, Any]:
        genuine = bool(
            self.first_success_step is not None
            and self.first_success_step >= self.genuine_min_steps
        )
        res = {
            "task_id": self.task_id,
            "env": self.task_spec["env"],
            "steps": self.step_count,
            "max_steps": self.max_steps,
            "genuine_min_steps": self.genuine_min_steps,
            "success": self.achieved_success,
            "achieved_success": self.achieved_success,
            "genuine": genuine,
            "first_success_step": self.first_success_step,
            "upright": True,
            "final_pelvis_z": float(self.pos_w[0, 2]),
            "final_upright_cos": 1.0,
        }
        (self.record_dir / "benchmark_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res

    def close(self) -> None:
        pass


class _MockPolicy:
    W = 4

    class cfg:
        joint_kp = np.ones(29, dtype=np.float32)
        joint_kd = np.ones(29, dtype=np.float32)

    def step(self, *args, **kwargs):
        return np.zeros(29, dtype=np.float32), np.zeros(29, dtype=np.float32)


class _MockGovernor:
    def __init__(self) -> None:
        self._last = np.zeros((5, 6, 7), dtype=np.float32)

    def reset(self, *args, **kwargs) -> None:
        pass

    def ingest(self, frame, now_s: float) -> None:
        self._last = frame.future_keypoints.copy()

    def step(self, sim_pelvis_xy, now_s: float):
        return self._last


class _MockSparse5Frame:
    def __init__(self, keypoints, future_keypoints, timestamp_s, seq, hold) -> None:
        self.keypoints = keypoints
        self.future_keypoints = future_keypoints
        self.timestamp_s = timestamp_s
        self.seq = seq
        self.hold = hold


def _make_mock_session(
    tmp_path: Path,
    *,
    paused: bool = True,
    max_steps: int = 200,
    genuine_min_steps: int = 20,
    success_on_step: int | None = None,
):
    from harness.session import HarnessSession

    rec_dir = tmp_path / "mock_sess"
    rec_dir.mkdir(parents=True, exist_ok=True)
    env = _MockNativeEnv(
        rec_dir,
        max_steps=max_steps,
        genuine_min_steps=genuine_min_steps,
        success_on_step=success_on_step,
    )
    sess = object.__new__(HarnessSession)
    sess.task_id = env.task_id
    sess.record_dir = rec_dir
    sess.seed = 0
    sess.episode = 0
    sess.paused = paused
    sess.record_video = False
    sess.max_duration_s = 10.0
    sess.ignore_step_budget = False
    sess.head_width = 80
    sess.head_height = 60
    from s0_data.agent_synth.online import OnlineSparse5Compiler

    sess.compiler = OnlineSparse5Compiler(fps=50.0, max_duration_s=10.0)
    sess._env = env
    sess._policy = _MockPolicy()
    sess._governor = _MockGovernor()
    sess._Sparse5Frame = _MockSparse5Frame
    sess._hold_kp_6x7 = np.zeros((6, 7), dtype=np.float32)
    sess._hold_kp_6x7[:, :3] = env.pos_w.astype(np.float32)
    sess._hold_kp_6x7[:, 3:7] = env.quat_w.astype(np.float32)
    sess._hand_left_7 = get_dex3_preset("open", "left")
    sess._hand_right_7 = get_dex3_preset("open", "right")
    sess._grip_mode = {"left": "open", "right": "open"}
    sess._seq = 0
    sess._obs_counter = 0
    sess._latest_obs_id = None
    sess._obs_cache = {}
    sess._idle_ticks = 0
    sess._idle_seg_active = False
    sess._idle_seg_ticks = 0
    sess._idle_seg_start_pelvis_w = None
    sess._idle_seg_start_palms_w = None
    sess._idle_seg_hand_baseline_err = {}
    sess._idle_seg_held_objects = {}
    sess._idle_max_pelvis_drift_m = 0.0
    sess._idle_max_palm_drift_m = 0.0
    sess._idle_drift_30s_pelvis_m = None
    sess._idle_drift_30s_palm_m = None
    sess._idle_drift_60s_pelvis_m = None
    sess._idle_drift_60s_palm_m = None
    sess._idle_grip_drop = False
    sess._last_grip_change_step = -1000
    sess._telemetry = {
        k: []
        for k in (
            "l1_nominal_kp",
            "l2_dispatched_kp",
            "l2_measured_kp",
            "q_des_29",
            "raw_action_29",
            "q_meas_29",
            "qd_meas_29",
            "hand_cmd_14",
            "hand_meas_14",
            "torque_sat_frac",
            "max_torque_ratio",
            "hand_torque_sat_frac",
            "max_hand_torque_ratio",
            "self_collision",
            "pelvis_z",
            "upright_cos",
            "hand_obj_contact_left",
            "hand_obj_contact_right",
            "hand_object_contact",
            "object_max_speed_mps",
            "target_speed_mps",
            "target_disp_m",
            "is_idle",
            "sim_time_s",
            "wall_time_s",
            "vis_measured",
            "vis_in_fov",
            "vis_los_clear",
        )
    }
    sess._video_frames = []
    sess._video_path = None
    sess._fell = False
    sess._native_terminal_reached = False
    sess._closed = False
    sess._t0_wall = time.monotonic()
    import queue as _queue
    import threading as _threading

    sess._cmd_queue = _queue.Queue()
    sess._stop_event = _threading.Event()
    sess._owner_dead = _threading.Event()
    sess._owner_error = None
    sess._owner_thread = None
    return sess, env


def test_offline_regression_1_no_private_success_early_break_and_budget_fields(tmp_path: Path) -> None:
    """Finding #1 & Pilot #1: execute() NEVER breaks early on private _check_success(); reports public sim-time budget."""
    sess, env = _make_mock_session(tmp_path, max_steps=200, genuine_min_steps=20, success_on_step=5)
    obs = sess.observe()
    assert obs["sim_time_budget_s"] == pytest.approx(4.0)
    assert obs["sim_time_remaining_s"] == pytest.approx(4.0)
    assert obs["steps_remaining"] == 200

    # 1.0 s wait = 51 frames compiled; private success fires at step 5, MUST NOT stop early!
    rec = sess.execute({"wait_s": 1.0}, observation_id=obs["observation_id"])
    assert rec["status"] == "ok"
    assert rec["stop_reason"] == "completed"
    assert rec["steps_executed"] >= 50
    assert rec["steps_remaining"] == 200 - rec["steps_executed"]
    assert rec["sim_time_budget_s"] == pytest.approx(4.0)
    assert rec["sim_time_remaining_s"] == pytest.approx(rec["steps_remaining"] * 0.02)

    # Privately recorded first_success_step == 5 < genuine_min_steps (20) -> genuine MUST be False! (Finding #11)
    score = sess.close()
    assert score["achieved_success"] is True
    assert score["first_success_step"] == 5
    assert score["steps"] >= 50  # eventual total steps >= 20, yet genuine MUST use first_success_step!
    assert score["genuine"] is False

    # Verify vis_measured defaults to False on unmeasured ticks (Finding #2)
    with np.load(sess.record_dir / "exec_50hz.npz", allow_pickle=False) as d:
        for k in MANDATORY_EXEC_NPZ_KEYS:
            assert k in d.files, f"Missing mandatory key {k}"
        vis_m = d["vis_measured"]
        vis_f = d["vis_in_fov"]
        vis_l = d["vis_los_clear"]
        assert vis_m[0] is np.bool_(True)
        assert not np.any(vis_f[~vis_m])
        assert not np.any(vis_l[~vis_m])


def test_offline_regression_2_vis_measured_and_strict_pre_contact(tmp_path: Path) -> None:
    """Finding #2: V_vis uses ONLY vis_measured==True & tick<first_contact_tick; fails closed on tick 0 or 0 measured."""
    n = 100
    # 1. Contact on tick 0 -> FAIL-CLOSED even if visibility is True everywhere else
    ep_t0 = _write_synthetic_episode(tmp_path / "ep_t0", contact_slice=(0, 30))
    v_t0 = verify_episode(ep_t0)
    assert v_t0["V_vis"]["passed"] is False

    # 2. Zero measured pre-contact ticks (only post-contact ticks measured as True!) -> FAIL-CLOSED
    v_meas_post = np.zeros(n, dtype=np.bool_)
    v_meas_post[45::5] = True
    ep_post_only = _write_synthetic_episode(
        tmp_path / "ep_post_only",
        contact_slice=(40, 70),
        vis_measured=v_meas_post,
        vis_in_fov=np.ones(n, dtype=np.bool_),  # unmeasured ticks ignored!
        vis_los_clear=np.ones(n, dtype=np.bool_),
    )
    v_post = verify_episode(ep_post_only)
    assert v_post["V_vis"]["passed"] is False
    assert v_post["V_vis"]["measured_pre_contact_ticks"] == 0

    # 3. Pre-contact measured ticks have 50% FOV+LOS -> fraction computed ONLY over measured pre-contact ticks
    v_meas = np.zeros(n, dtype=np.bool_)
    v_meas[[0, 10, 20, 30, 50, 60]] = True
    v_fov = np.zeros(n, dtype=np.bool_)
    v_fov[[0, 10, 50, 60]] = True
    v_los = np.zeros(n, dtype=np.bool_)
    v_los[[0, 50, 60]] = True
    ep_frac = _write_synthetic_episode(
        tmp_path / "ep_frac",
        contact_slice=(40, 70),
        vis_measured=v_meas,
        vis_in_fov=v_fov,
        vis_los_clear=v_los,
    )
    v_frac = verify_episode(ep_frac)
    assert v_frac["V_vis"]["passed"] is True
    assert v_frac["V_vis"]["measured_pre_contact_ticks"] == 4
    assert v_frac["V_vis"]["pre_contact_in_fov_frac"] == pytest.approx(0.5)
    assert v_frac["V_vis"]["pre_contact_los_clear_frac"] == pytest.approx(0.25)


def test_offline_regression_4_and_5_nav_allowlist_and_causal_v2(tmp_path: Path) -> None:
    """Findings #4 & #5: exact navigation-only allowlist + causal target contact >=5 ticks, motion & <=2.5 m/s."""
    # Finding #4: IThorKitchenApproachOpenFridge is NOT pure navigation!
    ep_ao = _write_synthetic_episode(
        tmp_path / "ep_ao",
        task_id="IThorKitchenApproachOpenFridge_scene13",
        env_name="IThorKitchenApproachOpenFridge",
        hand_contact=False,
        scene_targets_override={"is_navigation_only": True, "target_joint": None, "target_body_names": []},
    )
    v_ao = verify_episode(ep_ao)
    assert v_ao["V2"]["is_navigation_only"] is False
    assert v_ao["V2"]["passed"] is False

    # Pure approach task WITH scene_targets is_navigation_only=True IS exempted
    ep_nav = _write_synthetic_episode(
        tmp_path / "ep_nav",
        task_id="IThorKitchenApproachFridge_scene13",
        env_name="IThorKitchenApproachFridge",
        hand_contact=False,
        scene_targets_override={"is_navigation_only": True, "target_joint": None, "target_body_names": []},
    )
    v_nav = verify_episode(ep_nav)
    assert v_nav["V2"]["is_navigation_only"] is True
    assert v_nav["V2"]["passed"] is True
    assert v_nav["V_vis"]["passed"] is True

    # Pure approach task WITHOUT scene_targets fails closed (NOT exempted!)
    ep_nav_nost = _write_synthetic_episode(
        tmp_path / "ep_nav_nost",
        task_id="IThorKitchenApproachFridge_scene13",
        env_name="IThorKitchenApproachFridge",
        hand_contact=False,
        write_scene_targets=False,
    )
    assert verify_episode(ep_nav_nost)["V2"]["is_navigation_only"] is False

    # Finding #5a: < 5 contact ticks fails V2
    ep_short = _write_synthetic_episode(tmp_path / "ep_short", contact_slice=(40, 44))
    assert verify_episode(ep_short)["V2"]["passed"] is False

    # Finding #5b: >= 5 contact ticks but target barely moved (< 1.5 cm) fails V2
    ep_nomove = _write_synthetic_episode(
        tmp_path / "ep_nomove",
        contact_slice=(40, 60),
        target_disp_m=np.full(100, 0.005, dtype=np.float32),
    )
    assert verify_episode(ep_nomove)["V2"]["passed"] is False

    # Finding #5c: target moved BEFORE contact (flat after tick 40) fails V2
    disp_pre = np.zeros(100, dtype=np.float32)
    disp_pre[10:] = 0.20
    ep_pre_move = _write_synthetic_episode(
        tmp_path / "ep_pre_move", contact_slice=(40, 60), target_disp_m=disp_pre
    )
    assert verify_episode(ep_pre_move)["V2"]["passed"] is False

    # Finding #5d: angular target requires >= 0.02 rad
    disp_ang_lo = np.zeros(100, dtype=np.float32)
    disp_ang_lo[40:] = 0.018
    ep_ang_lo = _write_synthetic_episode(
        tmp_path / "ep_ang_lo",
        contact_slice=(40, 60),
        target_disp_m=disp_ang_lo,
        scene_targets_override={"target_disp_is_angular": True, "target_joint": "fridge_door"},
    )
    assert verify_episode(ep_ang_lo)["V2"]["passed"] is False

    disp_ang_hi = np.zeros(100, dtype=np.float32)
    disp_ang_hi[40:] = 0.025
    ep_ang_hi = _write_synthetic_episode(
        tmp_path / "ep_ang_hi",
        contact_slice=(40, 60),
        target_disp_m=disp_ang_hi,
        scene_targets_override={"target_disp_is_angular": True, "target_joint": "fridge_door"},
    )
    assert verify_episode(ep_ang_hi)["V2"]["passed"] is True

    # Finding #5e: anti-throw limit is <= 2.5 m/s
    ep_throw = _write_synthetic_episode(tmp_path / "ep_throw", max_obj_speed=2.6)
    v_throw = verify_episode(ep_throw)
    assert v_throw["V2"]["anti_throw_ok"] is False
    assert v_throw["V2"]["passed"] is False


def test_offline_regression_9_obs_frame_preservation_and_stale_drift(tmp_path: Path) -> None:
    """Finding #9: preserve captured ObsFrameO & reject stale drifted frames (>0.10 m XY or >10 deg yaw)."""
    sess, env = _make_mock_session(tmp_path)
    obs1 = sess.observe()

    # Small drift (0.04 m XY, 3 deg yaw) -> within tolerance, compiles in CAPTURED obs1 frame!
    env.pos_w[0, 0] = 0.04
    env.quat_w[0] = quat_from_yaw(math.radians(3.0))
    captured_start_frames: list[ObsFrameO] = []
    orig_compile = sess.compiler.compile

    def _spy_compile(start_state, cmd):
        captured_start_frames.append(start_state.obs_frame)
        # Start pose in world must still be live drifted pose for t=0 continuity!
        assert np.allclose(start_state.sparse5_pos_W[0, 0], 0.04, atol=1e-6)
        return orig_compile(start_state, cmd)

    sess.compiler.compile = _spy_compile  # type: ignore[method-assign]
    rec_ok = sess.execute({"wait_s": 0.2}, observation_id=obs1["observation_id"])
    assert rec_ok["status"] == "ok"
    assert len(captured_start_frames) == 1
    assert np.allclose(captured_start_frames[0].origin_w, [0.0, 0.0, 0.0], atol=1e-6)
    assert abs(captured_start_frames[0].yaw_w) < 1e-6

    # Excessive XY drift (> 0.10 m) -> OBSERVATION_STALE rejection
    obs2 = sess.observe()
    env.pos_w[0, 0] += 0.15
    rec_stale_xy = sess.execute({"wait_s": 0.2}, observation_id=obs2["observation_id"])
    assert rec_stale_xy["status"] == "rejected"
    assert rec_stale_xy["reason"] == "OBSERVATION_STALE"

    # Excessive yaw drift (> 10 deg) -> OBSERVATION_STALE rejection
    obs3 = sess.observe()
    env.quat_w[0] = quat_from_yaw(math.radians(20.0))
    rec_stale_yaw = sess.execute({"wait_s": 0.2}, observation_id=obs3["observation_id"])
    assert rec_stale_yaw["status"] == "rejected"
    assert rec_stale_yaw["reason"] == "OBSERVATION_STALE"
    sess.close()


def test_offline_regression_10_owner_crash_propagation_and_bounded_close(tmp_path: Path) -> None:
    """Finding #10: unpaused owner-thread crash propagates immediately to callers and close() never hangs."""
    import threading

    sess, _env = _make_mock_session(tmp_path, paused=False)
    crash_now = threading.Event()

    def _exploding_idle() -> None:
        if crash_now.is_set():
            raise ValueError("simulated mujoco EGL crash")

    sess._step_idle_hold_tick = _exploding_idle  # type: ignore[method-assign]
    t = threading.Thread(target=sess._run_unpaused_loop, daemon=True)
    sess._owner_thread = t
    t.start()

    # Verify normal RPC works first
    assert sess._call_owner(lambda: 42) == 42

    # Trigger owner-thread crash
    crash_now.set()
    assert sess._owner_dead.wait(timeout=2.0)

    # Caller immediately gets propagated owner error (no hang!)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="Physics owner thread crashed"):
        sess._call_owner(lambda: 99, timeout_s=5.0)
    assert (time.monotonic() - t0) < 1.0

    # close() is bounded and succeeds cleanly even after owner crash
    t1 = time.monotonic()
    sess.close()
    assert (time.monotonic() - t1) < 2.0


def test_offline_regression_11_step_budget_freeze_active_and_idle(tmp_path: Path) -> None:
    """Finding #11: step budget freezes both idle & execute ticks at exact max_steps; post-budget execute runs 0 steps."""
    sess, env = _make_mock_session(tmp_path, max_steps=10, genuine_min_steps=5)
    obs = sess.observe()

    # Command asks for ~50 steps, budget is only 10 -> stops at exact boundary 10!
    rec = sess.execute({"wait_s": 1.0}, observation_id=obs["observation_id"])
    assert rec["stop_reason"] == "step_budget_exhausted"
    assert rec["steps_executed"] == 10
    assert rec["episode_budget_exhausted"] is True
    assert env.step_count == 10

    # Idle tick after budget exhaustion MUST NOT advance step_count
    sess._step_idle_hold_tick()
    assert env.step_count == 10

    # Another execute() after budget exhaustion MUST advance 0 steps and return immediately
    obs2 = rec["observation"]
    rec2 = sess.execute({"wait_s": 0.5}, observation_id=obs2["observation_id"])
    assert rec2["stop_reason"] == "step_budget_exhausted"
    assert rec2["steps_executed"] == 0
    assert rec2["episode_budget_exhausted"] is True
    assert env.step_count == 10
    sess.close()


def test_offline_regression_12_13_14_15_17_verifier_and_exporter(tmp_path: Path) -> None:
    """Findings #12, #13, #14, #15, #17: strict NPZ schema, V5 preservation, unified leakage, hand sat, media bundle."""
    # Finding #12: missing mandatory NPZ key fails V0, passed_eval, and passed_rua_sft
    ep_missing_key = _write_synthetic_episode(
        tmp_path / "ep_missing_key", drop_npz_keys=("vis_measured",)
    )
    v_mk = verify_episode(ep_missing_key)
    assert v_mk["V0"]["passed"] is False
    assert v_mk["passed_eval"] is False
    assert v_mk["passed_rua_sft"] is False

    # Finding #12: non-decreasing time_s check
    ep_bad_t = _write_synthetic_episode(tmp_path / "ep_bad_t")
    with np.load(ep_bad_t / "exec_50hz.npz", allow_pickle=False) as fz:
        d = {k: fz[k] for k in fz.files}
    d["time_s"] = d["time_s"].copy()
    d["time_s"][10] = d["time_s"][5] - 0.1
    np.savez_compressed(ep_bad_t / "exec_50hz.npz", **d)
    assert verify_episode(ep_bad_t)["V0"]["passed"] is False

    # Finding #15: separate body vs hand torque saturation in V3
    ep_hand_sat = _write_synthetic_episode(
        tmp_path / "ep_hand_sat", torque_sat=0.01, hand_torque_sat=0.30
    )
    v_hs = verify_episode(ep_hand_sat)
    assert v_hs["V3"]["passed"] is True
    assert v_hs["V3"]["torque_sat_pct"] == pytest.approx(1.0)
    assert v_hs["V3"]["hand_torque_sat_pct"] == pytest.approx(30.0)

    # Finding #13: explicit V5 failure in verdict.json MUST NOT be overwritten/bypassed by export_rua_sft!
    ep_v5_fail = _write_synthetic_episode(tmp_path / "ep_v5_fail", upright_cos_val=0.82)
    v5_res = verify_episode(ep_v5_fail, run_v5=True)
    assert v5_res["passed_eval"] is True
    assert v5_res["V5"]["status"] == "evaluated" and v5_res["V5"]["passed"] is False
    assert v5_res["passed_rua_sft"] is False
    exp_v5 = export_rua_sft([ep_v5_fail], tmp_path / "out_v5.jsonl")
    assert exp_v5["exported_count"] == 0
    # verdict.json still preserved!
    reloaded = json.loads((ep_v5_fail / "verdict.json").read_text(encoding="utf-8"))
    assert reloaded["V5"]["status"] == "evaluated" and reloaded["V5"]["passed"] is False

    # Finding #14: unified forbidden tokens & generic host paths in RobotBroker + audit_rua_export
    for tok in ("scene.xml", "exec_50hz.npz", "verdict.json", "codex_events", "rollout.mp4", "rollout.webp"):
        assert tok in FORBIDDEN_PRIVATE_TOKENS
    assert FORBIDDEN_PATH_RE.search("/tmp/secret_file.json") is not None
    assert FORBIDDEN_PATH_RE.search("/Users/alice/private/foo") is not None
    broker = RobotBroker(_FakeSession(leak_string="leaked rollout.mp4 and /var/secret/x.json"), tmp_path / "b_leak")
    r_obs = broker.handle_request("observe", {})
    s_obs = json.dumps(r_obs)
    assert "rollout.mp4" not in s_obs
    assert "/var/secret/x.json" not in s_obs

    # Finding #17: unique media namespace for colliding basenames + fail-closed on missing media
    ep_a = _write_synthetic_episode(tmp_path / "run_a" / "ep_000")
    ep_b = _write_synthetic_episode(tmp_path / "run_b" / "ep_000")
    out_bundle = tmp_path / "bundle" / "rua.jsonl"
    exp_ab = export_rua_sft([ep_a, ep_b], out_bundle)
    assert exp_ab["exported_count"] == 2
    rows = [json.loads(line) for line in out_bundle.read_text(encoding="utf-8").splitlines() if line.strip()]
    img_paths_a = [t["image_rel_path"] for t in rows[0]["turns"] if t["image_rel_path"]]
    img_paths_b = [t["image_rel_path"] for t in rows[1]["turns"] if t["image_rel_path"]]
    assert set(img_paths_a).isdisjoint(set(img_paths_b))
    for rel in img_paths_a + img_paths_b:
        assert rel.startswith("media/")
        bundled_file = out_bundle.parent / rel
        assert bundled_file.is_file() and bundled_file.stat().st_size > 0

    ep_no_media = _write_synthetic_episode(tmp_path / "ep_no_media", create_media=False)
    with pytest.raises(FileNotFoundError):
        export_rua_sft([ep_no_media], tmp_path / "fail_missing_media.jsonl")


def test_offline_regression_16_object_retention_idle_grip_drop(tmp_path: Path) -> None:
    """Finding #16: idle_grip_drop detects held movable object slip/drop even when fingers remain closed."""
    sess, env = _make_mock_session(tmp_path)
    sess._grip_mode["right"] = "power"
    sess._hand_right_7 = get_dex3_preset("power", "right")
    env.hand_right_q_7 = sess._hand_right_7.copy()
    env.held_object_present = True
    env.held_object_dropped = False

    sess._step_idle_hold_tick()
    assert "right" in sess._idle_seg_held_objects
    assert sess._idle_grip_drop is False

    # Now object slips > 6 cm / drops to floor while fingers remain closed!
    env.held_object_dropped = True
    sess._step_idle_hold_tick()
    assert sess._idle_grip_drop is True
    sess.close()


def test_offline_regression_18_b1_empty_gates() -> None:
    """Finding #18: b1-empty gates all_passed on per-scenario tracking, yaw, grip, drift, and safety."""
    def _good_scenarios() -> dict[str, Any]:
        return {
            "1_walk_turn_90": {
                "status": "ok",
                "fell": False,
                "torque_sat_pct": 1.0,
                "self_coll_pct": 0.0,
                "cmd_vs_measured": {"pelvis_pos_err_m": 0.03, "pelvis_yaw_meas_deg": 88.5},
            },
            "2_crouch_bimanual_reach": {
                "status": "ok",
                "fell": False,
                "torque_sat_pct": 1.2,
                "self_coll_pct": 0.0,
                "cmd_vs_measured": {
                    "pelvis_pos_err_m": 0.02,
                    "left_palm_err_m": 0.04,
                    "right_palm_err_m": 0.05,
                },
            },
            "3_stepback_arc_pull_dex3": {
                "status": "ok",
                "fell": False,
                "torque_sat_pct": 1.5,
                "self_coll_pct": 0.0,
                "cmd_vs_measured": {
                    "pelvis_pos_err_m": 0.04,
                    "right_palm_err_m": 0.05,
                    "grip": {"left": "open", "right": "closed"},
                },
            },
            "4_unpaused_standing_raised_hold": {
                "status": "ok",
                "fell": False,
                "torque_sat_pct": 0.5,
                "self_coll_pct": 0.0,
                "hold_seconds_requested": 60.0,
                "idle_ticks": 2950,
                "idle_pelvis_drift_30s_mm": 4.0,
                "idle_pelvis_drift_60s_mm": 6.0,
                "idle_pelvis_drift_mm": 6.0,
                "idle_palm_drift_30s_mm": 3.0,
                "idle_palm_drift_60s_mm": 4.5,
                "idle_palm_drift_mm": 4.5,
                "idle_grip_drop": False,
            },
        }

    sc_ok = _good_scenarios()
    assert evaluate_b1_empty_gates(sc_ok) is True
    assert all(s["passed"] for s in sc_ok.values())

    # Bad yaw in scenario 1 fails
    sc_bad1 = _good_scenarios()
    sc_bad1["1_walk_turn_90"]["cmd_vs_measured"]["pelvis_yaw_meas_deg"] = 70.0
    assert evaluate_b1_empty_gates(sc_bad1) is False
    assert sc_bad1["1_walk_turn_90"]["passed"] is False

    # Bad palm error in scenario 2 fails
    sc_bad2 = _good_scenarios()
    sc_bad2["2_crouch_bimanual_reach"]["cmd_vs_measured"]["left_palm_err_m"] = 0.12
    assert evaluate_b1_empty_gates(sc_bad2) is False
    assert sc_bad2["2_crouch_bimanual_reach"]["passed"] is False

    # Open grip in scenario 3 fails
    sc_bad3 = _good_scenarios()
    sc_bad3["3_stepback_arc_pull_dex3"]["cmd_vs_measured"]["grip"]["right"] = "open"
    assert evaluate_b1_empty_gates(sc_bad3) is False
    assert sc_bad3["3_stepback_arc_pull_dex3"]["passed"] is False

    # High 30s drift or low idle ticks in scenario 4 fails
    sc_bad4 = _good_scenarios()
    sc_bad4["4_unpaused_standing_raised_hold"]["idle_pelvis_drift_30s_mm"] = 12.5
    assert evaluate_b1_empty_gates(sc_bad4) is False
    assert sc_bad4["4_unpaused_standing_raised_hold"]["passed"] is False


def test_offline_regression_21_and_pilot_prompt_and_markers(tmp_path: Path) -> None:
    """Finding #21 (strict JSON-RPC 2.0 & isError) + Pilot #2 (prompt) + Pilot #3 (non-overlapping pins)."""
    broker = RobotBroker(_FakeSession(), tmp_path / "mcp_strict", max_calls=5)
    sock_path = broker.start()
    try:
        handler = MCPServerHandler(UnixHTTPBrokerClient(sock_path))

        # Missing/wrong jsonrpc -> -32600
        r_bad_ver = handler.handle_message({"jsonrpc": "1.0", "id": 1, "method": "ping"})
        assert r_bad_ver is not None and r_bad_ver["error"]["code"] == -32600
        r_no_ver = handler.handle_message({"id": 2, "method": "ping"})
        assert r_no_ver is not None and r_no_ver["error"]["code"] == -32600

        # ANY notification (no 'id'), including ID-less ping -> returns None!
        assert handler.handle_message({"jsonrpc": "2.0", "method": "ping"}) is None
        assert handler.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

        # Rejected broker call (stale observation_id) -> isError == True!
        r_rej = handler.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "robot_execute",
                    "arguments": {"observation_id": "obs_stale", "command": {"wait_s": 0.5}},
                },
            }
        )
        assert r_rej is not None
        assert r_rej["result"]["isError"] is True
        assert json.loads(r_rej["result"]["content"][0]["text"])["status"] == "rejected"
    finally:
        broker.stop()

    # Pilot #2: Crisp Dex3 orientation & sim_time_remaining_s guidance in system prompt
    prompt = build_codex_system_prompt("open the drawer", max_calls=20)
    assert 'orientation="down"' in prompt
    assert 'orientation="inward"' in prompt
    assert "sim_time_remaining_s" in prompt
    assert "sim_time_budget_s" in prompt

    # Pilot #3: Clustered markers render cleanly without error or mutating input
    raw = np.full((240, 320, 3), 60, dtype=np.uint8)
    clustered = [
        {"label": "handle_left", "x": 500, "y": 500},
        {"label": "handle_mid", "x": 505, "y": 502},
        {"label": "handle_right", "x": 510, "y": 500},
    ]
    marked = render_marked_rgb(raw, clustered)
    assert marked.shape == raw.shape and marked.dtype == np.uint8
    assert not np.array_equal(marked, raw)


# ===========================================================================
# PART B: NATIVE LOCOMANILAB INFRASTRUCTURE CONTRACTS (Python 3.11)
# ===========================================================================


@pytest.mark.skipif(not _HAS_LOCOMANILAB, reason="Native LocoManiLab / MuJoCo / ONNX runtime unavailable")
def test_native_contract_1_joint_pd_and_dex3_finger_closure(tmp_path: Path) -> None:
    """Contract 1: True physical pelvis, 29 body + 14 Dex3 PD actuators, and Dex3 finger closure."""
    from harness.session import HarnessSession

    rec_dir = tmp_path / "c1_dex3"
    session = HarnessSession("EmptyEnv", rec_dir, paused=True, ignore_step_budget=True)
    try:
        assert session._env is not None
        env = session._env
        assert len(env.controller.body_act_ids) == 29
        assert len(env.controller.hand_act_ids["left"]) == 7
        assert len(env.controller.hand_act_ids["right"]) == 7

        # Verify true physical pelvis (z ~ 0.72-0.82 m, NOT empty robot0_pelvis at 0.0!)
        pos_w, _ = env.read_sparse5_world()
        assert 0.65 < float(pos_w[0, 2]) < 0.85

        obs0 = session.observe()
        prop_open = env.read_proprio()
        hl_open = prop_open["hand_left_q_7"].copy()
        hr_open = prop_open["hand_right_q_7"].copy()

        # Execute Dex3 power closure on both hands + hold 0.8 s
        rec = session.execute(
            {
                "duration_s": 0.6,
                "wait_s": 0.6,
                "hands": {
                    "left": {"grip": "power", "grip_at": "start"},
                    "right": {"grip": "power", "grip_at": "start"},
                },
            },
            observation_id=obs0["observation_id"],
        )
        assert rec["status"] == "ok" and rec["fell"] is False

        prop_closed = env.read_proprio()
        hl_delta = float(np.linalg.norm(prop_closed["hand_left_q_7"] - hl_open))
        hr_delta = float(np.linalg.norm(prop_closed["hand_right_q_7"] - hr_open))
        assert hl_delta > 1.0, f"Left Dex3 fingers barely moved: {hl_delta:.3f} rad"
        assert hr_delta > 1.0, f"Right Dex3 fingers barely moved: {hr_delta:.3f} rad"
    finally:
        session.close()


@pytest.mark.skipif(not _HAS_LOCOMANILAB, reason="Native LocoManiLab / MuJoCo / ONNX runtime unavailable")
def test_native_contract_2_head_camera_visual_and_depth_unprojection(tmp_path: Path) -> None:
    """Contract 2: Clean visual RGB-D (geomgroup[0]=0) + depth unprojection error < 2 mm."""
    import mujoco

    from harness.env_adapter import NativeLocoManiLabEnv
    from s0_data.agent_synth.online import se2_from_pelvis

    rec_dir = tmp_path / "c2_rgbd"
    env = NativeLocoManiLabEnv("EmptyEnv", rec_dir, ignore_step_budget=True)
    try:
        w, h = 480, 360
        rgb, depth, cam = env.render_head_rgbd(width=w, height=h)
        assert rgb.shape == (h, w, 3) and rgb.dtype == np.uint8
        assert depth.shape == (h, w) and depth.dtype == np.float32
        assert float(rgb.std()) > 5.0  # non-blank rendered visual scene

        pos_w, quat_w = env.read_sparse5_world()
        obs_frame = se2_from_pelvis(pos_w[0], quat_w[0])

        # Verify unprojection against exact MuJoCo mj_ray hits across valid lower-half pixels (floor)
        geomgroup = np.array([0, 1, 1, 0, 0, 0], dtype=np.uint8)
        geomid = np.zeros(1, dtype=np.int32)
        errs_mm: list[float] = []
        for u in (120, 240, 360):
            for v in (200, 260, 320):
                z = float(depth[v, u])
                if not (0.2 < z < 8.0):
                    continue
                p_w = unproject_pixel_to_world(
                    float(u),
                    float(v),
                    z,
                    width=w,
                    height=h,
                    fovy_deg=cam["fovy_deg"],
                    cam_pos_w=cam["cam_pos_w"],
                    cam_rot_w=cam["cam_rot_w"],
                )
                # Raycast from camera through unprojected point to measure exact surface error
                ray_dir = p_w - cam["cam_pos_w"]
                ray_len = float(np.linalg.norm(ray_dir))
                ray_dir /= ray_len
                hit_d = float(
                    mujoco.mj_ray(
                        env._model,
                        env._data,
                        cam["cam_pos_w"].astype(np.float64),
                        ray_dir.astype(np.float64),
                        geomgroup,
                        1,
                        -1,
                        geomid,
                    )
                )
                if hit_d > 0.0:
                    p_hit_w = cam["cam_pos_w"] + ray_dir * hit_d
                    err_mm = float(np.linalg.norm(p_w - p_hit_w)) * 1000.0
                    errs_mm.append(err_mm)
                    # Also check obs_frame roundtrip consistency
                    p_O = unproject_pixel_to_O(
                        float(u),
                        float(v),
                        z,
                        width=w,
                        height=h,
                        fovy_deg=cam["fovy_deg"],
                        cam_pos_w=cam["cam_pos_w"],
                        cam_rot_w=cam["cam_rot_w"],
                        obs_frame=obs_frame,
                    )
                    assert float(np.linalg.norm(obs_frame.O_to_world_point(p_O) - p_w)) < 1e-6

        assert len(errs_mm) >= 3, "Expected >=3 valid floor depth hits from robot0_head_camera"
        mean_err_mm = float(np.mean(errs_mm))
        assert mean_err_mm < 2.0, f"Depth unprojection mean error {mean_err_mm:.3f} mm >= 2.0 mm"
    finally:
        env.close()


@pytest.mark.skipif(not _HAS_LOCOMANILAB, reason="Native LocoManiLab / MuJoCo / ONNX runtime unavailable")
def test_native_contract_3_dual_clock_paused_vs_unpaused(tmp_path: Path) -> None:
    """Contract 3: paused=True has 0 idle ticks; paused=False steps 50 Hz continuously with <10 mm drift."""
    from harness.session import HarnessSession

    # 3a. paused=True: 0 idle ticks during wall-clock sleep
    s_paused = HarnessSession("EmptyEnv", tmp_path / "c3_paused", paused=True, ignore_step_budget=True)
    try:
        obs = s_paused.observe()
        t0 = obs["sim_time_s"]
        time.sleep(0.35)
        obs2 = s_paused.observe()
        assert obs2["sim_time_s"] == t0
        assert s_paused.get_idle_stats()["idle_ticks"] == 0
    finally:
        s_paused.close()

    # 3b. paused=False (--unpaused): continuous 50 Hz stepping for 3 s, <10 mm drift, 0 falls
    s_live = HarnessSession("EmptyEnv", tmp_path / "c3_unpaused", paused=False, ignore_step_budget=True)
    try:
        obs = s_live.observe()
        rec = s_live.execute(
            {
                "duration_s": 0.8,
                "hands": {
                    "right": {
                        "frame": "O",
                        "waypoints": [{"pos": [0.28, -0.18, 0.92], "orientation": "inward"}],
                        "grip": "closed",
                        "grip_at": "end",
                    }
                },
                "wait_s": 0.3,
            },
            observation_id=obs["observation_id"],
        )
        assert rec["status"] == "ok" and rec["fell"] is False

        # Sleep 3.0 s while background owner thread continuously holds pose at 50 Hz
        time.sleep(3.0)
        obs_after = s_live.observe()
        stats = s_live.get_idle_stats()
        assert obs_after["upright"] is True and obs_after["fell"] is False
        assert stats["idle_ticks"] >= 100, f"Expected >=100 idle ticks in 3s, got {stats['idle_ticks']}"
        assert stats["idle_max_pelvis_drift_m"] < 0.010, f"Pelvis drift {stats['idle_max_pelvis_drift_m']*1000:.2f} mm >= 10 mm"
        assert stats["idle_max_palm_drift_m"] < 0.010, f"Palm drift {stats['idle_max_palm_drift_m']*1000:.2f} mm >= 10 mm"
        assert stats["idle_grip_drop"] is False
    finally:
        s_live.close()


@pytest.mark.skipif(not _HAS_LOCOMANILAB, reason="Native LocoManiLab / MuJoCo / ONNX runtime unavailable")
def test_native_contract_4_canary_zero_leakage(tmp_path: Path) -> None:
    """Contract 4: Secret canary in private record_dir files never leaks into workspace, MCP, or logs."""
    from harness.session import HarnessSession

    canary = "S0_SECRET_CANARY_ALPHA_77492"
    rec_dir = tmp_path / "c4_private_record"
    ws_dir = tmp_path / "c4_empty_workspace"
    ws_dir.mkdir(parents=True, exist_ok=True)

    session = HarnessSession("EmptyEnv", rec_dir, paused=True, ignore_step_budget=True)
    # Plant secret canary inside private scene_targets.json & benchmark_result.json
    (rec_dir / "scene_targets.json").write_text(
        json.dumps({"canary": canary, "target_pos": [1.0, 2.0, 3.0]}), encoding="utf-8"
    )
    (rec_dir / "benchmark_result.json").write_text(
        json.dumps({"canary": canary, "success": False}), encoding="utf-8"
    )

    broker = RobotBroker(session, rec_dir, max_calls=10, extra_forbidden_tokens=(canary,))
    sock_path = broker.start()
    try:
        client = UnixHTTPBrokerClient(sock_path)
        handler = MCPServerHandler(client)

        r_obs = handler.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "robot_observe", "arguments": {}}}
        )
        assert r_obs is not None
        obs_text = r_obs["result"]["content"][0]["text"]
        obs_id = json.loads(obs_text)["observation_id"]

        r_perc = handler.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "robot_perceive",
                    "arguments": {"observation_id": obs_id, "points": [{"label": "floor", "x": 500, "y": 750}]},
                },
            }
        )
        r_exec = handler.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "robot_execute",
                    "arguments": {"observation_id": obs_id, "command": {"wait_s": 0.4}},
                },
            }
        )
        r_fin = handler.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "robot_finish",
                    "arguments": {"status": "failed", "summary": "sandbox check complete"},
                },
            }
        )

        # Assert zero canary leakage across all MCP responses, empty workspace, and agent_turns.jsonl
        for resp in (r_obs, r_perc, r_exec, r_fin):
            serialized = json.dumps(resp)
            assert canary not in serialized
            assert str(rec_dir) not in serialized
            assert "scene_targets" not in serialized

        assert list(ws_dir.iterdir()) == []
        turns_text = (rec_dir / "agent_turns.jsonl").read_text(encoding="utf-8")
        assert canary not in turns_text
        assert str(rec_dir) not in turns_text
    finally:
        broker.stop()
        session.close()


@pytest.mark.skipif(not _HAS_LOCOMANILAB, reason="Native LocoManiLab / MuJoCo / ONNX runtime unavailable")
def test_native_contract_5_target_resolution_telemetry_schema_and_budget(tmp_path: Path) -> None:
    """Contract 5 (Findings #2, #3, #11, #12, #15): target_joint resolution, mandatory NPZ schema, hand sat, budget."""
    from harness.env_adapter import NativeLocoManiLabEnv
    from harness.session import HarnessSession

    # 1. Articulated task resolves target_joint subtree (NOT unrelated freejoint kitchen clutter!)
    env_drawer = NativeLocoManiLabEnv(
        "IThorKitchenOpenDrawer_scene13", tmp_path / "c5_drawer", ignore_step_budget=False
    )
    try:
        st = json.loads((tmp_path / "c5_drawer" / "scene_targets.json").read_text(encoding="utf-8"))
        assert st["is_navigation_only"] is False
        assert st["target_joint"] is not None
        assert len(st["target_body_names"]) >= 1
        assert len(st["target_geom_names"]) >= 1
        # Must NOT include unrelated freejoint clutter bodies in _target_body_ids
        free_bids = {o["body_id"] for o in env_drawer._movable_objects}
        assert len(env_drawer._target_body_ids & free_bids) == 0
    finally:
        env_drawer.close()

    # 2. Session produces full mandatory exec_50hz.npz schema + separate body/hand torque sat + public budget
    rec_dir = tmp_path / "c5_empty_schema"
    sess = HarnessSession("EmptyEnv", rec_dir, paused=True, ignore_step_budget=False)
    try:
        obs = sess.observe()
        assert "sim_time_budget_s" in obs
        assert "sim_time_remaining_s" in obs
        assert "steps_remaining" in obs
        rec = sess.execute({"wait_s": 0.3}, observation_id=obs["observation_id"])
        assert rec["status"] == "ok"
        assert "sim_time_budget_s" in rec and "steps_remaining" in rec
    finally:
        sess.close()

    with np.load(rec_dir / "exec_50hz.npz", allow_pickle=False) as d:
        for k in MANDATORY_EXEC_NPZ_KEYS:
            assert k in d.files, f"Missing mandatory key {k} in native exec_50hz.npz"
        assert d["time_s"].shape[0] >= 10
        assert d["vis_measured"][0] is np.bool_(True)
        assert not np.any(d["vis_in_fov"][~d["vis_measured"]])
        assert not np.any(d["vis_los_clear"][~d["vis_measured"]])
        assert d["hand_torque_sat_frac"].shape == d["torque_sat_frac"].shape


def test_recheck_p1_fixes_schema_stale_export_paths_and_palm_drift(tmp_path: Path) -> None:
    """Regression tests for the 4 re-check P1 findings."""
    from harness.broker import RobotBroker
    from harness.cli import evaluate_b1_empty_gates
    from harness.verifier import audit_rua_export, export_rua_sft, verify_episode

    # 1. Deleting raw_action_29 or max_torque_ratio MUST fail V0 and block export
    ep_drop = _write_synthetic_episode(
        tmp_path / "ep_drop_safety_arrays",
        drop_npz_keys=("raw_action_29", "max_torque_ratio"),
    )
    v_drop = verify_episode(ep_drop, run_v5=True)
    assert v_drop["V0"]["passed"] is False
    assert v_drop["passed_eval"] is False
    assert v_drop["passed_rua_sft"] is False
    exp_drop = export_rua_sft([ep_drop], tmp_path / "drop_out.jsonl")
    assert exp_drop["exported_count"] == 0

    # 2. Export MUST revalidate current source artifacts even when stale verdict.json passed
    ep_stale = _write_synthetic_episode(tmp_path / "ep_stale_verdict")
    v_stale = verify_episode(ep_stale, run_v5=True)
    assert v_stale["passed_rua_sft"] is True
    (ep_stale / "exec_50hz.npz").unlink()
    exp_stale = export_rua_sft([ep_stale], tmp_path / "stale_out.jsonl")
    assert exp_stale["exported_count"] == 0
    assert len(exp_stale["skipped"]) == 1

    # 3. Generic host paths (including file:/// and colon-prefixed paths) MUST fail V0, audit, and broker redaction
    for bad_path in (
        "/mnt/private_run/scores.json",
        "/workspace/private_run/scores.json",
        "/etc/private_scores.json",
        "file:///tmp/private_run/scores.json",
        "path:/mnt/private_run/scores.json",
    ):
        ep_path = _write_synthetic_episode(
            tmp_path / f"ep_path_{abs(hash(bad_path)) % 100000}",
            poison_turn_text=f"leaked {bad_path}",
        )
        v_path = verify_episode(ep_path)
        assert v_path["V0"]["passed"] is False, f"V0 failed to catch {bad_path}"
        assert v_path["passed_rua_sft"] is False

        poison_jsonl = tmp_path / f"poison_{abs(hash(bad_path)) % 100000}.jsonl"
        poison_jsonl.write_text(json.dumps({"text": f"saw {bad_path}"}) + "\n", encoding="utf-8")
        aud = audit_rua_export(poison_jsonl)
        assert aud["passed"] is False, f"audit failed to catch {bad_path}"

    broker = RobotBroker(_FakeSession(), tmp_path / "broker_rec")
    redacted = broker._sanitize_str(
        "path:/mnt/private_run/scores.json and file:///tmp/private_run/scores.json and image/jpeg and media/ep_1/t.jpg"
    )
    assert "/mnt/private_run/scores.json" not in redacted
    assert "file:///tmp/private_run/scores.json" not in redacted
    assert "image/jpeg" in redacted
    assert "media/ep_1/t.jpg" in redacted

    # 4. B1 evaluate_b1_empty_gates MUST fail when idle palm drift exceeds 10 mm
    b1_pass = {
        "4_unpaused_standing_raised_hold": {
            "status": "ok",
            "fell": False,
            "torque_sat_pct": 0.0,
            "self_coll_pct": 0.0,
            "hold_seconds_requested": 60.0,
            "idle_ticks": 3000,
            "idle_pelvis_drift_30s_mm": 0.9,
            "idle_pelvis_drift_60s_mm": 0.9,
            "idle_pelvis_drift_mm": 0.9,
            "idle_palm_drift_30s_mm": 1.5,
            "idle_palm_drift_60s_mm": 1.6,
            "idle_palm_drift_mm": 1.6,
            "idle_grip_drop": False,
        }
    }
    assert evaluate_b1_empty_gates(b1_pass) is True
    b1_bad_palm = json.loads(json.dumps(b1_pass))
    b1_bad_palm["4_unpaused_standing_raised_hold"]["idle_palm_drift_30s_mm"] = 500.0
    b1_bad_palm["4_unpaused_standing_raised_hold"]["idle_palm_drift_60s_mm"] = 500.0
    b1_bad_palm["4_unpaused_standing_raised_hold"]["idle_palm_drift_mm"] = 500.0
    assert evaluate_b1_empty_gates(b1_bad_palm) is False
    assert b1_bad_palm["4_unpaused_standing_raised_hold"]["passed"] is False


def test_offline_regression_unpaused_video_save_outside_owner_timeout(tmp_path: Path) -> None:
    """Video encoding runs on caller thread after owner teardown so --unpaused --record-video never drops final_score."""
    import threading

    sess, _env = _make_mock_session(tmp_path / "unpaused_vid")
    sess.paused = False
    sess.record_video = True
    sess._video_frames = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(3)]

    video_thread_id: list[int] = []
    orig_save = sess._save_video_if_recorded

    def _wrapped_save():
        video_thread_id.append(threading.get_ident())
        return orig_save()

    sess._save_video_if_recorded = _wrapped_save  # type: ignore[method-assign]

    def _owner_worker() -> None:
        while not sess._stop_event.is_set():
            try:
                req = sess._cmd_queue.get(timeout=0.05)
            except Exception:
                continue
            if req is None:
                break
            try:
                req.result = req.fn()
            except BaseException as exc:
                req.error = exc
            finally:
                req.event.set()

    owner = threading.Thread(target=_owner_worker, daemon=True)
    sess._owner_thread = owner
    owner.start()

    score = sess.close()
    assert isinstance(score, dict) and "success" in score
    assert video_thread_id == [threading.get_ident()]
    assert (sess.record_dir / "exec_50hz.npz").is_file()
    assert any(
        (sess.record_dir / fn).is_file() and (sess.record_dir / fn).stat().st_size > 0
        for fn in ("rollout.mp4", "rollout.webp")
    )

