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
        "import harness.semantic_judge\n"
        "import harness.task_suites\n"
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
    for mode in ("open", "relaxed", "closed", "power", "pinch", "lateral"):
        ql = get_dex3_preset(mode, "left")
        qr = get_dex3_preset(mode, "right")
        assert ql.shape == (7,) and qr.shape == (7,)
        assert np.allclose(ql, -qr)  # exact sign mirror between left & right Dex3 hands
    assert DEX3_PRESETS["closed"] == DEX3_PRESETS["power"]
    assert float(get_dex3_preset("relaxed", "left")[1]) > 0.5
    assert float(get_dex3_preset("relaxed", "left")[2]) > 0.8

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


# ===========================================================================
# PART C: WAVE 0 SEMANTIC VERIFICATION, HINDSIGHT & BATCH HARNESS CONTRACTS
# ===========================================================================


def _write_wave0_episode(
    ep_dir: Path,
    *,
    task_id: str,
    prompt: str,
    scene_init: dict[str, Any],
    scene_final: dict[str, Any],
    native_success: bool = False,
    reported_status: str = "success",
    n_ticks: int = 100,
    max_steps: int = 500,
    max_calls: int = 20,
    calls_used: int = 8,
    dead_time_static: bool = False,
    hand_object_contact: np.ndarray | None = None,
    hand_semantic_contact: np.ndarray | None = None,
    target_speed_mps: np.ndarray | None = None,
    target_disp_m: np.ndarray | None = None,
    semantic_target_disp_m: np.ndarray | None = None,
    is_idle: np.ndarray | None = None,
    final_tail_metrics: dict[str, Any] | None = None,
    cached_judge: dict[str, Any] | None = None,
    pelvis_xy_end: tuple[float, float] = (0.0, 0.0),
) -> Path:
    ep_dir.mkdir(parents=True, exist_ok=True)
    n = int(n_ticks)
    t = np.arange(n, dtype=np.float64) * 0.02
    q = np.zeros((n, 29), dtype=np.float32)
    raw = np.sin(np.linspace(0.0, 2.0, n))[:, None].astype(np.float32) * np.ones(
        (1, 29), dtype=np.float32
    ) * 0.05

    l2 = np.zeros((n, 6, 7), dtype=np.float32)
    l2[:, :, 3] = 1.0
    if not dead_time_static:
        l2[:, 0, 0] = np.linspace(0.0, float(pelvis_xy_end[0]) or 0.35, n)
        l2[:, 0, 1] = np.linspace(0.0, float(pelvis_xy_end[1]), n)
        l2[:, 3, 0] = np.linspace(0.0, 0.45, n)
    else:
        l2[:, 0, 0] = float(pelvis_xy_end[0])
        l2[:, 0, 1] = float(pelvis_xy_end[1])

    h_obj = (
        hand_object_contact
        if hand_object_contact is not None
        else np.zeros(n, dtype=np.bool_)
    )
    h_sem = (
        hand_semantic_contact
        if hand_semantic_contact is not None
        else h_obj.copy()
    )
    spd = (
        target_speed_mps
        if target_speed_mps is not None
        else np.full(n, 0.01, dtype=np.float32)
    )
    disp = (
        target_disp_m
        if target_disp_m is not None
        else np.linspace(0.0, 0.2, n, dtype=np.float32)
    )
    v_meas = np.zeros(n, dtype=np.bool_)
    v_meas[::5] = True
    v_fov = v_meas.copy()
    v_los = v_meas.copy()

    npz_kwargs: dict[str, Any] = dict(
        time_s=t,
        sim_time_s=t,
        wall_time_s=t,
        qpos=q,
        qvel=q,
        q_meas_29=q,
        qd_meas_29=q,
        q_des_29=q,
        raw_action_29=raw,
        hand_cmd_14=np.zeros((n, 14), dtype=np.float32),
        hand_meas_14=np.zeros((n, 14), dtype=np.float32),
        l1_nominal_kp=l2,
        l2_dispatched_kp=l2,
        l2_measured_kp=l2,
        l1_sparse5_pos_W=l2[:, :, :3].copy(),
        l2_ref_kp_W=l2,
        meas_sparse5_pos_W=l2[:, :, :3].copy(),
        torque_sat_frac=np.zeros(n, dtype=np.float32),
        max_torque_ratio=np.full(n, 0.4, dtype=np.float32),
        hand_torque_sat_frac=np.zeros(n, dtype=np.float32),
        max_hand_torque_ratio=np.full(n, 0.2, dtype=np.float32),
        self_collision=np.zeros(n, dtype=np.bool_),
        pelvis_z=np.full(n, 0.74, dtype=np.float32),
        upright_cos=np.full(n, 0.99, dtype=np.float32),
        hand_obj_contact_left=np.zeros(n, dtype=np.bool_),
        hand_obj_contact_right=h_obj,
        hand_object_contact=h_obj,
        hand_semantic_target_contact=h_sem,
        object_max_speed_mps=spd,
        target_speed_mps=spd,
        target_disp_m=disp,
        is_idle=(is_idle if is_idle is not None else np.zeros(n, dtype=np.bool_)),
        vis_measured=v_meas,
        vis_in_fov=v_fov,
        vis_los_clear=v_los,
        idle_ticks=np.array(0, dtype=np.int64),
        idle_max_pelvis_drift_m=np.array(0.0, dtype=np.float32),
        idle_max_palm_drift_m=np.array(0.0, dtype=np.float32),
        idle_grip_drop=np.array(False, dtype=np.bool_),
    )
    if semantic_target_disp_m is not None:
        npz_kwargs["semantic_target_disp_m"] = semantic_target_disp_m
    np.savez_compressed(ep_dir / "exec_50hz.npz", **npz_kwargs)

    (ep_dir / "scene_targets.json").write_text(json.dumps(scene_init, indent=2), encoding="utf-8")
    (ep_dir / "scene_targets_final.json").write_text(
        json.dumps(scene_final, indent=2), encoding="utf-8"
    )

    bench: dict[str, Any] = {
        "task_id": task_id,
        "env": task_id.split("_scene")[0],
        "steps": n,
        "max_steps": max_steps,
        "effective_max_steps": max_steps,
        "step_budget_multiplier": 1.0,
        "genuine_min_steps": 20,
        "success": native_success,
        "achieved_success": native_success,
        "achieved_success_at_1x": native_success,
        "first_success_step_at_1x": 50 if native_success else None,
        "genuine": native_success,
        "first_success_step": 50 if native_success else None,
        "upright": True,
        "final_pelvis_z": 0.74,
        "final_upright_cos": 0.99,
    }
    if final_tail_metrics is not None:
        bench["final_tail_metrics"] = final_tail_metrics
    (ep_dir / "benchmark_result.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")

    from harness.verifier import REQUIRED_PROVENANCE

    prov = dict(REQUIRED_PROVENANCE)
    ep_meta = {
        "task_id": task_id,
        "task_prompt": prompt,
        "seed": 0,
        "episode": 0,
        "paused": True,
        "model": "gpt-6.2-sol",
        "max_calls": max_calls,
        "calls_used": calls_used,
        "finish_report": {"status": reported_status, "summary": "Completed task."},
        "idle_stats": {
            "idle_ticks": 0,
            "idle_max_pelvis_drift_m": 0.0,
            "idle_max_palm_drift_m": 0.0,
            "idle_grip_drop": False,
        },
        **prov,
    }
    (ep_dir / "episode.json").write_text(json.dumps(ep_meta, indent=2), encoding="utf-8")

    tdir = ep_dir / "turn_images"
    tdir.mkdir(parents=True, exist_ok=True)
    dummy_img = Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8), mode="RGB")
    dummy_img.save(tdir / "turn_001.jpg", format="JPEG")
    dummy_img.save(tdir / "turn_002.jpg", format="JPEG")

    turns = [
        {
            "turn_index": 1,
            "op": "observe",
            "request": {},
            "response": {"status": "ok", "observation_id": "obs_0001", "task_prompt": prompt},
            "image_rel_path": "turn_images/turn_001.jpg",
            **prov,
        },
        {
            "turn_index": 2,
            "op": "execute",
            "request": {"observation_id": "obs_0001", "command": {"wait_s": 0.5}},
            "response": {"status": "ok", "observation": {"observation_id": "obs_0002", "task_prompt": prompt}},
            "image_rel_path": "turn_images/turn_002.jpg",
            **prov,
        },
        {
            "turn_index": 3,
            "op": "finish",
            "request": {"status": reported_status, "summary": "done"},
            "response": {"status": "ok", "finished": True},
            "image_rel_path": None,
            **prov,
        },
    ]
    with (ep_dir / "agent_turns.jsonl").open("w", encoding="utf-8") as f:
        for row in turns:
            f.write(json.dumps(row) + "\n")

    if cached_judge is not None:
        from harness.semantic_judge import compute_judge_cache_fingerprint

        montage_p = ep_dir / "audit_keyframes.jpg"
        if not montage_p.is_file():
            dummy_img.save(montage_p, format="JPEG")
        cj = dict(cached_judge)
        if "cache_fingerprint" not in cj and str(cj.get("status", "")).lower() in ("ok", "evaluated"):
            fp, msha = compute_judge_cache_fingerprint(
                prompt or task_id,
                montage_p,
                model=str(cj.get("model", "gpt-6.1-sol")),
                reasoning_effort=str(cj.get("reasoning_effort", "high")),
            )
            cj["cache_fingerprint"] = fp
            cj["montage_sha256"] = msha
            cj.setdefault("task_prompt", prompt or task_id)
        (ep_dir / "semantic_judge.json").write_text(
            json.dumps(cj, indent=2), encoding="utf-8"
        )
    return ep_dir


def test_wave0_sibling_fridge_door_semantic_pass_and_fail_closed(tmp_path: Path) -> None:
    """Sibling fridge door open: V1=False, physics_functional_ok=True, PASS w/ judge PASS, fail-closed w/o judge."""
    from harness.verifier import verify_episode

    left_j = "refrigerator_14a808d19515703c7e4cc20a5049143a_1_6_0_Mesh93c90bee1_3"
    right_j = "refrigerator_14a808d19515703c7e4cc20a5049143a_1_8_0_Mesh823b96661_4"
    scene_init = {
        "task_id": "IThorKitchenOpenFridge_scene13",
        "env": "IThorKitchenOpenFridge",
        "is_navigation_only": False,
        "target_joint": left_j,
        "target_disp_is_angular": True,
        "target_body_names": ["refrigerator_14a808d19515703c7e4cc20a5049143a_1_6_0"],
        "target_geom_names": ["fridge_left_g0"],
        "dest_body_names": [],
        "dest_geom_names": [],
        "target_fixture_joints": {
            left_j: {"qpos": 0.0, "range": [0.0, 1.57], "jnt_type": "hinge"},
            right_j: {"qpos": 0.0, "range": [-1.57, 0.0], "jnt_type": "hinge"},
        },
        "articulated_joints": {left_j: 0.0, right_j: 0.0},
    }
    scene_final = {
        **scene_init,
        "target_fixture_joints": {
            left_j: {"qpos": 0.0, "range": [0.0, 1.57], "jnt_type": "hinge"},
            right_j: {"qpos": -0.65, "range": [-1.57, 0.0], "jnt_type": "hinge"},
        },
        "articulated_joints": {left_j: 0.0, right_j: -0.65},
    }
    h_obj = np.zeros(100, dtype=np.bool_)  # left door untouched
    h_sem = np.zeros(100, dtype=np.bool_)
    h_sem[25:55] = True  # right door touched via semantic target geoms
    tail_metrics = {
        "tail_max_target_speed_mps": 0.01,
        "final_target_on_floor": False,
        "final_receptacle_upright_cos": None,
        "final_hand_target_contact": False,
        "peak_fixture_joint_qpos": {left_j: 0.0, right_j: 0.68},
    }

    # 1. Fail-closed when VLM judge skipped
    ep_skip = _write_wave0_episode(
        tmp_path / "fridge_skip",
        task_id="IThorKitchenOpenFridge_scene13",
        prompt="open the fridge door in front of you",
        scene_init=scene_init,
        scene_final=scene_final,
        native_success=False,
        hand_object_contact=h_obj,
        hand_semantic_contact=h_sem,
        target_disp_m=np.zeros(100, dtype=np.float32),
        final_tail_metrics=tail_metrics,
        cached_judge=None,
    )
    v_skip = verify_episode(ep_skip, run_vlm_judge=False)
    assert v_skip["V1"]["passed"] is False
    assert v_skip["V1_semantic"]["physics_functional_ok"] is True
    assert v_skip["V1_semantic"]["final_stable_ok"] is True
    assert v_skip["V1_semantic"]["vlm_status"] == "skipped"
    assert v_skip["V1_semantic"]["passed"] is False
    assert v_skip["passed_semantic_eval"] is False

    # 2. Fail-closed when VLM judge returns FAIL
    ep_fail = _write_wave0_episode(
        tmp_path / "fridge_vlm_fail",
        task_id="IThorKitchenOpenFridge_scene13",
        prompt="open the fridge door in front of you",
        scene_init=scene_init,
        scene_final=scene_final,
        native_success=False,
        hand_object_contact=h_obj,
        hand_semantic_contact=h_sem,
        target_disp_m=np.zeros(100, dtype=np.float32),
        final_tail_metrics=tail_metrics,
        cached_judge={
            "status": "evaluated",
            "verdict": "FAIL",
            "confidence": 0.9,
            "reason": "Door barely ajar",
            "observed_subtask": "touched fridge",
            "hindsight_label": "",
        },
    )
    v_fail = verify_episode(ep_fail)
    assert v_fail["V1_semantic"]["passed"] is False
    assert v_fail["passed_semantic_eval"] is False

    # 3. PASS when VLM judge returns PASS (while native V1 stays False!)
    sem_disp = np.zeros(100, dtype=np.float32)
    sem_disp[28:] = np.linspace(0.05, 0.65, 72, dtype=np.float32)
    ep_pass = _write_wave0_episode(
        tmp_path / "fridge_pass",
        task_id="IThorKitchenOpenFridge_scene13",
        prompt="open the fridge door in front of you",
        scene_init=scene_init,
        scene_final=scene_final,
        native_success=False,
        hand_object_contact=h_obj,
        hand_semantic_contact=h_sem,
        target_disp_m=np.zeros(100, dtype=np.float32),
        semantic_target_disp_m=sem_disp,
        final_tail_metrics=tail_metrics,
        cached_judge={
            "status": "evaluated",
            "verdict": "PASS",
            "confidence": 0.95,
            "reason": "Right fridge door clearly opened and stable.",
            "observed_subtask": "opened right fridge door",
            "hindsight_label": "",
        },
    )
    v_pass = verify_episode(ep_pass)
    assert v_pass["V1"]["passed"] is False
    assert v_pass["passed_eval"] is False
    assert v_pass["V1_semantic"]["physics_functional_ok"] is True
    assert v_pass["V1_semantic"]["final_stable_ok"] is True
    assert v_pass["V1_semantic"]["passed"] is True
    assert v_pass["V2_semantic"]["passed"] is True
    assert v_pass["V4_semantic"]["passed"] is True
    assert v_pass["passed_semantic_eval"] is True
    assert v_pass["passed_semantic_sft"] is True
    assert v_pass["V_quality"]["tier"] == "Tier-A"


def test_wave0_adversarial_counterexamples_rejected(tmp_path: Path) -> None:
    """Reject mid-air drop, knocked-off-desk, tilted receptacle, and untouched target even if VLM says PASS."""
    from harness.verifier import verify_episode

    pass_judge = {
        "status": "evaluated",
        "verdict": "PASS",
        "confidence": 0.99,
        "reason": "mocked pass",
        "observed_subtask": "placed can",
        "hindsight_label": "",
    }
    base_init = {
        "task_id": "IThorBedroomApproachDeskAndPutCanInBasket_scene329",
        "env": "IThorBedroomApproachDeskAndPutCanInBasket",
        "is_navigation_only": False,
        "target_joint": None,
        "target_disp_is_angular": False,
        "target_body_names": ["item_main"],
        "dest_body_names": ["receptacle_main"],
        "task_objects": {
            "item": {
                "role": "source",
                "body_name": "item_main",
                "pos_w": [-0.15, 0.63, 0.68],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "upright_cos": 1.0,
                "on_floor": False,
            },
            "receptacle": {
                "role": "receptacle",
                "body_name": "receptacle_main",
                "pos_w": [-0.39, 0.63, 0.62],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "upright_cos": 1.0,
                "on_floor": False,
            },
        },
    }
    good_final = {
        **base_init,
        "task_objects": {
            "item": {
                "role": "source",
                "body_name": "item_main",
                "pos_w": [-0.38, 0.64, 0.66],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "upright_cos": 1.0,
                "on_floor": False,
            },
            "receptacle": {
                "role": "receptacle",
                "body_name": "receptacle_main",
                "pos_w": [-0.39, 0.63, 0.62],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "upright_cos": 1.0,
                "on_floor": False,
            },
        },
    }
    h_contact = np.zeros(100, dtype=np.bool_)
    h_contact[25:50] = True

    # 1. Mid-air high-speed drop (tail speed = 0.45 m/s >= 0.08 m/s)
    ep_midair = _write_wave0_episode(
        tmp_path / "adv_midair",
        task_id="IThorBedroomApproachDeskAndPutCanInBasket_scene329",
        prompt="walk to the desk and put the can in the basket",
        scene_init=base_init,
        scene_final=good_final,
        hand_object_contact=h_contact,
        final_tail_metrics={
            "tail_max_target_speed_mps": 0.45,
            "final_target_on_floor": False,
            "final_receptacle_upright_cos": 0.99,
            "final_hand_target_contact": False,
            "peak_fixture_joint_qpos": {},
        },
        cached_judge=pass_judge,
    )
    v_midair = verify_episode(ep_midair)
    assert v_midair["V1_semantic"]["final_stable_ok"] is False
    assert v_midair["V1_semantic"]["passed"] is False

    # 2. Knocked off desk onto floor
    floor_final = json.loads(json.dumps(good_final))
    floor_final["task_objects"]["item"]["pos_w"] = [-0.38, 0.64, 0.04]
    floor_final["task_objects"]["item"]["on_floor"] = True
    ep_floor = _write_wave0_episode(
        tmp_path / "adv_floor",
        task_id="IThorBedroomApproachDeskAndPutCanInBasket_scene329",
        prompt="walk to the desk and put the can in the basket",
        scene_init=base_init,
        scene_final=floor_final,
        hand_object_contact=h_contact,
        final_tail_metrics={
            "tail_max_target_speed_mps": 0.01,
            "final_target_on_floor": True,
            "final_receptacle_upright_cos": 0.99,
            "final_hand_target_contact": False,
            "peak_fixture_joint_qpos": {},
        },
        cached_judge=pass_judge,
    )
    v_floor = verify_episode(ep_floor)
    assert v_floor["V1_semantic"]["final_stable_ok"] is False
    assert v_floor["V1_semantic"]["physics_functional_ok"] is False
    assert v_floor["V1_semantic"]["passed"] is False

    # 3. Tilted receptacle (upright_cos = 0.50 < 0.85)
    tilt_final = json.loads(json.dumps(good_final))
    tilt_final["task_objects"]["receptacle"]["upright_cos"] = 0.50
    ep_tilt = _write_wave0_episode(
        tmp_path / "adv_tilt",
        task_id="IThorBedroomApproachDeskAndPutCanInBasket_scene329",
        prompt="walk to the desk and put the can in the basket",
        scene_init=base_init,
        scene_final=tilt_final,
        hand_object_contact=h_contact,
        final_tail_metrics={
            "tail_max_target_speed_mps": 0.01,
            "final_target_on_floor": False,
            "final_receptacle_upright_cos": 0.50,
            "final_hand_target_contact": False,
            "peak_fixture_joint_qpos": {},
        },
        cached_judge=pass_judge,
    )
    v_tilt = verify_episode(ep_tilt)
    assert v_tilt["V1_semantic"]["final_stable_ok"] is False
    assert v_tilt["V1_semantic"]["physics_functional_ok"] is False
    assert v_tilt["V1_semantic"]["passed"] is False

    # 4. Wrong / untouched object (0 contact ticks + zero displacement)
    ep_untouched = _write_wave0_episode(
        tmp_path / "adv_untouched",
        task_id="IThorBedroomApproachDeskAndPutCanInBasket_scene329",
        prompt="walk to the desk and put the can in the basket",
        scene_init=base_init,
        scene_final=base_init,
        hand_object_contact=np.zeros(100, dtype=np.bool_),
        hand_semantic_contact=np.zeros(100, dtype=np.bool_),
        target_disp_m=np.zeros(100, dtype=np.float32),
        final_tail_metrics={
            "tail_max_target_speed_mps": 0.0,
            "final_target_on_floor": False,
            "final_receptacle_upright_cos": 1.0,
            "final_hand_target_contact": False,
            "peak_fixture_joint_qpos": {},
        },
        cached_judge=pass_judge,
    )
    v_untouched = verify_episode(ep_untouched)
    assert v_untouched["V1_semantic"]["physics_functional_ok"] is False
    assert v_untouched["V2_semantic"]["passed"] is False
    assert v_untouched["passed_semantic_eval"] is False


def test_wave0_hindsight_segregation_and_export_modes(tmp_path: Path) -> None:
    """Hindsight-admitted failed episode is EXCLUDED from semantic export and INCLUDED in hindsight export (0 leaks)."""
    from harness.verifier import audit_rua_export, export_rua_sft, verify_episode

    scene_init = {
        "task_id": "IThorKitchenOpenDrawerTakeApple_scene13",
        "env": "IThorKitchenOpenDrawerTakeApple",
        "is_navigation_only": False,
        "target_joint": "drawer_008c0c0a7bc73471bf35f5fb3a98c586_1_1_0_joint_0",
        "target_disp_is_angular": False,
        "target_body_names": ["drawer_008c0c0a7bc73471bf35f5fb3a98c586_1_1_0"],
        "dest_body_names": [],
        "target_fixture_joints": {
            "drawer_008c0c0a7bc73471bf35f5fb3a98c586_1_1_0_joint_0": {
                "qpos": 0.0,
                "range": [0.0, 0.35],
                "jnt_type": "slide",
            }
        },
        "task_objects": {
            "apple": {
                "role": "source",
                "body_name": "apple_main",
                "pos_w": [0.5, 0.2, 0.72],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "upright_cos": 1.0,
                "on_floor": False,
            }
        },
    }
    # Drawer opened cleanly, but apple was NOT taken out -> main task FAIL, hindsight subtask PASS!
    scene_final_hs = json.loads(json.dumps(scene_init))
    scene_final_hs["target_fixture_joints"][
        "drawer_008c0c0a7bc73471bf35f5fb3a98c586_1_1_0_joint_0"
    ]["qpos"] = 0.22
    h_contact = np.zeros(100, dtype=np.bool_)
    h_contact[25:55] = True

    ep_hs = _write_wave0_episode(
        tmp_path / "ep_hindsight_only",
        task_id="IThorKitchenOpenDrawerTakeApple_scene13",
        prompt="open the drawer, take out the apple, and place it on the table",
        scene_init=scene_init,
        scene_final=scene_final_hs,
        native_success=False,
        reported_status="failed",
        hand_object_contact=h_contact,
        hand_semantic_contact=h_contact,
        final_tail_metrics={
            "tail_max_target_speed_mps": 0.01,
            "final_target_on_floor": False,
            "final_receptacle_upright_cos": None,
            "final_hand_target_contact": False,
            "peak_fixture_joint_qpos": {
                "drawer_008c0c0a7bc73471bf35f5fb3a98c586_1_1_0_joint_0": 0.22
            },
        },
        cached_judge={
            "status": "evaluated",
            "verdict": "FAIL",
            "confidence": 0.92,
            "reason": "Drawer opened cleanly but apple remained inside.",
            "observed_subtask": "opened the kitchen drawer",
            "hindsight_label": "open the kitchen drawer",
        },
    )

    # Also create a genuine semantic-passing episode
    scene_final_ok = json.loads(json.dumps(scene_final_hs))
    scene_final_ok["task_objects"]["apple"]["pos_w"] = [0.25, 0.15, 0.85]
    ep_sem_ok = _write_wave0_episode(
        tmp_path / "ep_semantic_ok",
        task_id="IThorKitchenOpenDrawerTakeApple_scene13",
        prompt="open the drawer, take out the apple, and place it on the table",
        scene_init=scene_init,
        scene_final=scene_final_ok,
        native_success=False,
        reported_status="success",
        hand_object_contact=h_contact,
        hand_semantic_contact=h_contact,
        final_tail_metrics={
            "tail_max_target_speed_mps": 0.01,
            "final_target_on_floor": False,
            "final_receptacle_upright_cos": None,
            "final_hand_target_contact": False,
            "peak_fixture_joint_qpos": {
                "drawer_008c0c0a7bc73471bf35f5fb3a98c586_1_1_0_joint_0": 0.22
            },
        },
        cached_judge={
            "status": "evaluated",
            "verdict": "PASS",
            "confidence": 0.95,
            "reason": "Drawer opened and apple placed on table stably.",
            "observed_subtask": "opened drawer and placed apple on table",
            "hindsight_label": "",
        },
    )

    v_hs = verify_episode(ep_hs)
    assert v_hs["passed_semantic_sft"] is False
    assert v_hs["hindsight_subtask"]["admitted"] is True
    assert v_hs["hindsight_subtask"]["hindsight_label"] == "open the kitchen drawer"

    v_ok = verify_episode(ep_sem_ok)
    assert v_ok["passed_semantic_sft"] is True
    assert v_ok["hindsight_subtask"]["admitted"] is False

    # Semantic export includes ONLY ep_sem_ok (excludes ep_hs!)
    sem_out = tmp_path / "exports" / "semantic.jsonl"
    res_sem = export_rua_sft([ep_hs, ep_sem_ok], sem_out, mode="semantic")
    assert res_sem["exported_count"] == 1
    assert res_sem["audit"]["passed"] is True
    assert len(res_sem["audit"]["violations"]) == 0
    sem_rec = json.loads(sem_out.read_text(encoding="utf-8").strip())
    assert sem_rec["episode_uid"] == "ep_semantic_ok"
    assert sem_rec["quality_tier"] == "Tier-A"
    assert audit_rua_export(sem_out)["passed"] is True

    # Hindsight export includes ONLY ep_hs (excludes ep_sem_ok!), relabeled cleanly with 0 leaks
    hs_out = tmp_path / "exports" / "hindsight.jsonl"
    res_hs = export_rua_sft([ep_hs, ep_sem_ok], hs_out, mode="hindsight")
    assert res_hs["exported_count"] == 1
    assert res_hs["audit"]["passed"] is True
    assert len(res_hs["audit"]["violations"]) == 0
    hs_rec = json.loads(hs_out.read_text(encoding="utf-8").strip())
    assert hs_rec["episode_uid"] == "ep_hindsight_only"
    assert hs_rec["prompt"] == "open the kitchen drawer"
    assert hs_rec["original_prompt"] == "open the drawer, take out the apple, and place it on the table"
    assert hs_rec["turns"][0]["response"]["task_prompt"] == "open the kitchen drawer"
    assert audit_rua_export(hs_out)["passed"] is True


def test_wave0_canary_leakage_quality_tiers_and_batch_resume(tmp_path: Path) -> None:
    """Private tokens trigger V0/audit rejection; V_quality tiers & run-batch resume helper behave strictly."""
    from harness.cli import should_skip_resume_episode
    from harness.verifier import REQUIRED_PROVENANCE, audit_rua_export, verify_episode

    # 1. Zero-leakage canary for new private tokens
    for tok in ("audit_keyframes.jpg", "semantic_judge", "V1_semantic", "hindsight_subtask"):
        ep_leak = _write_synthetic_episode(
            tmp_path / f"leak_{tok.replace('.', '_')}",
            poison_turn_text=f"saw {tok} inside private state",
        )
        v_leak = verify_episode(ep_leak)
        assert v_leak["V0"]["passed"] is False, f"V0 failed to reject {tok}"

        bad_jsonl = tmp_path / f"bad_{tok.replace('.', '_')}.jsonl"
        bad_jsonl.write_text(
            json.dumps({"provenance": dict(REQUIRED_PROVENANCE), "note": tok}) + "\n",
            encoding="utf-8",
        )
        aud = audit_rua_export(bad_jsonl)
        assert aud["passed"] is False, f"audit_rua_export failed to reject {tok}"

    # 2. V_quality Tier-A / Tier-B / reject classification
    scene_dummy = {
        "task_id": "IThorKitchenLiftEggplant_scene13",
        "env": "IThorKitchenLiftEggplant",
        "is_navigation_only": False,
        "target_joint": None,
        "target_disp_is_angular": False,
        "target_body_names": ["eggplant_main"],
        "dest_body_names": [],
    }
    # Tier-A: active_dead_time_ratio <= 0.50, pure_exec_ratio <= 1.25 (100/500 = 0.2)
    ep_a = _write_wave0_episode(
        tmp_path / "tier_a",
        task_id="IThorKitchenLiftEggplant_scene13",
        prompt="lift the eggplant",
        scene_init=scene_dummy,
        scene_final=scene_dummy,
        n_ticks=100,
        max_steps=500,
        dead_time_static=False,
    )
    assert verify_episode(ep_a)["V_quality"]["tier"] == "Tier-A"
    assert verify_episode(ep_a)["V_quality"]["passed"] is True

    # Tier-B: pure_exec_ratio = 2.0 (400/200), low dead time
    ep_b = _write_wave0_episode(
        tmp_path / "tier_b",
        task_id="IThorKitchenLiftEggplant_scene13",
        prompt="lift the eggplant",
        scene_init=scene_dummy,
        scene_final=scene_dummy,
        n_ticks=400,
        max_steps=200,
        dead_time_static=False,
    )
    vq_b = verify_episode(ep_b)["V_quality"]
    assert vq_b["tier"] == "Tier-B" and vq_b["passed"] is True

    # Reject: high dead time (100% static)
    ep_rej = _write_wave0_episode(
        tmp_path / "tier_rej",
        task_id="IThorKitchenLiftEggplant_scene13",
        prompt="lift the eggplant",
        scene_init=scene_dummy,
        scene_final=scene_dummy,
        n_ticks=100,
        max_steps=500,
        dead_time_static=True,
    )
    vq_r = verify_episode(ep_rej)["V_quality"]
    assert vq_r["tier"] == "reject" and vq_r["passed"] is False

    # 3. run-batch resume helper: skips only clean completed episode.json + valid V0 (+ judge if requested)
    ep_res = tmp_path / "resume_case"
    ep_res.mkdir()
    assert should_skip_resume_episode(ep_res, require_vlm_judge=False) is False

    (ep_res / "episode.json").write_text(
        json.dumps(
            {
                "codex_returncode": 0,
                "codex_error": None,
                "calls_used": 6,
                "max_calls": 20,
                "finish_report": {"status": "success", "summary": "done"},
            }
        ),
        encoding="utf-8",
    )

    # V0 passed, VLM skipped -> skip when judge NOT required, re-run when judge IS required
    (ep_res / "verdict.json").write_text(
        json.dumps(
            {
                "V0": {"passed": True},
                "V1_semantic": {"vlm_status": "skipped", "vlm_verdict": None},
            }
        ),
        encoding="utf-8",
    )
    assert should_skip_resume_episode(ep_res, require_vlm_judge=False) is True
    assert should_skip_resume_episode(ep_res, require_vlm_judge=True) is False

    # V0 passed + VLM evaluated -> skip even when judge IS required
    (ep_res / "verdict.json").write_text(
        json.dumps(
            {
                "V0": {"passed": True},
                "V1_semantic": {"vlm_status": "evaluated", "vlm_verdict": "PASS"},
            }
        ),
        encoding="utf-8",
    )
    assert should_skip_resume_episode(ep_res, require_vlm_judge=True) is True

    # V0 failed -> never skip!
    (ep_res / "verdict.json").write_text(
        json.dumps(
            {
                "V0": {"passed": False},
                "V1_semantic": {"vlm_status": "evaluated", "vlm_verdict": "PASS"},
            }
        ),
        encoding="utf-8",
    )
    assert should_skip_resume_episode(ep_res, require_vlm_judge=False) is False
    assert should_skip_resume_episode(ep_res, require_vlm_judge=True) is False


def test_p1_1_stdin_devnull_on_codex_and_judge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 #1: Both run_codex_episode and run_blind_vlm_judge MUST pass stdin=subprocess.DEVNULL."""
    import subprocess
    from PIL import Image

    import harness.broker as broker_mod
    import harness.semantic_judge as sj_mod

    # 1. Verify run_blind_vlm_judge passes stdin=subprocess.DEVNULL
    montage = tmp_path / "audit_keyframes.jpg"
    Image.fromarray(np.full((64, 64, 3), 100, dtype=np.uint8), mode="RGB").save(montage, format="JPEG")
    judge_calls: list[dict[str, Any]] = []

    def _fake_judge_run(cmd, **kwargs):
        judge_calls.append({"cmd": cmd, "kwargs": kwargs})
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_text(
            json.dumps(
                {
                    "verdict": "PASS",
                    "confidence": 0.91,
                    "reason": "Clean completion.",
                    "observed_subtask": "opened drawer",
                    "hindsight_label": "",
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(sj_mod.subprocess, "run", _fake_judge_run)
    jres = sj_mod.run_blind_vlm_judge(montage, "open the drawer")
    assert len(judge_calls) == 1
    assert judge_calls[0]["kwargs"].get("stdin") == subprocess.DEVNULL
    assert jres["status"] == "ok"
    assert jres["verdict"] == "PASS"
    assert isinstance(jres.get("cache_fingerprint"), str) and len(jres["cache_fingerprint"]) == 64
    assert isinstance(jres.get("montage_sha256"), str) and len(jres["montage_sha256"]) == 64

    # 2. Verify run_codex_episode passes stdin=subprocess.DEVNULL
    import harness.session as sess_mod

    class _MockSession:
        def __init__(self, *args, **kwargs):
            self.task_prompt = "open the drawer"

        def get_idle_stats(self):
            return {"idle_ticks": 0}

        def close(self):
            return {"success": False}

    codex_calls: list[dict[str, Any]] = []

    def _fake_codex_run(cmd, **kwargs):
        codex_calls.append({"cmd": cmd, "kwargs": kwargs})
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(sess_mod, "HarnessSession", _MockSession)
    monkeypatch.setattr(broker_mod.subprocess, "run", _fake_codex_run)
    ep_meta = broker_mod.run_codex_episode("EmptyEnv", tmp_path / "codex_ep")
    assert len(codex_calls) == 1
    assert codex_calls[0]["kwargs"].get("stdin") == subprocess.DEVNULL
    assert ep_meta["codex_returncode"] == 0


def test_p1_2_atomic_staging_and_fingerprinted_judge_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 #2: Failed run-batch retry never reports previous-attempt success; stale judge cache invalidated."""
    import argparse
    import subprocess
    from PIL import Image

    import harness.cli as cli_mod
    from harness.semantic_judge import compute_judge_cache_fingerprint
    from harness.verifier import verify_episode

    # 1. Pre-seed ep_dir with previous-attempt PASS, then simulate failed retry in run-batch
    out_root = tmp_path / "batch_out"
    prev_ep = out_root / "IThorKitchenOpenDrawer_scene13_ep000"
    prev_ep.mkdir(parents=True)
    (prev_ep / "verdict.json").write_text(
        json.dumps(
            {
                "passed_eval": True,
                "passed_rua_sft": True,
                "passed_semantic_eval": True,
                "passed_semantic_sft": True,
                "V0": {"passed": True},
                "V3": {"passed": True, "fell": False},
                "V_quality": {"tier": "Tier-A"},
                "hindsight_subtask": {"admitted": False},
            }
        ),
        encoding="utf-8",
    )
    (prev_ep / "agent_turns.jsonl").write_text('{"turn_index": 1}\n', encoding="utf-8")

    def _fail_retry(cmd, **kwargs):
        assert kwargs.get("stdin") == subprocess.DEVNULL
        rec_idx = cmd.index("--record-dir") + 1
        st_dir = Path(cmd[rec_idx])
        assert st_dir != prev_ep and ".staging_" in st_dir.name
        # Simulate crash partway through (no verdict.json / episode.json)
        (st_dir / "partial.tmp").write_text("boom", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="simulated crash")

    monkeypatch.setattr(cli_mod.subprocess, "run", _fail_retry)
    monkeypatch.setattr(cli_mod, "get_suite_tasks", lambda _s: ["IThorKitchenOpenDrawer_scene13"])

    args = argparse.Namespace(
        suite="wave1_anchor",
        out_dir=str(out_root),
        episodes=1,
        seed=0,
        workers=1,
        step_budget_mult=2.0,
        atomic_max_calls=20,
        composite_max_calls=30,
        model="gpt-6.2-sol",
        reasoning_effort="medium",
        wall_clock_budget_s=60.0,
        unpaused=False,
        record_video=False,
        policy_yaml=str(cli_mod.DEFAULT_POLICY_YAML),
        run_v5=False,
        run_vlm_judge=False,
        judge_model="gpt-6.1-sol",
        judge_reasoning_effort="high",
        resume=False,
    )
    cli_mod._cmd_run_batch(args)
    summary = json.loads((out_root / "eval_summary.json").read_text(encoding="utf-8"))
    row = summary["results"][0]
    assert row["passed_eval"] is False
    assert row["passed_semantic_eval"] is False
    assert row["failure_mode"] == "subprocess_error"
    assert not (prev_ep / "verdict.json").exists()
    assert any(p.name.startswith(".failed_") for p in out_root.iterdir())

    # 2. Fingerprinted judge cache invalidation on montage or prompt change
    scene = {
        "task_id": "IThorKitchenOpenDrawer_scene13",
        "env": "IThorKitchenOpenDrawer",
        "is_navigation_only": False,
        "target_joint": "drawer_j0",
        "target_disp_is_angular": False,
        "target_body_names": ["drawer_body"],
        "dest_body_names": [],
        "target_fixture_joints": {"drawer_j0": {"qpos": 0.0, "range": [0.0, 0.35], "jnt_type": "slide"}},
    }
    scene_f = json.loads(json.dumps(scene))
    scene_f["target_fixture_joints"]["drawer_j0"]["qpos"] = 0.25
    h_c = np.zeros(100, dtype=np.bool_)
    h_c[20:50] = True
    ep_fp = _write_wave0_episode(
        tmp_path / "fp_cache_ep",
        task_id="IThorKitchenOpenDrawer_scene13",
        prompt="open the drawer",
        scene_init=scene,
        scene_final=scene_f,
        hand_object_contact=h_c,
        hand_semantic_contact=h_c,
        final_tail_metrics={"tail_max_target_speed_mps": 0.01, "peak_fixture_joint_qpos": {"drawer_j0": 0.25}},
    )
    montage_p = ep_fp / "audit_keyframes.jpg"
    Image.fromarray(np.full((32, 32, 3), 50, dtype=np.uint8), mode="RGB").save(montage_p, format="JPEG")
    fp, msha = compute_judge_cache_fingerprint(
        "open the drawer", montage_p, model="gpt-6.1-sol", reasoning_effort="high"
    )
    (ep_fp / "semantic_judge.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "verdict": "PASS",
                "confidence": 0.95,
                "reason": "Drawer open.",
                "observed_subtask": "opened drawer",
                "hindsight_label": "",
                "cache_fingerprint": fp,
                "montage_sha256": msha,
                "task_prompt": "open the drawer",
            }
        ),
        encoding="utf-8",
    )
    v_hit = verify_episode(ep_fp, write_verdict=False)
    assert v_hit["V1_semantic"]["vlm_status"] == "cached"
    assert v_hit["V1_semantic"]["passed"] is True

    # Mutate montage image -> cache MUST invalidate
    Image.fromarray(np.full((32, 32, 3), 210, dtype=np.uint8), mode="RGB").save(montage_p, format="JPEG")
    v_stale_img = verify_episode(ep_fp, write_verdict=False)
    assert v_stale_img["V1_semantic"]["vlm_status"] == "skipped"
    assert v_stale_img["V1_semantic"]["passed"] is False

    # Restore montage image, mutate prompt -> cache MUST invalidate
    Image.fromarray(np.full((32, 32, 3), 50, dtype=np.uint8), mode="RGB").save(montage_p, format="JPEG")
    ep_meta = json.loads((ep_fp / "episode.json").read_text(encoding="utf-8"))
    ep_meta["task_prompt"] = "close the drawer"
    (ep_fp / "episode.json").write_text(json.dumps(ep_meta), encoding="utf-8")
    v_stale_prompt = verify_episode(ep_fp, write_verdict=False)
    assert v_stale_prompt["V1_semantic"]["vlm_status"] == "skipped"
    assert v_stale_prompt["V1_semantic"]["passed"] is False


def test_p1_3_strict_resume_and_never_cache_judge_error(tmp_path: Path) -> None:
    """P1 #3: Timed-out/incomplete episodes & status='error' cached judges MUST NOT be skipped or treated as cached."""
    from harness.cli import should_skip_resume_episode
    from harness.verifier import verify_episode

    # 1. verify_episode NEVER treats cached status="error" as cached PASS/FAIL
    scene = {
        "task_id": "IThorKitchenOpenDrawer_scene13",
        "env": "IThorKitchenOpenDrawer",
        "is_navigation_only": False,
        "target_joint": "drawer_j0",
        "target_disp_is_angular": False,
        "target_body_names": ["drawer_body"],
        "dest_body_names": [],
        "target_fixture_joints": {"drawer_j0": {"qpos": 0.0, "range": [0.0, 0.35], "jnt_type": "slide"}},
    }
    scene_f = json.loads(json.dumps(scene))
    scene_f["target_fixture_joints"]["drawer_j0"]["qpos"] = 0.25
    h_c = np.zeros(100, dtype=np.bool_)
    h_c[20:50] = True
    ep_err_judge = _write_wave0_episode(
        tmp_path / "err_judge_ep",
        task_id="IThorKitchenOpenDrawer_scene13",
        prompt="open the drawer",
        scene_init=scene,
        scene_final=scene_f,
        hand_object_contact=h_c,
        hand_semantic_contact=h_c,
        final_tail_metrics={"tail_max_target_speed_mps": 0.01, "peak_fixture_joint_qpos": {"drawer_j0": 0.25}},
        cached_judge={
            "status": "error",
            "verdict": "PASS",
            "confidence": 0.99,
            "reason": "Judge timed out",
        },
    )
    v_err = verify_episode(ep_err_judge, run_vlm_judge=False)
    assert v_err["V1_semantic"]["vlm_status"] == "error"
    assert v_err["V1_semantic"]["vlm_verdict"] is None
    assert v_err["V1_semantic"]["passed"] is False

    # 2. should_skip_resume_episode strict checks
    ep_dir = tmp_path / "resume_strict"
    ep_dir.mkdir()
    (ep_dir / "verdict.json").write_text(
        json.dumps({"V0": {"passed": True}, "V1_semantic": {"vlm_status": "ok", "vlm_verdict": "PASS"}}),
        encoding="utf-8",
    )
    # Missing episode.json -> False
    assert should_skip_resume_episode(ep_dir, require_vlm_judge=False) is False

    # Timed-out / non-zero returncode -> False
    (ep_dir / "episode.json").write_text(
        json.dumps(
            {
                "codex_returncode": 1,
                "codex_error": "TimeoutExpired",
                "calls_used": 5,
                "max_calls": 20,
                "finish_report": {"status": "failed"},
            }
        ),
        encoding="utf-8",
    )
    assert should_skip_resume_episode(ep_dir, require_vlm_judge=False) is False

    # rc=0, no error, but NO finish_report and neither step nor call budget exhausted -> False
    (ep_dir / "episode.json").write_text(
        json.dumps(
            {
                "codex_returncode": 0,
                "codex_error": None,
                "calls_used": 4,
                "max_calls": 20,
                "finish_report": None,
            }
        ),
        encoding="utf-8",
    )
    (ep_dir / "benchmark_result.json").write_text(
        json.dumps({"steps": 100, "max_steps": 500, "effective_max_steps": 1000}),
        encoding="utf-8",
    )
    assert should_skip_resume_episode(ep_dir, require_vlm_judge=False) is False

    # Clean termination via call budget exhaustion -> True
    (ep_dir / "episode.json").write_text(
        json.dumps(
            {
                "codex_returncode": 0,
                "codex_error": "",
                "calls_used": 20,
                "max_calls": 20,
                "finish_report": None,
            }
        ),
        encoding="utf-8",
    )
    assert should_skip_resume_episode(ep_dir, require_vlm_judge=True) is True

    # Cached judge error in verdict -> False when require_vlm_judge=True
    (ep_dir / "verdict.json").write_text(
        json.dumps({"V0": {"passed": True}, "V1_semantic": {"vlm_status": "error", "vlm_verdict": None}}),
        encoding="utf-8",
    )
    assert should_skip_resume_episode(ep_dir, require_vlm_judge=True) is False


def test_p1_4_role_separation_and_holodeck_placemat(tmp_path: Path) -> None:
    """P1 #4: Stationary placemat/support is classified as receptacle, never fails source min_disp."""
    from harness.env_adapter import classify_task_object_roles
    from harness.verifier import verify_episode

    src, dst = classify_task_object_roles(
        ["cup", "placemat"], "pick up the cup from the desk and place it on the placemat"
    )
    assert src == ["cup"] and dst == ["placemat"]

    # Single-object lift task MUST keep basket as source
    src_b, dst_b = classify_task_object_roles(["basket"], "lift the basket off the desk")
    assert src_b == ["basket"] and dst_b == []

    # Substring guard: 'tomato' must not match 'mat'
    src_t, dst_t = classify_task_object_roles(["tomato", "plate"], "put the tomato on the plate")
    assert src_t == ["tomato"] and dst_t == ["plate"]

    # End-to-end HolodeckPlaceCupOnPlacemat (even if legacy task_objects forgot role='receptacle' on placemat)
    scene_init = {
        "task_id": "HolodeckPlaceCupOnPlacemat_scene117",
        "env": "HolodeckPlaceCupOnPlacemat",
        "is_navigation_only": False,
        "target_joint": None,
        "target_disp_is_angular": False,
        "target_body_names": ["cup_main"],
        "dest_body_names": ["placemat_main"],
        "task_objects": {
            "cup": {
                "role": "source",
                "body_name": "cup_main",
                "pos_w": [0.10, 0.20, 0.78],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "upright_cos": 1.0,
                "on_floor": False,
            },
            "placemat": {
                "role": "object",  # intentionally untagged to test semantic_judge role disambiguation too
                "body_name": "placemat_main",
                "pos_w": [0.40, 0.20, 0.75],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "upright_cos": 1.0,
                "on_floor": False,
                "bbox_min_w": [0.25, 0.08, 0.74],
                "bbox_max_w": [0.55, 0.32, 0.76],
            },
        },
    }
    scene_final = json.loads(json.dumps(scene_init))
    # Cup placed cleanly on stationary placemat; placemat moved 0.0 m!
    scene_final["task_objects"]["cup"]["pos_w"] = [0.39, 0.21, 0.79]
    h_c = np.zeros(100, dtype=np.bool_)
    h_c[20:55] = True
    ep = _write_wave0_episode(
        tmp_path / "placemat_ok",
        task_id="HolodeckPlaceCupOnPlacemat_scene117",
        prompt="pick up the cup from the desk and place it on the placemat",
        scene_init=scene_init,
        scene_final=scene_final,
        hand_object_contact=h_c,
        hand_semantic_contact=h_c,
        cached_judge={"status": "ok", "verdict": "PASS", "confidence": 0.96, "reason": "Cup on placemat."},
    )
    v = verify_episode(ep)
    assert v["V1_semantic"]["physics_functional_ok"] is True
    assert v["V1_semantic"]["passed"] is True
    assert v["passed_semantic_eval"] is True


def test_p1_5_destination_containment_and_hybrid_progress(tmp_path: Path) -> None:
    """P1 #5: Untouched apple beside basket fails; cup slid away from sink fails; hybrid requires both joint & dest."""
    from harness.semantic_judge import evaluate_semantic_physics

    # 1. Untouched apple beside basket (0.0 m disp, even though within 10 cm of basket XY) -> MUST FAIL
    apple_init = {
        "task_id": "IThorKitchenAppleIntoBox_scene13",
        "env": "IThorKitchenAppleIntoBox",
        "is_navigation_only": False,
        "target_joint": None,
        "target_disp_is_angular": False,
        "task_objects": {
            "apple": {
                "role": "source",
                "body_name": "apple_main",
                "pos_w": [0.09, 0.0, 0.76],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "upright_cos": 1.0,
                "on_floor": False,
            },
            "basket": {
                "role": "receptacle",
                "body_name": "basket_main",
                "pos_w": [0.0, 0.0, 0.75],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "upright_cos": 1.0,
                "on_floor": False,
                "bbox_min_w": [-0.08, -0.08, 0.72],
                "bbox_max_w": [0.08, 0.08, 0.84],
            },
        },
    }
    res_untouched = evaluate_semantic_physics(
        {"task_prompt": "put the apple in the basket"},
        {"final_pelvis_z": 0.74, "final_upright_cos": 0.99},
        apple_init,
        apple_init,
        None,
    )
    assert res_untouched["physics_functional_ok"] is False

    # 2. Cup slid 0.25 m AWAY from sink dest_regions -> MUST FAIL; moved INTO sink -> MUST PASS
    sink_init = {
        "task_id": "IThorKitchenCupToSink_scene13",
        "env": "IThorKitchenCupToSink",
        "is_navigation_only": False,
        "target_joint": None,
        "target_disp_is_angular": False,
        "dest_regions": [
            {"name": "sink_receptacle", "kind": "receptacle", "bbox_min_w": [0.50, -0.20, 0.70], "bbox_max_w": [0.90, 0.20, 0.90]}
        ],
        "task_objects": {
            "cup": {
                "role": "source",
                "body_name": "cup_main",
                "pos_w": [0.30, 0.0, 0.85],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "upright_cos": 1.0,
                "on_floor": False,
            }
        },
    }
    sink_away = json.loads(json.dumps(sink_init))
    sink_away["task_objects"]["cup"]["pos_w"] = [0.05, 0.0, 0.85]  # slid away from sink
    res_away = evaluate_semantic_physics(
        {"task_prompt": "pick up the cup beside the sink and put it into the sink"},
        {"final_pelvis_z": 0.74, "final_upright_cos": 0.99},
        sink_init,
        sink_away,
        None,
    )
    assert res_away["physics_functional_ok"] is False

    sink_inside = json.loads(json.dumps(sink_init))
    sink_inside["task_objects"]["cup"]["pos_w"] = [0.70, 0.0, 0.76]  # inside sink XY & Z
    res_inside = evaluate_semantic_physics(
        {"task_prompt": "pick up the cup beside the sink and put it into the sink"},
        {"final_pelvis_z": 0.74, "final_upright_cos": 0.99},
        sink_init,
        sink_inside,
        None,
    )
    assert res_inside["physics_functional_ok"] is True

    # Floating far above sink (z > dest_max_z + 0.20) -> MUST FAIL
    sink_float = json.loads(json.dumps(sink_init))
    sink_float["task_objects"]["cup"]["pos_w"] = [0.70, 0.0, 1.25]
    res_float = evaluate_semantic_physics(
        {"task_prompt": "pick up the cup beside the sink and put it into the sink"},
        {"final_pelvis_z": 0.74, "final_upright_cos": 0.99},
        sink_init,
        sink_float,
        None,
    )
    assert res_float["physics_functional_ok"] is False

    # 3. Hybrid DrawerPnP: requires BOTH open-then-close AND apple inside drawer dest_region
    dpnp_init = {
        "task_id": "IThorKitchenDrawerPnP_scene13",
        "env": "IThorKitchenDrawerPnP",
        "is_navigation_only": False,
        "target_joint": "drawer_j0",
        "target_disp_is_angular": False,
        "target_fixture_joints": {"drawer_j0": {"qpos": 0.0, "range": [0.0, 0.35], "jnt_type": "slide"}},
        "dest_regions": [
            {"name": "drawer_receptacle_region", "kind": "receptacle", "bbox_min_w": [0.40, -0.15, 0.65], "bbox_max_w": [0.75, 0.15, 0.80]}
        ],
        "task_objects": {
            "apple": {
                "role": "source",
                "body_name": "apple_main",
                "pos_w": [0.15, 0.25, 0.85],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "upright_cos": 1.0,
                "on_floor": False,
            }
        },
    }
    bench_oc = {
        "final_pelvis_z": 0.74,
        "final_upright_cos": 0.99,
        "final_tail_metrics": {
            "tail_max_target_speed_mps": 0.01,
            "fixture_joint_extrema": {
                "drawer_j0": {
                    "init_q": 0.0,
                    "min_q": 0.0,
                    "min_q_step": 0,
                    "max_q": 0.25,
                    "max_q_step": 45,
                    "final_q": 0.01,
                    "final_step": 100,
                }
            },
        },
    }
    dpnp_bumped = json.loads(json.dumps(dpnp_init))
    dpnp_bumped["task_objects"]["apple"]["pos_w"] = [0.17, 0.25, 0.85]  # merely bumped 2 cm outside drawer
    assert (
        evaluate_semantic_physics(
            {"task_prompt": "open the drawer in front of you, put the apple inside, then close the drawer"},
            bench_oc,
            dpnp_init,
            dpnp_bumped,
            None,
        )["physics_functional_ok"]
        is False
    )

    dpnp_ok = json.loads(json.dumps(dpnp_init))
    dpnp_ok["task_objects"]["apple"]["pos_w"] = [0.55, 0.0, 0.72]  # inside drawer bbox
    assert (
        evaluate_semantic_physics(
            {"task_prompt": "open the drawer in front of you, put the apple inside, then close the drawer"},
            bench_oc,
            dpnp_init,
            dpnp_ok,
            None,
        )["physics_functional_ok"]
        is True
    )


def test_p1_6_temporal_order_open_then_close_and_close_then_open() -> None:
    """P1 #6: Enforce strict temporal order for open_then_close and close_then_open."""
    from harness.semantic_judge import evaluate_semantic_physics

    mw_init = {
        "task_id": "IThorKitchenCloseThenOpenLowMicrowave_scene13",
        "env": "IThorKitchenCloseThenOpenLowMicrowave",
        "is_navigation_only": False,
        "target_joint": "mw_door_j0",
        "target_disp_is_angular": True,
        "target_fixture_joints": {"mw_door_j0": {"qpos": 0.60, "range": [0.0, 1.57], "jnt_type": "hinge"}},
    }
    mw_farther_open = json.loads(json.dumps(mw_init))
    mw_farther_open["target_fixture_joints"]["mw_door_j0"]["qpos"] = 1.10

    # 1. CloseThenOpen without closing first (moved 0.60 -> 1.10 directly) -> MUST FAIL
    bench_no_close = {
        "final_pelvis_z": 0.74,
        "final_upright_cos": 0.99,
        "final_tail_metrics": {
            "tail_max_target_speed_mps": 0.02,
            "tail_is_angular": True,
            "fixture_joint_extrema": {
                "mw_door_j0": {
                    "init_q": 0.60,
                    "min_q": 0.60,
                    "min_q_step": 0,
                    "max_q": 1.10,
                    "max_q_step": 80,
                    "final_q": 1.10,
                    "final_step": 100,
                }
            },
        },
    }
    r_fail = evaluate_semantic_physics(
        {"task_prompt": "crouch down, close the microwave on the low table, then open its door"},
        bench_no_close,
        mw_init,
        mw_farther_open,
        None,
    )
    assert r_fail["physics_functional_ok"] is False

    # 2. CloseThenOpen with close at step 40 BEFORE open at step 90 -> MUST PASS
    bench_close_first = {
        "final_pelvis_z": 0.74,
        "final_upright_cos": 0.99,
        "final_tail_metrics": {
            "tail_max_target_speed_mps": 0.02,
            "tail_is_angular": True,
            "fixture_joint_extrema": {
                "mw_door_j0": {
                    "init_q": 0.60,
                    "min_q": 0.02,
                    "min_q_step": 40,
                    "max_q": 1.05,
                    "max_q_step": 90,
                    "final_q": 1.02,
                    "final_step": 100,
                }
            },
        },
    }
    r_ok = evaluate_semantic_physics(
        {"task_prompt": "crouch down, close the microwave on the low table, then open its door"},
        bench_close_first,
        mw_init,
        mw_farther_open,
        None,
    )
    assert r_ok["physics_functional_ok"] is True

    # 3. OpenThenClose do-nothing rollout -> MUST FAIL; open-before-close -> MUST PASS
    dr_init = {
        "task_id": "IThorBedroomOpenThenCloseDrawer_scene329",
        "env": "IThorBedroomOpenThenCloseDrawer",
        "is_navigation_only": False,
        "target_joint": "drawer_j0",
        "target_disp_is_angular": False,
        "target_fixture_joints": {"drawer_j0": {"qpos": 0.0, "range": [0.0, 0.35], "jnt_type": "slide"}},
    }
    bench_noop = {
        "final_pelvis_z": 0.74,
        "final_upright_cos": 0.99,
        "final_tail_metrics": {
            "tail_max_target_speed_mps": 0.0,
            "fixture_joint_extrema": {
                "drawer_j0": {
                    "init_q": 0.0,
                    "min_q": 0.0,
                    "min_q_step": 0,
                    "max_q": 0.0,
                    "max_q_step": 0,
                    "final_q": 0.0,
                    "final_step": 100,
                }
            },
        },
    }
    assert (
        evaluate_semantic_physics(
            {"task_prompt": "open the drawer and then close it"},
            bench_noop,
            dr_init,
            dr_init,
            None,
        )["physics_functional_ok"]
        is False
    )
    bench_oc_ok = {
        "final_pelvis_z": 0.74,
        "final_upright_cos": 0.99,
        "final_tail_metrics": {
            "tail_max_target_speed_mps": 0.01,
            "fixture_joint_extrema": {
                "drawer_j0": {
                    "init_q": 0.0,
                    "min_q": 0.0,
                    "min_q_step": 0,
                    "max_q": 0.24,
                    "max_q_step": 45,
                    "final_q": 0.01,
                    "final_step": 100,
                }
            },
        },
    }
    assert (
        evaluate_semantic_physics(
            {"task_prompt": "open the drawer and then close it"},
            bench_oc_ok,
            dr_init,
            dr_init,
            None,
        )["physics_functional_ok"]
        is True
    )


def test_p1_7_v2_semantic_strict_post_contact_causality(tmp_path: Path) -> None:
    """P1 #7: V2_semantic rejects pre-contact motion (ticks 0..9) + late contact (ticks 80..89)."""
    from harness.verifier import verify_episode

    scene_init = {
        "task_id": "IThorKitchenOpenDrawer_scene13",
        "env": "IThorKitchenOpenDrawer",
        "is_navigation_only": False,
        "target_joint": "drawer_j0",
        "target_disp_is_angular": False,
        "target_body_names": ["drawer_body"],
        "dest_body_names": [],
        "target_fixture_joints": {"drawer_j0": {"qpos": 0.0, "range": [0.0, 0.35], "jnt_type": "slide"}},
    }
    scene_final = json.loads(json.dumps(scene_init))
    scene_final["target_fixture_joints"]["drawer_j0"]["qpos"] = 0.22

    # Motion happens ONLY at ticks 0..9; contact happens ONLY at ticks 80..89
    disp_pre = np.zeros(100, dtype=np.float32)
    disp_pre[:10] = np.linspace(0.0, 0.22, 10, dtype=np.float32)
    disp_pre[10:] = 0.22
    h_late = np.zeros(100, dtype=np.bool_)
    h_late[80:90] = True

    # 1. With semantic_target_disp_m present -> MUST REJECT
    ep_sem_disp = _write_wave0_episode(
        tmp_path / "v2_pre_contact_sem_disp",
        task_id="IThorKitchenOpenDrawer_scene13",
        prompt="open the drawer",
        scene_init=scene_init,
        scene_final=scene_final,
        hand_object_contact=h_late,
        hand_semantic_contact=h_late,
        target_disp_m=disp_pre,
        semantic_target_disp_m=disp_pre,
    )
    v1 = verify_episode(ep_sem_disp)
    assert v1["V2_semantic"]["used_semantic_disp_channel"] is True
    assert v1["V2_semantic"]["contact_preceded_motion"] is False
    assert v1["V2_semantic"]["passed"] is False

    # 2. Legacy npz WITHOUT semantic_target_disp_m -> MUST ALSO REJECT
    ep_legacy = _write_wave0_episode(
        tmp_path / "v2_pre_contact_legacy",
        task_id="IThorKitchenOpenDrawer_scene13",
        prompt="open the drawer",
        scene_init=scene_init,
        scene_final=scene_final,
        hand_object_contact=h_late,
        hand_semantic_contact=h_late,
        target_disp_m=disp_pre,
        semantic_target_disp_m=None,
    )
    v2 = verify_episode(ep_legacy)
    assert v2["V2_semantic"]["used_semantic_disp_channel"] is False
    assert v2["V2_semantic"]["contact_preceded_motion"] is False
    assert v2["V2_semantic"]["passed"] is False

    # 3. Genuine post-contact motion on sibling door tracked via semantic_target_disp_m -> MUST PASS
    disp_post = np.zeros(100, dtype=np.float32)
    disp_post[25:60] = np.linspace(0.0, 0.30, 35, dtype=np.float32)
    disp_post[60:] = 0.30
    h_early = np.zeros(100, dtype=np.bool_)
    h_early[20:40] = True
    ep_ok = _write_wave0_episode(
        tmp_path / "v2_post_contact_ok",
        task_id="IThorKitchenOpenDrawer_scene13",
        prompt="open the drawer",
        scene_init=scene_init,
        scene_final=scene_final,
        hand_object_contact=np.zeros(100, dtype=np.bool_),
        hand_semantic_contact=h_early,
        target_disp_m=np.zeros(100, dtype=np.float32),
        semantic_target_disp_m=disp_post,
    )
    v3 = verify_episode(ep_ok)
    assert v3["V2_semantic"]["used_semantic_disp_channel"] is True
    assert v3["V2_semantic"]["contact_preceded_motion"] is True
    assert v3["V2_semantic"]["passed"] is True


def test_p1_8_actual_final_25_idle_ticks_stability_and_prompt_fallback(tmp_path: Path) -> None:
    """P1 #8: Actual final 25 idle ticks at 0.5 m/s rejected; decelerating settle accepted; native_manifest prompt read."""
    from harness.semantic_judge import evaluate_semantic_physics
    from harness.verifier import verify_episode

    scene_init = {
        "task_id": "IThorKitchenOpenDrawer_scene13",
        "env": "IThorKitchenOpenDrawer",
        "is_navigation_only": False,
        "target_joint": "drawer_j0",
        "target_disp_is_angular": False,
        "target_body_names": ["drawer_body"],
        "dest_body_names": [],
        "target_fixture_joints": {"drawer_j0": {"qpos": 0.0, "range": [0.0, 0.35], "jnt_type": "slide"}},
    }
    scene_final = json.loads(json.dumps(scene_init))
    scene_final["target_fixture_joints"]["drawer_j0"]["qpos"] = 0.24

    # 1. Earlier 75 active ticks at 0.01 m/s, ACTUAL final 25 IDLE ticks at 0.50 m/s -> MUST REJECT!
    spd_idle_fall = np.full(100, 0.01, dtype=np.float32)
    spd_idle_fall[-25:] = 0.50
    idle_mask = np.zeros(100, dtype=np.bool_)
    idle_mask[-25:] = True
    h_c = np.zeros(100, dtype=np.bool_)
    h_c[20:45] = True
    ep_idle_bad = _write_wave0_episode(
        tmp_path / "idle_fall_bad",
        task_id="IThorKitchenOpenDrawer_scene13",
        prompt="open the drawer",
        scene_init=scene_init,
        scene_final=scene_final,
        hand_object_contact=h_c,
        hand_semantic_contact=h_c,
        target_speed_mps=spd_idle_fall,
        is_idle=idle_mask,
        final_tail_metrics={"tail_max_target_speed_mps": 0.01, "peak_fixture_joint_qpos": {"drawer_j0": 0.24}},
        cached_judge={"status": "ok", "verdict": "PASS", "confidence": 0.99, "reason": "mock"},
    )
    v_bad = verify_episode(ep_idle_bad)
    assert v_bad["V1_semantic"]["final_stable_ok"] is False
    assert v_bad["V1_semantic"]["passed"] is False

    # 2. Clean decelerating end-of-pull (0.17 -> 0.025 m/s) -> ACCEPTED
    spd_decel = np.full(100, 0.01, dtype=np.float32)
    spd_decel[-25:] = np.linspace(0.17, 0.02, 25, dtype=np.float32)
    r_decel = evaluate_semantic_physics(
        {"task_prompt": "open the drawer"},
        {"final_pelvis_z": 0.74, "final_upright_cos": 0.99},
        scene_init,
        scene_final,
        {"target_speed_mps": spd_decel, "pelvis_z": np.full(100, 0.74), "upright_cos": np.full(100, 0.99)},
    )
    assert r_decel["final_stable_ok"] is True

    # 3. Hinge articulation with tail_is_angular=True at 0.25 rad/s -> ACCEPTED
    r_hinge = evaluate_semantic_physics(
        {"task_prompt": "open the fridge door"},
        {
            "final_pelvis_z": 0.74,
            "final_upright_cos": 0.99,
            "final_tail_metrics": {
                "tail_max_target_speed_mps": 0.25,
                "tail_final5_mean_speed_mps": 0.20,
                "tail_is_angular": True,
            },
        },
        {
            "is_navigation_only": False,
            "target_joint": "fridge_j0",
            "target_disp_is_angular": True,
            "target_fixture_joints": {"fridge_j0": {"qpos": 0.0, "range": [0.0, 1.57], "jnt_type": "hinge"}},
        },
        {
            "is_navigation_only": False,
            "target_joint": "fridge_j0",
            "target_disp_is_angular": True,
            "target_fixture_joints": {"fridge_j0": {"qpos": 0.85, "range": [0.0, 1.57], "jnt_type": "hinge"}},
        },
        None,
    )
    assert r_hinge["final_stable_ok"] is True

    # 4. Legacy prompt fallback from native_manifest.json when episode_meta & bench omit prompt
    r_prompt = evaluate_semantic_physics(
        {"task_id": "IThorKitchenOpenDrawer_scene13"},
        {"final_pelvis_z": 0.74, "final_upright_cos": 0.99},
        scene_init,
        scene_final,
        None,
        native_manifest={"prompt": "open the drawer in front of you"},
    )
    assert r_prompt["details"]["prompt"] == "open the drawer in front of you"
    assert r_prompt["task_family"] == "articulation_open"


def test_p2_9_malformed_semantic_judge_contained_never_crashes_export(tmp_path: Path) -> None:
    """P2 #9: Malformed semantic_judge.json is contained in V1_semantic and never breaks verify_episode or native export."""
    from harness.verifier import export_rua_sft, verify_episode

    ep = _write_synthetic_episode(tmp_path / "native_ok_bad_judge", success=True)
    # 1. Non-numeric confidence string
    (ep / "semantic_judge.json").write_text(
        json.dumps({"status": "ok", "verdict": "PASS", "confidence": "invalid"}),
        encoding="utf-8",
    )
    v = verify_episode(ep, write_verdict=False)
    assert v["passed_eval"] is True
    assert v["passed_rua_sft"] is True
    assert v["V1_semantic"]["vlm_status"] == "error"
    assert v["V1_semantic"]["passed"] is False
    assert "Malformed semantic_judge.json" in v["V1_semantic"]["vlm_reason"]

    # export_rua_sft(mode="native") MUST succeed cleanly despite malformed semantic_judge.json!
    out_jsonl = tmp_path / "native_export.jsonl"
    res = export_rua_sft([ep], out_jsonl, mode="native")
    assert res["exported_count"] == 1
    assert res["audit"]["passed"] is True

    # 2. Corrupt non-JSON file
    (ep / "semantic_judge.json").write_text("{not valid json", encoding="utf-8")
    v_corrupt = verify_episode(ep, write_verdict=False)
    assert v_corrupt["passed_eval"] is True
    assert v_corrupt["V1_semantic"]["vlm_status"] == "error"
    assert v_corrupt["V1_semantic"]["passed"] is False


def test_recheck_all_6_p1_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify all 6 re-check review P1 findings stay permanently closed."""
    from harness import cli
    from harness.semantic_judge import evaluate_semantic_physics
    from harness.verifier import verify_episode

    # 1. Unfingerprinted cache rejected (even under different model or missing montage)
    ep1 = _write_synthetic_episode(tmp_path / "unfingerprinted_cache", success=True)
    (ep1 / "semantic_judge.json").write_text(
        json.dumps({"status": "ok", "verdict": "PASS", "confidence": 0.99, "reason": "old"}),
        encoding="utf-8",
    )
    v1 = verify_episode(ep1, write_verdict=False, judge_model="gpt-6.2-sol")
    assert v1["V1_semantic"]["vlm_status"] == "skipped"
    assert v1["V1_semantic"]["passed"] is False

    # 2. Failed/killed subprocess (rc=-9, codex_error="TimeoutExpired") MUST NOT be promoted in run-batch
    batch_out = tmp_path / "batch_kill"
    def _fake_killed_subproc(cmd, **kwargs):
        rec_idx = cmd.index("--record-dir") + 1
        st_dir = Path(cmd[rec_idx])
        ep_tmp = _write_synthetic_episode(st_dir, success=True)
        ep_meta = json.loads((ep_tmp / "episode.json").read_text(encoding="utf-8"))
        ep_meta["codex_returncode"] = -9
        ep_meta["codex_error"] = "TimeoutExpired"
        (ep_tmp / "episode.json").write_text(json.dumps(ep_meta), encoding="utf-8")
        verify_episode(ep_tmp, write_verdict=True)
        return types.SimpleNamespace(returncode=-9, stdout="", stderr="killed")

    monkeypatch.setattr(cli.subprocess, "run", _fake_killed_subproc)
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "run-batch",
            "--suite",
            "wave1_anchor",
            "--out-dir",
            str(batch_out),
            "--episodes",
            "1",
            "--workers",
            "1",
        ]
    )
    cli._cmd_run_batch(args)
    assert not (batch_out / "IThorKitchenOpenDrawer_scene13_ep000").exists()
    summ = json.loads((batch_out / "eval_summary.json").read_text(encoding="utf-8"))
    assert all(r["passed_semantic_eval"] is False for r in summ["results"])
    assert all(r["passed_eval"] is False for r in summ["results"])

    # 3. Cup 8 cm outside basket Y boundary MUST FAIL XY containment (no 14 cm radial bypass)
    rec_init = {
        "is_navigation_only": False,
        "target_joint": None,
        "target_disp_is_angular": False,
        "task_objects": {
            "cup": {
                "role": "source",
                "body_name": "cup_main",
                "pos_w": [0.0, 0.0, 0.78],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "upright_cos": 1.0,
                "on_floor": False,
            },
            "basket": {
                "role": "receptacle",
                "body_name": "basket_main",
                "pos_w": [0.30, 0.0, 0.75],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "upright_cos": 1.0,
                "on_floor": False,
                "bbox_min_w": [0.24, -0.05, 0.74],
                "bbox_max_w": [0.36, 0.05, 0.84],
            },
        },
    }
    rec_final = json.loads(json.dumps(rec_init))
    # Basket Y max is 0.05; placing at Y=0.13 is 8 cm beyond boundary (center dist = 13 cm < 14 cm!)
    rec_final["task_objects"]["cup"]["pos_w"] = [0.30, 0.13, 0.78]
    r_out = evaluate_semantic_physics(
        {"task_prompt": "put the cup in the basket"},
        {"final_pelvis_z": 0.74, "final_upright_cos": 0.99},
        rec_init,
        rec_final,
        None,
    )
    assert r_out["physics_functional_ok"] is False

    # 4. Close-then-open starting open at 1.1 -> closed 0.02 at tick 40 -> reopened 1.0 at tick 120 MUST PASS
    mw_init = {
        "is_navigation_only": False,
        "target_joint": "microwave_door",
        "target_disp_is_angular": True,
        "target_fixture_joints": {"microwave_door": {"qpos": 1.1, "range": [0.0, 1.57], "jnt_type": "hinge"}},
    }
    mw_final = {
        "is_navigation_only": False,
        "target_joint": "microwave_door",
        "target_disp_is_angular": True,
        "target_fixture_joints": {"microwave_door": {"qpos": 1.0, "range": [0.0, 1.57], "jnt_type": "hinge"}},
    }
    r_cto = evaluate_semantic_physics(
        {"task_prompt": "close the microwave door, then open its door"},
        {
            "final_pelvis_z": 0.74,
            "final_upright_cos": 0.99,
            "final_tail_metrics": {
                "tail_max_target_speed_mps": 0.0,
                "tail_max_hinge_angvel_radps": 0.02,
                "tail_final5_mean_hinge_angvel_radps": 0.01,
                "fixture_joint_extrema": {
                    "microwave_door": {
                        "init_q": 1.1,
                        "min_abs_q": 0.02,
                        "min_abs_step": 40,
                        "max_abs_q": 1.1,
                        "max_abs_step": 0,
                        "post_min_max_abs_q": 1.0,
                        "post_min_max_abs_step": 120,
                        "final_q": 1.0,
                        "final_step": 120,
                    }
                },
            },
        },
        mw_init,
        mw_final,
        None,
    )
    assert r_cto["physics_functional_ok"] is True
    assert r_cto["final_stable_ok"] is True

    # 5. Legacy V2_semantic without semantic_target_disp_m MUST FAIL CLOSED on flat target_disp_m
    h_late = np.zeros(100, dtype=np.bool_)
    h_late[80:90] = True
    ep_leg = _write_wave0_episode(
        tmp_path / "legacy_precontact_sibling",
        task_id="IThorKitchenOpenFridge_scene13",
        prompt="open the fridge door in front of you",
        scene_init={
            "is_navigation_only": False,
            "target_joint": "fridge_left",
            "target_disp_is_angular": True,
            "target_fixture_joints": {
                "fridge_left": {"qpos": 0.0, "range": [0.0, 1.57], "jnt_type": "hinge"},
                "fridge_right": {"qpos": 0.0, "range": [-1.57, 0.0], "jnt_type": "hinge"},
            },
        },
        scene_final={
            "is_navigation_only": False,
            "target_joint": "fridge_left",
            "target_disp_is_angular": True,
            "target_fixture_joints": {
                "fridge_left": {"qpos": 0.0, "range": [0.0, 1.57], "jnt_type": "hinge"},
                "fridge_right": {"qpos": -0.7, "range": [-1.57, 0.0], "jnt_type": "hinge"},
            },
        },
        native_success=False,
        hand_object_contact=h_late,
        hand_semantic_contact=h_late,
        target_disp_m=np.zeros(100, dtype=np.float32),
        semantic_target_disp_m=None,
    )
    v_leg = verify_episode(ep_leg, write_verdict=False)
    assert v_leg["V2_semantic"]["passed"] is False

    # 6. Hinge spinning at 2.0 rad/s MUST FAIL stability even when linear target speed is 0.0 m/s
    r_spin = evaluate_semantic_physics(
        {"task_prompt": "open the fridge door"},
        {
            "final_pelvis_z": 0.74,
            "final_upright_cos": 0.99,
            "final_tail_metrics": {
                "tail_max_target_speed_mps": 0.0,
                "tail_final5_mean_speed_mps": 0.0,
                "tail_max_hinge_angvel_radps": 2.0,
                "tail_final5_mean_hinge_angvel_radps": 2.0,
                "tail_is_angular": True,
            },
        },
        mw_init,
        mw_final,
        None,
    )
    assert r_spin["final_stable_ok"] is False


@pytest.mark.skipif(not _HAS_LOCOMANILAB, reason="Native LocoManiLab / MuJoCo / ONNX runtime unavailable")
def test_native_contract_6_wave0_fixture_joints_mult_and_audit_keyframes(tmp_path: Path) -> None:
    """Native Wave 0 check: sibling fridge joints, step_budget_multiplier=2.0, 3rd-person render & audit_keyframes.jpg."""
    from harness.session import HarnessSession

    rec_dir = tmp_path / "c6_fridge_wave0"
    sess = HarnessSession(
        "IThorKitchenOpenFridge_scene13",
        rec_dir,
        paused=True,
        step_budget_multiplier=2.0,
    )
    try:
        assert sess._env is not None
        assert sess.effective_max_steps == int(round(sess.max_steps * 2.0))
        tp = sess._env.render_third_person_rgb(width=240, height=180)
        assert tp.shape == (180, 240, 3) and tp.dtype == np.uint8 and float(tp.std()) > 5.0

        obs = sess.observe()
        rec = sess.execute({"wait_s": 0.3}, observation_id=obs["observation_id"])
        assert rec["status"] == "ok"
    finally:
        score = sess.close()

    st = json.loads((rec_dir / "scene_targets.json").read_text(encoding="utf-8"))
    assert len(st["target_fixture_joints"]) >= 2, "Expected both fridge doors/fixture joints resolved"
    assert len(st["articulated_joint_ranges"]) >= len(st["target_fixture_joints"])
    assert "task_objects" in st
    assert "dest_regions" in st

    bench = json.loads((rec_dir / "benchmark_result.json").read_text(encoding="utf-8"))
    assert bench["step_budget_multiplier"] == 2.0
    assert bench["effective_max_steps"] == int(round(bench["max_steps"] * 2.0))
    assert "achieved_success_at_1x" in bench
    assert "first_success_step_at_1x" in bench
    assert "final_tail_metrics" in bench
    assert "peak_fixture_joint_qpos" in bench["final_tail_metrics"]
    assert "fixture_joint_extrema" in bench["final_tail_metrics"]
    assert "tail_final5_mean_speed_mps" in bench["final_tail_metrics"]
    assert "tail_is_angular" in bench["final_tail_metrics"]

    with np.load(rec_dir / "exec_50hz.npz", allow_pickle=False) as d:
        assert "hand_semantic_target_contact" in d.files
        assert d["hand_semantic_target_contact"].shape == d["hand_object_contact"].shape
        assert "semantic_target_disp_m" in d.files
        assert d["semantic_target_disp_m"].shape == d["target_disp_m"].shape

    montage = rec_dir / "audit_keyframes.jpg"
    assert montage.is_file() and montage.stat().st_size > 1000
    with Image.open(montage) as im:
        assert im.size == (1280, 720), f"Expected 6-panel 3x2 dual-view 1280x720, got {im.size}"


def test_wave05_inverted_convention_articulated_joints() -> None:
    """Wave 0.5 Fix 2: Task-agnostic inverted-convention Open/Close joint physics without task-name hardcoding."""
    from harness.semantic_judge import evaluate_semantic_physics

    def _joint_scene(
        qpos: float,
        *,
        jrange: list[float] | None = None,
        closed_qpos: float | None = None,
        open_qpos: float | None = None,
    ) -> dict[str, Any]:
        jentry: dict[str, Any] = {
            "qpos": qpos,
            "range": list(jrange if jrange is not None else [0.0, 1.5708]),
            "jnt_type": "hinge",
        }
        if closed_qpos is not None and open_qpos is not None:
            jentry["closed_qpos"] = closed_qpos
            jentry["open_qpos"] = open_qpos
        return {
            "is_navigation_only": False,
            "target_joint": "articulated_lid_joint_0",
            "target_disp_is_angular": True,
            "target_fixture_joints": {"articulated_lid_joint_0": jentry},
        }

    def _laptop_scene(qpos: float) -> dict[str, Any]:
        return _joint_scene(qpos, jrange=[0.0, 1.5708], closed_qpos=1.5708, open_qpos=0.0)

    def _cabinet_scene(qpos: float, *, with_meta: bool = True, neg: bool = False) -> dict[str, Any]:
        rng = [-1.5708, 0.0] if neg else [0.0, 1.5708]
        if with_meta:
            return _joint_scene(qpos, jrange=rng, closed_qpos=0.0, open_qpos=(-1.5708 if neg else 1.5708))
        return _joint_scene(qpos, jrange=rng)

    # 1. OpenLaptop inverted: 1.0472 -> 0.0 with peak_delta=1.1047 -> PASS
    r_open_ok = evaluate_semantic_physics(
        {"task_prompt": "open the laptop on the desk"},
        {
            "final_pelvis_z": 0.74,
            "final_upright_cos": 0.99,
            "final_tail_metrics": {
                "tail_max_target_speed_mps": 0.0,
                "tail_max_hinge_angvel_radps": 0.02,
                "tail_final5_mean_hinge_angvel_radps": 0.01,
                "fixture_joint_extrema": {
                    "articulated_lid_joint_0": {
                        "init_q": 1.0472,
                        "min_q": -0.0575,
                        "max_q": 1.0472,
                        "peak_delta_from_init": 1.1047,
                        "final_q": 0.0,
                        "final_step": 120,
                    }
                },
            },
        },
        _laptop_scene(1.0472),
        _laptop_scene(0.0),
        None,
    )
    assert r_open_ok["task_family"] == "articulation_open"
    assert r_open_ok["physics_functional_ok"] is True
    assert r_open_ok["final_stable_ok"] is True

    # 2. Untouched OpenLaptop: 1.0472 -> 1.0472 -> FAIL
    r_open_noop = evaluate_semantic_physics(
        {"task_prompt": "open the laptop on the desk"},
        {"final_pelvis_z": 0.74, "final_upright_cos": 0.99},
        _laptop_scene(1.0472),
        _laptop_scene(1.0472),
        None,
    )
    assert r_open_noop["physics_functional_ok"] is False

    # 3. Rebounded OpenLaptop: 1.0472 -> 0.0 -> 0.95 -> FAIL (and partial rebound 1.0472 -> 0.0 -> 0.45 -> FAIL)
    for rebound_q in (0.95, 0.45):
        r_rebound = evaluate_semantic_physics(
            {"task_prompt": "open the laptop on the desk"},
            {
                "final_pelvis_z": 0.74,
                "final_upright_cos": 0.99,
                "final_tail_metrics": {
                    "fixture_joint_extrema": {
                        "articulated_lid_joint_0": {
                            "init_q": 1.0472,
                            "min_q": 0.0,
                            "max_q": 1.0472,
                            "final_q": rebound_q,
                            "final_step": 120,
                        }
                    }
                },
            },
            _laptop_scene(1.0472),
            _laptop_scene(rebound_q),
            None,
        )
        assert r_rebound["physics_functional_ok"] is False

    # 4. Slightly pre-opened standard drawer (0.04 -> 0.05, range=[0, 0.20], thresh=0.06) -> FAIL
    dr_init = {
        "is_navigation_only": False,
        "target_joint": "drawer_j0",
        "target_disp_is_angular": False,
        "target_fixture_joints": {"drawer_j0": {"qpos": 0.04, "range": [0.0, 0.20], "jnt_type": "slide"}},
    }
    dr_final = json.loads(json.dumps(dr_init))
    dr_final["target_fixture_joints"]["drawer_j0"]["qpos"] = 0.05
    assert (
        evaluate_semantic_physics(
            {"task_prompt": "open the drawer"},
            {"final_pelvis_z": 0.74, "final_upright_cos": 0.99},
            dr_init,
            dr_final,
            None,
        )["physics_functional_ok"]
        is False
    )

    # 5. CloseLaptop inverted: 0.2356 -> 1.4736 and 0.2356 -> 1.28 (range=[0, 1.5708]) -> PASS
    for closed_q in (1.4736, 1.28):
        r_close_ok = evaluate_semantic_physics(
            {"task_prompt": "close the laptop lid"},
            {
                "final_pelvis_z": 0.74,
                "final_upright_cos": 0.99,
                "final_tail_metrics": {
                    "tail_max_target_speed_mps": 0.0,
                    "tail_max_hinge_angvel_radps": 0.01,
                    "tail_final5_mean_hinge_angvel_radps": 0.01,
                    "fixture_joint_extrema": {
                        "articulated_lid_joint_0": {
                            "init_q": 0.2356,
                            "min_q": 0.2356,
                            "max_q": closed_q,
                            "peak_delta_from_init": abs(closed_q - 0.2356),
                            "final_q": closed_q,
                            "final_step": 100,
                        }
                    },
                },
            },
            _laptop_scene(0.2356),
            _laptop_scene(closed_q),
            None,
        )
        assert r_close_ok["task_family"] == "articulation_close"
        assert r_close_ok["physics_functional_ok"] is True

    # 6. Untouched CloseLaptop: 0.2356 -> 0.2356 -> FAIL
    r_close_noop = evaluate_semantic_physics(
        {"task_prompt": "close the laptop lid"},
        {"final_pelvis_z": 0.74, "final_upright_cos": 0.99},
        _laptop_scene(0.2356),
        _laptop_scene(0.2356),
        None,
    )
    assert r_close_noop["physics_functional_ok"] is False

    # 7. Adversarial opposite-goal motion MUST FAIL (with or without metadata, positive or negative range!)
    for with_meta in (True, False):
        for neg in (False, True):
            s = -1.0 if neg else 1.0
            # Open task where door is physically CLOSED (1.0 -> 0.0 or -1.0 -> 0.0) -> FAIL
            r_open_opp = evaluate_semantic_physics(
                {"task_prompt": "open the cabinet door"},
                {"final_pelvis_z": 0.74, "final_upright_cos": 0.99},
                _cabinet_scene(s * 1.0, with_meta=with_meta, neg=neg),
                _cabinet_scene(0.0, with_meta=with_meta, neg=neg),
                None,
            )
            assert r_open_opp["physics_functional_ok"] is False

            # Close task where door is physically OPENED farther (0.3 -> 1.5 or 1.0 -> 1.5) -> FAIL
            for q_start in (0.3, 1.0):
                r_close_opp = evaluate_semantic_physics(
                    {"task_prompt": "close the cabinet door"},
                    {"final_pelvis_z": 0.74, "final_upright_cos": 0.99},
                    _cabinet_scene(s * q_start, with_meta=with_meta, neg=neg),
                    _cabinet_scene(s * 1.5, with_meta=with_meta, neg=neg),
                    None,
                )
                assert r_close_opp["physics_functional_ok"] is False

    # 8. Standard CloseCabinet (1.0 -> 0.0 and -1.0 -> 0.0) -> PASS
    for with_meta in (True, False):
        for neg in (False, True):
            s = -1.0 if neg else 1.0
            r_cab_ok = evaluate_semantic_physics(
                {"task_prompt": "close the cabinet door"},
                {"final_pelvis_z": 0.74, "final_upright_cos": 0.99},
                _cabinet_scene(s * 1.0, with_meta=with_meta, neg=neg),
                _cabinet_scene(0.0, with_meta=with_meta, neg=neg),
                None,
            )
            assert r_cab_ok["physics_functional_ok"] is True


def test_wave05_degenerate_montage_v3_fallback_cache_invalidation_and_backtest_breakdown(
    tmp_path: Path,
) -> None:
    """Wave 0.5 Fix 1 & CLI: degenerate 2x2 detection, v3 turn fallback, v2->v3 cache invalidation, backtest breakdown."""
    import argparse
    import hashlib
    from PIL import ImageDraw

    from harness import cli
    from harness.semantic_judge import (
        JUDGE_SCHEMA_VERSION,
        build_blind_judge_prompt,
        compute_judge_cache_fingerprint,
        is_degenerate_audit_montage,
        resolve_audit_montage_path,
    )

    assert JUDGE_SCHEMA_VERSION == "v3"
    assert "audit_keyframes_v3.jpg" in FORBIDDEN_PRIVATE_TOKENS
    assert "audit_keyframes" in FORBIDDEN_PRIVATE_TOKENS
    jp = build_blind_judge_prompt("open the drawer, put the apple inside, then close the drawer")
    assert "6-panel" in jp and "multi-stage" in jp.lower()

    # 1. Build a degenerate 2x2 dual-view audit_keyframes.jpg (1280x480) where TR, BL, BR are identical t_end
    ep_deg = tmp_path / "ep_degenerate"
    ep_deg.mkdir(parents=True)
    tdir = ep_deg / "turn_images"
    tdir.mkdir()
    for i in range(1, 7):
        arr = np.zeros((360, 480, 3), dtype=np.uint8)
        arr[:, :, 0] = min(255, i * 35)
        arr[:, :, 1] = min(255, 255 - i * 30)
        arr[:, :, 2] = 80
        Image.fromarray(arr, mode="RGB").save(tdir / f"turn_{i:03d}.jpg", format="JPEG")

    panel_t0 = np.full((240, 640, 3), 40, dtype=np.uint8)
    panel_tend = np.zeros((240, 640, 3), dtype=np.uint8)
    panel_tend[:, :320, :] = [180, 70, 50]
    panel_tend[:, 320:, :] = [60, 170, 210]  # distinct 3rd-person right half
    deg_canvas = Image.new("RGB", (1280, 480), (0, 0, 0))
    draw = ImageDraw.Draw(deg_canvas)
    for (lbl, arr), (ox, oy) in zip(
        [("t=0", panel_t0), ("mid", panel_tend), ("t_end - 0.5s", panel_tend), ("t_end", panel_tend)],
        [(0, 0), (640, 0), (0, 240), (640, 240)],
    ):
        deg_canvas.paste(Image.fromarray(arr, mode="RGB"), (ox, oy))
        draw.rectangle([ox + 4, oy + 4, ox + 175, oy + 20], fill=(0, 0, 0))
        draw.text((ox + 8, oy + 6), lbl, fill=(255, 255, 0))
    orig_montage = ep_deg / "audit_keyframes.jpg"
    deg_canvas.save(orig_montage, format="JPEG", quality=85)
    orig_sha = hashlib.sha256(orig_montage.read_bytes()).hexdigest()

    assert is_degenerate_audit_montage(orig_montage) is True

    # Non-degenerate 2x2 montage -> False
    good_2x2 = ep_deg / "good_2x2.jpg"
    g_canvas = Image.new("RGB", (1280, 480), (0, 0, 0))
    for val, (ox, oy) in zip((20, 90, 160, 230), [(0, 0), (640, 0), (0, 240), (640, 240)]):
        g_canvas.paste(Image.fromarray(np.full((240, 640, 3), val, dtype=np.uint8), mode="RGB"), (ox, oy))
    g_canvas.save(good_2x2, format="JPEG", quality=85)
    assert is_degenerate_audit_montage(good_2x2) is False

    # resolve_audit_montage_path falls back cleanly to 6-panel audit_keyframes_v3.jpg WITHOUT overwriting audit_keyframes.jpg
    resolved, src = resolve_audit_montage_path(ep_deg)
    assert resolved is not None and resolved.name == "audit_keyframes_v3.jpg"
    assert "v3" in src
    assert hashlib.sha256(orig_montage.read_bytes()).hexdigest() == orig_sha
    with Image.open(resolved) as im_v3:
        assert im_v3.size == (480 * 3, 360 * 2)
    assert is_degenerate_audit_montage(resolved) is False

    # 2. Stale v2 judge cache MUST be invalidated under v3 schema
    scene_init = {
        "task_id": "IThorKitchenOpenDrawer_scene13",
        "env": "IThorKitchenOpenDrawer",
        "is_navigation_only": False,
        "target_joint": "drawer_j0",
        "target_disp_is_angular": False,
        "target_body_names": ["drawer_body"],
        "dest_body_names": [],
        "target_fixture_joints": {"drawer_j0": {"qpos": 0.0, "range": [0.0, 0.35], "jnt_type": "slide"}},
    }
    scene_final = json.loads(json.dumps(scene_init))
    scene_final["target_fixture_joints"]["drawer_j0"]["qpos"] = 0.24
    h_c = np.zeros(100, dtype=np.bool_)
    h_c[20:50] = True
    ep_v2 = _write_wave0_episode(
        tmp_path / "ep_v2_stale",
        task_id="IThorKitchenOpenDrawer_scene13",
        prompt="open the drawer",
        scene_init=scene_init,
        scene_final=scene_final,
        hand_object_contact=h_c,
        hand_semantic_contact=h_c,
        final_tail_metrics={"tail_max_target_speed_mps": 0.01, "peak_fixture_joint_qpos": {"drawer_j0": 0.24}},
    )
    montage_p = ep_v2 / "audit_keyframes.jpg"
    Image.fromarray(np.full((32, 32, 3), 90, dtype=np.uint8), mode="RGB").save(montage_p, format="JPEG")
    fp_v2, msha_v2 = compute_judge_cache_fingerprint(
        "open the drawer", montage_p, model="gpt-6.1-sol", reasoning_effort="high", schema_version="v2"
    )
    (ep_v2 / "semantic_judge.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "verdict": "PASS",
                "confidence": 0.95,
                "reason": "Stale v2 pass.",
                "observed_subtask": "opened drawer",
                "hindsight_label": "",
                "schema_version": "v2",
                "cache_fingerprint": fp_v2,
                "montage_sha256": msha_v2,
                "task_prompt": "open the drawer",
            }
        ),
        encoding="utf-8",
    )
    v_stale = verify_episode(ep_v2, write_verdict=False)
    assert v_stale["V1_semantic"]["vlm_status"] == "skipped"
    assert v_stale["V1_semantic"]["passed"] is False

    # 3. backtest-dev includes breakdown while preserving all legacy keys
    bt_out = tmp_path / "backtest_report.json"
    bt_args = argparse.Namespace(
        dirs=[str(ep_v2)],
        out=str(bt_out),
        run_vlm_judge=False,
        judge_model="gpt-6.1-sol",
        judge_reasoning_effort="high",
        no_cache=False,
    )
    assert cli._cmd_backtest_dev(bt_args) == 0
    bt_report = json.loads(bt_out.read_text(encoding="utf-8"))
    for k in (
        "total_episodes",
        "run_vlm_judge",
        "confusion_native_V1_vs_semantic_physics",
        "confusion_native_V1_vs_semantic_V1",
        "breakdown",
        "episodes",
    ):
        assert k in bt_report
    for sl in ("overall", "anchor", "held_out", "atomic", "composite"):
        assert sl in bt_report["breakdown"]
        assert "failure_taxonomy" in bt_report["breakdown"][sl]


def test_wave05_review_regressions_readonly_corrupt_chronology_and_downsampling(tmp_path: Path) -> None:
    """Regressions for GPT-6.1 sol High review findings (#2 read-only, #3 distinct pool, #4 chronology, #5 corrupt, #6 pruning)."""
    import collections
    import os
    import stat

    from harness.semantic_judge import resolve_audit_montage_path
    from harness.session import HarnessSession
    from harness.verifier import export_rua_sft, verify_episode

    # Finding #5: corrupt audit_keyframes.jpg ("not a jpeg") recovers cleanly from turn_images
    ep_corrupt = tmp_path / "ep_corrupt"
    tdir = ep_corrupt / "turn_images"
    tdir.mkdir(parents=True)
    (ep_corrupt / "audit_keyframes.jpg").write_bytes(b"not a jpeg")
    for i in range(1, 7):
        arr = np.full((120, 160, 3), i * 30, dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(tdir / f"turn_{i:03d}.jpg", format="JPEG")
    res_c, src_c = resolve_audit_montage_path(ep_corrupt, allow_write=True)
    assert res_c is not None and res_c.name == "audit_keyframes_v3.jpg"
    assert src_c == "audit_keyframes_v3_from_corrupt"
    assert (ep_corrupt / "audit_keyframes.jpg").read_bytes() == b"not a jpeg"

    # Finding #2: read-only episode dir with degenerate 2x2 montage + 3 turn images MUST NOT break verify_episode or native export
    scene_init = {
        "task_id": "IThorKitchenOpenDrawer_scene13",
        "env": "IThorKitchenOpenDrawer",
        "is_navigation_only": False,
        "target_joint": "drawer_j0",
        "target_disp_is_angular": False,
        "target_body_names": ["drawer_body"],
        "dest_body_names": [],
        "target_fixture_joints": {"drawer_j0": {"qpos": 0.0, "range": [0.0, 0.35], "jnt_type": "slide"}},
    }
    scene_final = json.loads(json.dumps(scene_init))
    scene_final["target_fixture_joints"]["drawer_j0"]["qpos"] = 0.30
    h_c = np.zeros(100, dtype=np.bool_)
    h_c[15:45] = True
    ep_ro = _write_wave0_episode(
        tmp_path / "ep_readonly_deg",
        task_id="IThorKitchenOpenDrawer_scene13",
        prompt="open the drawer",
        scene_init=scene_init,
        scene_final=scene_final,
        native_success=True,
        hand_object_contact=h_c,
        hand_semantic_contact=h_c,
        final_tail_metrics={"tail_max_target_speed_mps": 0.01, "peak_fixture_joint_qpos": {"drawer_j0": 0.30}},
    )
    # Add 3rd turn image and a degenerate 2x2 audit_keyframes.jpg
    Image.fromarray(np.full((32, 32, 3), 200, dtype=np.uint8), mode="RGB").save(
        ep_ro / "turn_images" / "turn_003.jpg", format="JPEG"
    )
    deg = Image.new("RGB", (1280, 480), (0, 0, 0))
    deg.paste(Image.fromarray(np.full((240, 640, 3), 20, dtype=np.uint8), mode="RGB"), (0, 0))
    for ox, oy in ((640, 0), (0, 240), (640, 240)):
        deg.paste(Image.fromarray(np.full((240, 640, 3), 180, dtype=np.uint8), mode="RGB"), (ox, oy))
    deg.save(ep_ro / "audit_keyframes.jpg", format="JPEG", quality=85)

    orig_mode = ep_ro.stat().st_mode
    try:
        os.chmod(ep_ro, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)
        v_ro = verify_episode(ep_ro, write_verdict=False, run_vlm_judge=False)
        assert v_ro["V0"]["passed"] is True
        assert v_ro["passed_eval"] is True
        assert not (ep_ro / "audit_keyframes_v3.jpg").exists()

        exp_out = tmp_path / "ro_native_export.jsonl"
        exp = export_rua_sft([ep_ro], exp_out, mode="native")
        assert exp["exported_count"] == 1
        assert exp["audit"]["passed"] is True
    finally:
        os.chmod(ep_ro, orig_mode)

    # Finding #6: streaming 100 evenly-spaced appends into _kf_progress_ring retains middle temporal coverage + peak
    ring: list[tuple[int, float, np.ndarray]] = []
    stub_frame = np.zeros((4, 8, 3), dtype=np.uint8)
    for t_i in range(1, 101):
        disp = 0.99 if t_i == 53 else 0.05
        ring.append((t_i, disp, stub_frame))
        if len(ring) > 32:
            ring = HarnessSession._prune_progress_ring(ring, max_len=32)
    retained_ticks = [item[0] for item in ring]
    assert len(retained_ticks) == 32
    assert retained_ticks[0] == 1 and retained_ticks[-1] == 100
    assert 53 in retained_ticks
    assert retained_ticks == sorted(retained_ticks)
    assert any(40 <= t <= 60 for t in retained_ticks if t != 53)
    max_gap = max(b - a for a, b in zip(retained_ticks, retained_ticks[1:]))
    assert max_gap <= 6, f"Lost middle temporal coverage: max_gap={max_gap}, ticks={retained_ticks}"

    # Finding #3: single execute ending at tick 200 with tail samples every 25 ticks picks 6 distinct timestamps
    sess_f3, _ = _make_mock_session(tmp_path / "sess_f3")
    sess_f3._total_tick_counter = 200
    sess_f3._kf_t0 = np.full((240, 640, 3), 10, dtype=np.uint8)
    sess_f3._kf_tend = np.full((240, 640, 3), 240, dtype=np.uint8)
    sess_f3._kf_progress_ring = [(200, 0.20, np.full((240, 640, 3), 240, dtype=np.uint8))]
    sess_f3._kf_tail_ring = collections.deque(
        [(tk, np.full((240, 640, 3), min(230, tk), dtype=np.uint8)) for tk in range(25, 201, 25)],
        maxlen=24,
    )
    sess_f3._kf_contact_best = None
    sess_f3._kf_peak_disp_frame = None
    p_f3 = sess_f3._save_audit_keyframes_montage()
    assert p_f3 is not None and p_f3.is_file()
    ticks_f3 = sess_f3._last_audit_panel_ticks
    assert len(ticks_f3) == 6
    assert len(set(ticks_f3)) == 6, f"Duplicate panel timestamps selected: {ticks_f3}"
    assert ticks_f3 == sorted(ticks_f3)
    assert ticks_f3[0] == 0 and ticks_f3[-2] == 175 and ticks_f3[-1] == 200

    # Finding #4: peak at tick 170 with progress at 50/100/150/200 MUST remain strictly chronological!
    sess_f4, _ = _make_mock_session(tmp_path / "sess_f4")
    sess_f4._total_tick_counter = 200
    sess_f4._kf_t0 = np.full((240, 640, 3), 10, dtype=np.uint8)
    sess_f4._kf_tend = np.full((240, 640, 3), 240, dtype=np.uint8)
    sess_f4._kf_progress_ring = [
        (50, 0.05, np.full((240, 640, 3), 50, dtype=np.uint8)),
        (100, 0.10, np.full((240, 640, 3), 100, dtype=np.uint8)),
        (150, 0.15, np.full((240, 640, 3), 150, dtype=np.uint8)),
        (200, 0.12, np.full((240, 640, 3), 200, dtype=np.uint8)),
    ]
    sess_f4._kf_peak_disp_frame = np.full((240, 640, 3), 170, dtype=np.uint8)
    sess_f4._kf_peak_disp_val = 0.85
    sess_f4._kf_peak_disp_tick = 170
    sess_f4._kf_contact_best = None
    sess_f4._kf_tail_ring = collections.deque(
        [(175, np.full((240, 640, 3), 175, dtype=np.uint8))], maxlen=24
    )
    p_f4 = sess_f4._save_audit_keyframes_montage()
    assert p_f4 is not None and p_f4.is_file()
    ticks_f4 = sess_f4._last_audit_panel_ticks
    assert ticks_f4 == sorted(ticks_f4), f"Out-of-order panel timestamps: {ticks_f4}"
    assert 170 in ticks_f4 and 175 in ticks_f4
    assert len(set(ticks_f4)) == 6

    # Re-check Finding #2 (P2): <4 interior samples + _kf_mid_ring MUST NOT invent fake timestamps!
    sess_pad, _ = _make_mock_session(tmp_path / "sess_pad")
    sess_pad._total_tick_counter = 100
    sess_pad._kf_t0 = np.full((240, 640, 3), 10, dtype=np.uint8)
    sess_pad._kf_tend = np.full((240, 640, 3), 240, dtype=np.uint8)
    sess_pad._kf_progress_ring = [(50, 0.10, np.full((240, 640, 3), 50, dtype=np.uint8))]
    sess_pad._kf_mid_ring = [np.full((240, 640, 3), 50, dtype=np.uint8)]
    sess_pad._kf_tail_ring = collections.deque(
        [
            (25, np.full((240, 640, 3), 25, dtype=np.uint8)),
            (75, np.full((240, 640, 3), 75, dtype=np.uint8)),
        ],
        maxlen=24,
    )
    sess_pad._kf_contact_best = None
    sess_pad._kf_peak_disp_frame = None
    p_pad = sess_pad._save_audit_keyframes_montage()
    assert p_pad is not None and p_pad.is_file()
    # Declared ticks MUST match exact frame pixel intensities (padded with 75, NOT fabricated 25 for frame 50!)
    assert sess_pad._last_audit_panel_ticks == [0, 25, 50, 75, 75, 100]
    with Image.open(p_pad) as im_pad:
        arr_pad = np.asarray(im_pad.convert("RGB"), dtype=np.float32)
    coords = [(0, 0), (640, 0), (0, 240), (640, 240), (0, 480), (640, 480)]
    means = [float(arr_pad[oy + 40 : oy + 200, ox + 40 : ox + 600].mean()) for ox, oy in coords]
    assert abs(means[1] - 25.0) < 3.0
    assert abs(means[2] - 50.0) < 3.0
    assert abs(means[3] - 75.0) < 3.0
    assert abs(means[4] - 75.0) < 3.0

    # Re-check Finding #1 (P1): broker ThreadingMixIn request thread runs close_current_thread_renderers on exact request thread
    import threading

    req_tids: list[int] = []
    close_tids: list[int] = []

    class _TidTrackingSession(_FakeSession):
        def observe(self) -> dict[str, Any]:
            req_tids.append(threading.get_ident())
            return super().observe()

        def close_current_thread_renderers(self) -> None:
            close_tids.append(threading.get_ident())

    b_trk = RobotBroker(_TidTrackingSession(), tmp_path / "broker_tid_rec")
    sock_p = b_trk.start()
    try:
        resp = UnixHTTPBrokerClient(sock_p).call("observe", {})
        assert resp["status"] == "ok"
    finally:
        b_trk.stop()
    assert len(req_tids) == 1
    assert req_tids[0] in close_tids, f"Request thread {req_tids[0]} never ran EGL cleanup; cleaned={close_tids}"


@pytest.mark.skipif(not _HAS_LOCOMANILAB, reason="Native LocoManiLab / MuJoCo / ONNX runtime unavailable")
def test_native_contract_7_multithread_egl_renderer_and_6panel_storyboard(tmp_path: Path) -> None:
    """Wave 0.5 Fix 1 native check: thread-local EGL renderers across Thread A/B + non-degenerate 6-panel montage."""
    import threading

    from harness.env_adapter import NativeLocoManiLabEnv, get_dex3_preset
    from harness.semantic_judge import is_degenerate_audit_montage
    from harness.session import HarnessSession

    # 1. Direct multi-thread EGL test on NativeLocoManiLabEnv (Thread A init + render -> Thread B step + render)
    env_dir = tmp_path / "mt_egl_env"
    env = NativeLocoManiLabEnv("EmptyEnv", env_dir, ignore_step_budget=True)
    try:
        tp_a = env.render_third_person_rgb(width=320, height=240)
        assert tp_a.shape == (240, 320, 3) and tp_a.dtype == np.uint8 and float(tp_a.std()) > 2.0

        thread_b_out: dict[str, Any] = {}

        def _worker_b() -> None:
            try:
                q_shifted = env.default_qpos_29.copy()
                # Raise right arm slightly so the rendered view visibly changes
                q_shifted[-7:] += 0.25
                for _ in range(15):
                    env.step_pd(
                        q_shifted,
                        env.default_kp_29,
                        env.default_kd_29,
                        get_dex3_preset("open", "left"),
                        get_dex3_preset("closed", "right"),
                    )
                head_b, depth_b, _ = env.render_head_rgbd(width=320, height=240)
                tp_b = env.render_third_person_rgb(width=320, height=240)
                thread_b_out["head_b"] = head_b
                thread_b_out["depth_b"] = depth_b
                thread_b_out["tp_b"] = tp_b
                thread_b_out["n_threads"] = len({k[0] for k in env._renderers.keys()})
            except BaseException as exc:
                thread_b_out["error"] = exc
            finally:
                env.close_current_thread_renderers()

        tb = threading.Thread(target=_worker_b, name="test-egl-thread-b")
        tb.start()
        tb.join(timeout=30.0)
        assert not tb.is_alive(), "Thread B hung during EGL rendering"
        assert "error" not in thread_b_out, f"Thread B EGL error: {thread_b_out.get('error')}"
        head_b = thread_b_out["head_b"]
        tp_b = thread_b_out["tp_b"]
        assert head_b.shape == (240, 320, 3) and float(head_b.std()) > 2.0
        assert tp_b.shape == (240, 320, 3) and float(tp_b.std()) > 2.0
        assert float(np.mean(np.abs(tp_a.astype(np.float32) - tp_b.astype(np.float32)))) > 0.5
        # Verify distinct thread-keyed renderers were allocated & worker closed its own cleanly
        assert thread_b_out["n_threads"] >= 2
        assert all(k[0] == threading.get_ident() for k in env._renderers.keys())
    finally:
        # Must close cleanly on Thread A without crashing on exited Thread B's renderer
        env.close()

    # 2. HarnessSession paused=True initialized on main thread, observe()/execute() called from broker-like worker thread
    sess_dir = tmp_path / "mt_session_6panel"
    sess = HarnessSession("EmptyEnv", sess_dir, paused=True, ignore_step_budget=True)
    worker_err: list[BaseException] = []
    try:
        def _broker_like_worker() -> None:
            try:
                obs0 = sess.observe()
                rec1 = sess.execute(
                    {"base_move": {"target_xy": [0.35, 0.0], "turn_deg": 25.0}, "wait_s": 0.2},
                    observation_id=obs0["observation_id"],
                )
                assert rec1["status"] == "ok"
                obs1 = rec1["observation"]
                rec2 = sess.execute(
                    {
                        "duration_s": 1.2,
                        "base_move": {"target_xy": [0.30, 0.15], "turn_deg": -45.0},
                        "hands": {
                            "right": {
                                "frame": "O",
                                "waypoints": [{"pos": [0.32, -0.16, 0.96], "orientation": "inward"}],
                                "grip": "closed",
                            }
                        },
                        "wait_s": 0.2,
                    },
                    observation_id=obs1["observation_id"],
                )
                assert rec2["status"] == "ok"
                obs2 = rec2["observation"]
                rec3 = sess.execute(
                    {"base_move": {"target_xy": [-0.20, 0.0], "turn_deg": 35.0}, "wait_s": 0.3},
                    observation_id=obs2["observation_id"],
                )
                assert rec3["status"] == "ok"
            except BaseException as exc:
                worker_err.append(exc)

        tw = threading.Thread(target=_broker_like_worker, name="test-broker-socket-thread")
        tw.start()
        tw.join(timeout=60.0)
        assert not tw.is_alive(), "Broker-like worker thread timed out"
        assert not worker_err, f"Broker-like worker error: {worker_err[0]}"
        assert len(sess._kf_progress_ring) >= 3
        assert len(sess._kf_tail_ring) >= 2
    finally:
        sess.close()

    montage = sess_dir / "audit_keyframes.jpg"
    assert montage.is_file() and montage.stat().st_size > 2000
    assert is_degenerate_audit_montage(montage) is False
    with Image.open(montage) as im:
        assert im.size == (1280, 720)
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    # Panels in 3x2 grid (2 cols x 3 rows, each 640x240): exclude top 24px label bar
    p_early = arr[24:240, 640:1280, :]
    p_mid = arr[240 + 24 : 480, 0:640, :]
    p_end = arr[480 + 24 : 720, 640:1280, :]
    assert float(np.mean(np.abs(p_early - p_end))) > 1.5, "Early panel should differ from t_end!"
    assert float(np.mean(np.abs(p_mid - p_end))) > 1.5, "Mid panel should differ from t_end!"


def test_offline_relaxed_hand_state_machine(tmp_path: Path) -> None:
    """Relaxed hand state machine: safe idle/walk, pre-grasp auto-open, strict explicit-grip protection."""
    sess, env = _make_mock_session(tmp_path / "relaxed_sm", max_steps=2000)
    sess.ignore_step_budget = True
    sess.relaxed_idle_hands = True
    sess._hand_posture = {"left": "relaxed", "right": "relaxed"}
    sess._hand_ramps = {"left": None, "right": None}
    sess._hand_left_7 = get_dex3_preset("relaxed", "left")
    sess._hand_right_7 = get_dex3_preset("relaxed", "right")
    init_rw_rel = (env.pos_w[3] - env.pos_w[0]).copy()
    try:
        # 1. Public grip stays 'open' with exact public hand keys (no extra schema keys)
        obs0 = sess.observe()
        assert obs0["hands"]["left"]["grip"] == "open"
        assert obs0["hands"]["right"]["grip"] == "open"
        assert set(obs0["hands"]["left"].keys()) == {
            "palm_pos_O",
            "palm_normal_O",
            "fingers_dir_O",
            "thumb_dir_O",
            "grip",
        }

        # 2. Free walk keeps both hands physically relaxed
        rec_walk = sess.execute(
            {"base_move": {"target_xy": [0.4, 0.0]}, "duration_s": 2.0},
            observation_id=obs0["observation_id"],
        )
        assert rec_walk["status"] == "ok"
        assert sess._hand_posture == {"left": "relaxed", "right": "relaxed"}
        assert np.allclose(sess._hand_left_7, get_dex3_preset("relaxed", "left"))
        assert np.allclose(sess._hand_right_7, get_dex3_preset("relaxed", "right"))

        # 3. Manipulation reach on right hand smoothly opens right hand while left stays relaxed
        obs1 = rec_walk["observation"]
        n_before = len(sess._telemetry["hand_cmd_14"])
        rec_reach = sess.execute(
            {
                "duration_s": 0.8,
                "hands": {
                    "right": {
                        "frame": "O",
                        "waypoints": [{"pos": [0.35, -0.18, 0.92], "orientation": "inward"}],
                    }
                },
            },
            observation_id=obs1["observation_id"],
        )
        assert rec_reach["status"] == "ok"
        assert sess._hand_posture == {"left": "relaxed", "right": "open"}
        assert np.allclose(sess._hand_left_7, get_dex3_preset("relaxed", "left"))
        assert np.allclose(sess._hand_right_7, get_dex3_preset("open", "right"))
        # Verify ramp was smooth (intermediate tick strictly between relaxed and open)
        mid_cmd_r = sess._telemetry["hand_cmd_14"][n_before + 4][7:14]
        assert 0.1 < float(np.linalg.norm(mid_cmd_r)) < float(
            np.linalg.norm(get_dex3_preset("relaxed", "right"))
        )

        # 4. Walking while right arm is raised away from hip preserves open right hand
        env.pos_w[3] = env.pos_w[0] + np.array([0.35, -0.18, 0.18])
        obs2 = sess.observe()
        rec_stepback = sess.execute(
            {"base_move": {"target_xy": [-0.25, 0.0]}, "duration_s": 2.0},
            observation_id=obs2["observation_id"],
        )
        assert rec_stepback["status"] == "ok"
        assert sess._hand_posture["right"] == "open"
        assert sess._hand_posture["left"] == "relaxed"

        # 5. home=True without grip smoothly returns right hand to relaxed
        obs3 = rec_stepback["observation"]
        rec_home = sess.execute(
            {"duration_s": 0.6, "hands": {"right": {"home": True}}},
            observation_id=obs3["observation_id"],
        )
        assert rec_home["status"] == "ok"
        assert sess._hand_posture["right"] == "relaxed"
        assert np.allclose(sess._hand_right_7, get_dex3_preset("relaxed", "right"))

        # 6. Explicit grip="open" overrides home=True and stays open
        obs4 = rec_home["observation"]
        rec_exp_open = sess.execute(
            {"duration_s": 0.6, "hands": {"right": {"home": True, "grip": "open", "grip_at": "start"}}},
            observation_id=obs4["observation_id"],
        )
        assert rec_exp_open["status"] == "ok"
        assert sess._hand_posture["right"] == "open"
        assert np.allclose(sess._hand_right_7, get_dex3_preset("open", "right"))

        # 6b. Backward and lateral contact-preserving walks never curl an open hand
        env.pos_w[3] = env.pos_w[0] + init_rw_rel
        obs_lat = sess.observe()
        rec_lat = sess.execute(
            {"base_move": {"target_xy": [0.0, 0.25]}},
            observation_id=obs_lat["observation_id"],
        )
        assert rec_lat["status"] == "ok", rec_lat
        assert sess._hand_posture["right"] == "open"
        assert np.allclose(sess._hand_right_7, get_dex3_preset("open", "right"))

        obs_back = rec_lat["observation"]
        rec_back = sess.execute(
            {"base_move": {"target_xy": [-0.25, 0.0]}},
            observation_id=obs_back["observation_id"],
        )
        assert rec_back["status"] == "ok", rec_back
        assert sess._hand_posture["right"] == "open"
        assert np.allclose(sess._hand_right_7, get_dex3_preset("open", "right"))

        # 7. Forward free walk when arm is near nominal hip pose relaxes open -> relaxed
        env.pos_w[3] = env.pos_w[0] + init_rw_rel
        obs5 = sess.observe()
        rec_walk2 = sess.execute(
            {"base_move": {"target_xy": [0.3, 0.0]}},
            observation_id=obs5["observation_id"],
        )
        assert rec_walk2["status"] == "ok", rec_walk2
        assert sess._hand_posture["right"] == "relaxed"

        # 7b. Unfinished ramp records 'transitioning', cancels cleanly in place, and retimes shorter deadlines
        sess._start_hand_ramp("right", "open", ticks=10)
        assert sess._hand_posture["right"] == "transitioning"
        for _ in range(3):
            sess._advance_hand_ramps()
        frozen_q7 = sess._hand_right_7.copy()
        assert 0.05 < float(np.linalg.norm(frozen_q7)) < float(np.linalg.norm(get_dex3_preset("relaxed", "right")))
        sess._cancel_hand_ramps()
        assert sess._hand_ramps["right"] is None
        assert sess._hand_posture["right"] == "transitioning"
        sess._advance_hand_ramps()
        assert np.allclose(sess._hand_right_7, frozen_q7)
        # Retime to finish opening in 4 ticks from frozen_q7
        sess._ensure_hand_posture("right", "open", ticks=4)
        assert sess._hand_ramps["right"] is not None and sess._hand_ramps["right"]["total"] == 4
        for _ in range(4):
            sess._advance_hand_ramps()
        assert sess._hand_posture["right"] == "open"
        assert np.allclose(sess._hand_right_7, get_dex3_preset("open", "right"))
        # Reset right back to relaxed before deferred grasp test
        sess._start_hand_ramp("right", "relaxed", ticks=1)
        assert sess._hand_posture["right"] == "relaxed"

        # 8. Deferred grasp (waypoints + grip="power", grip_at="end") opens before closing to power
        env.pos_w[3] = env.pos_w[0] + np.array([0.12, -0.20, 0.05])
        obs6 = sess.observe()
        n_before_grasp = len(sess._telemetry["hand_cmd_14"])
        rec_grasp = sess.execute(
            {
                "duration_s": 1.2,
                "hands": {
                    "right": {
                        "frame": "O",
                        "waypoints": [{"pos": [0.35, -0.18, 0.90], "orientation": "inward"}],
                        "grip": "power",
                        "grip_at": "end",
                    }
                },
            },
            observation_id=obs6["observation_id"],
        )
        assert rec_grasp["status"] == "ok", rec_grasp
        mid_grasp_r = sess._telemetry["hand_cmd_14"][n_before_grasp + 15][7:14]
        assert np.allclose(mid_grasp_r, get_dex3_preset("open", "right"))
        assert sess._grip_mode["right"] == "power"
        assert sess._hand_posture["right"] == "power"
        assert np.allclose(sess._hand_right_7, get_dex3_preset("power", "right"))

        # 9. Active power grasp is strictly protected across walking, home=True, and recover=True
        obs7 = rec_grasp["observation"]
        rec_carry = sess.execute(
            {"base_move": {"target_xy": [0.3, 0.0]}, "duration_s": 2.0, "recover": True},
            observation_id=obs7["observation_id"],
        )
        assert rec_carry["status"] == "ok"
        assert sess._grip_mode["right"] == "power"
        assert sess._hand_posture["right"] == "power"
        assert np.allclose(sess._hand_right_7, get_dex3_preset("power", "right"))
        assert sess._hand_posture["left"] == "relaxed"

        # 10. Opt-out flag relaxed_idle_hands=False preserves legacy open behavior
        sess.relaxed_idle_hands = False
        sess._apply_grip("left", "open")
        obs8 = sess.observe()
        rec_legacy = sess.execute(
            {"base_move": {"target_xy": [0.3, 0.0]}, "duration_s": 2.0},
            observation_id=obs8["observation_id"],
        )
        assert rec_legacy["status"] == "ok"
        assert sess._hand_posture["left"] == "open"
        assert np.allclose(sess._hand_left_7, get_dex3_preset("open", "left"))
    finally:
        sess.close()


@pytest.mark.skipif(not _HAS_LOCOMANILAB, reason="Native LocoManiLab / MuJoCo / ONNX runtime unavailable")
def test_native_relaxed_hand_walk_and_grasp_transition(tmp_path: Path) -> None:
    """Native MuJoCo: relaxed hands eliminate walk collisions and open cleanly before grasping."""
    from harness.session import HarnessSession

    rec_dir = tmp_path / "native_relaxed"
    sess = HarnessSession("EmptyEnv", rec_dir, paused=True, ignore_step_budget=True)
    try:
        obs0 = sess.observe()
        assert obs0["hands"]["left"]["grip"] == "open"
        assert obs0["hands"]["right"]["grip"] == "open"
        assert sess._hand_posture == {"left": "relaxed", "right": "relaxed"}
        assert np.allclose(sess._hand_left_7, get_dex3_preset("relaxed", "left"))
        assert np.allclose(sess._hand_right_7, get_dex3_preset("relaxed", "right"))

        # 1. Walk + 90 deg turn: hands remain relaxed with zero self-collision
        rec_walk = sess.execute(
            {"base_move": {"target_xy": [0.6, 0.0], "turn_deg": 90.0}, "wait_s": 0.3},
            observation_id=obs0["observation_id"],
        )
        assert rec_walk["status"] == "ok" and rec_walk["fell"] is False
        assert not any(sess._telemetry["self_collision"]), "Walk with relaxed hands had self-collision"
        assert rec_walk["cmd_vs_measured"]["pelvis_pos_err_m"] <= 0.08

        # 2. Deferred grasp reach on right hand: opens during approach, closes at end, left stays relaxed
        n_before = len(sess._telemetry["hand_meas_14"])
        rec_grasp = sess.execute(
            {
                "duration_s": 1.2,
                "hands": {
                    "right": {
                        "frame": "O",
                        "waypoints": [{"pos": [0.34, -0.16, 0.88], "orientation": "inward"}],
                        "grip": "closed",
                        "grip_at": "end",
                    }
                },
                "wait_s": 0.3,
            },
            observation_id=rec_walk["observation"]["observation_id"],
        )
        assert rec_grasp["status"] == "ok" and rec_grasp["fell"] is False
        assert rec_grasp["cmd_vs_measured"]["right_palm_err_m"] <= 0.08
        assert rec_grasp["cmd_vs_measured"]["grip"] == {"left": "open", "right": "closed"}
        # Right hand physically opened before end-of-motion closure (~t=0.6s = tick +30)
        mid_meas_r = sess._telemetry["hand_meas_14"][n_before + 30][7:14]
        assert float(np.max(np.abs(mid_meas_r))) < 0.15, f"Right hand did not open pre-grasp: {mid_meas_r}"
        # Left hand remained relaxed throughout
        assert np.allclose(sess._hand_left_7, get_dex3_preset("relaxed", "left"))

        # 3. Explicit release then return home: open -> relaxed smoothly
        rec_rel = sess.execute(
            {"duration_s": 0.5, "hands": {"right": {"grip": "open", "grip_at": "start"}}},
            observation_id=rec_grasp["observation"]["observation_id"],
        )
        assert rec_rel["status"] == "ok"
        assert sess._hand_posture["right"] == "open"
        rec_home = sess.execute(
            {"duration_s": 0.8, "hands": {"right": {"home": True}}},
            observation_id=rec_rel["observation"]["observation_id"],
        )
        assert rec_home["status"] == "ok"
        assert sess._hand_posture["right"] == "relaxed"
        assert np.allclose(sess._hand_right_7, get_dex3_preset("relaxed", "right"))
    finally:
        sess.close()




