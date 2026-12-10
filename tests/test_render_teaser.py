"""Tests for scripts/render_teaser.py: config parsing, feasibility metrics, stitching, and WebP smoke render."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "render_teaser.py"


def _load_render_teaser():
    spec = importlib.util.spec_from_file_location("render_teaser", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["render_teaser"] = mod
    spec.loader.exec_module(mod)
    return mod


rt = _load_render_teaser()

from s0_assets.registry import get_robot_spec
from s0_data.common import compute_grounded_standing_qpos


def _offscreen_gl_available() -> bool:
    """Check whether headless MuJoCo offscreen Renderer works in the current environment."""
    try:
        m = mujoco.MjModel.from_xml_string(
            "<mujoco><worldbody><geom type='sphere' size='0.1'/></worldbody></mujoco>"
        )
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        with mujoco.Renderer(m, height=64, width=64) as r:
            r.update_scene(d)
            rgb = r.render()
        return rgb.shape == (64, 64, 3)
    except Exception:
        return False


def _make_standing_clip_npz(
    path: Path,
    robot_name: str,
    *,
    num_frames: int = 20,
    fps: float = 50.0,
    z_offset: float = 0.0,
    x_vel: float = 0.0,
    joint_amp: float = 0.0,
    fmt: str = "s0_raw",
) -> Path:
    spec = get_robot_spec(robot_name)
    model = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
    q0, _ = compute_grounded_standing_qpos(model, spec)
    qpos_idx = [
        int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])
        for j in spec.joint_names
    ]
    t = np.arange(num_frames, dtype=np.float64) / float(fps)
    root_pos = np.repeat(q0[0:3][None, :], num_frames, axis=0)
    root_pos[:, 0] += x_vel * t
    root_pos[:, 2] += z_offset
    root_quat = np.repeat(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), num_frames, axis=0)
    joint_pos = np.repeat(q0[qpos_idx][None, :], num_frames, axis=0).astype(np.float32)
    if joint_amp != 0.0:
        # Oscillate shoulder pitch gently (or joint 0)
        j_i = (
            spec.joint_names.index("left_shoulder_pitch_joint")
            if "left_shoulder_pitch_joint" in spec.joint_names
            else 0
        )
        joint_pos[:, j_i] += (joint_amp * np.sin(2.0 * np.pi * t)).astype(np.float32)

    if fmt == "roto":
        qpos_arr = np.concatenate([root_pos, root_quat, joint_pos], axis=1).astype(np.float32)
        joint_names = np.asarray(["floating_base_joint", *spec.joint_names], dtype=str)
        np.savez_compressed(path, fps=np.float32(fps), qpos=qpos_arr, joint_names=joint_names)
    else:
        np.savez_compressed(
            path,
            fps=np.float32(fps),
            joint_names=np.asarray(spec.joint_names, dtype=str),
            root_pos=root_pos.astype(np.float32),
            root_quat=root_quat,
            joint_pos=joint_pos,
            clip_source="agent_synth",
        )
    return path


# ---------------------------------------------------------------------------
# 1. Config Parsing Tests
# ---------------------------------------------------------------------------


def test_config_parsing_grid_and_flat(tmp_path: Path) -> None:
    clip_a = tmp_path / "a.npz"
    clip_b = tmp_path / "b.npz"
    clip_a.write_bytes(b"")
    clip_b.write_bytes(b"")

    raw_2d = {
        "mode": "tracking",
        "title": "Closed-Loop Sparse5 Tracking",
        "fps": 25,
        "cell_width": 320,
        "cell_height": 240,
        "grid": [
            [
                {"robot": "unitree_g1", "motion": "a.npz", "capability": "Held-out Agile"},
                {"robot": "unitree_g1", "tier1_task": "wrist_shift", "camera": {"elevation": -18.0, "distance": 2.8}},
            ],
            [
                {"robot": "agibot_a3", "motion": "b.npz", "closed_chain": True},
                {"robot": "agibot_a3", "tier1_task": "push_disturbance", "closed_chain": True, "wrist_payload_kg": 1.5},
            ],
        ],
    }
    cfg_path = tmp_path / "grid.json"
    cfg_path.write_text(json.dumps(raw_2d), encoding="utf-8")

    cfg = rt.load_grid_config(cfg_path)
    assert cfg.mode == "tracking"
    assert (cfg.rows, cfg.cols) == (2, 2)
    assert len(cfg.cells) == 4
    assert cfg.col_titles == ["Held-out Agile", "6D Keypoint Edit"]
    assert cfg.row_labels[0] == "Unitree G1"
    assert "[Closed-Chain]" in cfg.row_labels[1]
    assert cfg.cells[0].motion == clip_a.resolve()
    assert cfg.cells[1].camera.distance == pytest.approx(2.8)
    assert cfg.cells[3].closed_chain is True
    assert cfg.cells[3].wrist_payload_kg == pytest.approx(1.5)

    # Flat cells format + mode override
    flat = {
        "cols": 2,
        "cells": [
            {"robot": "g1", "motion": "a.npz"},
            {"robot": "h2", "motion": "b.npz"},
        ],
    }
    cfg2 = rt.parse_grid_config_dict(flat, base_dir=tmp_path, mode_override="agent_synth")
    assert cfg2.mode == "agent_synth"
    assert (cfg2.rows, cfg2.cols) == (1, 2)
    assert cfg2.col_titles == ["Static Hold", "Crouch"]
    assert cfg2.cells[1].row == 0 and cfg2.cells[1].col == 1


def test_config_parsing_rejects_invalid_mode_and_bounds() -> None:
    with pytest.raises(ValueError, match="Unsupported teaser mode"):
        rt.parse_grid_config_dict({"mode": "invalid", "cells": [{"robot": "g1"}]})
    with pytest.raises(ValueError, match="out of bounds"):
        rt.parse_grid_config_dict({"rows": 1, "cols": 1, "cells": [{"row": 2, "col": 0, "robot": "g1"}]})


# ---------------------------------------------------------------------------
# 2. ECHO G1 BFS -> DFS Remap & Motion Loading Tests
# ---------------------------------------------------------------------------


def test_echo_g1_bfs_to_dfs_remap() -> None:
    spec = get_robot_spec("unitree_g1")
    bfs_vals = np.arange(29, dtype=np.float32)[None, :]  # unique ID per BFS slot
    dfs_vals = rt.remap_echo_g1_bfs_to_dfs(bfs_vals, spec.joint_names)
    assert dfs_vals.shape == (1, 29)

    bfs_index = {name: i for i, name in enumerate(rt.G1_ISAACLAB_BFS_JOINT_NAMES)}
    for dfs_i, jname in enumerate(spec.joint_names):
        assert float(dfs_vals[0, dfs_i]) == float(bfs_index[jname])

    # Spot check well-known permutation indices:
    # BFS slot 3 is left_hip_roll_joint -> DFS slot 1
    assert spec.joint_names[1] == "left_hip_roll_joint"
    assert float(dfs_vals[0, 1]) == 3.0
    # BFS slot 9 is left_knee_joint -> DFS slot 3
    assert spec.joint_names[3] == "left_knee_joint"
    assert float(dfs_vals[0, 3]) == 9.0
    # BFS slot 2 is waist_yaw_joint -> DFS slot 12
    assert spec.joint_names[12] == "waist_yaw_joint"
    assert float(dfs_vals[0, 12]) == 2.0


def test_load_kinematic_motion_roto_and_echo(tmp_path: Path) -> None:
    spec = get_robot_spec("unitree_g1")
    model = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))

    # Native roto .npz
    roto_path = _make_standing_clip_npz(tmp_path / "roto_clip.npz", "unitree_g1", num_frames=12, fmt="roto")
    loaded_roto = rt.load_kinematic_motion(roto_path, model, spec)
    assert loaded_roto.source_format == "roto"
    assert loaded_roto.qpos.shape == (12, model.nq)

    # Synthetic ECHO G1 .npz (BFS joint order, no joint_names, with FK body_pos_w)
    q0, _ = compute_grounded_standing_qpos(model, spec)
    qpos_idx = [
        int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])
        for j in spec.joint_names
    ]
    q_dfs = q0[qpos_idx].astype(np.float32)
    q_dfs[spec.joint_names.index("left_shoulder_pitch_joint")] = 0.85
    q_dfs[spec.joint_names.index("left_knee_joint")] = 0.90

    # Forward kinematics in DFS order to produce ground-truth body_pos_w
    data = mujoco.MjData(model)
    data.qpos[:] = q0
    data.qpos[qpos_idx] = q_dfs
    mujoco.mj_kinematics(model, data)
    body_pos_w = np.repeat(data.xpos[1:][None, :, :], 5, axis=0).astype(np.float32)
    body_quat_w = np.repeat(data.xquat[1:][None, :, :], 5, axis=0).astype(np.float32)

    # Convert DFS -> BFS to simulate ECHO G1 dataset export
    dfs_to_bfs_idx = [spec.joint_names.index(j) for j in rt.G1_ISAACLAB_BFS_JOINT_NAMES]
    q_bfs = np.repeat(q_dfs[dfs_to_bfs_idx][None, :], 5, axis=0)
    echo_path = tmp_path / "echo_g1.npz"
    np.savez_compressed(
        echo_path,
        fps=np.array([50], dtype=np.int64),
        joint_pos=q_bfs,
        body_pos_w=body_pos_w,
        body_quat_w=body_quat_w,
    )

    loaded_echo = rt.load_kinematic_motion(echo_path, model, spec, joint_order="auto")
    assert loaded_echo.source_format == "echo_g1"
    np.testing.assert_allclose(loaded_echo.qpos[0, qpos_idx], q_dfs, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Feasibility Metrics Tests
# ---------------------------------------------------------------------------


def test_feasibility_metrics_clean_vs_penetration_slip_and_vel() -> None:
    spec = get_robot_spec("unitree_g1")
    model = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
    q0, _ = compute_grounded_standing_qpos(model, spec)
    fps = 50.0
    T = 25

    # (a) Clean grounded standing trajectory
    q_clean = np.repeat(q0[None, :], T, axis=0)
    m_clean = rt.compute_feasibility_metrics(model, q_clean, fps, spec)
    assert m_clean.self_coll_mm == pytest.approx(0.0, abs=0.1)
    assert m_clean.floor_mm <= 1.0
    assert m_clean.vel_ratio == pytest.approx(0.0, abs=1e-6)
    assert m_clean.slip_cms == pytest.approx(0.0, abs=1e-3)

    # (b) Floor penetration: drop root z by 35 mm
    q_pen = q_clean.copy()
    q_pen[:, 2] -= 0.035
    m_pen = rt.compute_feasibility_metrics(model, q_pen, fps, spec)
    assert m_pen.floor_mm >= 30.0

    # (c) Horizontal stance foot slip: translate root X at 0.25 m/s (25 cm/s)
    q_slip = q_clean.copy()
    q_slip[:, 0] += (np.arange(T) / fps) * 0.25
    m_slip = rt.compute_feasibility_metrics(model, q_slip, fps, spec)
    assert 20.0 <= m_slip.slip_cms <= 30.0

    # (d) Joint velocity spike: 25 rad/s on knee (limit = 20 rad/s -> vel_ratio >= 1.2)
    q_fast = q_clean.copy()
    knee_adr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_knee_joint")])
    q_fast[5:, knee_adr] += 0.5  # 0.5 rad in 0.02 s = 25 rad/s
    m_fast = rt.compute_feasibility_metrics(model, q_fast, fps, spec)
    assert m_fast.vel_ratio >= 1.2

    # (e) Precomputed roto_qa passthrough & explicit override
    m_qa = rt.compute_feasibility_metrics(
        model,
        q_clean,
        fps,
        spec,
        roto_qa={"selfcol_max_mm": 0.4, "pen_max_mm": 0.8, "slip_cms": 3.2},
        overrides={"slip_cms": 1.5},
    )
    assert m_qa.self_coll_mm == pytest.approx(0.4)
    assert m_qa.floor_mm == pytest.approx(0.8)
    assert m_qa.slip_cms == pytest.approx(1.5)
    assert m_qa.source == "override"


# ---------------------------------------------------------------------------
# 4. HUD Overlay, Grid Stitching & Animated WebP Encoding Tests
# ---------------------------------------------------------------------------


def test_hud_stitching_and_webp_encoding(tmp_path: Path) -> None:
    cfg = rt.parse_grid_config_dict(
        {
            "mode": "retarget",
            "title": "Retarget Feasibility Showcase",
            "subtitle": "3 Robots x 2 Motions",
            "rows": 2,
            "cols": 2,
            "cell_width": 240,
            "cell_height": 180,
            "row_labels": ["Unitree G1", "AgiBot A3"],
            "col_titles": ["Locomotion", "Agile Jump"],
            "cells": [
                {"row": 0, "col": 0, "robot": "unitree_g1"},
                {"row": 0, "col": 1, "robot": "unitree_g1"},
                {"row": 1, "col": 0, "robot": "agibot_a3"},
                {"row": 1, "col": 1, "robot": "agibot_a3"},
            ],
        },
        base_dir=tmp_path,
    )

    feas = rt.FeasibilityMetrics(self_coll_mm=0.0, floor_mm=0.4, vel_ratio=0.62, slip_cms=2.1)
    frames: list[Image.Image] = []
    for f in range(6):
        rgb = np.full((180, 240, 3), 210 - f * 10, dtype=np.uint8)
        cell_imgs = {
            (0, 0): rt.draw_cell_hud(rgb, mode="retarget", top_title="Walk", top_badge="roto", feasibility=feas),
            (0, 1): rt.draw_cell_hud(rgb, mode="agent_synth", top_title="Crouch", synth_caption="Pelvis z=0.62m"),
            (1, 0): rt.draw_cell_hud(
                rgb, mode="tracking", top_badge="Closed-Chain", tracking_mpjpe_mm=28.4, tracking_kp_mm=19.2, capability="Held-out Agile"
            ),
            # Leave (1, 1) absent to test placeholder cell handling
        }
        stitched = rt.stitch_grid_frame(cell_imgs, cfg)
        frames.append(stitched)

    # Check mosaic dimensions: row_lbl_w(132) + divider(2) + 2*240 + divider(2) = 616
    assert frames[0].size == (132 + 2 + 2 * 240 + 2, 44 + 30 + 2 + 2 * 180 + 2)

    out_webp = tmp_path / "stitched.webp"
    rt.save_animated_webp(frames, out_webp, fps=25.0, quality=82, method=4)
    assert out_webp.exists() and out_webp.stat().st_size > 200
    with Image.open(out_webp) as im:
        assert im.format == "WEBP"
        assert getattr(im, "is_animated", False) is True
        assert getattr(im, "n_frames", 1) == 6


# ---------------------------------------------------------------------------
# 5. End-to-End Offscreen MuJoCo 10-frame 1x2 Animated WebP Smoke Render
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _offscreen_gl_available(), reason="Headless MuJoCo EGL/OSMesa offscreen GL unavailable")
def test_offscreen_mujoco_smoke_render_1x2_webp(tmp_path: Path) -> None:
    clip_g1 = _make_standing_clip_npz(tmp_path / "g1_wave.npz", "unitree_g1", num_frames=24, fps=50.0, joint_amp=0.35)
    clip_a3 = _make_standing_clip_npz(tmp_path / "a3_wave.npz", "agibot_a3", num_frames=24, fps=50.0, joint_amp=0.35)

    # 1x2 retarget mode smoke test (10 frames)
    cfg_ret = rt.parse_grid_config_dict(
        {
            "mode": "retarget",
            "title": "Smoke Test 1x2",
            "rows": 1,
            "cols": 2,
            "cell_width": 256,
            "cell_height": 192,
            "fps": 25.0,
            "max_frames": 10,
            "cells": [
                {"row": 0, "col": 0, "robot": "unitree_g1", "motion": str(clip_g1), "title": "Unitree G1"},
                {"row": 0, "col": 1, "robot": "agibot_a3", "motion": str(clip_a3), "title": "AgiBot A3"},
            ],
        },
        base_dir=tmp_path,
    )
    out_ret = tmp_path / "smoke_retarget_1x2.webp"
    summary_ret = rt.render_teaser_grid(cfg_ret, out_ret)
    assert out_ret.exists() and summary_ret["webp_bytes"] > 1000
    assert summary_ret["num_frames"] == 10
    with Image.open(out_ret) as im:
        assert im.format == "WEBP"
        assert getattr(im, "is_animated", False) is True
        assert getattr(im, "n_frames", 1) == 10

    # 1x1 agent_synth smoke test verifying 3D sparse5 overlay injection
    cfg_synth = rt.parse_grid_config_dict(
        {
            "mode": "agent_synth",
            "rows": 1,
            "cols": 1,
            "cell_width": 224,
            "cell_height": 168,
            "fps": 25.0,
            "max_frames": 6,
            "cells": [{"row": 0, "col": 0, "robot": "unitree_g1", "motion": str(clip_g1), "title": "Static Hold"}],
        },
        base_dir=tmp_path,
    )
    out_synth = tmp_path / "smoke_synth.webp"
    summary_synth = rt.render_teaser_grid(cfg_synth, out_synth)
    assert out_synth.exists() and summary_synth["webp_bytes"] > 500
    assert summary_synth["num_frames"] == 6

    # 1x1 tracking smoke test (live PD-only closed-chain AgiBot A3, 6 frames)
    cfg_track = rt.parse_grid_config_dict(
        {
            "mode": "tracking",
            "rows": 1,
            "cols": 1,
            "cell_width": 224,
            "cell_height": 168,
            "fps": 25.0,
            "max_frames": 6,
            "cells": [
                {
                    "row": 0,
                    "col": 0,
                    "robot": "agibot_a3",
                    "tier1_task": "static_hold",
                    "closed_chain": True,
                    "capability": "Stillness",
                }
            ],
        },
        base_dir=tmp_path,
    )
    out_track = tmp_path / "smoke_tracking_a3_cc.webp"
    summary_track = rt.render_teaser_grid(cfg_track, out_track)
    assert out_track.exists() and summary_track["webp_bytes"] > 500
    assert summary_track["num_frames"] == 6
    assert summary_track["cells"][0]["tracking"]["closed_chain"] is True
    assert summary_track["cells"][0]["tracking"]["has_policy"] is False
    assert summary_track["cells"][0]["top_badge"] == "PD Stand Baseline"
    assert summary_track["cells"][0]["tracking"]["mean_mpjpe_mm"] is None


# ---------------------------------------------------------------------------
# 6. Regression Tests for P1 #8, #9, #10 and P2 Findings
# ---------------------------------------------------------------------------


def test_p1_8_live_tracking_reference_echo_and_roto_a3_31_to_29(tmp_path: Path) -> None:
    # (a) ECHO G1 sample: canonical loader must remap BFS -> DFS (< 1 mm vs body_pos_w)
    g1_spec = get_robot_spec("unitree_g1")
    g1_model = mujoco.MjModel.from_xml_path(str(g1_spec.mjcf_path))
    echo_sample = REPO_ROOT / ".tmp_echo_samples" / "sample_100style.npz"
    if not echo_sample.is_file():
        # Synthesize a self-contained 60-frame ECHO G1 BFS clip with ground-truth FK body_pos_w
        T_syn = 60
        data = mujoco.MjData(g1_model)
        j_qadr = [int(g1_model.jnt_qposadr[mujoco.mj_name2id(g1_model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in g1_spec.joint_names]
        bfs_idx = [list(g1_spec.joint_names).index(jn) for jn in rt.G1_ISAACLAB_BFS_JOINT_NAMES]
        jp_dfs = np.zeros((T_syn, len(g1_spec.joint_names)), dtype=np.float32)
        for j in range(len(g1_spec.joint_names)):
            jp_dfs[:, j] = 0.25 * np.sin(np.linspace(0.0, 2.0 * np.pi, T_syn) + 0.3 * j)
        bp_w = np.zeros((T_syn, g1_model.nbody - 1, 3), dtype=np.float32)
        bq_w = np.zeros((T_syn, g1_model.nbody - 1, 4), dtype=np.float32)
        for t in range(T_syn):
            data.qpos[:] = 0.0
            data.qpos[:3] = [0.01 * t, 0.0, 0.78]
            data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            for j, adr in enumerate(j_qadr):
                data.qpos[adr] = float(jp_dfs[t, j])
            mujoco.mj_kinematics(g1_model, data)
            bp_w[t] = data.xpos[1:]
            bq_w[t] = data.xquat[1:]
        echo_sample = tmp_path / "synth_echo_bfs.npz"
        np.savez(echo_sample, fps=np.array([50]), joint_pos=jp_dfs[:, bfs_idx], body_pos_w=bp_w, body_quat_w=bq_w)

    ref_echo = rt.load_tracking_reference(echo_sample, g1_spec, target_fps=50.0)
    assert ref_echo.source_format == "echo_g1"
    T_echo = ref_echo.sparse5_kp.shape[0]
    assert ref_echo.sparse5_kp.shape == (T_echo, 6, 7)
    assert ref_echo.tracked_body_pos is not None
    assert ref_echo.tracked_body_pos.shape == (T_echo, len(g1_spec.tracked_bodies), 3)
    assert ref_echo.init_root_pos is not None
    assert ref_echo.init_root_quat is not None
    assert ref_echo.init_joint_pos is not None
    assert ref_echo.init_root_vel is not None and ref_echo.init_root_vel.shape == (6,)
    assert ref_echo.init_joint_vel is not None and ref_echo.init_joint_vel.shape == (g1_spec.num_joints,)

    # Verify remapped FK matches body_pos_w to < 1 mm (fixing the 252 mm bug!)
    loaded_echo = rt.load_kinematic_motion(echo_sample, g1_model, g1_spec)
    fk_pos, _ = rt.compute_sparse5_fk(g1_model, g1_spec, loaded_echo.qpos)
    max_diff_mm = float(np.max(np.linalg.norm(ref_echo.sparse5_kp[:, :, :3] - fk_pos, axis=-1))) * 1000.0
    assert max_diff_mm < 1.0

    raw_echo = np.load(echo_sample, allow_pickle=True)
    bp = np.asarray(raw_echo["body_pos_w"], dtype=np.float64)
    # Check Chamfer/nearest-body error on sampled frames against ECHO ground-truth body_pos_w
    for t in (0, T_echo // 3, (2 * T_echo) // 3, T_echo - 1):
        dists = np.linalg.norm(ref_echo.sparse5_kp[t, :, None, :3] - bp[t, None, :, :], axis=-1)
        assert float(np.max(np.min(dists, axis=1))) * 1000.0 < 1.0

    # (b) Native roto qpos .npz for Unitree G1 (30 Hz -> 50 Hz) with permuted joint_names
    roto_g1_path = tmp_path / "roto_g1_permuted.npz"
    q0_g1, _ = compute_grounded_standing_qpos(g1_model, g1_spec)
    qpos_idx_g1 = [
        int(g1_model.jnt_qposadr[mujoco.mj_name2id(g1_model, mujoco.mjtObj.mjOBJ_JOINT, j)])
        for j in g1_spec.joint_names
    ]
    T_roto = 15
    q_roto_g1 = np.repeat(q0_g1[None, :], T_roto, axis=0)
    q_roto_g1[:, 0] += np.linspace(0.0, 0.4, T_roto)
    q_roto_g1[:, qpos_idx_g1[g1_spec.joint_names.index("left_shoulder_pitch_joint")]] += 0.6
    perm = list(reversed(range(g1_spec.num_joints)))
    perm_names = ["free_joint", *[g1_spec.joint_names[i] for i in perm]]
    perm_hinges = q_roto_g1[:, [qpos_idx_g1[i] for i in perm]]
    np.savez_compressed(
        roto_g1_path,
        fps=np.float32(30.0),
        qpos=np.concatenate([q_roto_g1[:, :7], perm_hinges], axis=1).astype(np.float32),
        joint_names=np.asarray(perm_names, dtype=str),
    )
    ref_roto_g1 = rt.load_tracking_reference(roto_g1_path, g1_spec, target_fps=50.0)
    assert ref_roto_g1.source_format == "roto"
    assert ref_roto_g1.fps == pytest.approx(50.0)
    assert ref_roto_g1.tracked_body_pos is not None
    # Frame 0 FK must match exact q_roto_g1[0] to < 0.5 mm
    expected_s5_0, _ = rt.compute_sparse5_fk(g1_model, g1_spec, q_roto_g1[:1])
    assert float(np.max(np.linalg.norm(ref_roto_g1.sparse5_kp[0, :, :3] - expected_s5_0[0], axis=-1))) * 1000.0 < 0.5

    # (c) Native roto qpos .npz for AgiBot A3 with 31 hinge joints (29 body + 2 head -> 29 mapped)
    a3_spec = get_robot_spec("agibot_a3")
    a3_model = mujoco.MjModel.from_xml_path(str(a3_spec.mjcf_path))
    q0_a3, _ = compute_grounded_standing_qpos(a3_model, a3_spec)
    qpos_idx_a3 = [
        int(a3_model.jnt_qposadr[mujoco.mj_name2id(a3_model, mujoco.mjtObj.mjOBJ_JOINT, j)])
        for j in a3_spec.joint_names
    ]
    q_a3_29 = np.repeat(q0_a3[qpos_idx_a3][None, :], 10, axis=0)
    q_a3_29[:, a3_spec.joint_names.index("left_elbow_joint")] += 0.55
    head_2 = np.full((10, 2), 0.25, dtype=np.float64)
    a3_31_names = ["free_joint", "head_yaw_joint", "head_pitch_joint", *a3_spec.joint_names]
    a3_31_qpos = np.concatenate(
        [np.repeat(q0_a3[:7][None, :], 10, axis=0), head_2, q_a3_29], axis=1
    ).astype(np.float32)
    roto_a3_path = tmp_path / "roto_a3_31dof.npz"
    np.savez_compressed(
        roto_a3_path,
        fps=np.float32(50.0),
        qpos=a3_31_qpos,
        joint_names=np.asarray(a3_31_names, dtype=str),
    )
    ref_roto_a3 = rt.load_tracking_reference(roto_a3_path, a3_spec, target_fps=50.0)
    assert ref_roto_a3.source_format == "roto"
    assert ref_roto_a3.sparse5_kp.shape == (10, 6, 7)
    assert ref_roto_a3.tracked_body_pos is not None
    assert ref_roto_a3.tracked_body_pos.shape == (10, len(a3_spec.tracked_bodies), 3)
    np.testing.assert_allclose(ref_roto_a3.init_joint_pos, q_a3_29[0], atol=1e-5)


def test_p1_9_every_frame_spikes_cropped_qa_and_terrain_clearance(tmp_path: Path) -> None:
    spec = get_robot_spec("unitree_g1")
    model = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
    q0, _ = compute_grounded_standing_qpos(model, spec)
    fps = 50.0

    # (a) Single-frame self-collision spike AND single-frame floor penetration spike in a 650-frame clip
    # Placed at odd frame indices (325, 401) that any stride >= 2 would miss.
    T = 650
    q_traj = np.repeat(q0[None, :], T, axis=0)

    # Inject a known single-frame self-collision at t = 325
    q_coll_frame = q0.copy()
    for jname, val in (
        ("left_shoulder_pitch_joint", 0.2),
        ("left_shoulder_roll_joint", -0.6),
        ("left_shoulder_yaw_joint", -0.8),
        ("left_elbow_joint", 1.4),
    ):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        q_coll_frame[int(model.jnt_qposadr[jid])] = val
    q_traj[325] = q_coll_frame

    # Inject a known single-frame 55 mm floor penetration spike at t = 401
    q_floor_frame = q0.copy()
    q_floor_frame[2] -= 0.055
    q_traj[401] = q_floor_frame

    expected_coll = rt.compute_feasibility_metrics(model, q_coll_frame[None, :], fps, spec).self_coll_mm
    expected_floor = rt.compute_feasibility_metrics(model, q_floor_frame[None, :], fps, spec).floor_mm
    assert expected_coll > 50.0
    assert expected_floor >= 50.0

    m_full = rt.compute_feasibility_metrics(model, q_traj, fps, spec)
    assert m_full.self_coll_mm == pytest.approx(expected_coll, abs=0.5)
    assert m_full.floor_mm == pytest.approx(expected_floor, abs=0.5)

    # (b) Terrain boxes: clearance measured against rendered terrain surface height (z = 0.50 m), not z = 0
    box_top = 0.50
    box_corners = np.array(
        [[[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-0.5, box_top)]],
        dtype=np.float64,
    )
    q_on_box = np.repeat(q0[None, :], 12, axis=0)
    q_on_box[:, 2] += box_top
    m_on_box = rt.compute_feasibility_metrics(model, q_on_box, fps, spec, terrain_boxes=box_corners)
    assert m_on_box.floor_mm <= 1.0
    assert m_on_box.slip_cms is not None and m_on_box.slip_cms == pytest.approx(0.0, abs=1e-3)

    # Penetrate 40 mm into the 0.50 m box top (still 0.46 m above z = 0!)
    q_in_box = q_on_box.copy()
    q_in_box[:, 2] -= 0.040
    m_in_box = rt.compute_feasibility_metrics(model, q_in_box, fps, spec, terrain_boxes=box_corners)
    assert m_in_box.floor_mm == pytest.approx(40.0, abs=2.0)

    # (c) Cropped clip must compute interval-specific QA instead of blindly showing whole-clip roto_qa
    if _offscreen_gl_available():
        q_crop_clip = np.repeat(q0[None, :], 60, axis=0)
        q_crop_clip[10, 2] -= 0.050  # 50 mm floor penetration spike only on frame 10
        roto_clip_path = tmp_path / "roto_with_qa.npz"
        joint_names = np.asarray(["floating_base_joint", *spec.joint_names], dtype=str)
        info_json = json.dumps({"qa": {"selfcol_max_mm": 0.0, "pen_max_mm": 0.0, "slip_cms": 0.0}})
        np.savez_compressed(
            roto_clip_path,
            fps=np.float32(50.0),
            qpos=q_crop_clip.astype(np.float32),
            joint_names=joint_names,
            info=np.asarray(info_json),
        )

        # Crop to first 10 frames @ 25 Hz (native source frames 0..18, containing spike at frame 10)
        cfg_spike_crop = rt.parse_grid_config_dict(
            {
                "mode": "retarget",
                "rows": 1,
                "cols": 1,
                "cell_width": 160,
                "cell_height": 120,
                "fps": 25.0,
                "max_frames": 10,
                "cells": [{"row": 0, "col": 0, "robot": "unitree_g1", "motion": str(roto_clip_path)}],
            },
            base_dir=tmp_path,
        )
        sum_spike = rt.render_teaser_grid(cfg_spike_crop, tmp_path / "crop_spike.webp")
        feas_spike = sum_spike["cells"][0]["feasibility"]
        assert feas_spike["source"] == "computed"
        assert feas_spike["floor_mm"] >= 45.0

        # Crop to clean tail [30, 60): must also recompute and report ~0 mm floor penetration
        cfg_clean_crop = rt.parse_grid_config_dict(
            {
                "mode": "retarget",
                "rows": 1,
                "cols": 1,
                "cell_width": 160,
                "cell_height": 120,
                "fps": 25.0,
                "cells": [
                    {
                        "row": 0,
                        "col": 0,
                        "robot": "unitree_g1",
                        "motion": str(roto_clip_path),
                        "start_frame": 30,
                    }
                ],
            },
            base_dir=tmp_path,
        )
        sum_clean = rt.render_teaser_grid(cfg_clean_crop, tmp_path / "crop_clean.webp")
        feas_clean = sum_clean["cells"][0]["feasibility"]
        assert feas_clean["source"] == "computed"
        assert feas_clean["floor_mm"] <= 1.0


def test_p1_10_post_step_alignment_init_state_and_honest_mpjpe_hud(tmp_path: Path) -> None:
    spec = get_robot_spec("unitree_g1")
    model = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
    q0, _ = compute_grounded_standing_qpos(model, spec)

    # Create a clip starting at x = 1.5 m, y = -0.6 m translating at vx = 1.0 m/s (20 mm/step at 50 Hz)
    T = 20
    fps = 50.0
    t_arr = np.arange(T, dtype=np.float64) / fps
    qpos_idx = [
        int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])
        for j in spec.joint_names
    ]
    root_pos = np.repeat(q0[0:3][None, :], T, axis=0)
    root_pos[:, 0] = 1.5 + 1.0 * t_arr
    root_pos[:, 1] = -0.6
    root_quat = np.repeat(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), T, axis=0)
    joint_pos = np.repeat(q0[qpos_idx][None, :], T, axis=0).astype(np.float32)

    clip_path = tmp_path / "moving_g1.npz"
    np.savez_compressed(
        clip_path,
        fps=np.float32(fps),
        joint_names=np.asarray(spec.joint_names, dtype=str),
        root_pos=root_pos.astype(np.float32),
        root_quat=root_quat,
        joint_pos=joint_pos,
    )

    ref = rt.load_tracking_reference(clip_path, spec, target_fps=50.0)
    assert ref.init_root_pos is not None
    assert ref.init_root_vel is not None
    assert ref.init_root_pos[0] == pytest.approx(1.5, abs=1e-5)
    assert ref.init_root_vel[0] == pytest.approx(1.0, abs=1e-4)

    cell = rt.CellConfig(row=0, col=0, robot="unitree_g1", motion=clip_path)
    rollout = rt._run_live_tracking_rollout(spec, cell, max_sim_steps=5)
    assert rollout.has_policy is False
    assert rollout.mpjpe_mm is not None

    # Verify live rollout was initialized at frame 0 (x ~ 1.5, y ~ -0.6) instead of origin (0, 0)
    assert abs(float(rollout.robot_qpos[0, 0]) - 1.5) < 0.08
    assert abs(float(rollout.robot_qpos[0, 1]) - (-0.6)) < 0.08

    # Verify post-step state at step t is scored against ref frame t + 1 (not t) and mj_forward matches FK
    np.testing.assert_allclose(rollout.ref_kp_pos[0], ref.sparse5_kp[1, :, :3], atol=1e-5)
    act_s5, _, act_tb = rt.compute_tracked_and_sparse5_fk(model, spec, rollout.robot_qpos)
    for step_t in range(len(rollout.robot_qpos)):
        t_next = min(step_t + 1, len(ref.sparse5_kp) - 1)
        exp_kp_mm = float(np.mean(np.linalg.norm(act_s5[step_t] - ref.sparse5_kp[t_next, :, :3], axis=-1))) * 1000.0
        exp_mpjpe_mm = float(np.mean(np.linalg.norm(act_tb[step_t] - ref.tracked_body_pos[t_next], axis=-1))) * 1000.0
        assert float(rollout.kp_err_mm[step_t]) == pytest.approx(exp_kp_mm, abs=0.05)
        assert float(rollout.mpjpe_mm[step_t]) == pytest.approx(exp_mpjpe_mm, abs=0.05)

    # Recorded rollout with ONLY keypoints must omit MPJPE (NOT copy kp_err_mm into mpjpe_mm!)
    rec_only_kp = tmp_path / "recorded_kp_only.npz"
    np.savez_compressed(
        rec_only_kp,
        fps=np.float32(50.0),
        robot_qpos=rollout.robot_qpos.astype(np.float32),
        ref_kp_pos=rollout.ref_kp_pos,
        ref_kp_rot=rollout.ref_kp_rot,
    )
    loaded_rec = rt._load_recorded_rollout(rec_only_kp, model, spec, rt.CellConfig(row=0, col=0, robot="unitree_g1"))
    assert loaded_rec.mpjpe_mm is None
    assert rt.format_tracking_hud_text(None, 24.3) == "KP: 24.3 mm"
    assert "MPJPE" not in rt.format_tracking_hud_text(None, 24.3)
    assert rt.format_tracking_hud_text(31.2, 24.3) == "MPJPE: 31.2 mm | KP: 24.3 mm"

    rgb = np.full((180, 240, 3), 200, dtype=np.uint8)
    hud_no_mpjpe = rt.draw_cell_hud(rgb, mode="tracking", tracking_mpjpe_mm=None, tracking_kp_mm=24.3)
    assert hud_no_mpjpe.size == (240, 180)


def test_p2_airborne_slip_na_and_honest_synth_and_baseline_labels(tmp_path: Path) -> None:
    spec = get_robot_spec("unitree_g1")
    model = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
    q0, _ = compute_grounded_standing_qpos(model, spec)
    fps = 50.0
    T = 25

    # (a) Airborne translating G1 0.5 m above floor at 0.25 m/s -> MUST report slip_cms=None ("Slip: N/A")!
    q_air = np.repeat(q0[None, :], T, axis=0)
    q_air[:, 2] += 0.50
    q_air[:, 0] += (np.arange(T) / fps) * 0.25
    m_air = rt.compute_feasibility_metrics(model, q_air, fps, spec)
    assert m_air.slip_cms is None
    assert m_air.to_dict()["slip_cms"] is None
    assert rt.format_slip_text(m_air.slip_cms) == "Slip: N/A"

    rgb = np.full((180, 240, 3), 200, dtype=np.uint8)
    hud_air = rt.draw_cell_hud(rgb, mode="retarget", feasibility=m_air)
    assert hud_air.size == (240, 180)

    # (b) agent_synth: FK-derived keypoints -> "Sparse5 FK", commanded targets -> "IK Target"
    if _offscreen_gl_available():
        clip_fk = _make_standing_clip_npz(tmp_path / "synth_fk.npz", "unitree_g1", num_frames=12, fps=50.0)
        cfg_fk = rt.parse_grid_config_dict(
            {
                "mode": "agent_synth",
                "rows": 1,
                "cols": 1,
                "cell_width": 160,
                "cell_height": 120,
                "fps": 25.0,
                "max_frames": 4,
                "cells": [{"row": 0, "col": 0, "robot": "unitree_g1", "motion": str(clip_fk)}],
            },
            base_dir=tmp_path,
        )
        sum_fk = rt.render_teaser_grid(cfg_fk, tmp_path / "synth_fk.webp")
        assert sum_fk["cells"][0]["agent_synth"]["sparse5_source"] == "achieved_fk"
        assert sum_fk["cells"][0]["agent_synth"]["badge"] == "Sparse5 FK"
        assert sum_fk["cells"][0]["top_badge"] == "Sparse5 FK"

        # Now save a synth clip WITH explicit commanded target keypoints
        d_fk = dict(np.load(clip_fk, allow_pickle=True))
        loaded_fk = rt.load_kinematic_motion(clip_fk, model, spec)
        cmd_pos, cmd_quat = rt.compute_sparse5_fk(model, spec, loaded_fk.qpos)
        cmd_pos = cmd_pos.copy()
        cmd_pos[:, 2:4, 2] += 0.08  # offset wrist targets from achieved FK
        clip_cmd = tmp_path / "synth_cmd.npz"
        np.savez_compressed(clip_cmd, **d_fk, cmd_sparse5_pos_w=cmd_pos, cmd_sparse5_quat_w=cmd_quat)

        cfg_cmd = rt.parse_grid_config_dict(
            {
                "mode": "agent_synth",
                "rows": 1,
                "cols": 1,
                "cell_width": 160,
                "cell_height": 120,
                "fps": 25.0,
                "max_frames": 4,
                "cells": [{"row": 0, "col": 0, "robot": "unitree_g1", "motion": str(clip_cmd)}],
            },
            base_dir=tmp_path,
        )
        sum_cmd = rt.render_teaser_grid(cfg_cmd, tmp_path / "synth_cmd.webp")
        assert sum_cmd["cells"][0]["agent_synth"]["sparse5_source"] == "commanded_target"
        assert sum_cmd["cells"][0]["agent_synth"]["badge"] == "IK Target"
        assert sum_cmd["cells"][0]["top_badge"] == "IK Target"
