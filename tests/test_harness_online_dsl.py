"""Unit tests for the online deterministic sparse5 command compiler (s0_data.agent_synth.online)."""

from __future__ import annotations

import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from s0_assets.hands import compute_virtual_palm_pose, get_hand_spec
from s0_data.agent_synth.core.locomotion import quintic_hermite
from s0_data.agent_synth.dsl import (
    SPARSE5_ORDER,
    get_default_nominal_pose,
    get_robot_profile,
    quat_from_euler_xyz,
    quat_from_yaw,
    quat_mul_wxyz,
    quat_normalize_wxyz,
    rot_z_2d,
)
from s0_data.agent_synth.online import (
    CommandRejectedError,
    CompiledTrajectory,
    HandCommand,
    ObsFrameO,
    OnlineSparse5Compiler,
    OnlineStartState,
    PalmWaypoint,
    Sparse5Command,
    compile_command,
    palm_axes_from_quat,
    palm_to_wrist_pose,
    parse_command,
    quat_angle_rad,
    quat_to_mat_wxyz,
    resolve_palm_orientation,
    se2_from_pelvis,
    wrist_to_palm_pose,
    yaw_from_quat_wxyz,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_quintic_hermite_nonuniform_knots():
    t = np.array([0, 0.17, 0.9, 1.3])
    p = np.array([[0, 0, 0], [0.1, 0.1, 0.1], [0.2, 0.2, -0.3], [0.3, 0, 0]])
    v = np.array([[0, 0, 0], [0.2, 0.3, 0], [0.3, 0, 0], [0, 0, 0]])
    path = quintic_hermite(t, p, v)
    np.testing.assert_allclose(path(t), p, atol=1e-12)
    np.testing.assert_allclose(path(t, nu=1), v, atol=1e-12)
    np.testing.assert_allclose(path(t, nu=2), 0, atol=1e-12)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_trajectory_invariants(
    traj: CompiledTrajectory,
    start: OnlineStartState,
    *,
    pos_tol_m: float = 1e-4,
    ori_tol_deg: float = 0.1,
) -> None:
    """Assert finiteness, dtype, unit quaternion continuity, palm consistency, and exact t=0 continuity."""
    assert isinstance(traj, CompiledTrajectory)
    t_len = traj.sparse5_pos_W.shape[0]
    assert t_len >= 2
    assert traj.sparse5_pos_W.shape == (t_len, 6, 3)
    assert traj.sparse5_quat_W.shape == (t_len, 6, 4)
    assert traj.sparse5_pos_O.shape == (t_len, 6, 3)
    assert traj.sparse5_quat_O.shape == (t_len, 6, 4)
    assert traj.sparse5_pos_W.dtype == np.float32
    assert traj.sparse5_quat_W.dtype == np.float32
    assert traj.sparse5_pos_O.dtype == np.float32
    assert traj.sparse5_quat_O.dtype == np.float32

    for name, arr in (
        ("sparse5_pos_W", traj.sparse5_pos_W),
        ("sparse5_quat_W", traj.sparse5_quat_W),
        ("sparse5_pos_O", traj.sparse5_pos_O),
        ("sparse5_quat_O", traj.sparse5_quat_O),
    ):
        assert np.isfinite(arr).all(), f"{name} contains non-finite values"

    # Unit quaternions + temporal sign continuity
    for q_arr in (traj.sparse5_quat_W, traj.sparse5_quat_O):
        norms = np.linalg.norm(q_arr.astype(np.float64), axis=-1)
        assert np.allclose(norms, 1.0, atol=1e-5)
        dots = np.sum(q_arr[:-1].astype(np.float64) * q_arr[1:].astype(np.float64), axis=-1)
        assert float(dots.min()) >= -1e-5

    # Exact t=0 continuity in world W and observation frame O
    assert start.sparse5_pos_W is not None and start.sparse5_quat_W is not None
    pos_err_w = float(np.linalg.norm(traj.sparse5_pos_W[0].astype(np.float64) - start.sparse5_pos_W, axis=-1).max())
    ori_err_w = float(np.degrees(quat_angle_rad(traj.sparse5_quat_W[0].astype(np.float64), start.sparse5_quat_W)).max())
    assert pos_err_w < pos_tol_m, f"t=0 world pos discontinuity: {pos_err_w:.6f} m"
    assert ori_err_w < ori_tol_deg, f"t=0 world ori discontinuity: {ori_err_w:.4f} deg"

    pos_err_o = float(np.linalg.norm(traj.sparse5_pos_O[0].astype(np.float64) - start.sparse5_pos_O, axis=-1).max())
    ori_err_o = float(np.degrees(quat_angle_rad(traj.sparse5_quat_O[0].astype(np.float64), start.sparse5_quat_O)).max())
    assert pos_err_o < pos_tol_m, f"t=0 O-frame pos discontinuity: {pos_err_o:.6f} m"
    assert ori_err_o < ori_tol_deg, f"t=0 O-frame ori discontinuity: {ori_err_o:.4f} deg"

    # World <-> O frame consistency across entire trajectory
    p_w_check, q_w_check = start.obs_frame.O_to_world_pose(
        traj.sparse5_pos_O.astype(np.float64), traj.sparse5_quat_O.astype(np.float64)
    )
    assert np.allclose(p_w_check, traj.sparse5_pos_W.astype(np.float64), atol=1e-4)
    assert float(np.degrees(quat_angle_rad(q_w_check, traj.sparse5_quat_W.astype(np.float64))).max()) < 0.05

    # Palm target consistency with wrist trajectory
    for side, w_idx in (("left", 2), ("right", 3)):
        assert side in traj.palm_target_pos_W and side in traj.palm_target_quat_W
        p_loc, q_loc = start.palm_offset_for_side(side)
        pp_exp, pq_exp = wrist_to_palm_pose(
            traj.sparse5_pos_W[:, w_idx].astype(np.float64),
            traj.sparse5_quat_W[:, w_idx].astype(np.float64),
            p_loc,
            q_loc,
        )
        assert np.allclose(traj.palm_target_pos_W[side].astype(np.float64), pp_exp, atol=2e-4)
        assert float(np.degrees(quat_angle_rad(traj.palm_target_quat_W[side].astype(np.float64), pq_exp)).max()) < 0.05


def _make_perturbed_g1_state(hand_spec=None) -> OnlineStartState:
    """Create a realistic non-nominal perturbed measured G1 state at an arbitrary world pose."""
    nom = get_default_nominal_pose("unitree_g1")
    pos_O = nom.pos.copy()
    quat_O = nom.quat.copy()

    # Perturb pelvis height + small roll/pitch (yaw stays 0 in O)
    pos_O[0, 2] -= 0.055  # slightly crouched
    quat_O[0] = quat_from_euler_xyz(np.radians([3.5, 4.2, 0.0]))

    # Perturb torso offset + pitch/roll/yaw
    pos_O[1] = pos_O[0] + np.array([0.012, -0.008, 0.045])
    quat_O[1] = quat_from_euler_xyz(np.radians([-2.0, 9.5, -6.0]))

    # Perturb left & right wrists to arbitrary non-nominal poses
    pos_O[2] = np.array([0.22, 0.24, 0.84])
    quat_O[2] = quat_from_euler_xyz(np.radians([15.0, -25.0, -12.0]))
    pos_O[3] = np.array([0.28, -0.18, 0.88])
    quat_O[3] = quat_from_euler_xyz(np.radians([-18.0, -20.0, 14.0]))

    # Perturb staggered feet + slight ankle pitch/roll
    pos_O[4] = np.array([0.045, 0.135, 0.039])
    quat_O[4] = quat_from_euler_xyz(np.radians([1.5, -2.5, 5.0]))
    pos_O[5] = np.array([-0.035, -0.112, 0.035])
    quat_O[5] = quat_from_euler_xyz(np.radians([-1.0, 2.0, -4.0]))

    # Place at arbitrary world XY and yaw
    obs = ObsFrameO(origin_w=np.array([2.35, -1.70, 0.0]), yaw_w=math.radians(127.0))
    pos_W, quat_W = obs.O_to_world_pose(pos_O, quat_O)
    return OnlineStartState.from_world("unitree_g1", pos_W, quat_W, hand_spec=hand_spec)


# ---------------------------------------------------------------------------
# 1. Pure-Python / Zero Heavy Imports Isolation
# ---------------------------------------------------------------------------


def test_online_zero_heavy_imports() -> None:
    """Importing s0_data.agent_synth.online must NOT pull in roto, mujoco, torch, yaml, or mink."""
    code = (
        "import sys\n"
        "import s0_data.agent_synth.online as online\n"
        "for mod in ('roto', 'mujoco', 'torch', 'yaml', 'mink'):\n"
        "    assert mod not in sys.modules, f'Unexpected import: {mod}'\n"
        "assert len(online.SPARSE5_ORDER) == 6\n"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"stderr:\n{res.stderr}"


# ---------------------------------------------------------------------------
# 2. ObsFrameO World <-> O Round-Trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pelvis_xy", "yaw_deg", "roll_deg", "pitch_deg"),
    [
        ((0.0, 0.0), 0.0, 0.0, 0.0),
        ((3.4, -2.1), 90.0, 4.0, -3.0),
        ((-5.2, 1.8), -143.5, -6.0, 8.0),
        ((0.7, 4.9), 179.5, 2.0, 2.0),
    ],
)
def test_obs_frame_O_round_trip(
    pelvis_xy: tuple[float, float], yaw_deg: float, roll_deg: float, pitch_deg: float
) -> None:
    pel_pos_w = np.array([pelvis_xy[0], pelvis_xy[1], 0.76], dtype=np.float64)
    # Intrinsic ZYX: q_yaw * q_rp
    q_yaw = quat_from_yaw(math.radians(yaw_deg))
    q_rp = quat_from_euler_xyz(np.radians([roll_deg, pitch_deg, 0.0]))
    pel_quat_w = quat_mul_wxyz(q_yaw, q_rp)

    obs = se2_from_pelvis(pel_pos_w, pel_quat_w)
    assert obs.origin_w[2] == 0.0
    assert np.allclose(obs.origin_w[:2], pelvis_xy, atol=1e-12)

    # Pelvis in O must sit at (0, 0, z) with yaw == 0
    pel_pos_O, pel_quat_O = obs.world_to_O_pose(pel_pos_w, pel_quat_w)
    assert np.allclose(pel_pos_O, [0.0, 0.0, 0.76], atol=1e-12)
    assert abs(yaw_from_quat_wxyz(pel_quat_O)) < 1e-10

    # Arbitrary batched points & quaternions round-trip W -> O -> W and O -> W -> O
    rng = np.random.default_rng(42)
    pts_w = rng.uniform(-4.0, 4.0, size=(20, 6, 3))
    quats_w = quat_normalize_wxyz(rng.normal(size=(20, 6, 4)))

    pts_o, quats_o = obs.world_to_O_pose(pts_w, quats_w)
    pts_w2, quats_w2 = obs.O_to_world_pose(pts_o, quats_o)
    assert np.allclose(pts_w2, pts_w, atol=1e-12)
    assert float(quat_angle_rad(quats_w2, quats_w).max()) < 1e-11

    pts_o2 = obs.world_to_O_point(obs.O_to_world_point(pts_o))
    assert np.allclose(pts_o2, pts_o, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Virtual Palm <-> Wrist Round-Trip with Real Unitree G1 Dex3-1 HandSpec
# ---------------------------------------------------------------------------


def test_palm_wrist_round_trip_with_real_g1_dex3_spec() -> None:
    hand_spec = get_hand_spec("unitree_g1", "dex3_1")
    rng = np.random.default_rng(7)

    for side in ("left", "right"):
        p_loc = hand_spec.palm_offset_for_side(side)  # type: ignore[arg-type]
        q_loc = hand_spec.palm_quat_for_side(side)  # type: ignore[arg-type]

        # Also test non-identity palm_quat_in_wrist to exercise full SO(3) inverse
        q_loc_nonid = quat_from_euler_xyz(np.radians([12.0, -18.0, 25.0]))

        wrist_pos = rng.uniform(-2.0, 2.0, size=(15, 3))
        wrist_quat = quat_normalize_wxyz(rng.normal(size=(15, 4)))

        # 1. Must match s0_assets.hands.compute_virtual_palm_pose identically
        ref_palm_p, ref_palm_q = compute_virtual_palm_pose(wrist_pos, wrist_quat, hand_spec, side=side)  # type: ignore[arg-type]
        got_palm_p, got_palm_q = wrist_to_palm_pose(wrist_pos, wrist_quat, p_loc, q_loc)
        assert np.allclose(got_palm_p, ref_palm_p, atol=1e-12)
        assert float(quat_angle_rad(got_palm_q, ref_palm_q).max()) < 1e-11

        # 2. Exact inverse palm -> wrist -> palm with real Dex3-1 spec
        rec_w_p, rec_w_q = palm_to_wrist_pose(got_palm_p, got_palm_q, p_loc, q_loc)
        assert np.allclose(rec_w_p, wrist_pos, atol=1e-12)
        assert float(quat_angle_rad(rec_w_q, wrist_quat).max()) < 1e-11

        # 3. Exact inverse with non-identity local rotation
        pp2, pq2 = wrist_to_palm_pose(wrist_pos, wrist_quat, p_loc, q_loc_nonid)
        rw2, rq2 = palm_to_wrist_pose(pp2, pq2, p_loc, q_loc_nonid)
        assert np.allclose(rw2, wrist_pos, atol=1e-12)
        assert float(quat_angle_rad(rq2, wrist_quat).max()) < 1e-11


# ---------------------------------------------------------------------------
# 4. Palm Orientation Presets, Orthogonality, Symmetry & Round-Trip
# ---------------------------------------------------------------------------


def test_palm_orientation_presets_symmetry_and_round_trip() -> None:
    expected_axes = {
        "inward": {
            "left": (np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0])),
            "right": (np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])),
        },
        "down": {
            "left": (np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])),
            "right": (np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])),
        },
        "up": {
            "left": (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])),
            "right": (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])),
        },
        "forward": {
            "left": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
            "right": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        },
    }

    for preset, side_map in expected_axes.items():
        q_l = resolve_palm_orientation(preset, "left")
        q_r = resolve_palm_orientation(preset, "right")
        # Exact XZ-mirror symmetry between left and right hands: q_r == [w, -x, y, -z]
        q_l_mirrored = np.array([q_l[0], -q_l[1], q_l[2], -q_l[3]], dtype=np.float64)
        assert float(quat_angle_rad(q_r, q_l_mirrored)) < 1e-10, f"Preset {preset} broke L/R symmetry"

        for side, q in (("left", q_l), ("right", q_r)):
            R = quat_to_mat_wxyz(q)
            assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
            assert pytest.approx(float(np.linalg.det(R)), abs=1e-12) == 1.0
            n_got, f_got, _ = palm_axes_from_quat(q, side)  # type: ignore[arg-type]
            n_exp, f_exp = side_map[side]
            assert np.allclose(n_got, n_exp, atol=1e-10)
            assert np.allclose(f_got, f_exp, atol=1e-10)

    # Explicit {normal, fingers} arbitrary oblique orientation round-trip
    n_in = np.array([1.0, -1.0, -0.5])
    f_in = np.array([0.2, 0.7, 1.0])
    for side in ("left", "right"):
        q = resolve_palm_orientation({"normal": n_in.tolist(), "fingers": f_in.tolist()}, side)  # type: ignore[arg-type]
        n_got, f_got, _ = palm_axes_from_quat(q, side)  # type: ignore[arg-type]
        n_unit = n_in / np.linalg.norm(n_in)
        f_orth = f_in - np.dot(f_in, n_unit) * n_unit
        f_orth /= np.linalg.norm(f_orth)
        assert np.allclose(n_got, n_unit, atol=1e-10)
        assert np.allclose(f_got, f_orth, atol=1e-10)

    # Reject collinear vectors & unknown preset
    with pytest.raises(CommandRejectedError) as exc_info:
        resolve_palm_orientation({"normal": [1.0, 0.0, 0.0], "fingers": [-2.0, 0.0, 0.0]}, "left")
    assert exc_info.value.reason == "INVALID_ORIENTATION"

    with pytest.raises(CommandRejectedError) as exc_info2:
        resolve_palm_orientation("upside_down", "right")
    assert exc_info2.value.reason == "INVALID_ORIENTATION"


# ---------------------------------------------------------------------------
# 5. Five Core Whole-Body Scenarios (+ Perturbed t=0 Continuity & Latency)
# ---------------------------------------------------------------------------


def test_scenario_1_inplace_bimanual_reach_crouch_torso_pitch() -> None:
    """Scenario 1: pure in-place bimanual reach + crouch + torso pitch + grip + wait_s."""
    dex3 = get_hand_spec("unitree_g1", "dex3_1")
    start = _make_perturbed_g1_state(hand_spec=dex3)

    cmd = {
        "duration_s": 2.0,
        "pelvis_z": 0.62,
        "torso_rpy_deg": [0.0, 22.0, -5.0],
        "hands": {
            "left": {
                "frame": "O",
                "waypoints": [{"pos": [0.42, 0.18, 0.78], "orientation": "down"}],
                "grip": "pinch",
                "grip_at": "end",
            },
            "right": {
                "frame": "O",
                "waypoints": [{"pos": [0.44, -0.16, 0.76], "orientation": "inward"}],
                "grip": "power",
                "grip_at": "end",
            },
        },
        "wait_s": 0.5,
    }
    traj = compile_command(start, cmd, fps=50.0)
    _assert_trajectory_invariants(traj, start)
    assert traj.notes["compile_ms"] < 10.0

    # Duration = 2.0s motion + 0.5s wait = 2.5s (126 frames)
    assert traj.sparse5_pos_O.shape[0] == 126
    # Final pelvis Z hits 0.62 m
    assert pytest.approx(float(traj.sparse5_pos_O[-1, 0, 2]), abs=1e-3) == 0.62
    # Ankles stay completely stationary
    assert np.allclose(traj.sparse5_pos_O[:, 4], start.sparse5_pos_O[4], atol=1e-4)
    assert np.allclose(traj.sparse5_pos_O[:, 5], start.sparse5_pos_O[5], atol=1e-4)

    # Final palms hit commanded O targets (transformed to W)
    exp_lp_w = start.obs_frame.O_to_world_point(np.array([0.42, 0.18, 0.78]))
    exp_rp_w = start.obs_frame.O_to_world_point(np.array([0.44, -0.16, 0.76]))
    assert np.allclose(traj.palm_target_pos_W["left"][-1], exp_lp_w, atol=1e-3)
    assert np.allclose(traj.palm_target_pos_W["right"][-1], exp_rp_w, atol=1e-3)

    # Finger schedule fires at end of motion (frame 100), right before 0.5s wait hold
    assert traj.finger_schedule == [(100, "left", "pinch"), (100, "right", "power")]
    # Wait frames hold constant
    assert np.allclose(traj.sparse5_pos_W[100:], traj.sparse5_pos_W[100:101], atol=1e-5)


def test_scenario_2_pure_base_move_walk_and_turn() -> None:
    """Scenario 2: pure base_move walk + turn (auto footsteps and explicit footsteps)."""
    dex3 = get_hand_spec("unitree_g1", "dex3_1")
    start = _make_perturbed_g1_state(hand_spec=dex3)

    # 2a. Auto-planned walk + turn
    cmd_auto = {"base_move": {"target_xy": [0.75, 0.0], "turn_deg": 45.0}}
    traj = compile_command(start, cmd_auto, fps=50.0)
    _assert_trajectory_invariants(traj, start)
    assert traj.notes["compile_ms"] < 10.0
    assert traj.notes["num_footsteps"] >= 3

    # Pelvis reaches near target XY and +45 deg yaw in O
    end_pel_xy_O = traj.sparse5_pos_O[-1, 0, :2].astype(np.float64)
    assert float(np.linalg.norm(end_pel_xy_O - np.array([0.75, 0.0]))) < 0.05
    end_yaw_deg = math.degrees(yaw_from_quat_wxyz(traj.sparse5_quat_O[-1, 0]))
    assert abs(end_yaw_deg - 45.0) < 2.0

    # Both feet actually lift above ground during swing
    assert float(traj.sparse5_pos_O[:, 4, 2].max()) > float(start.sparse5_pos_O[4, 2]) + 0.05
    assert float(traj.sparse5_pos_O[:, 5, 2].max()) > float(start.sparse5_pos_O[5, 2]) + 0.05

    # Unmentioned hands remain cleanly fixed in pelvis heading frame
    w_rel_l0 = start.sparse5_pos_O[2] - start.sparse5_pos_O[0]
    exp_lw_end = traj.sparse5_pos_O[-1, 0] + rot_z_2d(math.radians(end_yaw_deg), w_rel_l0)
    assert np.allclose(traj.sparse5_pos_O[-1, 2], exp_lw_end, atol=2e-3)

    # 2b. Explicit footsteps list
    cmd_explicit = {
        "base_move": {
            "footsteps": [
                {"side": "left", "xy": [0.22, 0.12], "yaw_deg": 10.0},
                {"side": "right", "xy": [0.22, -0.12], "yaw_deg": 10.0},
            ]
        }
    }
    traj_exp = compile_command(start, cmd_explicit, fps=50.0)
    _assert_trajectory_invariants(traj_exp, start)
    assert traj_exp.notes["num_footsteps"] == 2
    assert np.allclose(traj_exp.sparse5_pos_O[-1, 4, :2], [0.22, 0.12], atol=2e-3)
    assert np.allclose(traj_exp.sparse5_pos_O[-1, 5, :2], [0.22, -0.12], atol=2e-3)


def test_scenario_3_simultaneous_step_back_and_frame_O_hand_arc_pull() -> None:
    """Scenario 3: fridge/drawer opening — simultaneous step-back + fixed frame='O' hand arc pull."""
    dex3 = get_hand_spec("unitree_g1", "dex3_1")
    start = _make_perturbed_g1_state(hand_spec=dex3)

    wp1_O = np.array([0.28, -0.06, 0.90], dtype=np.float64)
    wp2_O = np.array([0.08, 0.06, 0.90], dtype=np.float64)
    cmd = {
        "duration_s": 3.0,
        "base_move": {"target_xy": [-0.36, 0.0], "turn_deg": 0.0},
        "hands": {
            "right": {
                "frame": "O",
                "waypoints": [
                    {"pos": wp1_O.tolist(), "t_frac": 0.5, "orientation": "inward"},
                    {"pos": wp2_O.tolist(), "t_frac": 1.0, "orientation": "inward"},
                ],
                "grip": "power",
                "grip_at": "start",
            }
        },
    }
    traj = compile_command(start, cmd, fps=50.0)
    _assert_trajectory_invariants(traj, start)
    assert traj.notes["compile_ms"] < 10.0

    # Pelvis & both feet stepped backward in O
    assert float(traj.sparse5_pos_O[-1, 0, 0]) < -0.32
    assert float(traj.sparse5_pos_O[-1, 4, 0]) < -0.30
    assert float(traj.sparse5_pos_O[-1, 5, 0]) < -0.30

    # Right palm hits exact fixed-world arc waypoints at t_frac=0.5 (frame 75) and t_frac=1.0 (frame 150)
    wp1_W = start.obs_frame.O_to_world_point(wp1_O)
    wp2_W = start.obs_frame.O_to_world_point(wp2_O)
    mid_idx = traj.sparse5_pos_W.shape[0] // 2
    assert float(np.linalg.norm(traj.palm_target_pos_W["right"][mid_idx] - wp1_W)) < 2e-3
    assert float(np.linalg.norm(traj.palm_target_pos_W["right"][-1] - wp2_W)) < 1e-3

    # Unmentioned left hand stepped back cleanly with pelvis (constant relative offset!)
    lw_rel_start = start.sparse5_pos_O[2] - start.sparse5_pos_O[0]
    lw_rel_end = traj.sparse5_pos_O[-1, 2].astype(np.float64) - traj.sparse5_pos_O[-1, 0].astype(np.float64)
    assert np.allclose(lw_rel_end, lw_rel_start, atol=2e-3)

    # Finger schedule engages power grasp at frame 0
    assert traj.finger_schedule == [(0, "right", "power")]


def test_scenario_4_simultaneous_walk_and_frame_pelvis_carry() -> None:
    """Scenario 4: simultaneous walk + turn while carrying bimanually in frame='pelvis'."""
    dex3 = get_hand_spec("unitree_g1", "dex3_1")
    start = _make_perturbed_g1_state(hand_spec=dex3)

    carry_l_pel = np.array([0.32, 0.16, 0.12], dtype=np.float64)
    carry_r_pel = np.array([0.32, -0.16, 0.12], dtype=np.float64)
    cmd = {
        "base_move": {"target_xy": [0.80, 0.0], "turn_deg": 35.0},
        "hands": {
            "left": {
                "frame": "pelvis",
                "waypoints": [{"pos": carry_l_pel.tolist(), "t_frac": 0.35, "orientation": "inward"}],
                "grip": "power",
                "grip_at": "start",
            },
            "right": {
                "frame": "pelvis",
                "waypoints": [{"pos": carry_r_pel.tolist(), "t_frac": 0.35, "orientation": "inward"}],
                "grip": "power",
                "grip_at": "start",
            },
        },
    }
    traj = compile_command(start, cmd, fps=50.0)
    _assert_trajectory_invariants(traj, start)
    assert traj.notes["compile_ms"] < 10.0

    # After t_frac >= 0.35, both palms remain locked at carry_l_pel / carry_r_pel in moving pelvis heading frame
    n = traj.sparse5_pos_O.shape[0]
    check_start = int(math.ceil(0.36 * (n - 1)))
    p_loc_l, q_loc_l = start.palm_offset_for_side("left")
    p_loc_r, q_loc_r = start.palm_offset_for_side("right")
    for idx in range(check_start, n, 5):
        pel_p = traj.sparse5_pos_O[idx, 0].astype(np.float64)
        pel_yaw = yaw_from_quat_wxyz(traj.sparse5_quat_O[idx, 0])
        lp_O, _ = wrist_to_palm_pose(traj.sparse5_pos_O[idx, 2], traj.sparse5_quat_O[idx, 2], p_loc_l, q_loc_l)
        rp_O, _ = wrist_to_palm_pose(traj.sparse5_pos_O[idx, 3], traj.sparse5_quat_O[idx, 3], p_loc_r, q_loc_r)
        rel_l = rot_z_2d(-pel_yaw, lp_O - pel_p)
        rel_r = rot_z_2d(-pel_yaw, rp_O - pel_p)
        assert np.allclose(rel_l, carry_l_pel, atol=2e-3)
        assert np.allclose(rel_r, carry_r_pel, atol=2e-3)


def test_scenario_5_direct_ankles_single_leg_override() -> None:
    """Scenario 5: direct ankle single-leg override (pedal press / single-leg lift)."""
    start = _make_perturbed_g1_state()
    cmd = {
        "duration_s": 2.0,
        "ankles": {
            "right": [
                {"pos": [0.16, -0.12, 0.20], "t_frac": 0.5, "rpy_deg": [0.0, 12.0, 0.0]},
                {"pos": [0.22, -0.12, 0.06], "t_frac": 1.0, "rpy_deg": [0.0, 0.0, 0.0]},
            ]
        },
    }
    traj = compile_command(start, cmd, fps=50.0)
    _assert_trajectory_invariants(traj, start)
    assert traj.notes["compile_ms"] < 10.0

    # Left ankle stays planted at start
    assert np.allclose(traj.sparse5_pos_O[:, 4], start.sparse5_pos_O[4], atol=1e-4)
    # Right ankle passes through lifted apex at mid-frame and lands at final pedal target
    mid = traj.sparse5_pos_O.shape[0] // 2
    assert np.allclose(traj.sparse5_pos_O[mid, 5], [0.16, -0.12, 0.20], atol=2e-3)
    assert np.allclose(traj.sparse5_pos_O[-1, 5], [0.22, -0.12, 0.06], atol=1e-3)

    # Conflicting ankles + base_move must be rejected
    with pytest.raises(CommandRejectedError) as exc_info:
        compile_command(
            start,
            {
                "base_move": {"target_xy": [0.3, 0.0]},
                "ankles": {"right": [{"pos": [0.15, -0.12, 0.15]}]},
            },
        )
    assert exc_info.value.reason == "CONFLICTING_FIELDS"


def test_home_return_and_pure_wait_hold() -> None:
    """Hands home=True smoothly returns wrists to nominal pose; pure wait_s holds exact pose."""
    dex3 = get_hand_spec("unitree_g1", "dex3_1")
    start = _make_perturbed_g1_state(hand_spec=dex3)

    traj_home = compile_command(
        start,
        {"duration_s": 1.2, "hands": {"left": {"home": True, "grip": "open"}, "right": {"home": True}}},
    )
    _assert_trajectory_invariants(traj_home, start)
    nom = get_default_nominal_pose("unitree_g1")
    exp_lw_rel = nom.pos[2] - nom.pos[0]
    got_lw_rel = traj_home.sparse5_pos_O[-1, 2].astype(np.float64) - traj_home.sparse5_pos_O[-1, 0].astype(np.float64)
    assert np.allclose(got_lw_rel, exp_lw_rel, atol=1e-3)

    traj_wait = compile_command(start, {"wait_s": 1.0})
    _assert_trajectory_invariants(traj_wait, start)
    assert traj_wait.sparse5_pos_W.shape[0] == 51
    assert np.allclose(traj_wait.sparse5_pos_W, traj_wait.sparse5_pos_W[0:1], atol=1e-6)


# ---------------------------------------------------------------------------
# 6. Fast Guardrails: Reachability, Speed Auto-Stretch, Schema Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dy", [-0.65, 0.65])
def test_g1_plus_sidestep_retains_footprints_and_both_hand_frames(dy):
    start = OnlineStartState.from_nominal("unitree_g1_plus", pelvis_xy_w=(1.2, -0.8), yaw_w=0.6)
    cmd = {
        "duration_s": 3.0, "base_move": {"target_xy": [0, dy]},
        "hands": {
            "left": {"frame": "pelvis", "waypoints": [{"pos": [0.28, 0.17, 0.14]}]},
            "right": {"frame": "O", "waypoints": [
                {"pos": [0.28, dy * 0.5 - 0.17, 0.9], "t_frac": 0.5},
                {"pos": [0.28, dy - 0.17, 0.9]},
            ]},
        },
    }
    original = compile_command(start, cmd)
    centered = compile_command(start, cmd, g1_plus_motion=True)
    old, new = original.sparse5_pos_W, centered.sparse5_pos_W
    assert old.shape == new.shape and np.max(abs(old[:, 0] - new[:, 0])) > .01
    np.testing.assert_array_equal(old[[0, -1]], new[[0, -1]])
    np.testing.assert_array_equal(old[:, 4:], new[:, 4:])
    np.testing.assert_array_equal(original.palm_target_pos_W["right"], centered.palm_target_pos_W["right"])
    np.testing.assert_allclose(original.palm_target_pos_W["left"] - old[:, 0],
                               centered.palm_target_pos_W["left"] - new[:, 0], atol=5e-7)
    _assert_trajectory_invariants(centered, start)


def test_g1_plus_grasp_approach_only_shapes_the_first_open_hand_segment():
    start = OnlineStartState.from_nominal("unitree_g1_plus")
    p = start.palm_pose_O("right")[0]
    waypoints = [
        {"pos": (p + [0.11, 0.00, 0.18]).tolist(), "t_frac": 0.5},
        {"pos": (p + [0.18, 0.01, 0.15]).tolist(), "t_frac": 1.0},
    ]

    def plan(**options):
        hand = {"waypoints": waypoints, "grip": "power", **options}
        cmd = {"duration_s": 2.0, "hands": {"right": hand}}
        return compile_command(start, cmd, g1_plus_motion=True)

    plain = plan()
    start.open_hands = ("right",)
    arc = plan()
    delta = arc.sparse5_pos_W - plain.sparse5_pos_W
    assert delta[25, 3, 2] > 0 > delta[25, 3, 0]
    np.testing.assert_array_equal(delta[50:], 0)
    np.testing.assert_array_equal(delta[:, [0, 1, 2, 4, 5]], 0)
    np.testing.assert_array_equal(arc.sparse5_quat_W, plain.sparse5_quat_W)
    assert arc.finger_schedule == plain.finger_schedule
    for unchanged in (plan(grip="open"), plan(grip_at="start")):
        np.testing.assert_array_equal(unchanged.sparse5_pos_W, plain.sparse5_pos_W)


@pytest.mark.parametrize(("side", "sign"), [("right", 1), ("left", -1)])
def test_open_inward_descent_preserves_knots_and_only_eases_overshoot(side, sign):
    start = OnlineStartState.from_nominal("unitree_g1_plus")
    p = start.palm_pose_O(side)[0]

    def path(first_x, open_hand):
        start.open_hands = (side,) if open_hand else ()
        hand = {"grip": "open", "waypoints": [
            {"pos": (p + [first_x, sign * .035, .02]).tolist(), "t_frac": .5},
            {"pos": (p + [.16, sign * .095, -.05]).tolist(), "t_frac": .85},
        ]}
        cmd = {"duration_s": 2., "hands": {side: hand}}
        return compile_command(start, cmd, g1_plus_motion=True).palm_target_pos_W[side]

    plain, shaped = path(.15, False), path(.15, True)
    assert plain[50:85, 0].max() > plain[85, 0] + .001
    assert shaped[68, 0] < plain[68, 0] - .005
    assert shaped[50:85, 0].min() >= shaped[50, 0] - 1e-12
    np.testing.assert_array_equal(shaped[:51], plain[:51])
    np.testing.assert_array_equal(shaped[85:], plain[85:])
    np.testing.assert_array_equal(shaped[:, 1:], plain[:, 1:])
    np.testing.assert_array_equal(path(.06, False), path(.06, True))


def test_explicit_pelvis_grip_moves_with_rise_using_the_measured_offset():
    nominal = OnlineStartState.from_nominal("unitree_g1_plus")
    crouch = compile_command(nominal, {
        "duration_s": 1.5, "pelvis_z": .62,
        "hands": {side: {"frame": "pelvis", "waypoints": [
            {"pos": [.30, y, .10], "orientation": "inward"}
        ]} for side, y in (("left", .16), ("right", -.16))},
    })
    start = OnlineStartState.from_world("unitree_g1_plus", crouch.sparse5_pos_W[-1], crouch.sparse5_quat_W[-1])
    hands = {"left": {"frame": "pelvis", "grip": "power"}, "right": {"grip": "pinch"}}
    command = {"duration_s": 1.4, "pelvis_z": .75, "hands": hands}
    original = compile_command(start, command)
    carry = compile_command(start, command, g1_plus_motion=True)
    left = start.palm_pose_O("left")[0] - start.sparse5_pos_O[0]
    explicit = {**hands, "left": {**hands["left"], "waypoints": [{"pos": left.tolist()}]}}
    reference = compile_command(start, {**command, "hands": explicit})
    assert "waypoints" not in hands["left"]
    np.testing.assert_array_equal(carry.sparse5_pos_W, reference.sparse5_pos_W)
    np.testing.assert_array_equal(carry.sparse5_quat_W, reference.sparse5_quat_W)
    assert carry.finger_schedule == original.finger_schedule == reference.finger_schedule
    np.testing.assert_array_equal(carry.palm_target_pos_W["right"], original.palm_target_pos_W["right"])
    assert carry.palm_target_pos_W["left"][-1, 2] - original.palm_target_pos_W["left"][-1, 2] == pytest.approx(.13)
    for ignored in (
        {"hands": {}},
        {"hands": {"left": {"frame": "pelvis", "grip": "open"}}},
        {"arm_mode": "hold"},
        {"recover": True},
    ):
        other = {**command, **ignored}
        old = compile_command(start, other)
        new = compile_command(start, other, g1_plus_motion=True)
        np.testing.assert_array_equal(old.sparse5_pos_W, new.sparse5_pos_W)
        assert old.finger_schedule == new.finger_schedule


def test_release_tracks_each_hands_compiled_waypoint_and_respects_a_replan():
    state = OnlineStartState.from_nominal("unitree_g1_plus")
    hands = {}
    for side, index in (("left", 1), ("right", 2)):
        pos = state.palm_pose_W(side)[0]
        hands[side] = dict(grip="open", grip_at=f"waypoint_{index}", waypoints=[
            dict(pos=pos.tolist(), t_frac=.251), dict(pos=pos.tolist(), t_frac=.75)
        ])
    cmd = dict(duration_s=1., wait_s=.4, hands=hands)
    with pytest.raises(CommandRejectedError, match="grip_at"):
        compile_command(state, cmd)
    compiler = OnlineSparse5Compiler(waypoint_release=True)
    path = compiler.compile(state, cmd)
    assert path.finger_schedule == [(13, "left", "open"), (38, "right", "open")]
    assert path.control_intervals(.5).finger_schedule == [(12, "left", "open")]
    assert path.control_intervals(.1).finger_schedule == []
    # No change to arm motion, commanded duration or the stationary tail.
    baseline = compile_command(state, {**cmd, "hands": {s: dict(h, grip_at="end") for s, h in hands.items()}})
    np.testing.assert_array_equal(path.sparse5_pos_W, baseline.sparse5_pos_W)
    np.testing.assert_array_equal(path.sparse5_quat_W, baseline.sparse5_quat_W)
    hand = hands["right"]
    for invalid in (dict(grip="power"), dict(grip=None), dict(grip_at="waypoint_0"),
                    dict(grip_at="waypoint_3"), dict(grip_at=0.5), dict(grip_at=[])):
        with pytest.raises(CommandRejectedError, match="grip_at"):
            compiler.compile(state, dict(cmd, hands={"right": dict(hand, **invalid)}))


def test_release_follows_rescaled_segment_times():
    state = OnlineStartState.from_nominal("unitree_g1_plus")
    pos = state.palm_pose_W("right")[0]
    cmd = dict(duration_s=.8, wait_s=.2, hands={"right": dict(
        grip="open", grip_at="waypoint_1", waypoints=[
            dict(pos=(pos + [.06, 0, .06]).tolist(), duration_s=.2),
            dict(pos=pos.tolist(), duration_s=.6),
        ],
    )})
    traj = compile_command(state, cmd, waypoint_release=True, max_wrist_speed_mps=.25)
    steps = len(traj.sparse5_pos_W) - 1 - 10
    assert steps > 40
    assert traj.finger_schedule == [(math.ceil(.25 * steps), "right", "open")]


def test_short_sidestep_and_retreat_retain_the_original_sway():
    start = OnlineStartState.from_nominal("unitree_g1_plus")
    for xy in ([0, 0.28], [-0.22, 0], [0, 0]):
        cmd = {"duration_s": 2.5, "base_move": {"target_xy": xy}}
        old = compile_command(start, cmd)
        new = compile_command(start, cmd, g1_plus_motion=True)
        np.testing.assert_array_equal(old.sparse5_pos_W, new.sparse5_pos_W)


@pytest.mark.parametrize("xy, turn", [([0.036, 0], 25), ([-0.03, 0.02], -40), ([0, 0.001], 75)])
def test_g1_plus_keeps_fine_translation_during_turns(xy, turn):
    start = OnlineStartState.from_nominal("unitree_g1_plus", pelvis_xy_w=(1.2, -0.8), yaw_w=0.5)
    cmd = {"base_move": {"target_xy": xy, "turn_deg": turn}}
    traj = compile_command(start, cmd, g1_plus_motion=True)
    _assert_trajectory_invariants(traj, start)
    np.testing.assert_allclose(traj.sparse5_pos_O[-1, 0, :2] - start.sparse5_pos_O[0, :2], xy, atol=1e-6)
    pivot = compile_command(start, {"base_move": {"turn_deg": turn}}, g1_plus_motion=True)
    assert traj.notes["num_footsteps"] == pivot.notes["num_footsteps"]
    np.testing.assert_allclose(
        traj.sparse5_pos_O[-1, 4:, :2] - pivot.sparse5_pos_O[-1, 4:, :2], [xy, xy], atol=1e-6
    )


def test_g1_plus_equal_feet_have_a_repeatable_swing_but_clear_stagger_wins():
    def lead(delta):
        start = OnlineStartState.from_nominal("unitree_g1_plus")
        start.sparse5_pos_O[4, 0] += delta
        start.sparse5_pos_W[4, 0] += delta
        cmd = {"duration_s": 1.8, "base_move": {"target_xy": [0.3, 0]}}
        pos = compile_command(start, cmd, g1_plus_motion=True).sparse5_pos_O
        return int(np.argmax(pos[:20, 4:, 2].max(axis=0)))

    assert lead(-0.001) == lead(0.001)
    assert lead(-0.025) != lead(0.025)


def test_g1_plus_short_retreat_unloads_each_swing_without_moving_the_footprints():
    start = OnlineStartState.from_nominal("unitree_g1_plus")
    cmd = {"duration_s": 1.9, "base_move": {"target_xy": [-.105, 0.0]}}
    base = compile_command(start, cmd)
    motion = compile_command(start, cmd, g1_plus_motion=True)
    _assert_trajectory_invariants(motion, start)
    poses = motion.sparse5_pos_O
    np.testing.assert_array_equal(poses[:, 4:], base.sparse5_pos_O[:, 4:])
    np.testing.assert_allclose(poses[-1], base.sparse5_pos_O[-1], atol=1e-6)
    for foot, support in ((4, 5), (5, 4)):
        peak = np.argmax(poses[:, foot, 2])
        assert abs(poses[peak, 0, 1] - poses[peak, support, 1]) < 0.5 * abs(poses[peak, support, 1])


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("distance", [.095, .105])
def test_short_retreat_after_stop_keeps_the_hip_inside_the_support_ankle(direction, distance):
    start = OnlineStartState.from_nominal("unitree_g1_plus")
    moving, stance = (4, 5) if direction == 1 else (5, 4)
    for pose in (start.sparse5_pos_O, start.sparse5_pos_W):
        pose[moving, 1] = .174 * direction
        pose[stance, 1] = -.044 * direction
    # Straddle the 14 cm ankle travel boundary between shuffle and retreat.
    cmd = {"duration_s": 1.9, "base_move": {"target_xy": [-distance, -.024 * direction]}}
    traj = compile_command(start, cmd, g1_plus_motion=True)
    _assert_trajectory_invariants(traj, start)
    p = traj.sparse5_pos_O
    peak = np.argmax(p[:, moving, 2])
    assert peak < len(p) // 2
    assert np.min(direction * (p[:peak + 1, 0, 1] - p[:peak + 1, stance, 1])) > 0


@pytest.mark.parametrize("direction", [1, -1])
def test_g1_plus_restart_uses_the_unloaded_foot(direction):
    start = OnlineStartState.from_nominal("unitree_g1_plus")
    # After a stopped sidestep, the torso is still over the previous stance foot.
    moving, stance = (4, 5) if direction == 1 else (5, 4)
    for pose in (start.sparse5_pos_O, start.sparse5_pos_W):
        pose[moving, 1] = 0.25 * direction
        pose[stance, 1] = -0.09 * direction
    for move in ({"target_xy": [0.12 * direction, 0]}, {"turn_deg": -20 * direction}):
        cmd = {"base_move": move, "duration_s": 1.4, "auto_slow": False}
        traj = compile_command(start, cmd, g1_plus_motion=True)
        _assert_trajectory_invariants(traj, start)
        pos = traj.sparse5_pos_O
        assert pos[:30, moving, 2].max() > 0.05
        np.testing.assert_allclose(pos[:30, stance, 2], pos[0, stance, 2], atol=1e-6)
        assert np.linalg.norm(np.diff(pos[:, 0], axis=0), axis=1).max() * traj.fps <= 1.4


@pytest.mark.parametrize("direction", [-1, 1])
def test_g1_plus_walk_turn_keeps_the_feet_apart_and_hits_the_requested_pose(direction):
    start = OnlineStartState.from_nominal("unitree_g1_plus")
    target = [0.84, 0.03 * direction]
    turn = -69 * direction
    cmd = {"duration_s": 3.6, "auto_slow": False, "base_move": {"target_xy": target, "turn_deg": turn}}
    traj = compile_command(start, cmd, g1_plus_motion=True)
    _assert_trajectory_invariants(traj, start)
    pos = traj.sparse5_pos_O
    assert len(pos) == 181
    assert np.linalg.norm(pos[:, 4, :2] - pos[:, 5, :2], axis=1).min() > 0.18
    np.testing.assert_allclose(pos[-1, 0, :2], target, atol=1e-6)
    assert math.degrees(yaw_from_quat_wxyz(traj.sparse5_quat_O[-1, 0])) == pytest.approx(turn)


@pytest.mark.parametrize("direction", [-1, 1])
def test_g1_plus_plans_first_swing_for_the_last_turn(direction):
    start = OnlineStartState.from_nominal("unitree_g1_plus")
    move = {"target_xy": [.8, 0.0], "turn_deg": direction * 43.0}
    cmd = {"duration_s": 2., "base_move": move, "auto_slow": False}
    traj = compile_command(start, cmd, g1_plus_motion=True)
    _assert_trajectory_invariants(traj, start)
    pos = traj.sparse5_pos_O
    assert len(pos) == 101 and traj.notes["num_footsteps"] == 4
    assert np.linalg.norm(pos[:, 4, :2] - pos[:, 5, :2], axis=1).min() > .18
    np.testing.assert_allclose(pos[-1, 0, :2], move["target_xy"], atol=1e-6)
    assert math.degrees(yaw_from_quat_wxyz(traj.sparse5_quat_O[-1, 0])) == pytest.approx(move["turn_deg"])


@pytest.mark.parametrize("advance,shift", [(.11, 0.), (0., .07)])
def test_g1_plus_turn_does_not_lead_with_an_advanced_or_loaded_foot(advance, shift):
    start = OnlineStartState.from_nominal("unitree_g1_plus")
    for pose in (start.sparse5_pos_O, start.sparse5_pos_W):
        pose[4, 0] -= advance
        pose[5, 0] += advance
        pose[4:6, 1] += shift
    cmd = {"duration_s": 3., "base_move": {"target_xy": [.8, 0.], "turn_deg": 43.}}
    traj = compile_command(start, cmd, g1_plus_motion=True)
    _assert_trajectory_invariants(traj, start)
    feet = traj.sparse5_pos_O[:, 4:, 2]
    first = np.flatnonzero((feet > feet[0] + .01).any(axis=1))[0]
    assert feet[first, 0] > feet[first, 1]
    np.testing.assert_allclose(traj.sparse5_pos_O[-1, 0, :2], [.8, 0.], atol=1e-6)


def test_g1_plus_lateral_restart_transfers_weight_before_lifting_the_loaded_foot():
    start = OnlineStartState.from_nominal("unitree_g1_plus")
    for pose in (start.sparse5_pos_O, start.sparse5_pos_W):
        pose[4:, 1] = [0.08, -0.26]
    cmd = {"duration_s": 1.6, "auto_slow": False, "base_move": {"target_xy": [0.04, 0.2]}}
    traj = compile_command(start, cmd, g1_plus_motion=True)
    _assert_trajectory_invariants(traj, start)
    pos = traj.sparse5_pos_O
    assert len(pos) == 81
    assert np.linalg.norm(np.diff(pos[:, 0], axis=0), axis=1).max() * traj.fps <= 1.4
    assert pos[:35, 4, 2].max() > 0.05
    np.testing.assert_allclose(pos[-1, 0, :2], [0.04, 0.2], atol=1e-6)


def test_g1_plus_short_rise_retimes_the_same_stride_and_preserves_explicit_hand_goal():
    start = OnlineStartState.from_nominal("unitree_g1_plus")
    start.sparse5_pos_O[:4, 2] -= 0.12
    start.sparse5_pos_W[:4, 2] -= 0.12
    cmd = {
        "duration_s": 1.2,
        "base_move": {"target_xy": [-0.16, 0]},
        "pelvis_z": 0.76,
        "torso_rpy_deg": [0, 0, 0],
        "hands": {"right": {"frame": "O", "waypoints": [{"pos": [0.22, -0.19, 0.89]}]}},
    }
    a = compile_command(start, cmd)
    b = compile_command(start, cmd, g1_plus_motion=True)
    assert len(a.sparse5_pos_O) == len(b.sparse5_pos_O) == 61
    assert b.sparse5_pos_O[20, 0, 2] > a.sparse5_pos_O[20, 0, 2]
    np.testing.assert_allclose(a.sparse5_pos_O[[0, -1]], b.sparse5_pos_O[[0, -1]], atol=1e-7)
    np.testing.assert_allclose(a.palm_target_pos_W["right"], b.palm_target_pos_W["right"], atol=1e-7)


def test_step_centering_on_a_turn_keeps_footprints_and_endpoints():
    start = OnlineStartState.from_nominal("unitree_g1_plus", yaw_w=1.1)
    cmd = {"duration_s": 2.5, "base_move": {"target_xy": [0.72, -0.12], "turn_deg": 30}}
    old = compile_command(start, cmd).sparse5_pos_O
    new = compile_command(start, cmd, g1_plus_motion=True).sparse5_pos_O
    assert np.max(np.abs(old[:, 0, 1] - new[:, 0, 1])) > 0.01
    np.testing.assert_array_equal(old[:, 4:], new[:, 4:])
    np.testing.assert_array_equal(old[[0, -1]], new[[0, -1]])


def test_control_intervals_cut_swing_without_advancing_a_grip_or_editing_the_plan():
    start = OnlineStartState.from_nominal("unitree_g1_plus", pelvis_xy_w=(1.2, -0.8), yaw_w=0.6)
    traj = compile_command(start, {
        "duration_s": 1.8, "base_move": {"target_xy": [0.48, 0.0]},
        "hands": {
            "left": {"grip": "open", "grip_at": "start"},
            "right": {"grip": "power", "grip_at": "end"},
        },
    })
    original = traj.sparse5_pos_W.copy()
    full = traj.control_intervals()
    np.testing.assert_array_equal(full.sparse5_pos_W, original[1:])
    n = len(original) - 1
    assert full.finger_schedule == [(0, "left", "open"), (n - 1, "right", "power")]
    k = int(np.argmax(original[:, 4:, 2].max(axis=1)))
    assert original[k, 4:, 2].max() > original[-1, 4:, 2].max() + .01
    cut = traj.control_intervals(k / n)
    assert cut.finger_schedule == [(0, "left", "open")]
    assert len(cut.sparse5_pos_W) == k and cut.notes["planned_steps"] == n
    np.testing.assert_array_equal(cut.sparse5_pos_W[:, :4], original[1:k + 1, :4])
    np.testing.assert_array_equal(cut.sparse5_pos_W[:, 4:, :2], original[1:k + 1, 4:, :2])
    np.testing.assert_allclose(cut.sparse5_pos_W[-1, 4:, 2], original[-1, 4:, 2], atol=.001)
    pw, qw = start.obs_frame.O_to_world_pose(cut.sparse5_pos_O, cut.sparse5_quat_O)
    np.testing.assert_allclose(pw, cut.sparse5_pos_W, atol=1e-6)
    np.testing.assert_allclose(qw, cut.sparse5_quat_W, atol=1e-6)
    np.testing.assert_array_equal(traj.sparse5_pos_W, original)


def test_interrupted_turn_respects_combined_ankle_speed_at_the_requested_tick():
    start = OnlineStartState.from_nominal("unitree_g1_plus", pelvis_xy_w=(0.5, 0.1), yaw_w=-1.2)
    compiler = OnlineSparse5Compiler(g1_plus_motion=True)
    traj = compiler.compile(start, {
        "duration_s": 1.06, "base_move": {"target_xy": [0.8849324, 0.0], "turn_deg": 55.660516},
    })
    # The swing foot is fast horizontally. Adding an unconstrained landing
    # ramp would take it over 3.2 m/s even though the full plan is legal.
    k = 34
    cut = traj.control_intervals(k / (len(traj.sparse5_pos_O) - 1))
    for raw, part in ((traj.sparse5_pos_O, cut.sparse5_pos_O), (traj.sparse5_pos_W, cut.sparse5_pos_W)):
        assert len(part) == k and raw[k, 4:, 2].max() > raw[-1, 4:, 2].max() + .01
        np.testing.assert_array_equal(part[:, 4:, :2], raw[1:k + 1, 4:, :2])
        np.testing.assert_allclose(part[-1, 4:, 2], raw[-1, 4:, 2], atol=.001)
        feet = np.concatenate((raw[:1, 4:], part[:, 4:]))
        speed = np.linalg.norm(np.diff(feet, axis=0), axis=2) * traj.fps
        assert speed.max() <= compiler.max_ankle_speed_mps + 1e-5


def test_guardrail_unreachable_wrist_and_crouch_or_step_recovery() -> None:
    """Out-of-reach wrist waypoint rejects with UNREACHABLE_WRIST, then succeeds when stepping closer."""
    dex3 = get_hand_spec("unitree_g1", "dex3_1")
    start = OnlineStartState.from_nominal("unitree_g1", hand_spec=dex3)

    far_target = [0.95, -0.15, 0.95]
    with pytest.raises(CommandRejectedError) as exc_info:
        compile_command(
            start,
            {"duration_s": 1.5, "hands": {"right": {"frame": "O", "waypoints": [{"pos": far_target}]}}},
        )
    err = exc_info.value
    assert err.reason == "UNREACHABLE_WRIST"
    assert err.details["dist_m"] > err.details["max_reach_m"]
    assert "base_move" in err.message

    # Same world target becomes reachable when stepping forward simultaneously!
    traj_ok = compile_command(
        start,
        {
            "base_move": {"target_xy": [0.55, 0.0]},
            "hands": {"right": {"frame": "O", "waypoints": [{"pos": far_target, "t_frac": 1.0}]}},
        },
    )
    _assert_trajectory_invariants(traj_ok, start)


@pytest.mark.parametrize("limb", ["hands", "ankles"])
def test_round_trip_inside_a_tick_must_be_retimed_or_rejected(limb):
    start = OnlineStartState.from_nominal("unitree_g1_plus")
    p = start.palm_pose_O("left")[0] if limb == "hands" else start.sparse5_pos_O[4]
    points = [{"pos": (p + [dx, 0, 0]).tolist(), "duration_s": 0.004} for dx in (0.18, 0.0)]
    cmd = {"duration_s": 1.0, limb: {"left": {"waypoints": points} if limb == "hands" else points}}
    with pytest.raises(CommandRejectedError) as exc:
        compile_command(start, cmd, auto_slow=False)
    assert exc.value.reason == "SPEED_LIMIT"

    # The explicitly timed segments can use the rest of the requested second.
    traj = compile_command(start, cmd, auto_slow=True)
    path = traj.palm_target_pos_W["left"] if limb == "hands" else traj.sparse5_pos_O[:, 4]
    assert len(path) == 51
    np.testing.assert_allclose(path[[0, 25, 50]], [p, p + [0.18, 0, 0], p], atol=1e-6)
    assert np.max(np.linalg.norm(np.diff(path, axis=0), axis=1)) * traj.fps < 1.2

    # Fixed fractions cannot be met at a safe speed, even with the full time budget.
    for i, point in enumerate(points, 1):
        del point["duration_s"]
        point["t_frac"] = i * 0.002
    with pytest.raises(CommandRejectedError) as exc:
        compile_command(start, cmd, auto_slow=True)
    assert exc.value.reason == "SPEED_LIMIT"

    points[0]["t_frac"] = 1.0
    del points[1]["t_frac"]
    with pytest.raises(CommandRejectedError) as exc:
        compile_command(start, cmd)
    assert exc.value.reason == "INVALID_SCHEMA"


def test_guardrail_speed_auto_stretch_and_speed_limit_rejection() -> None:
    """Fast command auto-stretches when auto_slow=True and rejects with SPEED_LIMIT when auto_slow=False or impossible."""
    start = OnlineStartState.from_nominal("unitree_g1")
    # Fast wrist excursion (~0.45 m in 0.4 s -> peak min_jerk speed > 2.0 m/s > 1.2 m/s limit)
    fast_cmd = {
        "duration_s": 0.4,
        "hands": {
            "left": {
                "frame": "O",
                "waypoints": [{"pos": [0.35, 0.18, 1.15], "orientation": "up"}],
            }
        },
    }

    # 1. Auto-stretch succeeds and reports stretched_duration_s
    compiler = OnlineSparse5Compiler(fps=50.0, max_wrist_speed_mps=1.2, auto_slow=True)
    traj = compiler.compile(start, fast_cmd)
    _assert_trajectory_invariants(traj, start)
    assert traj.notes["stretched"] is True
    assert traj.notes["stretched_duration_s"] is not None
    assert traj.notes["stretched_duration_s"] > 0.4
    assert traj.notes["max_wrist_speed_mps"] <= 1.21

    # 2. Same command with auto_slow=False rejects with SPEED_LIMIT
    with pytest.raises(CommandRejectedError) as exc_info:
        compiler.compile(start, fast_cmd, auto_slow=False)
    assert exc_info.value.reason == "SPEED_LIMIT"

    # 3. Impossible distance within max_duration_s=10.0 rejects with SPEED_LIMIT even with auto_slow=True
    with pytest.raises(CommandRejectedError) as exc_info2:
        compile_command(
            start,
            {
                "duration_s": 1.0,
                "wait_s": 4.0,  # leaves 6.0s motion budget -> max base dist ~4.8m at 0.8 m/s
                "base_move": {"target_xy": [5.8, 0.0]},
            },
            auto_slow=True,
        )
    assert exc_info2.value.reason == "SPEED_LIMIT"


def test_schema_and_range_validation_errors() -> None:
    """Strict schema parser rejects non-finite, out-of-range, and malformed inputs with clear reasons."""
    start = OnlineStartState.from_nominal("unitree_g1")

    with pytest.raises(CommandRejectedError) as e_nan:
        parse_command({"duration_s": float("nan"), "pelvis_z": 0.7})
    assert e_nan.value.reason == "NON_FINITE"

    with pytest.raises(CommandRejectedError) as e_key:
        parse_command({"bogus_field": 123})
    assert e_key.value.reason == "INVALID_SCHEMA"

    with pytest.raises(CommandRejectedError) as e_pitch:
        parse_command({"torso_rpy_deg": [0.0, 60.0, 0.0]})
    assert e_pitch.value.reason == "OUT_OF_RANGE"

    with pytest.raises(CommandRejectedError) as e_pelz:
        compile_command(start, {"pelvis_z": 0.25})
    assert e_pelz.value.reason == "OUT_OF_RANGE"

    with pytest.raises(CommandRejectedError) as e_wps:
        parse_command({"hands": {"left": {"waypoints": [{"pos": [0.2, 0.2, 0.9]}] * 13}}})
    assert e_wps.value.reason == "OUT_OF_RANGE"


# ---------------------------------------------------------------------------
# 7. Multi-Robot Support & Compile Latency Benchmark (< 10 ms)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("robot", ("unitree_g1", "agibot_a3", "unitree_h2"))
def test_multi_robot_compile_and_latency(robot: str) -> None:
    prof = get_robot_profile(robot)
    start = OnlineStartState.from_nominal(robot, pelvis_xy_w=(1.2, -0.8), yaw_w=0.6)
    cmd = {
        "base_move": {"target_xy": [0.5, -0.1], "turn_deg": -20.0},
        "pelvis_z": round(0.54 * prof.height_m, 3),
        "torso_rpy_deg": [0.0, 10.0, 0.0],
        "hands": {
            "right": {
                "frame": "pelvis",
                "waypoints": [{"pos": [0.28, -0.20, 0.08], "orientation": "inward"}],
                "grip": "power",
            }
        },
    }
    # Warm-up + timed run
    traj = compile_command(start, cmd, fps=50.0)
    _assert_trajectory_invariants(traj, start)

    t0 = time.perf_counter()
    for _ in range(5):
        traj = compile_command(start, cmd, fps=50.0)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    assert avg_ms < 10.0, f"{robot} compile latency {avg_ms:.2f} ms exceeded 10 ms"
    assert traj.notes["compile_ms"] < 10.0


# ---------------------------------------------------------------------------
# 8. Regression Tests for Review Findings (#6, #7, #8, #19, #20)
# ---------------------------------------------------------------------------


def _sampled_peak_speeds(traj: CompiledTrajectory) -> dict[str, float]:
    """Compute true finite-difference peak speeds directly from compiled O-frame trajectory."""
    fps = float(traj.fps)
    p = traj.sparse5_pos_O.astype(np.float64)
    q = traj.sparse5_quat_O.astype(np.float64)
    pel_yaws = np.unwrap([yaw_from_quat_wxyz(qi) for qi in q[:, 0]])
    return {
        "base_lin": float(np.linalg.norm(np.diff(p[:, 0], axis=0), axis=-1).max() * fps),
        "base_yaw": float(np.abs(np.diff(pel_yaws)).max() * fps),
        "left_wrist_lin": float(np.linalg.norm(np.diff(p[:, 2], axis=0), axis=-1).max() * fps),
        "left_wrist_ang": float(quat_angle_rad(q[:-1, 2], q[1:, 2]).max() * fps),
        "right_wrist_lin": float(np.linalg.norm(np.diff(p[:, 3], axis=0), axis=-1).max() * fps),
        "right_wrist_ang": float(quat_angle_rad(q[:-1, 3], q[1:, 3]).max() * fps),
        "ankle_lin": max(
            float(np.linalg.norm(np.diff(p[:, 4], axis=0), axis=-1).max() * fps),
            float(np.linalg.norm(np.diff(p[:, 5], axis=0), axis=-1).max() * fps),
        ),
    }


def test_regression_6_true_peak_sampled_base_and_ankle_speeds() -> None:
    """[P1 #6] Measure true sampled peak pelvis linear/yaw & both ankle speeds (not averages)."""
    start = OnlineStartState.from_nominal("unitree_g1")
    fast_walk = {"duration_s": 0.4, "base_move": {"target_xy": [0.3, 0.0]}}

    # Must NEVER pass with auto_slow=False (avg 0.3/0.4=0.75 m/s hid huge peak pelvis & ankle spikes)
    with pytest.raises(CommandRejectedError) as exc_info:
        compile_command(start, fast_walk, auto_slow=False)
    assert exc_info.value.reason == "SPEED_LIMIT"
    assert exc_info.value.details["max_base_speed_mps"] > 1.4
    assert exc_info.value.details["max_ankle_speed_mps"] > 3.2

    # With auto_slow=True, must stretch until true sampled peak pelvis, yaw, and BOTH ankles are within limits
    traj = compile_command(start, fast_walk, auto_slow=True)
    _assert_trajectory_invariants(traj, start)
    assert traj.notes["stretched"] is True
    assert traj.notes["motion_duration_s"] > 0.4
    pk = _sampled_peak_speeds(traj)
    assert pk["base_lin"] <= 2.2 + 1e-2
    assert pk["base_yaw"] <= 2.5 + 1e-2
    assert pk["ankle_lin"] <= 3.2 + 1e-2

    # Fast pure turn in place: reject with auto_slow=False, stretch cleanly with auto_slow=True
    fast_turn = {"duration_s": 0.4, "base_move": {"turn_deg": 90.0}}
    with pytest.raises(CommandRejectedError) as exc_turn:
        compile_command(start, fast_turn, auto_slow=False)
    assert exc_turn.value.reason == "SPEED_LIMIT"

    traj_turn = compile_command(start, fast_turn, auto_slow=True)
    _assert_trajectory_invariants(traj_turn, start)
    pk_turn = _sampled_peak_speeds(traj_turn)
    assert pk_turn["base_lin"] <= 2.2 + 1e-2
    assert pk_turn["base_yaw"] <= 2.5 + 1e-2
    assert pk_turn["ankle_lin"] <= 3.2 + 1e-2

    # Tight ankle speed cap must also be enforced on base_move footsteps
    with pytest.raises(CommandRejectedError) as exc_ankle:
        compile_command(
            start,
            {"duration_s": 4.0, "base_move": {"target_xy": [0.3, 0.0]}},
            max_ankle_speed_mps=0.5,
            auto_slow=False,
        )
    assert exc_ankle.value.reason == "SPEED_LIMIT"
    traj_ankle = compile_command(
        start,
        {"duration_s": 4.0, "base_move": {"target_xy": [0.3, 0.0]}},
        max_ankle_speed_mps=0.5,
        auto_slow=True,
    )
    assert _sampled_peak_speeds(traj_ankle)["ankle_lin"] <= 0.5 + 1e-2


def test_regression_7_explicit_waypoint_duration_stretch_and_post_stretch_check() -> None:
    """[P1 #7] Scale explicit waypoint duration_s on auto_slow and always verify post-stretch speeds."""
    start = OnlineStartState.from_nominal("unitree_g1")

    # 1. Fast 0.2s linear wrist waypoint (> 1.2 m/s) inside a 1.0s command
    fast_lin_wp = {
        "duration_s": 1.0,
        "hands": {
            "left": {
                "frame": "O",
                "waypoints": [{"pos": [0.35, 0.18, 1.15], "duration_s": 0.2}],
            }
        },
    }
    with pytest.raises(CommandRejectedError) as e_lin_no_slow:
        compile_command(start, fast_lin_wp, auto_slow=False)
    assert e_lin_no_slow.value.reason == "SPEED_LIMIT"

    traj_lin = compile_command(start, fast_lin_wp, auto_slow=True)
    _assert_trajectory_invariants(traj_lin, start)
    assert traj_lin.notes["stretched"] is True
    pk_lin = _sampled_peak_speeds(traj_lin)
    assert pk_lin["left_wrist_lin"] <= 1.2 + 1e-2
    assert pk_lin["left_wrist_ang"] <= 4.0 + 1e-2

    # Impossible budget even with auto_slow=True must reject with SPEED_LIMIT
    with pytest.raises(CommandRejectedError) as e_lin_budget:
        compile_command(
            start,
            {
                "duration_s": 0.4,
                "hands": {
                    "left": {
                        "frame": "O",
                        "waypoints": [{"pos": [0.35, 0.18, 1.15], "duration_s": 0.2}],
                    }
                },
            },
            max_duration_s=0.6,
            auto_slow=True,
        )
    assert e_lin_budget.value.reason == "SPEED_LIMIT"

    # 2. Fast 0.2s angular wrist waypoint (> 4.0 rad/s) with small linear displacement
    start_palm_l, _ = start.palm_pose_O("left")
    fast_ang_wp = {
        "duration_s": 0.8,
        "hands": {
            "left": {
                "frame": "O",
                "waypoints": [
                    {
                        "pos": (start_palm_l + np.array([0.02, 0.0, 0.02])).tolist(),
                        "duration_s": 0.2,
                        "orientation": "up",
                    }
                ],
            }
        },
    }
    with pytest.raises(CommandRejectedError) as e_ang_no_slow:
        compile_command(start, fast_ang_wp, auto_slow=False)
    assert e_ang_no_slow.value.reason == "SPEED_LIMIT"

    traj_ang = compile_command(start, fast_ang_wp, auto_slow=True)
    _assert_trajectory_invariants(traj_ang, start)
    assert traj_ang.notes["stretched"] is True
    pk_ang = _sampled_peak_speeds(traj_ang)
    assert pk_ang["left_wrist_lin"] <= 1.2 + 1e-2
    assert pk_ang["left_wrist_ang"] <= 4.0 + 1e-2

    with pytest.raises(CommandRejectedError) as e_ang_budget:
        compile_command(
            start,
            {
                "duration_s": 0.4,
                "hands": {
                    "left": {
                        "frame": "O",
                        "waypoints": [
                            {
                                "pos": (start_palm_l + np.array([0.02, 0.0, 0.02])).tolist(),
                                "duration_s": 0.2,
                                "orientation": "up",
                            }
                        ],
                    }
                },
            },
            max_duration_s=0.45,
            auto_slow=True,
        )
    assert e_ang_budget.value.reason == "SPEED_LIMIT"

    # 3. Multi-waypoint explicit durations: fast first segment stretches proportionally
    multi_wp = {
        "duration_s": 1.0,
        "hands": {
            "left": {
                "frame": "O",
                "waypoints": [
                    {"pos": [0.35, 0.18, 1.15], "duration_s": 0.2},
                    {"pos": [0.32, 0.20, 1.10], "duration_s": 0.8},
                ],
            }
        },
    }
    traj_multi = compile_command(start, multi_wp, auto_slow=True)
    _assert_trajectory_invariants(traj_multi, start)
    assert traj_multi.notes["stretched"] is True
    assert _sampled_peak_speeds(traj_multi)["left_wrist_lin"] <= 1.2 + 1e-2


def test_regression_8_full_trajectory_wrist_reachability() -> None:
    """[P1 #8] Check spherical arm reachability across EVERY sample tick, not just waypoint times."""
    start = OnlineStartState.from_nominal("unitree_g1")

    # Exact repro: 5s 1m forward walk with O-frame right-hand target [0.15, -0.18, 0.9] at t_frac=0.1.
    # Reachable at t_frac=0.1, but holding stationary in O while base walks pulls shoulder ~0.867 m away.
    cmd = {
        "duration_s": 5.0,
        "base_move": {"target_xy": [1.0, 0.0]},
        "hands": {
            "right": {
                "frame": "O",
                "waypoints": [{"pos": [0.15, -0.18, 0.9], "t_frac": 0.1}],
            }
        },
    }
    with pytest.raises(CommandRejectedError) as exc_info:
        compile_command(start, cmd)
    err = exc_info.value
    assert err.reason == "UNREACHABLE_WRIST"
    assert err.details["side"] == "right"
    assert err.details["dist_m"] > 0.80
    assert err.details["dist_m"] > err.details["max_reach_m"]
    assert "base_move" in err.message

    # Unmentioned resting/pelvis-following arm with minor initial state noise must stay unaffected
    noisy_pos_W = start.sparse5_pos_W.copy()  # type: ignore[union-attr]
    noisy_pos_W[2] += np.array([0.45, 0.0, 0.0])  # perturb unmentioned left arm slightly past nominal sphere
    noisy_start = OnlineStartState.from_world("unitree_g1", noisy_pos_W, start.sparse5_quat_W)  # type: ignore[arg-type]
    traj_ok = compile_command(
        noisy_start,
        {
            "duration_s": 1.2,
            "hands": {
                "right": {
                    "frame": "O",
                    "waypoints": [{"pos": [0.22, -0.18, 0.88]}],
                }
            },
        },
    )
    _assert_trajectory_invariants(traj_ok, noisy_start)


def test_regression_19_compiler_honors_command_auto_slow() -> None:
    """[P2 #19] OnlineSparse5Compiler.compile() honors command-level auto_slow when kwarg is None."""
    start = OnlineStartState.from_nominal("unitree_g1")
    fast_dict_no_slow = {
        "duration_s": 0.4,
        "auto_slow": False,
        "base_move": {"target_xy": [0.3, 0.0]},
    }
    fast_dict_yes_slow = {
        "duration_s": 0.4,
        "auto_slow": True,
        "base_move": {"target_xy": [0.3, 0.0]},
    }
    fast_dict_omitted = {
        "duration_s": 0.4,
        "base_move": {"target_xy": [0.3, 0.0]},
    }

    # 1. Compiler(auto_slow=True) + dict(auto_slow=False) -> rejects identically to compile_command
    comp_true = OnlineSparse5Compiler(auto_slow=True)
    with pytest.raises(CommandRejectedError) as e_fn:
        compile_command(start, fast_dict_no_slow)
    with pytest.raises(CommandRejectedError) as e_cls:
        comp_true.compile(start, fast_dict_no_slow)
    assert e_fn.value.reason == "SPEED_LIMIT"
    assert e_cls.value.reason == "SPEED_LIMIT"

    # 2. Compiler(auto_slow=False) + dict(auto_slow=True) -> honors command True and stretches
    comp_false = OnlineSparse5Compiler(auto_slow=False)
    traj_override = comp_false.compile(start, fast_dict_yes_slow)
    _assert_trajectory_invariants(traj_override, start)
    assert traj_override.notes["stretched"] is True

    # 3. Compiler(auto_slow=False) + dict omitting auto_slow -> falls back to self.auto_slow=False
    with pytest.raises(CommandRejectedError) as e_fallback:
        comp_false.compile(start, fast_dict_omitted)
    assert e_fallback.value.reason == "SPEED_LIMIT"

    # 4. Sparse5Command with explicit auto_slow=False honored by Compiler(auto_slow=True)
    cmd_obj_false = Sparse5Command(
        duration_s=0.4,
        hands={"left": HandCommand(frame="O", waypoints=[PalmWaypoint(pos=np.array([0.35, 0.18, 1.15]))])},
        auto_slow=False,
    )
    with pytest.raises(CommandRejectedError) as e_obj:
        comp_true.compile(start, cmd_obj_false)
    assert e_obj.value.reason == "SPEED_LIMIT"

    # 5. Sparse5Command with auto_slow=None falls back to self.auto_slow
    cmd_obj_none = Sparse5Command(
        duration_s=0.4,
        hands={"left": HandCommand(frame="O", waypoints=[PalmWaypoint(pos=np.array([0.35, 0.18, 1.15]))])},
    )
    with pytest.raises(CommandRejectedError) as e_obj_fb:
        comp_false.compile(start, cmd_obj_none)
    assert e_obj_fb.value.reason == "SPEED_LIMIT"

    # 6. Explicit compile(..., auto_slow=False) kwarg still overrides command auto_slow=True
    with pytest.raises(CommandRejectedError) as e_kwarg:
        comp_true.compile(start, fast_dict_yes_slow, auto_slow=False)
    assert e_kwarg.value.reason == "SPEED_LIMIT"


def test_regression_20_max_duration_s_enforced_uniformly() -> None:
    """[P2 #20] Enforce max_duration_s across explicit duration_s, grip-only, and pure wait_s."""
    start = OnlineStartState.from_nominal("unitree_g1")
    compiler = OnlineSparse5Compiler(max_duration_s=1.0)

    over_limit_cmds = [
        {"duration_s": 8.0, "hands": {"right": {"grip": "power"}}},  # 8s grip-only
        {"wait_s": 4.0},  # 4s pure wait_s
        {"duration_s": 2.0, "pelvis_z": 0.72},  # explicit duration_s > max_duration_s
        {"duration_s": 0.6, "wait_s": 0.6},  # pure hold duration_s + wait_s > max_duration_s
        {"duration_s": 0.6, "wait_s": 0.6, "hands": {"right": {"grip": "power"}}},  # grip + wait_s > max_duration_s
    ]
    for cmd in over_limit_cmds:
        with pytest.raises(CommandRejectedError) as e_fn:
            compile_command(start, cmd, max_duration_s=1.0)
        assert e_fn.value.reason in ("DURATION_LIMIT", "OUT_OF_RANGE")

        with pytest.raises(CommandRejectedError) as e_cls:
            compiler.compile(start, cmd)
        assert e_cls.value.reason in ("DURATION_LIMIT", "OUT_OF_RANGE")

    # Within max_duration_s=1.0 must succeed for both pure wait_s and grip-only
    traj_wait = compiler.compile(start, {"wait_s": 1.0})
    _assert_trajectory_invariants(traj_wait, start)
    assert pytest.approx(traj_wait.notes["duration_s"], abs=1e-3) == 1.0

    traj_grip = compiler.compile(start, {"duration_s": 0.6, "wait_s": 0.4, "hands": {"right": {"grip": "power"}}})
    _assert_trajectory_invariants(traj_grip, start)
    assert pytest.approx(traj_grip.notes["duration_s"], abs=1e-3) == 1.0


def test_regression_stage2_base_speed_cap_and_balanced_gait() -> None:
    """Default base speed cap is 1.4 m/s across both entrypoints; compressed walks reject while natural walks stay <= 1.4 m/s."""
    start = OnlineStartState.from_nominal("unitree_g1")
    compiler = OnlineSparse5Compiler()
    assert compiler.max_base_speed_mps == pytest.approx(1.4)
    assert compiler.max_base_yaw_speed_radps == pytest.approx(2.0)
    assert compiler.max_ankle_speed_mps == pytest.approx(3.2)

    # Exact review repro: compressed 0.1 m / 1.5 s with auto_slow=False must be rejected (> 1.4 m/s peak CoM shift)
    compressed_cmd = {"duration_s": 1.5, "auto_slow": False, "base_move": {"target_xy": [0.1, 0.0]}}
    with pytest.raises(CommandRejectedError) as e_fn:
        compile_command(start, compressed_cmd)
    with pytest.raises(CommandRejectedError) as e_cls:
        compiler.compile(start, compressed_cmd)
    assert e_fn.value.reason == "SPEED_LIMIT"
    assert e_cls.value.reason == "SPEED_LIMIT"

    # Natural multi-step walk (2.0 m) completes < 10 s without stretching and respects <= 1.4 m/s base cap
    traj_walk = compiler.compile(start, {"base_move": {"target_xy": [2.0, 0.0]}, "auto_slow": False})
    _assert_trajectory_invariants(traj_walk, start)
    assert traj_walk.notes["stretched"] is False
    assert traj_walk.notes["duration_s"] < 10.0
    assert traj_walk.notes["max_base_speed_mps"] <= 1.401
    assert traj_walk.notes["max_ankle_speed_mps"] <= 3.201

    # Natural walk + 90 deg turn completes unstretched under the 1.4 m/s base and 2.0 rad/s yaw caps
    traj_turn = compiler.compile(
        start, {"base_move": {"target_xy": [0.6, 0.0], "turn_deg": 90.0}, "auto_slow": False}
    )
    _assert_trajectory_invariants(traj_turn, start)
    assert traj_turn.notes["stretched"] is False
    assert traj_turn.notes["max_base_speed_mps"] <= 1.401
    assert traj_turn.notes["max_base_yaw_speed_radps"] <= 2.001
    assert traj_turn.notes["max_ankle_speed_mps"] <= 3.201

