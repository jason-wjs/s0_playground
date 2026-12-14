"""Numerical contracts for the shared offline and online gait."""

import subprocess
import sys
import time

import numpy as np
import pytest

from s0_data.agent_synth.core.prior import (
    compute_gait_timing,
    compute_swing_lift_m,
    eval_swing_pitch_curve,
    eval_swing_z_curve,
    load_motion_prior,
)
from s0_data.agent_synth.dsl import generate_scene, get_default_nominal_pose
from s0_data.agent_synth.mining.naturalness_eval import analyze_sparse5_segment
from s0_data.agent_synth.online import (
    CommandRejectedError,
    OnlineStartState,
    compile_command,
    parse_command,
    yaw_from_quat_wxyz,
)

ROBOTS = ("unitree_g1", "agibot_a3", "unitree_h2")
WALK = {"base_move": {"target_xy": [2.3, -0.07]}, "duration_s": 5.0, "torso_rpy_deg": [0, 0, 0]}


@pytest.mark.parametrize("robot", (*ROBOTS, "unseen"))
def test_fitted_gait(robot):
    prior = load_motion_prior(robot)
    assert load_motion_prior(robot) is prior
    assert prior["robot"] == robot
    assert prior["source"] == ("tele3_retargeted_motion" if robot in ROBOTS else "dimensionless_fallback")
    leg = prior.get("morphology_ref", {}).get("leg_len", 0.8)
    lengths = np.array([0.024, 0.12, 0.35, 0.6])
    lifts = compute_swing_lift_m(prior, lengths, 0.05, leg)
    assert np.all(np.diff(lifts) > 0.0) and 0.02 < lifts[0] < 0.04
    assert compute_swing_lift_m(prior, 0.12, 0.25, leg) > lifts[1]
    t = np.linspace(0.0, 1.0, 101)
    z = eval_swing_z_curve(prior, t)
    assert 0.30 < t[z.argmax()] < 0.40
    assert not z[[0, -1]].any() and not eval_swing_pitch_curve(prior, t)[[0, -1]].any()
    assert 0.14 <= compute_gait_timing(prior, 0.4, leg).ds_ratio <= 0.24


@pytest.mark.parametrize("robot", ROBOTS)
def test_walk_and_carry(robot):
    track = generate_scene(robot, "loco_stop", stage="walk_to_stop").robots[0]
    start = OnlineStartState.from_nominal(robot)
    walk = compile_command(start, WALK)
    for pos, quat, fps in (
        (track.sparse5_pos, track.sparse5_quat, track.fps),
        (walk.sparse5_pos_O, walk.sparse5_quat_O, walk.fps),
    ):
        metrics = analyze_sparse5_segment(pos, quat, robot=robot, fps=fps)
        assert metrics["r_arm_leg"] <= -0.50
        assert metrics["torso_yaw_ptp_deg"] >= 3.5
        assert metrics["arm_swing_ptp_cm"] >= 5.0
    if robot == "unitree_g1":
        assert walk.notes["motion_duration_s"] <= 5.75
    for stage in ("bimanual_carry_walk", "bimanual_carry_turn"):
        track = generate_scene(robot, "bimanual_carry", stage=stage).robots[0]
        metrics = analyze_sparse5_segment(track.sparse5_pos, track.sparse5_quat, robot=robot, fps=track.fps)
        assert metrics["hand_z_ptp_cm"] <= 3.0
        assert abs(metrics["corr_pelvis_hand_z"]) <= 0.40


@pytest.mark.parametrize(
    "dx,mode,extended",
    [(-0.65, "auto", False), (0.8, "auto", True), (0.8, "hold", False), (0.8, "carry", False)],
)
def test_contact_preserves_xy_and_world_z(dx, mode, extended):
    start = OnlineStartState.from_nominal("unitree_g1")
    if extended:
        pos = start.sparse5_pos_W.copy()
        pos[2:4, 0], pos[2:4, 2] = 0.40, 0.92
        start = OnlineStartState.from_world(start.robot, pos, start.sparse5_quat_W)
    traj = compile_command(start, {"base_move": {"target_xy": [dx, 0]}, "arm_mode": mode})
    pos = traj.sparse5_pos_O
    assert np.max(np.ptp(pos[:, 2:4, :2] - pos[:, :1, :2], axis=0)) < 1e-5
    assert np.max(np.ptp(pos[:, 2:4, 2], axis=0)) < 1e-5


def test_recover_and_explicit_priority():
    nom = get_default_nominal_pose("unitree_g1")
    pos = nom.pos.copy()
    pos[2:4, 0] += 0.18
    start = OnlineStartState.from_world("unitree_g1", pos, nom.quat)
    target = [0.2, -0.18, 0.9]
    for mode in ({"recover": True}, {"arm_mode": "recover"}):
        traj = compile_command(
            start, {**mode, "torso_rpy_deg": [0, 0, 12], "hands": {"right": {"waypoints": [{"pos": target}]}}}
        )
        np.testing.assert_allclose(traj.sparse5_pos_O[0], pos, atol=1e-5)
        np.testing.assert_allclose(traj.sparse5_pos_O[-1, 2], nom.pos[2], atol=1e-5)
        np.testing.assert_allclose(traj.palm_target_pos_W["right"][-1], target, atol=1e-5)
        assert np.degrees(yaw_from_quat_wxyz(traj.sparse5_quat_O[-1, 1])) == pytest.approx(12.0, abs=0.01)
    for invalid in ({"arm_mode": "swing"}, {"recover": 1}):
        with pytest.raises(CommandRejectedError):
            parse_command({**WALK, **invalid})


def test_isolation_and_latency():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys, s0_data.agent_synth
assert not {'numpy', 'scipy'} & sys.modules.keys()
import s0_data.agent_synth.online
assert not {'roto', 'mink', 'mujoco', 'torch', 'yaml'} & sys.modules.keys()
""",
        ],
        check=True,
    )
    start = OnlineStartState.from_nominal("unitree_g1")
    compile_command(start, WALK)
    timings = []
    for _ in range(25):
        before = time.perf_counter()
        compile_command(start, WALK)
        timings.append((time.perf_counter() - before) * 1000)
    assert np.percentile(timings, 95) <= 12.0


def test_free_override_and_grip_only():
    start = OnlineStartState.from_nominal("unitree_g1")
    cmd = {"base_move": {"target_xy": [-0.8, 0.0]}, "arm_mode": "free"}
    pos = compile_command(start, cmd).sparse5_pos_O
    assert np.ptp(pos[:, 2, 0] - pos[:, 0, 0]) > 0.04
    grip = {"hands": {"left": {"grip": "power", "grip_at": "start"}}}
    traj = compile_command(start, {**WALK, **grip})
    pos = traj.sparse5_pos_O
    assert np.ptp(pos[:, 2, 0] - pos[:, 0, 0]) < 1e-5
    assert np.ptp(pos[:, 3, 0] - pos[:, 0, 0]) > 0.05
    assert traj.finger_schedule == [(0, "left", "power")]


def test_implicit_torso_recovery():
    nom = get_default_nominal_pose("unitree_g1")
    quat = nom.quat.copy()
    quat[1] = [np.cos(0.15), 0.0, 0.0, np.sin(0.15)]
    start = OnlineStartState.from_world("unitree_g1", nom.pos, quat)
    traj = compile_command(start, {"recover": True})
    assert yaw_from_quat_wxyz(traj.sparse5_quat_O[0, 1]) == pytest.approx(0.30)
    assert yaw_from_quat_wxyz(traj.sparse5_quat_O[-1, 1]) == pytest.approx(0.0, abs=1e-5)


def test_review_guards_sideways_release_and_implicit_speed():
    # 1. Sideways move and scheduled open-release must NOT swing arms
    start = OnlineStartState.from_nominal("unitree_g1")
    side = compile_command(start, {"base_move": {"target_xy": [0.0, 0.45]}}).sparse5_pos_O
    assert np.max(np.ptp(side[:, 2:4, :2] - side[:, :1, :2], axis=0)) < 1e-5

    rel_traj = compile_command(
        start,
        {
            "base_move": {"target_xy": [0.8, 0.0]},
            "hands": {"left": {"grip": "open", "grip_at": "end"}},
        },
    )
    assert np.ptp(rel_traj.sparse5_pos_O[:, 2, 0] - rel_traj.sparse5_pos_O[:, 0, 0]) < 1e-5
    assert np.ptp(rel_traj.sparse5_pos_O[:, 3, 0] - rel_traj.sparse5_pos_O[:, 0, 0]) > 0.05

    # 2. Implicit arm swing must be measured & bounded by max_wrist_speed_mps (auto_slow)
    a3_start = OnlineStartState.from_nominal("agibot_a3")
    fast_a3 = compile_command(a3_start, {"base_move": {"target_xy": [0.5, 0.0]}, "duration_s": 0.4})
    assert fast_a3.notes["max_wrist_speed_mps"] > 0.0
    assert fast_a3.notes["max_wrist_speed_mps"] <= 1.25

