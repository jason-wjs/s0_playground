"""CPU regression tests for native paired G1+ data and opt-in arrival rewards."""

import json
import math
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
import torch

from s0_train.engines.partymimic.dr import XiLayout
from s0_train.engines.partymimic.kinematics import Kinematics
from s0_train.engines.partymimic.mdp import CONTROL_DT, MDP, RewardCfg
from s0_train.engines.partymimic.mirror import Mirror
from s0_train.engines.partymimic.motion import MotionLib, load_clip_arrays
from s0_train.engines.partymimic.robot import get_robot
from s0_train.engines.partymimic.rotations import mat_to_quat
from scripts import build_g1_hold_dataset as builder

ROBOT = "unitree_g1_plus"


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("PM_MOTION_CACHE", "0")
    robot = get_robot(ROBOT)
    kin = Kinematics(robot, "cpu")
    q = torch.tensor(robot.default_joint_pos_list())
    layout = XiLayout(robot, "cpu")
    src = dict(
        root_pos=np.tile([0, 0, 0.76], (8, 1)).astype("f"),
        root_quat=np.tile([1, 0, 0, 0], (8, 1)).astype("f"),
        joint_pos=np.tile(q.numpy(), (8, 1)),
        joint_names=robot.joint_names,
        fps=50,
    )

    def load(dual):
        motion = MotionLib.from_dir(str(tmp_path), robot, kin, "cpu", dual_ref=dual)
        motion.set_interface("sparse5", robot.tracked_bodies, explicit_sparse5=robot.sparse5_bodies)
        return motion

    np.savez(tmp_path / "a.npz", **src)
    plain = load(False)
    pos, rot = plain.keypoints(torch.arange(8))
    pos[..., 0] += 0.06  # Move the entire command relative to the IK teacher.
    task = torch.cat((pos, mat_to_quat(rot)), -1)
    np.savez(tmp_path / "b.npz", **src, r_task_sparse5=task.numpy())
    mixed = load(True)

    def make(cfg=RewardCfg(), *, dual=False):
        motion = mixed if dual else plain
        mdp = MDP(kin, motion, q, layout.dim, cfg=cfg)
        mdp.feet = motion.kp[4:]
        return mdp

    return make


def test_c56077e_default_reward_and_layout(setup):
    mdp = setup()
    f = torch.arange(4)
    state = list(mdp.motion.ref_state(f))
    state[0][:, 0] = torch.tensor([0.0, 0.05, 0.10, 0.20])
    state[2][:, 1] = torch.tensor([0.0, 0.0, 0.125, 0.25])
    a = torch.zeros_like(state[4])
    a[-1, 0] = 0.5
    prev = torch.zeros_like(a)
    # Exact CPU float32 outputs recorded with c56077e.
    expected = torch.tensor([0.09999962896108627, 0.09972566366195679, 0.09863793849945068, 0.0946996882557869])
    assert (mdp.obs_dim, mdp.xi_dim, mdp.critic_extra) == (126, 33, 113)
    assert torch.equal(mdp.reward(state, f, a, prev), expected)
    precise = setup(RewardCfg(w_root_xy_fine=1, w_wrist_world=1, stillness_mode="v3", w_stillness=1))
    xi = torch.zeros(len(f), mdp.xi_dim)
    assert (precise.obs_dim, precise.xi_dim, precise.critic_extra) == (mdp.obs_dim, mdp.xi_dim, mdp.critic_extra)
    assert torch.equal(mdp.obs(state, prev, xi, f), precise.obs(state, prev, xi, f))


@pytest.mark.parametrize(("weight", "std"), [("w_root_xy_fine", 0.05), ("w_wrist_world", 0.035)])
def test_world_error_and_mixed_command_fallback(setup, weight, std):
    cfg = RewardCfg(w_root_pos=0, w_wrist=2.8, wrist_std=0.018)
    f = torch.tensor([0, 0, 8, 8])
    base = setup(cfg, dual=True)
    precise = setup(replace(cfg, **{weight: 1}), dual=True)
    state = list(base.motion.ref_state(f))
    state[0][:, 0] = torch.tensor([0.0, 0.05, 0.06, 0.11])
    a = torch.zeros_like(state[4])
    anchored = base.reward(state, f, a, a)
    torch.testing.assert_close(anchored, anchored[0].expand_as(anchored))
    reward = precise.reward(state, f, a, a)
    expected = torch.tensor([1.0, math.exp(-(0.05 / std) ** 2)] * 2)
    torch.testing.assert_close((reward - anchored) / CONTROL_DT, expected)
    assert reward[0] > reward[1] and reward[2] > reward[3]
    assert precise.max_step_reward() == pytest.approx(base.max_step_reward() + CONTROL_DT)
    if weight == "w_wrist_world":
        offsets = torch.zeros(4, 4, 3)
        offsets[1::2, :2, 0] = 0.05
        args = (state, f, a, a)
        gain = precise.reward(*args, kp_dp=offsets) - base.reward(*args, kp_dp=offsets)
        torch.testing.assert_close(gain, torch.full_like(gain, CONTROL_DT))


@pytest.mark.parametrize("world_weight", [0.0, 0.5])
def test_v3_braking_at_arrival_and_60mm_short(setup, world_weight):
    cfg = RewardCfg(w_stillness=0.85, stillness_mode="v2", stillness_world_w=world_weight)
    base = setup(dual=True)
    v2 = setup(cfg, dual=True)
    v3 = setup(replace(cfg, stillness_mode="v3"), dual=True)
    f = torch.tensor([0, 0, 8, 8])
    state = list(base.motion.ref_state(f))
    state[0][:, 0] = torch.tensor([0.0, -0.06, 0.06, 0.0])
    state[0].requires_grad_()
    state[2][:, 0] = 0.2
    a = torch.full_like(state[4], 0.25)
    args = (state, f, a, torch.zeros_like(a))
    r, r2, r3 = (m.reward(*args) for m in (base, v2, v3))
    assert torch.equal(r2[::2], r3[::2])
    assert torch.all(r > r2)
    # Quieting must not give the policy a gradient incentive to miss the target.
    grad = torch.autograd.grad((r - r3).sum(), state[0])[0]
    torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-7, rtol=0)
    torch.testing.assert_close((r - r3)[1::2], (r - r2)[1::2] * math.exp(-2.25), atol=1e-8, rtol=1e-5)


def test_precision_compile_and_gradients(setup):
    mdp = setup(RewardCfg(w_root_xy_fine=1, w_wrist_world=1, w_stillness=1, stillness_mode="v3"), dual=True)
    f = torch.tensor([0, 8])
    state = tuple(x.detach().requires_grad_() for x in mdp.motion.ref_state(f))
    a = torch.zeros_like(state[4], requires_grad=True)
    offsets = torch.zeros(2, 4, 3, requires_grad=True)
    reward = torch.compile(mdp.reward, backend="eager", fullgraph=True)
    result = reward(state, f, a, torch.zeros_like(a), kp_dp=offsets)
    grads = torch.autograd.grad(result.sum(), (*state, a, offsets))
    assert all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("name", ["root_pos_std", "root_xy_fine_std", "wrist_world_std", "stillness_root_gate_m"])
def test_positive_scales(setup, name):
    for invalid in (0, -0.1, math.nan, math.inf):
        with pytest.raises(ValueError, match=name):
            setup(RewardCfg(**{name: invalid}))


def test_mirrored_commands_reflect_pose_and_orientation():
    waypoints = [
        {"pos": [0.3, 0.1, 0.9], "orientation": {"normal": [0, -1, 0], "fingers": [1, 0.2, 0]}},
        {"pos": [0.4, 0.2, 0.9], "orientation": [0.5, 0.5, 0.5, 0.5]},
    ]
    commands = [{
        "base_move": {"target_xy": [0.5, 0.2], "turn_deg": 30},
        "torso_rpy_deg": [10, 15, 20],
        "hands": {"left": {"waypoints": waypoints}, "right": {"home": True}},
    }]
    reflected = builder.mirror_commands(commands)
    assert builder.mirror_commands(reflected) == commands
    cmd = reflected[0]
    assert cmd["base_move"] == {"target_xy": [0.5, -0.2], "turn_deg": -30}
    assert cmd["torso_rpy_deg"] == [-10, 15, -20]
    assert cmd["hands"]["left"] == {"home": True}
    assert cmd["hands"]["right"]["waypoints"] == [
        {"pos": [0.3, -0.1, 0.9], "orientation": {"normal": [0, 1, 0], "fingers": [1, -0.2, 0]}},
        {"pos": [0.4, -0.2, 0.9], "orientation": [0.5, -0.5, 0.5, -0.5]},
    ]


def test_native_g1plus_paired_dataset(tmp_path, monkeypatch):
    monkeypatch.setenv("PM_MOTION_CACHE", "0")
    manifest = tmp_path / "manifest.json"
    subprocess.run(
        [
            sys.executable, builder.__file__, "build-dual-ref",
            "--robot", ROBOT, "--family-set", "v7_g1plus_precision",
            "--mirror-pairs", "--num-clips", "16", "--workers", "1",
            "--out-dir", str(tmp_path / "clips"), "--out-manifest", str(manifest),
        ],
        check=True,
    )
    data = json.loads(manifest.read_text())
    summary = json.loads(manifest.with_suffix(".summary.json").read_text())
    clips = data["clips"]
    assert data["robot"] == ROBOT and len(clips) == summary["accepted"] == summary["requested"] == 16
    assert summary["accepted_pairs"] == 8
    assert set(summary["families"]) == set(builder.FAMILY_SETS["v7_g1plus_precision"])

    robot = get_robot(ROBOT)
    kin = Kinematics(robot, "cpu")
    motion = MotionLib.from_manifest(manifest, robot, kin, "cpu", dual_ref=True)
    assert motion.dual_ref and motion.num_frames == summary["frames"]
    assert motion.q.shape == (summary["frames"], 29)
    model, kp, spec = builder.model(ROBOT)
    mirror = Mirror(robot, {}, "cpu")
    for row in clips:
        p, quat, joints, fps = load_clip_arrays(
            row["path"], robot_name=ROBOT, robot_joint_names=robot.joint_names, fmt=row["format"]
        )
        assert fps == builder.FPS and joints.shape == (row["frames"], 29)
        assert row["max_wrist_m"] <= 0.045 and row["max_ankle_m"] <= 0.025
        with np.load(row["path"]) as clip:
            assert tuple(clip["joint_names"]) == spec.all_joint_names
            assert tuple(clip["body_names"]) == tuple(model.body(i).name for i in range(1, model.nbody))
            np.testing.assert_array_equal(np.column_stack((p, quat, joints)), clip["qpos"][:, :36])
            for key, offset in (("pos", 7), ("vel", 6)):
                full = clip["joint_" + key]
                assert full.shape == (row["frames"], 31) and (full[:, 29:] == 0).all()
                np.testing.assert_array_equal(full, clip["q" + key][:, offset:])
            np.testing.assert_array_equal(clip["body_pos_w"][:, kp - 1], clip["sparse5_pos_w"])
            np.testing.assert_array_equal(clip["body_quat_w"][:, kp - 1], clip["sparse5_quat_w"])
            assert (clip["qvel"][-row["hold_frames"]:] == 0).all()
            if row["family"] == "walk_stop_precise":
                assert 2 * fps <= row["hold_frames"] <= 4 * fps

    for left, right in zip(clips[::2], clips[1::2]):
        assert left["pair_id"] == right["pair_id"] and not left["mirrored"] and right["mirrored"]
        assert left["commands"] == builder.mirror_commands(right["commands"])
        with np.load(left["path"]) as a, np.load(right["path"]) as b:
            order = [0, 1, 3, 2, 5, 4]
            for key, signs in (
                ("r_task_sparse5", [1, -1, 1, 1, -1, 1, -1]),
                ("sparse5_pos_w", [1, -1, 1]),
                ("sparse5_quat_w", [1, -1, 1, -1]),
            ):
                np.testing.assert_array_equal(a[key][:, order] * signs, b[key])
            for key in ("joint_pos", "joint_vel"):
                np.testing.assert_array_equal(a[key][:, mirror.perm.numpy()] * mirror.sign.numpy(), b[key][:, :29])
