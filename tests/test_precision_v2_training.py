"""CPU regression tests for paired G1+ data, arrival rewards and Sparse5 policy symmetry."""

import json
import math
import subprocess
import sys
from copy import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from s0_train.engines.partymimic import grip
from s0_train.engines.partymimic.dr import XiLayout
from s0_train.engines.partymimic.kinematics import Kinematics
from s0_train.engines.partymimic.mdp import CONTROL_DT, MDP, RewardCfg
from s0_train.engines.partymimic.mirror import Mirror
from s0_train.engines.partymimic.motion import MotionLib, load_clip_arrays
from s0_train.engines.partymimic.networks import Policy
from s0_train.engines.partymimic.robot import get_robot
from s0_train.engines.partymimic.rotations import mat_to_quat, so3_exp
from scripts import build_g1_hold_dataset as builder

ROBOT = "unitree_g1_plus"


def test_average_actor_keeps_frozen_tensors_and_rejects_incompatible_inputs(tmp_path):
    from scripts.average_g1_plus_policy import average

    def save(name, seed, value, scale=1.):
        path = tmp_path / name
        args = dict(robot=ROBOT, interface="sparse5", seed=seed, init="parent")
        actor = {"enc.0.weight": torch.tensor([value]), "dec.0.weight": torch.tensor([-value]),
                 "scale": torch.tensor([scale])}
        torch.save(dict(args=args, iteration=6000, pi=actor), path)
        return path

    a, b = save("a", 0, 1.), save("b", 101, 3.)
    mix = average([a, b], [.25, .75])
    assert [s["seed"] for s in mix["mix"]] == [0, 101]
    assert {k: v.item() for k, v in mix["pi"].items()} == {
        "enc.0.weight": 2.5, "dec.0.weight": -2.5, "scale": 1.,
    }
    with pytest.raises(ValueError, match="summing to one"):
        average([a, b], [.25, .5])
    with pytest.raises(ValueError, match="Duplicate seed"):
        average([a, a], [.5, .5])
    with pytest.raises(ValueError, match="frozen tensor"):
        average([a, save("other", 202, 3., scale=2.)], [.5, .5])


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


def test_g1plus_flow_samples_are_mirrorable_and_disjoint():
    assert set(builder.FLOW_FAMILIES).isdisjoint(builder.FAMILY_SETS["v7_g1plus_precision"])
    assert len(set(builder.SEED_BASES.values())) == len(builder.SEED_BASES)
    for family in builder.FLOW_FAMILIES:
        commands = builder.sample_commands(family, np.random.default_rng(42))
        assert any("base_move" in cmd for cmd in commands)
        assert not any("object" in cmd for cmd in commands)
        assert builder.mirror_commands(builder.mirror_commands(commands)) == commands


@pytest.mark.parametrize("family_set,seed,hands", [
    ("v9_g1plus_depth", 460000, 1),
    ("v10_g1plus_bimanual", 604400, 2),
])
def test_g1plus_mirrored_deep_reach_keeps_depth_and_joint_speed(tmp_path, family_set, seed, hands):
    args = SimpleNamespace(robot=ROBOT, family_set=family_set, seed=seed, mirror_pairs=True,
                           hand_profile="web_pocket", out_dir=tmp_path)
    clips, _ = builder.build_one((args, 0, None))
    assert len(clips) == 2
    assert clips[0]["commands"] == builder.mirror_commands(clips[1]["commands"])
    for row in clips:
        assert len(row["commands"][0]["hands"]) == hands
        with np.load(row["path"]) as data:
            task = data["r_task_sparse5"][:, 0, :3]
            bottom = task[:, 2].argmin()
            if hands == 1:
                assert task[bottom, 2] < .56
            else:
                assert .61 <= task[bottom, 2] <= .72
            actual = data["root_pos"]
            assert abs(actual[bottom, 2] - task[bottom, 2]) <= .016
            assert np.linalg.norm(actual[:, :2] - task[:, :2], axis=1).max() <= .05
            assert np.abs(np.diff(data["joint_pos"], axis=0)).max() * builder.FPS <= 8.


@pytest.fixture(scope="module")
def paired_dataset(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("paired_g1plus")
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
    robot = get_robot(ROBOT)
    kin = Kinematics(robot, "cpu")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PM_MOTION_CACHE", "0")
        motion = MotionLib.from_manifest(manifest, robot, kin, "cpu", dual_ref=True)
    return manifest, robot, motion


def test_native_g1plus_paired_dataset(paired_dataset):
    manifest, robot, motion = paired_dataset
    data = json.loads(manifest.read_text())
    summary = json.loads(manifest.with_suffix(".summary.json").read_text())
    clips = data["clips"]
    assert data["robot"] == ROBOT and len(clips) == summary["accepted"] == summary["requested"] == 16
    assert summary["accepted_pairs"] == 8
    assert set(summary["families"]) == set(builder.FAMILY_SETS["v7_g1plus_precision"])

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


@pytest.mark.parametrize("has_grip", [False, True])
@pytest.mark.parametrize(("interface", "obs_err"), [("sparse5", "none"), ("joint", "kp")])
def test_sparse5_physical_mirror(paired_dataset, monkeypatch, has_grip, interface, obs_err):
    _, robot, library = paired_dataset
    motion = copy(library)
    motion.set_interface(interface, robot.tracked_bodies, obs_err, explicit_sparse5=robot.sparse5_bodies)
    monkeypatch.setattr(grip, "enabled", has_grip)
    monkeypatch.setattr(grip, "XI_ON", -1)  # XiLayout sets this global when enabled.
    layout = XiLayout(robot, "cpu")
    mirror = Mirror(robot, layout.slices, "cpu")
    q0 = torch.tensor(robot.default_joint_pos_list())
    assert torch.equal(mirror.joints(q0), q0)
    alpha = torch.tensor(robot.action_scale_list())
    assert torch.equal(alpha[mirror.perm], alpha)
    mdp = MDP(motion.kin, motion, q0, layout.dim)

    # Sample the start, movement and padded end of every pair.
    starts = motion.clip_start.view(-1, 2)
    lengths = motion.clip_len[::2, None]
    offsets = (lengths - 1) * torch.arange(5) // 4
    f_a, f_b = (starts[:, :, None] + offsets[:, None, :]).transpose(0, 1).flatten(1)
    rng = torch.Generator().manual_seed(42)

    def rand(width):
        return torch.randn(len(f_a), width, generator=rng)

    J = robot.num_joints
    state = (rand(3), so3_exp(rand(3) * 0.5), rand(3), rand(3), q0 + rand(J) * 0.3, rand(J))
    prev, xi = rand(J), rand(layout.dim) * 0.01
    if has_grip:
        xi[:, grip.XI_ON] = torch.arange(len(f_a)) % 2
    o = mdp.obs(state, prev, xi, f_a)
    expected = mdp.obs(mirror.state(state), mirror.joints(prev), mirror.xi(xi), f_b)
    reflected = mirror.sparse5_obs(o, has_grip=has_grip)
    torch.testing.assert_close(reflected, expected, atol=1e-4, rtol=0)
    history = o.view(len(starts), 5, -1)
    reflected_history = mirror.sparse5_obs(history, has_grip=has_grip)
    assert torch.equal(reflected_history.flatten(0, 1), reflected)
    assert torch.equal(mirror.sparse5_obs(reflected_history, has_grip=has_grip), history)
    with pytest.raises(ValueError, match="obs_dim"):
        mirror.sparse5_obs(o, has_grip=not has_grip)

    if interface == "sparse5":
        for K in (1, 10):
            g = motion.goal(f_a, K)
            reflected_goal = mirror.sparse5_goal(g, K)
            torch.testing.assert_close(reflected_goal, motion.goal(f_b, K), atol=1e-4, rtol=0)
            assert torch.equal(mirror.sparse5_goal(reflected_goal, K), g)
            with pytest.raises(ValueError, match="goal"):
                mirror.sparse5_goal(g, K + 1)


def test_sparse5_policy_symmetry_gradients(paired_dataset):
    _, robot, library = paired_dataset
    motion = copy(library)
    motion.set_interface("sparse5", robot.tracked_bodies, explicit_sparse5=robot.sparse5_bodies)
    layout = XiLayout(robot, "cpu")
    mirror = Mirror(robot, layout.slices, "cpu")
    mdp = MDP(motion.kin, motion, torch.tensor(robot.default_joint_pos_list()), layout.dim)
    K, hist = 10, 3
    frames = motion.clip_start[::2, None] + torch.arange(hist)
    state = motion.ref_state(frames)
    o = mdp.obs(state, torch.zeros_like(state[4]), torch.zeros(*frames.shape, layout.dim), frames)
    g = motion.goal(frames[:, -1], K)
    alpha = torch.tensor(robot.action_scale_list())
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        pi = Policy(
            mdp.obs_dim, g.shape[-1], robot.num_joints, hist=hist, obs_err=27, enc_hidden=(16,), dec_hidden=(16,)
        )

    def symmetric(obs, goal):
        other = pi(mirror.sparse5_obs(obs), mirror.sparse5_goal(goal, K))
        return 0.5 * (pi(obs, goal) + mirror.joints(other))

    def loss(policy):
        base = policy(o, g)
        reflected = policy(mirror.sparse5_obs(o), mirror.sparse5_goal(g, K))
        return (((reflected - mirror.joints(base)) * alpha) ** 2).mean()

    assert loss(symmetric).item() < 1e-10
    asymmetric = loss(pi)
    assert asymmetric.item() > 0
    grads = torch.autograd.grad(asymmetric, tuple(pi.parameters()))
    assert all(torch.isfinite(grad).all() and grad.norm() > 0 for grad in grads)


def test_policy_symmetry_cli():
    cmd = [sys.executable, "-m", "s0_train.engines.partymimic.train"]
    help_text = subprocess.check_output([*cmd, "--help"], text=True)
    assert "--w_pi_sym" in help_text

    def parse_error(*args):
        # Stop after validation, before GPU initialization, even for valid symmetry arguments.
        result = subprocess.run([*cmd, *args, "--init_reset_wm"], capture_output=True, text=True)
        assert result.returncode == 2
        return result.stderr.splitlines()[-1]

    for value in ("-0.1", "nan", "inf", "invalid"):
        assert "--w_pi_sym" in parse_error("--interface", "sparse5", "--w_pi_sym", value)
    assert "requires --interface sparse5" in parse_error("--obs_err", "kp", "--w_pi_sym", "1")
    assert "--init_reset_wm requires --init" in parse_error()
    assert "--init_reset_wm requires --init" in parse_error("--w_pi_sym", "0")
    enabled = parse_error("--interface", "sparse5", "--w_pi_sym", "1", "--wm_mirror", "0")
    assert "--init_reset_wm requires --init" in enabled
