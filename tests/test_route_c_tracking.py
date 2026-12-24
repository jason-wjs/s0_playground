"""Training-time localization and displacement rewards, no training loop or GPU needed."""

import mujoco
import numpy as np
import pytest
import torch

from s0_assets.registry import get_robot_spec
from s0_bridge.runtime.route_b_adapter import build_policy_loc_estimator
from s0_train.engines.partymimic.buffer import ReplayBuffer
from s0_train.engines.partymimic.kinematics import Kinematics
from s0_train.engines.partymimic.localization import TemporalLocalization
from s0_train.engines.partymimic.robot import get_robot
from s0_train.engines.partymimic.rotations import quat_to_mat


def test_paired_reset_uses_double_cdf_and_excludes_empty_bins():
    from s0_train.engines.partymimic.env import _paired_bins

    p = torch.tensor([0., .5, 0., 2.**-26, .5, 0.])
    u = torch.tensor([0., .5, .6, 1.], dtype=torch.float64)
    assert _paired_bins(p, u).tolist() == [1, 3, 4, 4]
    assert torch.equal(_paired_bins(p, u), _paired_bins(2. * p, u))


def test_root_offsets_including_collect_wrap_reset_and_oldest():
    # 64 rows, next insertion at 7, two different environments.
    buf = ReplayBuffer(64, 2, "cpu", 1, 1)
    buf.size, buf.ptr = 64, 7
    buf.use_device_ptr(device_size=True)
    ages = torch.arange(64)
    rows = buf._row(ages)
    buf.data["s"][rows, :, :2] = 2 * ages[:, None, None] + torch.tensor([1., 5.])[None, :, None]
    buf.data["f"][rows] = ages[:, None] + 10

    class Command:
        @staticmethod
        def task_root(f):
            return (f[..., None].float().expand(*f.shape, 3), None)

    # The collection step scores i+1=65, hence the anchor at 15.
    actual = buf.root_offsets(Command, buf.size_t, torch.arange(2), torch.tensor([64, 48]), 1)
    torch.testing.assert_close(actual, torch.tensor([[[6., 6.], [0., 0.]]]))
    # The 32 rewards for i=53 need positions at 4..35. Env1 was reset
    # at age 23, so only the last 13 positions are eligible there.
    off = buf.root_offsets(Command, torch.tensor([53, 53, 18]), torch.tensor([0, 1, 0]),
                           torch.tensor([80, 30, 80]), 32)
    torch.testing.assert_close(off[:, 0, 0], torch.arange(4., 36.) - 9)
    assert off[:19, 1].count_nonzero().item() == 0
    torch.testing.assert_close(off[19:, 1, 1], torch.arange(23., 36.) - 5)
    assert off[:-1, 2].count_nonzero().item() == 0
    torch.testing.assert_close(off[-1, 2], torch.tensor([-9., -9.]))
    # Even with future data retained in the replay buffer, it cannot be used.
    buf.data["s"][buf._row(ages[36:])] = 1e5
    torch.testing.assert_close(buf.root_offsets(Command, torch.tensor([53]), torch.tensor([0]),
                                                torch.tensor([80]), 32)[:, 0], off[:, 0])
    with pytest.raises(ValueError):
        buf.root_offsets(Command, 53, torch.tensor([0]), torch.tensor([80]), 50)


def test_replay_restores_measurements_and_fifo_without_crossing_episode():
    buf = ReplayBuffer(8, 2, "cpu", 1, 1, loc_dim=16)
    buf.size, buf.ptr = 8, 3
    rows = buf._row(torch.arange(8))
    buf.data["loc_state"][rows] = torch.arange(8.)[:, None, None]
    buf.data["ep_step"][rows] = torch.arange(8, dtype=torch.int32)[:, None]
    buf.data["ep_step"][rows[6], 0] = 1
    start, hist = buf.starts_at(torch.tensor([6, 6]), torch.tensor([0, 1]), 4)
    torch.testing.assert_close(start["loc_state"], torch.full((2, 16), 6.))
    target = torch.tensor([[5., 5., 5., 6.], [3., 4., 5., 6.]])
    torch.testing.assert_close(hist["loc_pert"], target[:, :, None].expand(-1, -1, 9))


def test_registered_origin_only_changes_xy_at_reset_and_propagates_through_replay():
    robot = get_robot("unitree_g1_plus")
    kin = Kinematics(robot, "cpu")
    rel = TemporalLocalization(robot, kin, .1)
    reg = TemporalLocalization(robot, kin, .1, registered_origin_xy=True)
    # Nominal, stress, blackout, jump, perfect packets and continuous dropout.
    u = torch.tensor([[x, .25, .2] for x in (.0, .55, .65, .75, .85, .95)])
    n = len(u)
    a = b = torch.zeros(n, rel.dim)
    ref = torch.tensor([[.4, -.2]]).expand(n, 2)
    shift = torch.zeros_like(ref)
    R = torch.eye(3).expand(n, 3, 3)
    q = torch.zeros(n, 29)
    for k in range(145):
        p = torch.tensor([[.35 + .001 * k, -.17, .77]]).expand(n, 3)
        reset = torch.full((n,), k == 0)
        reset[0] |= k == 10
        shift = torch.where(reset[:, None], p[:, :2] - ref, shift)
        # Last 15 steps are imagination without a new reference, as in train.py.
        args = dict(uniform=u, normal=torch.zeros(n, 4))
        if k < 130:
            args.update(reset=reset, ref_xy=ref, neck=torch.zeros(n, 1))
        a = rel.step(a, p, R, q, **args)
        b = reg.step(b, p, R, q, **args)
        torch.testing.assert_close(b[:, :2] - a[:, :2], shift, atol=1e-7, rtol=0)
        torch.testing.assert_close(b[:, 2:16], a[:, 2:16], atol=0, rtol=0)
        torch.testing.assert_close(b[:, 16:18] - a[:, 16:18], shift, atol=1e-7, rtol=0)
        torch.testing.assert_close(b[:, 18:], a[:, 18:], atol=0, rtol=0)
    assert b[:, 10].tolist() == list(range(6))


def test_batched_sensor_against_deployed_fusion_and_feed():
    """Identical innovations, foot motion, packet timing and mid-rollout resets."""
    spec = get_robot_spec("unitree_g1_plus")
    robot = get_robot("unitree_g1_plus")
    sim = TemporalLocalization(robot, Kinematics(robot, "cpu"), .1)
    m = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
    bids = [m.body(b).id for b in spec.sparse5_bodies]
    adr = [int(m.jnt_qposadr[m.joint(j).id]) for j in spec.joint_names]
    profiles = ["superodom_nominal", "superodom_stress", "superodom_dropout", "superodom_jump", "oracle_sim"]
    deployed = [build_policy_loc_estimator(m, bids, adr, policy_loc_mode=mode) for mode in profiles]
    # Replay the feed's exact innovations, not a statistical comparison.
    rng = np.random.default_rng(17)
    angle, sign = rng.random(2)
    normal = rng.standard_normal((180, 4))
    u = torch.tensor([[a, angle, sign] for a in (.2, .55, .65, .75, .85, .95)], dtype=torch.float32)
    state = torch.full((len(u), sim.dim), 1000.)
    ref = torch.tensor([[1.5, -2.]]).expand(len(u), 2)
    for i in range(180):
        x = i * .02
        q = torch.tensor(spec.default_joint_pos_list()) + .04 * torch.sin(torch.arange(robot.num_joints) * .1 + x)
        quat = np.array([np.cos(.07 * x), 0., 0., np.sin(.07 * x)])
        R = quat_to_mat(torch.tensor(quat, dtype=torch.float32))
        p = np.array([.025 * x, .002 * np.sin(x), .75 + .01 * np.cos(x)])
        neck = .5 * np.sin(x)
        reset = torch.full((len(u),), i == 0)
        reset[-1] |= i == 117
        state = sim.step(state, torch.tensor(p + [4., -5., 0.], dtype=torch.float32).expand(len(u), 3),
                         R.expand(len(u), 3, 3), q.expand(len(u), -1), reset=reset, ref_xy=ref,
                         neck=torch.full((len(u), 1), float(neck)), uniform=u,
                         normal=torch.tensor(normal[i], dtype=torch.float32).expand(len(u), 4))
        assert state[-1, 4:6].tolist() == [0., 1.]
        assert state[-1, 9].item() == (i + 1 if i < 117 else i - 116)
        for j, (est, feed) in enumerate(deployed):
            packet = feed.step(p, neck_yaw_rad=neck, sim_time_s=x)
            expected = est.step(q.numpy(), quat, [1.5, -2., .75], loc_packet=packet, sim_time_s=x)
            measured = state[j, [0, 1, 2, 6, 7, 8, 3, 4, 5]].numpy()
            np.testing.assert_allclose(measured, expected, atol=6e-5, rtol=0, err_msg=f"{profiles[j]} tick {i}")
    assert deployed[3][0].stats["loc_jump_clamps"] > 0
    assert deployed[2][0].stats["loc_dropout_ticks"] == 52


def test_reset_xy_alignment_uses_command_without_changing_height_or_random_stream():
    from types import SimpleNamespace

    from s0_train.engines.partymimic.env import TrackingSim

    targets = torch.tensor([[.1, .2, .71], [.3, -.4, .76]])
    sim = SimpleNamespace(align_reset_xy=False, motion=SimpleNamespace(task_root=lambda f: (targets[f], None)))
    p = torch.tensor([[.34, -.41, .73], [.05, .23, .77]])
    before = p.clone()
    frames = torch.tensor([1, 0])
    assert TrackingSim._reset_position(sim, p, frames) is p
    sim.align_reset_xy = True
    rng = torch.random.get_rng_state()
    result = TrackingSim._reset_position(sim, p, frames)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert torch.equal(result[:, :2], targets[frames, :2])
    assert torch.equal(result[:, 2], p[:, 2])
    assert torch.equal(p, before)


def test_delay_and_reset_independent_of_absolute_origin():
    robot = get_robot("unitree_g1_plus")
    sim = TemporalLocalization(robot, Kinematics(robot, "cpu"), .1)
    init = torch.zeros(3, sim.dim)
    R = torch.eye(3).expand(3, 3, 3)
    q = torch.tensor(robot.default_joint_pos_list()).expand(3, -1)
    ref = torch.ones(3, 2)
    u = torch.full((3, 3), .25)
    p = torch.tensor([[0., 0., .75], [0., 0., .75], [23., -7., .75]])
    s = init
    for t in range(9):
        if t == 4:
            p[1, 0] += .01
        reset = torch.tensor([t == 0, t == 0, t in (0, 5)])
        kwargs = dict(reset=reset, ref_xy=ref, neck=torch.zeros(3, 1), uniform=u, normal=torch.zeros(3, 4))
        s = sim.step(s, p, R, q, **kwargs)
        if t < 5:
            torch.testing.assert_close(s[0, :9], s[2, :9])
        if t == 5:
            torch.testing.assert_close(s[2], sim.step(init, p, R, q, **kwargs)[2])
        if t < 6:
            torch.testing.assert_close(s[0, :9], s[1, :9])
        if t == 6:
            assert abs(s[1, 0] - s[0, 0]) > .002


def test_oracle_slip_cannot_trigger_a_delayed_rebase():
    """A real 40 mm displacement arrives instantly; no delayed packets can move the origin."""
    robot = get_robot("unitree_g1_plus")
    sim = TemporalLocalization(robot, Kinematics(robot, "cpu"), .1)
    R = torch.eye(3)[None]
    q = torch.tensor(robot.default_joint_pos_list())[None]
    state = torch.zeros(1, sim.dim)
    for i in range(8):
        p = torch.tensor([[.04 if i else 0., 0., .75]])
        state = sim.step(state, p, R, q, reset=torch.tensor([i == 0]), ref_xy=torch.zeros(1, 2),
                         neck=torch.zeros(1, 1), uniform=torch.tensor([[.85, 0., .5]]),
                         normal=torch.zeros(1, 4))
        torch.testing.assert_close(state[:, :3], p)
        assert state[0, 3:6].tolist() == [0., 1., 0.]
        torch.testing.assert_close(state[0, 6:9], torch.tensor([2. if i == 1 else 0., 0., 0.]))
