"""Replay, coordinate and policy-boundary checks for load training."""
from dataclasses import replace

import torch

from s0_train.engines.partymimic.dr import XiLayout
from s0_train.engines.partymimic.mirror import Mirror
from s0_train.engines.partymimic.robot import get_robot
from s0_train.engines.partymimic.wrist_load import WristLoad


def test_pulse_replay_across_cycles_and_resets():
    rng = torch.random.get_rng_state()
    load = WristLoad(8., 202, "cpu")
    assert torch.equal(rng, torch.random.get_rng_state())
    env = torch.arange(256)
    first = env * 19
    age = (env * 13 + 197) % 400
    payload = torch.stack((env % 2 * 1.5, env / 256 * 1.5), dim=-1)
    imagined = load.rollout(env, first + age, age, payload, 32)
    for t in range(33):
        applied = load.sample(env, first, age + t, payload)
        torch.testing.assert_close(imagined[t], applied, atol=0, rtol=0)
    norm = imagined.unflatten(-1, (2, 2)).norm(dim=-1)
    assert (norm + payload * 9.81 <= 1.5 * 9.81 + 1e-5).all()
    assert (norm > 4.905).any() and (norm <= 8.00001).all()
    assert (imagined[..., 1::2] <= 0).all()
    assert (imagined[..., ::2].abs() > 0).any()
    assert (norm[0] != norm[-1]).any()
    assert (load.sample(env, first, torch.zeros_like(age), None) == 0).all()


def test_load_disabled_layout_and_mirror():
    robot = get_robot("unitree_g1_plus")
    robot = replace(robot, dr=replace(robot.dr, wrist_payload=1.5))
    old = XiLayout(robot, "cpu")
    assert "wrist_force" not in old.slices
    layout = XiLayout(replace(robot, dr=replace(robot.dr, wrist_force=8.)), "cpu")
    assert layout.dim == old.dim + 4
    assert all(layout.slices[key] == value for key, value in old.slices.items())
    mirror = Mirror(robot, layout.slices, "cpu")
    xi = layout.center.repeat(2, 3, 1)
    xi[..., layout.slices["payload"]] = torch.tensor([.25, .75])
    xi[..., layout.slices["wrist_force"]] = torch.tensor([2., -4., -3., -5.])
    mirrored = mirror.xi(xi)
    assert torch.equal(mirror.xi(mirrored), xi)
    assert layout.get(mirrored, "payload")[0, 0].tolist() == [.75, .25]
    assert layout.get(mirrored, "wrist_force")[0, 0].tolist() == [3., -5., -2., -4.]
    torch.testing.assert_close(layout.normalize(xi)[..., :-4], old.normalize(xi[..., :-4]))
    torch.testing.assert_close(layout.normalize(xi)[..., -4:], xi[..., -4:] / torch.tensor([1., 2.8] * 2))
    # Reflect a pitched, rolled and yawed pelvis about the sagittal plane.
    rotation = torch.linalg.qr(torch.tensor([[4., 1., 2.], [3., 5., 0.], [2., 1., 3.]])).Q
    reflection = torch.diag(torch.tensor([1., -1., 1.]))
    real = WristLoad.wrench(layout.get(xi, "wrist_force"), rotation)
    reflected = WristLoad.wrench(layout.get(mirrored, "wrist_force"), reflection @ rotation @ reflection)
    torch.testing.assert_close(reflected[..., :3], real.flip(-2)[..., :3] @ reflection)


def test_pulse_edge_durations():
    force = WristLoad(8., 202, "cpu").pulses.amax(-1)
    for waves in (force, force.flip(1)):
        rising = (waves.diff(dim=1) > 0).sum(1)
        assert set(rising.tolist()) == {0, 1, *range(5, 20)}


def test_wrench_uses_heading_and_zero_moment():
    yaw90 = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    headings = torch.stack((torch.eye(3), yaw90))
    force = torch.tensor([2., -4., 0., -4.905]).expand(2, -1)
    wrench = WristLoad.wrench(force, headings)
    torch.testing.assert_close(wrench[:, 0, :3], torch.tensor([[0., 2., -4.], [-2., 0., -4.]]))
    torch.testing.assert_close(wrench[:, 1, :3], torch.tensor([0., 0., -4.905]).expand(2, -1))
    assert not wrench[..., 3:].any()
