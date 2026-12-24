"""Exercise only the experimental support veto, without a trained model."""
import numpy as np
import pytest

from scripts.route_c_support import SupportVeto
from s0_bridge.runtime.sparse5_policy import _StanceXYFilter


def test_causal_stencils_match_double_integral_and_remove_trends():
    rng = np.random.default_rng(9)
    # A 90 degree yaw maps local X to world Y.
    q = np.tile([2**-.5, 0., 0., 2**-.5], (10, 1))
    a = rng.normal(size=(3010, 3))
    t = np.arange(len(a)) * .002
    leg = rng.normal(size=(302, 3)) * .001
    x = np.cumsum(np.cumsum(a, axis=0), axis=0)[9::10, :2] * .002**2
    p = np.vstack((np.zeros(2), np.c_[-x[:, 1], x[:, 0]])) - leg[:, :2]
    guard, constant, linear = SupportVeto(), SupportVeto(), SupportVeto()
    for i in range(1, len(leg)):
        sl = slice((i - 1) * 10, i * 10)
        for obj, data in ((guard, a[sl]), (constant, a[sl] + 3.),
                          (linear, a[sl] + t[sl, None])):
            obj.observe(q, data, leg[i-1], leg[i])
        for j, h, c in ((0, 25, [1, -2, 0, 2, -1]), (1, 50, [1, -4, 6, -4, 1])):
            expected = c @ p[i-4*h:i+1:h] * 1000 if i >= 4*h else np.zeros(2)
            np.testing.assert_allclose(guard.scores_mm[j], expected, atol=1e-8)
        np.testing.assert_allclose(constant.scores_mm, guard.scores_mm, atol=1e-8)
        np.testing.assert_allclose(linear.scores_mm[1], guard.scores_mm[1], atol=1e-8)
    assert np.linalg.norm(linear.scores_mm[0]-guard.scores_mm[0]) > 100


def sample():
    q = np.tile([1., 0., 0., 0.], (10, 1))
    a = np.tile([0., 0., 9.81], (10, 1))
    return q, a, np.zeros(3), np.zeros(3)


def test_support_measurements_reject_gaps_and_invalid_inputs():
    obj = SupportVeto()
    q, a, start, end = sample()
    obj.observe(q, a, start, end)
    for args in ((q, a, start+1, end), (q[:9], a, start, end),
                 (2*q, a, start, end), (q, a*np.nan, start, end)):
        with pytest.raises(ValueError):
            obj.observe(*args)
    obj.reset()
    obj.observe(q, a, start+1, end)
    assert not obj.scores_mm.any()


def test_replay_localization_reset_clears_saved_rollback():
    from scripts.eval_route_c_support import _ObservedStance
    from s0_bridge.runtime.sparse5_policy import Sparse5RuntimePolicy
    from types import SimpleNamespace

    f = _StanceXYFilter("innovation_zero_vxy")
    obj = SupportVeto()
    wrapped = _ObservedStance(f, obj)
    packet = np.zeros(9, dtype=np.float32)
    packet[7] = 1.
    inputs = (np.zeros((6, 7)), np.zeros(3), np.zeros(29))
    for i in range(170):
        packet[1] = i * .00003
        wrapped.step(packet, *inputs)
        obj.observe(*sample())
    obj.scores_mm[0] = [0., -6.]
    wrapped.step(packet, *inputs)
    assert obj.active and f.delta[1] > 0
    Sparse5RuntimePolicy.reset_localization(SimpleNamespace(_stance_filter=wrapped))
    assert wrapped.explicit_resets == [171]
    assert not obj.active and not f.delta.any() and f.last_packet is None
    np.testing.assert_array_equal(wrapped.step(packet, *inputs), packet)


@pytest.mark.parametrize("limit, step_mm", [(False, 24.), (True, .5)])
def test_rollback_during_motion_and_packet_reset(limit, step_mm):
    """Reproduce opposite bias extremes, including an alarm on a moving tick."""
    f = _StanceXYFilter("innovation_zero_vxy")
    obj = SupportVeto(limit_rollback=limit)
    packet = np.zeros(9, dtype=np.float32)
    packet[7] = 1.
    pose = np.zeros((6, 7))
    gyro, qd = np.zeros(3), np.zeros(29)
    for i in range(225):
        # Build up +12 mm, hold it, then ramp back to -12 mm.
        packet[0] = .0004 * np.clip(i-20, 0, 30) - .0004 * np.clip(i-100, 0, 60)
        obj.step(f, packet, pose, gyro, qd)
        obj.observe(*sample())
    assert f.delta[0] == pytest.approx(-.012)
    before = f.delta.copy()
    gyro[0] = .21
    obj.scores_mm[0] = [0., -6.]
    out = obj.step(f, packet, pose, gyro, qd)
    assert obj.active and obj.alarm and f.quiet_ticks == 0
    assert abs(f.delta[0]-before[0])*1000 == pytest.approx(step_mm)
    np.testing.assert_allclose(out[:2], packet[:2]-f.delta, atol=1.e-9)
    obj.scores_mm[:] = 0.
    for _ in range(48):
        before = f.delta.copy()
        obj.step(f, packet, pose, gyro, qd)
        assert np.linalg.norm(f.delta - before) <= .000500001
        assert np.linalg.norm(f.delta) <= .012000001
    assert f.delta[0] == pytest.approx(.012)
    packet[1] += .007
    np.testing.assert_array_equal(obj.step(f, packet, pose, gyro, qd), packet)
    assert not obj.active and not f.delta.any()


@pytest.mark.parametrize("interruption", ["invalid", "jump", "command", "expire"])
def test_only_rollback_recent_bias_then_release(interruption):
    obj = SupportVeto()
    f = _StanceXYFilter("innovation_zero_vxy")
    control = _StanceXYFilter("innovation_zero_vxy")
    packet = np.zeros(9, dtype=np.float32)
    packet[7] = 1.
    inputs = (np.zeros((6, 7)), np.zeros(3), np.zeros(29))
    for i in range(200):
        packet[0] = min(i, 80)*.00008
        expected = control.step(packet, *inputs)
        out = obj.step(f, packet, *inputs)
        np.testing.assert_array_equal(out, expected)
        assert not obj.active
        if i == 50:
            earlier = f.delta.copy()
        obj.observe(*sample())
    assert .001 < earlier[0] < f.delta[0]
    before = packet.copy()
    obj.scores_mm[0] = [-3., 4.]
    out = obj.step(f, packet, *inputs)
    assert obj.active and obj.alarm
    np.testing.assert_array_equal(f.delta, earlier)
    np.testing.assert_array_equal(before, packet)
    np.testing.assert_allclose(out[:2], packet[:2] - earlier, atol=1e-9)
    obj.scores_mm[:] = 0.
    if interruption == "expire":
        for _ in range(100):
            obj.step(f, packet, *inputs)
            assert obj.active and not obj.alarm
        packet[0] += .0001
        obj.step(f, packet, *inputs)
        assert f.delta[0] > earlier[0] and not obj.active
        return
    if interruption == "invalid":
        packet[7] = 0.
    elif interruption == "jump":
        packet[1] = .0065
    else:
        inputs[0][4, 0] = .005
    obj.scores_mm[:] = 100.
    out = obj.step(f, packet, *inputs)
    assert not obj.active and not obj.alarm and not f.delta.any()
    np.testing.assert_array_equal(out, packet)
