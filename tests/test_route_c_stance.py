"""C4 uses only current and past deployment inputs and is disabled by default."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from s0_bridge.runtime.sparse5_policy import Sparse5PolicyConfig, Sparse5RuntimePolicy


class _Recorder:
    input_names = ["proprio", "root_quat_hist", "ref_kp", "global_loc"]
    output_names = ["action"]

    def __call__(self, feed):
        self.last = feed["global_loc"].copy()
        return {"action": np.zeros(29, dtype=np.float32)}


def _policy(**kw):
    names = tuple(f"j{i}" for i in range(29))
    cfg = Sparse5PolicyConfig(
        robot="unitree_g1_plus", interface="sparse5", model_path=Path("test.onnx"),
        control_freq_hz=50., history_steps=10, future_steps=10, joint_names=names,
        hardware_joint_names=names, sparse5_bodies=("root", "head", "l", "r", "lf", "rf"),
        default_joint_pos=np.zeros(29), action_scale=np.ones(29), joint_kp=np.ones(29),
        joint_kd=np.ones(29), effort_limit=np.ones(29), global_err="anchor",
    )
    return Sparse5RuntimePolicy(replace(cfg, **kw), onnx_module=_Recorder())


def _tick(policy, mm, *, valid=1, gyro=0., qd=0., speed=0., target=0., future=0., ankle=0.):
    loc = np.array([.016 + mm * .001, -.009, .75, speed, 0., 0., .005, valid, .4], dtype=np.float32)
    original = loc.copy()
    ref = np.zeros((11, 6, 7), np.float32)
    ref[:, :, 3] = 1.
    ref[0, 5, 1] = ankle
    ref[0, 2, 0] = target
    ref[1:, 2, 0] = future
    policy.step(np.zeros(29), np.full(29, qd), np.array([1., 0., 0., 0.]),
                np.array([0., 0., gyro]), ref, global_loc=loc)
    np.testing.assert_array_equal(loc, original)
    np.testing.assert_array_equal(policy.module.last[1:], original[1:])
    return float(original[0] - policy.module.last[0]) * 1000.


def test_default_equivalence_anchor_frozen_and_bias_bounded():
    base, filtered = _policy(), _policy(stance_xy_filter=True)
    for i in range(301):
        mm = .2 * max(i - 20, 0)
        assert _tick(base, mm) == 0
        # No future command, ground truth or test-mode flag can affect the result.
        assert _tick(filtered, mm, future=i) == pytest.approx(min(mm, 12.), abs=1e-5)


@pytest.mark.parametrize("release", [
    {"valid": 0}, {"gyro": .25}, {"speed": -.05}, {"qd": .45}, {"target": .001},
    {"mm": 18.}, {"reset": True}, {"activate": True},
])
def test_held_correction_released_by_motion_or_reset(release):
    p = _policy(stance_xy_filter=True)
    for i in range(71):
        difference = _tick(p, .2 * max(i - 20, 0))
    assert difference == pytest.approx(10., abs=1e-5)
    if "reset" in release or "activate" in release:
        getattr(p, next(iter(release)))()
        release = {}
    assert _tick(p, **({"mm": 10.} | release)) == 0.
    assert _tick(p, 10.) == 0.


def test_rapid_position_change_releases_even_if_velocity_sensor_is_quiet():
    policy = _policy(stance_xy_filter=True)
    for i in range(31):
        _tick(policy, .2 * max(i - 20, 0))
    for mm in range(3, 12):
        delta = _tick(policy, mm)
    assert delta == 0.


def test_filter_requires_explicit_opt_in_and_compatible_model():
    for overrides in ({"stance_xy_filter": "false"}, {"control_freq_hz": 100.}, {"robot": "unitree_g1"}):
        with pytest.raises(ValueError, match="stance_xy_filter"):
            _policy(**({"stance_xy_filter": True} | overrides))


def test_innovation_uses_leg_displacement_despite_wrist_servo_changes():
    policy = _policy(stance_xy_filter="innovation")
    speed, pos = 0., 0.
    for i in range(181):
        # Movement from stance kinematics, plus a separate localization ramp.
        raw = .009 * np.cos(i / 8) if i > 20 else 0.
        speed = .5 * (speed + raw)
        pos += 20. * raw
        noise = .2 * min(50, max(0, i - 20))
        out = _tick(policy, pos + noise, speed=speed, target=i * .00001, future=-i)
        assert out == pytest.approx(noise, abs=2e-5)


def test_innovation_does_not_lock_residual_on_recovery():
    policy = _policy(stance_xy_filter="innovation")
    for i in range(71):
        delta = _tick(policy, .2 * max(i - 20, 0))
    assert delta == pytest.approx(10., abs=1e-5)
    speed, pos = 0., 10.
    for raw in [.15] * 10 + [0.] * 50 + [-.01] * 150 + [0.] * 120:
        speed = .5 * (speed + raw)
        pos += 20. * raw
        assert _tick(policy, pos, speed=speed) == pytest.approx(10., abs=3e-5)


@pytest.mark.parametrize("release", ["invalid", "speed", "rotation", "qd", "ref", "jump", "reset"])
def test_stance_zero_velocity_suppresses_only_output_and_immediately_releases(release):
    pol = _policy(stance_xy_filter="innovation_zero_vxy")
    original = _policy(stance_xy_filter="innovation")
    ref = np.zeros((11, 6, 7), np.float32)
    ref[:, :, 3] = 1.
    xy = np.zeros(2)
    speed = np.zeros(2)
    for i in range(53):
        raw = .012 * np.array([np.sin(i * .52), np.cos(i * .52)])
        speed = .5 * (speed + raw)
        xy += .02 * raw
        loc = np.array([*xy, .75, *speed, .003, .012, 1., .4], dtype=np.float32)
        loc[0] += .0002 * max(i - 12, 0)
        gyro, qd = np.zeros(3), np.zeros(29)
        if i == 51:
            if release == "invalid":
                loc[7] = 0.
            elif release == "speed":
                loc[4] = -.05
            elif release == "rotation":
                gyro[1] = .25
            elif release == "qd":
                qd[:] = .45
            elif release == "ref":
                ref[0, 4, 0] = .0001
            elif release == "jump":
                loc[1] += .012
            else:
                pol.reset_localization()
                original.reset_localization()
        unchanged = loc.copy()
        for p in (original, pol):
            p.step(np.zeros(29), qd, np.array([1., 0., 0., 0.]), gyro, ref, global_loc=loc)
            np.testing.assert_array_equal(loc, unchanged)
        expected = original.module.last.copy()
        if 10 <= i <= 50:
            expected[3:5] = 0.
        np.testing.assert_array_equal(pol.module.last, expected)
        # The estimator still sees the unmodified velocity, including the
        # previous sample used to undo its exponential moving average.
        if i == 50:
            assert loc[0] - expected[0] == pytest.approx(.0076, abs=2e-7)


@pytest.mark.parametrize("change", [{"ankle": .0001}, {"valid": 0}, {"mm": 23.}, {"reset": True}])
def test_innovation_bound_and_frame_reset(change):
    policy = _policy(stance_xy_filter="innovation")
    for i in range(101):
        out = _tick(policy, .2 * max(i - 20, 0))
    assert out == pytest.approx(12., abs=1e-5)
    if "reset" in change:
        policy.reset()
        change = {}
    assert _tick(policy, **({"mm": 16.} | change)) == 0.
    assert _tick(policy, 16.) == 0.


@pytest.mark.parametrize("exposure", [False, True])
def test_new_wait_origin_invalidates_small_bias_but_gaze_keeps_it(exposure):
    import mujoco

    from s0_assets.registry import get_robot_spec
    from s0_bridge.agent_api.global_feedback import LocalizationPacket
    from s0_bridge.runtime.route_b_adapter import GlobalLocEstimator

    spec = get_robot_spec("unitree_g1_plus")
    model = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
    bids = [model.body(b).id for b in spec.sparse5_bodies]
    enc = [int(model.jnt_qposadr[model.joint(j).id]) for j in spec.joint_names]
    est = GlobalLocEstimator(model, bids, enc)
    policy = _policy(stance_xy_filter="innovation")
    ref = np.array([.016, -.009, .75])
    q = np.array(spec.default_joint_pos_list())
    quat = np.array([1., 0., 0., 0.])

    def advance(i):
        # Measured positions are in episode coordinates, not the reference frame.
        pos = np.array([np.clip((i - 25) * .0001, 0., .005), 0., ref[2]])
        pkt = LocalizationPacket(pos, 0., True, 0., i, i * .02)
        obs = est.step(q, quat, ref, loc_packet=pkt, sim_time_s=i * .02)
        return _tick(policy, 1000 * (float(obs[0]) - ref[0]))

    for t in range(150):
        value = advance(t)
    assert value == pytest.approx(5., abs=.001)
    assert not est.begin({"gaze": "ahead", "wait_s": 1.})
    assert advance(150) == pytest.approx(5., abs=.001)
    if exposure:
        est.on_exposure(ref[:2])
    history = policy.proprio_hist.copy()
    assert est.begin({"wait_s": 2.}, use_exposure_anchor=exposure)
    policy.reset_localization()
    np.testing.assert_array_equal(history, policy.proprio_hist)
    assert policy._initialized
    for t in range(151, 252):
        assert advance(t) == pytest.approx(0., abs=.001)
        assert policy.module.last[0] == pytest.approx(ref[0], abs=1e-6)
