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


def _tick(policy, mm, *, valid=1, gyro=0., qd=0., speed=0., target=0., future=0.):
    loc = np.array([.016 + mm * .001, -.009, .75, speed, 0., 0., .005, valid, .4], dtype=np.float32)
    original = loc.copy()
    ref = np.zeros((11, 6, 7), np.float32)
    ref[:, :, 3] = 1.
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
