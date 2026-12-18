"""Single-threaded C1 kinematics and policy interception. No dynamics or ONNX."""

from time import perf_counter_ns
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from s0_assets.registry import get_robot_spec
from s0_bridge.runtime.local_arm_residual import LocalArmResidualController
from s0_dev import precision_v2 as precision

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
ZERO = np.zeros(3)


@pytest.fixture(scope="module")
def robot():
    spec = get_robot_spec("unitree_g1_plus")
    model = mj.MjModel.from_xml_path(str(spec.mjcf_path))
    data = mj.MjData(model)
    body_q = [model.joint(name).qposadr[0] for name in spec.joint_names]
    bodies = [model.body(name).id for name in spec.sparse5_bodies]

    def fk(q, attitude=IDENTITY):
        data.qpos[3:7] = attitude
        data.qpos[body_q] = q
        mj.mj_kinematics(model, data)
        return np.column_stack((data.xpos[bodies], data.xquat[bodies]))

    return SimpleNamespace(
        q=np.array(spec.default_joint_pos_list()), fk=fk, model=model, data=data,
        bounds=np.array([model.joint(name).range for name in spec.joint_names]),
    )


@pytest.fixture(scope="module")
def controller():
    return LocalArmResidualController()


@pytest.fixture(autouse=True)
def reset(controller):
    controller.reset()


def _window(pose):
    return np.repeat(pose[None], 11, axis=0)


def _transform(pose, yaw, translation):
    rot = Rotation.from_euler("z", yaw)
    out = pose.copy()
    out[..., :3] = pose[..., :3] @ rot.as_matrix().T + translation
    quat = Rotation.from_quat(pose[..., 3:].reshape(-1, 4), scalar_first=True)
    out[..., 3:] = (rot * quat).as_quat(scalar_first=True).reshape(pose[..., 3:].shape)
    return out


def test_independent_world_frame_invariance(robot, controller):
    q = robot.q
    attitude = Rotation.from_euler("xyz", [0.16, -0.08, 1.23]).as_quat(scalar_first=True)
    state = robot.fk(q, attitude)
    ref = _window(state)
    ref[:, 2:4, :3] += [[0.015, -0.011, 0.008], [-0.008, 0.02, 0.0]]
    ref[:, 2:4, 3:] = _transform(ref[:, 2:4], -0.06, ZERO)[..., 3:]
    # Small motion through the +/-pi wrap must still qualify as stationary.
    ref = _transform(ref, np.pi - 1.23 - 0.01, [2.0, -1.0, 0.5])
    ref[-1] = _transform(ref[-1], 0.02, ZERO)
    ref[-1, 0, :3] = ref[0, 0, :3] + [0.004, -0.003, 0]

    def trace(measured, governed):
        controller.reset()
        deltas, alphas = [], []
        for _ in range(24):
            _, diag = controller.step(q, q * 0.1, measured[0, 3:], [0.2, 0.1, -0.1], governed, q)
            deltas.append(diag["delta_q_arm"])
            alphas.append(diag["alpha"])
        return np.stack(deltas), np.asarray(alphas)

    baseline, base_alpha = trace(state, ref)
    assert np.all(base_alpha > 0.0) and np.max(np.abs(baseline)) > 0.01
    shift = [100.0, -50.0, 10.0]
    moved = _transform(state, -2.173, shift)
    changed = _transform(ref, -2.173, shift)
    for m_in, r_in in ((moved, changed), (moved, ref), (state, changed)):
        d_out, a_out = trace(m_in, r_in)
        np.testing.assert_allclose(a_out, base_alpha, atol=1e-10, rtol=0)
        np.testing.assert_allclose(d_out, baseline, atol=1e-10, rtol=0)


def test_inclusive_stance_thresholds_after_frame_change(robot, controller):
    q = robot.q
    state = robot.fk(q)
    ref = _window(state)
    ref[:, 2, 0] += 0.015
    ref[:, 0, 0] += np.linspace(0.0, 0.05 * 10 * controller.dt, len(ref))
    yaws = np.linspace(0.0, 0.15 * 10 * controller.dt, len(ref))
    ref[:, 0, 3:] = Rotation.from_euler("z", yaws[:, None]).as_quat(scalar_first=True)
    # Test both float64 and production governor float32 windows at world X=10 m.
    for dtype, shift in ((np.float64, [100, -50, 10]), (np.float32, [10.0, 0.0, 0.0])):
        for yaw in (0, 1.2345, -2.173):
            controller.reset()
            moved = _transform(state, yaw, shift).astype(dtype)
            changed = _transform(ref, yaw, shift).astype(dtype)
            _, diag = controller.step(q, q * 0, moved[0, 3:], [0, 1.2, 0], changed, q)
            assert diag["alpha"] > 0.0 and diag["max_delta_rad"] > 0.0


def test_reversal_motion_and_out_of_range_base(robot, controller):
    q = robot.q
    state = robot.fk(q)
    # Reversal walk: moves +5 cm out then returns to 0 at endpoint -> must gate OFF.
    walk_rev = _window(state)
    walk_rev[:, 2, 0] += 0.05
    walk_rev[5, 0, 0] += 0.05
    _, d_walk = controller.step(q, q * 0, IDENTITY, ZERO, walk_rev, q)
    assert d_walk["alpha"] == 0.0 and d_walk["max_delta_rad"] == 0.0

    # Reversal turn: turns +0.2 rad then returns to 0 at endpoint -> must gate OFF.
    turn_rev = _window(state)
    turn_rev[:, 2, 0] += 0.05
    turn_rev[5, 0, 3:] = Rotation.from_euler("z", 0.20).as_quat(scalar_first=True)
    _, d_turn = controller.step(q, q * 0, IDENTITY, ZERO, turn_rev, q)
    assert d_turn["alpha"] == 0.0 and d_turn["max_delta_rad"] == 0.0

    # Out-of-range base command when gated off must pass through untouched with 0 reported delta.
    bad_base = q.copy()
    bad_base[controller._arms[0]] = controller._hi[0] + 1.0
    out, d_bad = controller.step(q, q * 0, IDENTITY, ZERO, walk_rev, bad_base)
    np.testing.assert_array_equal(out, bad_base)
    assert d_bad["max_delta_rad"] == 0.0


@pytest.mark.parametrize("reason", ["walk", "turn", "tilt", "gyro", "leg_qd", "foot_swing"])
def test_stance_gate_and_smooth_exit(robot, controller, reason):
    q = robot.q
    hold = _window(robot.fk(q))
    hold[:, 2, 0] += 0.1
    ref = hold.copy()
    attitude, gyro, qd = IDENTITY, ZERO, q * 0
    if reason == "walk":
        ref[:, 0, 1] += np.linspace(0, 0.05, len(ref))  # 0.25 m/s
    elif reason == "turn":
        ref[-1, 0, 3:] = Rotation.from_euler("z", -0.04).as_quat(scalar_first=True)
    elif reason == "tilt":
        attitude = Rotation.from_euler("x", 0.7).as_quat(scalar_first=True)
    elif reason == "gyro":
        gyro = [0.9, -0.9, 0]
    elif reason == "leg_qd":
        qd = np.zeros_like(q)
        qd[controller._legs[0]] = 1.5
    else:
        ref[:, 4, 2] += np.linspace(0, 0.05, len(ref))
    unsafe = q, qd, attitude, gyro, ref, q
    np.testing.assert_array_equal(controller.step(*unsafe)[0], q)
    controller.reset()
    alpha = 0.0
    for _ in range(20):
        previous, diag = controller.step(q, q * 0, IDENTITY, ZERO, hold, q)
        assert alpha < diag["alpha"] < 1
        alpha = diag["alpha"]
    assert diag["max_delta_rad"] > 0.05
    # Hysteresis on leg_qd takes a few ticks of sustained high velocity before decaying.
    exiting = False
    for tick in range(70):
        corrected, diag = controller.step(*unsafe)
        if reason != "leg_qd":
            assert 0 <= diag["alpha"] <= alpha
            if tick == 0:
                assert 0 < diag["alpha"] < alpha
                assert diag["max_delta_rad"] > 0
            assert np.all(np.abs(corrected - q) <= np.abs(previous - q) + 1e-12)
        else:
            if diag["alpha"] < alpha:
                exiting = True
            if exiting:
                assert 0 <= diag["alpha"] <= alpha
        assert np.max(np.abs(corrected - previous)) <= 0.03 + 1e-12
        previous, alpha = corrected, diag["alpha"]
    assert alpha == diag["max_delta_rad"] == 0
    np.testing.assert_array_equal(corrected, q)
    controller.reset()
    np.testing.assert_array_equal(controller.step(q, q * 0, IDENTITY, ZERO, _window(robot.fk(q)), q)[0], q)


def test_deadband_and_orientation_only(robot, controller):
    q = robot.q
    ref = _window(robot.fk(q))
    ref[:, 2:4, 0] += 0.0009
    ref[:, 2:4, 3:] = _transform(ref[:, 2:4], np.deg2rad(0.4), ZERO)[..., 3:]
    for _ in range(25):
        corrected, diag = controller.step(q, q * 0, IDENTITY, ZERO, ref, q)
        np.testing.assert_array_equal(corrected, q)
        assert diag["max_delta_rad"] == 0
    assert diag["alpha"] > 0.95
    ref[:, 2, 3:] = _transform(ref[:, 2], 0.08, ZERO)[..., 3:]
    corrected, _ = controller.step(q, q * 0, IDENTITY, ZERO, ref, q)
    assert np.max(np.abs(corrected[15:22] - q[15:22])) > 0.01
    np.testing.assert_array_equal(corrected[22:], q[22:])


def test_saturation_limits_and_reset(robot, controller):
    q = robot.q
    ref = _window(robot.fk(q))
    ref[:, 2, 0] += 0.3
    base = q.copy()
    base[15] = robot.bounds[15, 0] + 0.005
    previous = base
    for _ in range(30):
        out, diag = controller.step(q, q * 0, IDENTITY, ZERO, ref, base)
        assert np.max(np.abs(out - previous)) <= 0.03 + 1e-12
        assert np.all((robot.bounds[:, 0] <= out) & (out <= robot.bounds[:, 1]))
        assert diag["max_delta_rad"] <= 0.22 + 1e-12
        np.testing.assert_array_equal(out[:15], base[:15])
        np.testing.assert_array_equal(out[22:], base[22:])
        previous = out
    assert out[15] == robot.bounds[15, 0]
    assert diag["max_delta_rad"] == pytest.approx(0.22)
    assert np.linalg.norm(controller._integral[0]) == pytest.approx(0.04)
    controller.reset()
    np.testing.assert_array_equal(controller.step(q, q * 0, IDENTITY, ZERO, _window(robot.fk(q)), q)[0], q)


def test_kinematic_convergence_and_latency(robot, controller):
    ref = _window(robot.fk(robot.q))
    # Compute a shoulder rotation with an exact 25 mm wrist chord.
    joint = robot.model.joint("left_shoulder_pitch_joint").id
    offset = ref[0, 2, :3] - robot.data.xanchor[joint]
    radius = np.linalg.norm(np.cross(robot.data.xaxis[joint], offset))
    base = robot.q.copy()
    base[[15, 22]] += np.array([1, -1]) * 2 * np.arcsin(0.0125 / radius)

    def errors(q):
        return np.linalg.norm(robot.fk(q)[2:4, :3] - ref[0, 2:4, :3], axis=1)

    q = base.copy()
    previous = errors(q)
    np.testing.assert_allclose(previous, 0.025, atol=1e-9)
    qd = np.zeros_like(q)
    elapsed = 0
    ticks = 100
    for _ in range(ticks):
        start = perf_counter_ns()
        out, diag = controller.step(q, qd, IDENTITY, ZERO, ref, base)
        elapsed += perf_counter_ns() - start
        np.testing.assert_array_equal(out[:15], base[:15])
        assert diag["max_delta_rad"] <= 0.22
        assert np.max(np.abs(out - q)) <= 1.5 * controller.dt + 1e-12
        # Ideal joint servo, fixed underlying tracker target at every tick.
        qd, q = (out - q) / controller.dt, out
        current = errors(q)
        assert np.all(current <= previous)
        previous = current
    assert current.max() < 0.002
    mean_ms = elapsed / ticks / 1e6
    print(f"C1 mean {mean_ms:.4f} ms/step, final wrist errors {current * 1000} mm")
    assert mean_ms < 1.0


def test_sign_aware_anti_windup_and_gates(robot, controller):
    # Independent leg-index check for Unitree G1+ (12 leg DoFs: 6 per side).
    spec = get_robot_spec("unitree_g1_plus")
    expected_legs = [
        i for i, n in enumerate(spec.joint_names)
        if n.startswith(("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"))
    ]
    assert len(expected_legs) == 12
    assert list(controller._legs) == expected_legs

    q = robot.q
    base_state = robot.fk(q)
    # Foot vertical reversal (up +10 mm then back to 0 -> path 20 mm > 15 mm) must gate OFF.
    foot_rev = _window(base_state)
    foot_rev[:, 2, 0] += 0.05
    foot_rev[5, 4, 2] += 0.010
    _, d_frev = controller.step(q, q * 0, IDENTITY, ZERO, foot_rev, q)
    assert d_frev["alpha"] == 0.0 and d_frev["max_delta_rad"] == 0.0

    # Exact float32 world-Z translation at 15 mm foot threshold must stay active.
    foot_ok = _window(base_state)
    foot_ok[:, 2, 0] += 0.05
    foot_ok[:, 4, 2] += np.linspace(0.0, 0.015, len(foot_ok))
    for shift in ([0.0, 0.0, 0.0], [10.0, -5.0, 10.0]):
        controller.reset()
        moved = _transform(base_state, 0.5, shift).astype(np.float32)
        changed = _transform(foot_ok, 0.5, shift).astype(np.float32)
        _, d_ok = controller.step(q, q * 0, moved[0, 3:], ZERO, changed, q)
        assert d_ok["alpha"] > 0.0 and d_ok["max_delta_rad"] > 0.0

    # Component-wise anti-windup: preload integral on X & Z, reverse X only -> X unwinds, Z persists.
    controller.reset()
    diag_ref = _window(base_state)
    diag_ref[:, 2, 0] += 0.06
    diag_ref[:, 2, 2] += 0.06
    for _ in range(30):
        controller.step(q, q * 0, IDENTITY, ZERO, diag_ref, q)
    ix0, iz0 = float(controller._integral[0, 0]), float(controller._integral[0, 2])
    assert ix0 > 0.02 and iz0 > 0.02

    # Preloaded integral inside deadband decays only slowly (tau=25s).
    deadband_ref = _window(base_state)
    deadband_ref[:, 2, 0] += 0.0005
    for _ in range(10):
        controller.step(q, q * 0, IDENTITY, ZERO, deadband_ref, q)
    assert float(controller._integral[0, 0]) > ix0 * 0.98
    assert float(controller._integral[0, 2]) > iz0 * 0.98

    # Brief 3-tick leg recoil (0.7 rad/s) during settled stance does NOT drop C1 (hysteresis).
    recoil_qd = np.zeros_like(q)
    recoil_qd[controller._legs[3]] = 0.7
    for _ in range(3):
        _, d_rec = controller.step(q, recoil_qd, IDENTITY, ZERO, deadband_ref, q)
        assert d_rec["alpha"] > 0.95

    # Opposing X error unwinds X quickly while preserving orthogonal Z hold.
    opp_ref = _window(base_state)
    opp_ref[:, 2, 0] -= 0.01
    for _ in range(15):
        controller.step(q, q * 0, IDENTITY, ZERO, opp_ref, q)
    assert abs(float(controller._integral[0, 0])) < 0.005
    assert float(controller._integral[0, 2]) > iz0 * 0.95


@pytest.mark.parametrize("enabled", [False, True])
def test_case_hook_restores_after_stop(robot, monkeypatch, enabled):
    q = robot.q
    ref = _window(robot.fk(q))
    ref[:, 2, 0] += 0.02
    raw_action = object()

    class Policy:
        def step(self, *args, input_in_target_order):
            assert input_in_target_order
            return q, raw_action

    session = SimpleNamespace(
        robot="unitree_g1_plus", policy=Policy(), _reset=lambda seed: None,
        governor=SimpleNamespace(_clamp_arm_reach=None), data=SimpleNamespace(xfrc_applied=np.zeros(6)),
        _metrics=lambda: dict(total_ticks=1, torque_sat_pct=0, self_coll_pct=0),
    )

    def trial(session, case, probe, row):
        target, action = session.policy.step(q, q * 0, IDENTITY, ZERO, ref, input_in_target_order=True)
        assert action is raw_action
        assert (not np.array_equal(target, q)) == enabled
        raise precision._Stopped("fell")

    monkeypatch.setattr(precision, "_trial", trial)
    cases = precision.build_cases("dev")
    before = precision.manifest_sha256(cases)
    options = {"c1_residual": True} if enabled else {}
    row = precision._run_case(session, cases[0], "b2", **options)
    assert "step" not in vars(session.policy)
    assert precision.manifest_sha256(cases) == before
    if enabled:
        assert 0 < row["c1_max_delta_rad"] < 0.03
        assert row["c1_mean_gate"] == pytest.approx(1 - np.exp(-0.02 / 0.15))
    else:
        assert not any(key.startswith("c1_") for key in row)
