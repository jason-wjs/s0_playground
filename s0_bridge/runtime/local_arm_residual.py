"""Heading-local wrist PI feedback for the 50 Hz Sparse5 tracker."""

from __future__ import annotations

import math

import mujoco as mj
import numpy as np

from s0_assets.registry import get_robot_spec

_ARM_JOINTS = (
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw",
)


def _yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), w * w + x * x - y * y - z * z)


def _inverse_yaw_quat(yaw):
    return np.array([math.cos(yaw / 2), 0.0, 0.0, -math.sin(yaw / 2)])


def _deadband(error, radius):
    """Continuous radial deadband, preserving the direction outside it."""
    norm = math.sqrt(error @ error)
    if norm <= radius:
        error.fill(0)
    else:
        error *= 1 - radius / norm


class LocalArmResidualController:
    """Add two independent 7-DoF corrections to a joint-limited tracker command.

    All joint vectors follow the robot spec's 29 body joints. Only the commanded
    wrists relative to the reference pelvis enter feedback. The private model
    never receives a measured root position, heading, velocity or contact state.
    """

    def __init__(self, robot="unitree_g1_plus", *, dt=0.02, max_delta_rad=0.22, max_slew_radps=1.5):
        if not all(math.isfinite(v) and v > 0 for v in (dt, max_delta_rad, max_slew_radps)):
            raise ValueError("Expected positive finite dt, residual and slew limits")
        self.dt = dt
        self.max_delta_rad = max_delta_rad
        self.max_slew_radps = max_slew_radps
        self._rise = -math.expm1(-dt / 0.15)
        self._fall = math.exp(-dt / 0.08)
        self._leak = math.exp(-dt / 25.0)
        self._unwind = math.exp(-dt / 0.12)
        self._leg_ema_alpha = -math.expm1(-dt / 0.08)
        spec = get_robot_spec(robot)
        m = self._model = mj.MjModel.from_xml_path(str(spec.mjcf_path))
        self._data = mj.MjData(m)
        self._data.qpos.fill(0)  # fixed origin, auxiliary neck neutral
        joints = np.array([m.joint(name).id for name in spec.joint_names])
        self._body_q = m.jnt_qposadr[joints]
        self._legs = np.array([
            i for i, name in enumerate(spec.joint_names)
            if any(tok in name for tok in ("hip", "knee", "ankle"))
        ])
        self._arms = np.array([
            spec.joint_names.index(f"{side}_{joint}_joint")
            for side in ("left", "right") for joint in _ARM_JOINTS
        ])
        arm_joints = joints[self._arms]
        self._lo, self._hi = m.jnt_range[arm_joints].T
        self._cols = m.jnt_dofadr[arm_joints].reshape(2, 7)
        self._wrists = [m.body(name).id for name in spec.wrist_bodies]
        self._jac = np.empty((6, m.nv))
        # Separate damping scales for metres and radians.
        self._damping = np.diag([0.035**2] * 3 + [0.20**2] * 3)
        self._integral = np.zeros((2, 3))
        self._delta = np.zeros(14)
        self.reset()

    def reset(self):
        self._alpha = 0.0
        self._integral.fill(0)
        self._delta.fill(0)
        self._leg_qd_ema = None
        self._legs_quiet = False

    def _solve(self, q, ref, ref_yaw):
        m, d = self._model, self._data
        d.qpos[self._body_q] = q
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)  # joint axes in the COM frame for mj_jacBody

        inv_heading = _inverse_yaw_quat(ref_yaw)
        desired_quat = np.empty(4)
        rhs = np.empty(6)
        pos, ori = rhs[:3], rhs[3:]
        target = np.empty((2, 7))
        for i, bid in enumerate(self._wrists):
            wrist = ref[2 + i]
            mj.mju_rotVecQuat(pos, wrist[:3] - ref[0, :3], inv_heading)
            pos -= d.xpos[bid]
            mj.mju_mulQuat(desired_quat, inv_heading, wrist[3:])
            mj.mju_normalize4(desired_quat)
            # subQuat gives the log in the measured body frame. Rotate it
            # into the heading frame used by both rows of the spatial Jacobian.
            mj.mju_subQuat(ori, desired_quat, d.xquat[bid])
            ori[:] = d.xmat[bid].reshape(3, 3) @ ori
            _deadband(pos, 0.0015)
            _deadband(ori, math.radians(0.5))

            # Store the integral contribution in metres (Ki = 5/s).
            # Component-wise anti-windup: unwind only axes where error opposes stored integral,
            # preserving perpendicular gravity/payload hold and full steady-state DC gain.
            integral = self._integral[i]
            opposing = (pos * integral) < -1e-6
            integral *= np.where(opposing, self._unwind, self._leak)
            integral += (5.0 * self.dt * self._alpha) * pos
            norm = math.sqrt(integral @ integral)
            if norm > 0.04:
                integral *= 0.04 / norm
            pos *= 0.65
            pos += integral
            ori *= 0.6

            mj.mj_jacBody(m, d, self._jac[:3], self._jac[3:], bid)
            jac = self._jac[:, self._cols[i]]
            target[i] = jac.T @ np.linalg.solve(jac @ jac.T + self._damping, rhs)
        return self._alpha * target.ravel()

    def step(self, q_meas, qd_meas, root_quat_wxyz, root_angvel_b, ref_kp, q_des_base):
        """Return the corrected target and diagnostics for one governed window."""
        q = np.asarray(q_meas, dtype=float).reshape(29)
        qd = np.asarray(qd_meas, dtype=float).reshape(29)
        out = np.array(q_des_base, dtype=float, copy=True).reshape(29)
        imu = np.asarray(root_quat_wxyz, dtype=float).reshape(4)
        gyro = np.asarray(root_angvel_b, dtype=float).reshape(3)
        ref = np.asarray(ref_kp, dtype=float).reshape(-1, 6, 7)
        if len(ref) < 2 or not all(
            np.isfinite(x).all() for x in (q, qd, out, imu, gyro, ref)
        ):
            raise ValueError("Expected finite body state, command and a nonempty lookahead")

        # Quaternion equivalent of yaw_mat(R).T @ R. No robot heading is
        # compared to a reference heading, even when computing the gate.
        tilt = self._data.qpos[3:7]
        mj.mju_mulQuat(tilt, _inverse_yaw_quat(_yaw(imu)), imu)
        if mj.mju_normalize4(tilt) < 1e-8:
            raise ValueError("Degenerate IMU quaternion")
        upright = 1 - 2 * (tilt[1] ** 2 + tilt[2] ** 2)
        horizon = (len(ref) - 1) * self.dt
        ref_xy = ref[:, 0, :2]
        # Check BOTH full-window excursion and per-step displacement so reversal trajectories cannot pass.
        max_excursion = float(np.linalg.norm(ref_xy - ref_xy[0:1], axis=-1).max())
        step_path = float(np.linalg.norm(np.diff(ref_xy, axis=0), axis=-1).sum())
        ref_yaws = np.array([_yaw(q_w) for q_w in ref[:, 0, 3:]], dtype=float)
        ref_yaw = float(ref_yaws[0])
        yaw_steps = np.array([math.remainder(ref_yaws[k + 1] - ref_yaws[k], math.tau) for k in range(len(ref_yaws) - 1)])
        unwrapped_yaw = np.concatenate(([0.0], np.cumsum(yaw_steps)))
        max_yaw_excursion = float(np.max(np.abs(unwrapped_yaw)))
        total_yaw_path = float(np.sum(np.abs(yaw_steps)))
        # Check reference foot vertical swing (world SE(2)+Z invariant up to float32 quantization
        # margin eps_pos=1e-4 at world offsets <= 10 m) and hysteresis-filtered leg joint speeds so
        # C1 stays off during stepping/mid-stride braking without dropping on brief wrench recoil.
        feet_z = ref[:, 4:6, 2]
        foot_z_excursion = float(np.max(np.abs(feet_z - feet_z[0:1])))
        foot_z_path = float(np.sum(np.abs(np.diff(feet_z, axis=0)), axis=0).max())
        max_leg_qd = float(np.max(np.abs(qd[self._legs]))) if len(self._legs) else 0.0
        if self._leg_qd_ema is None:
            self._leg_qd_ema = max_leg_qd
        else:
            self._leg_qd_ema += self._leg_ema_alpha * (max_leg_qd - self._leg_qd_ema)
        # Float32-aware tolerance: governor outputs float32 world coords (~1e-6 m at 10 m world offset).
        eps_pos = 1e-4
        eps_ang = 1e-4
        leg_thresh = (0.90 if self._legs_quiet else 0.45) + eps_ang
        self._legs_quiet = self._leg_qd_ema <= leg_thresh
        active = (
            upright >= 0.80 - eps_ang
            and float(gyro @ gyro) <= 1.2**2 + eps_ang
            and self._legs_quiet
            and max(max_excursion, step_path) <= 0.05 * horizon + eps_pos
            and max(foot_z_excursion, foot_z_path) <= 0.015 + eps_pos
            and max(max_yaw_excursion, total_yaw_path) <= 0.15 * horizon + eps_ang
        )
        if active:
            self._alpha += (1 - self._alpha) * self._rise
            target = self._solve(q, ref[0], ref_yaw)
        else:
            self._alpha *= self._fall
            self._integral *= self._fall
            target = self._delta * self._fall
            if self._alpha < 1e-5:
                self._alpha = 0.0
                self._integral.fill(0)
                target.fill(0)

        slew = self.max_slew_radps * self.dt
        delta = self._delta + np.clip(target - self._delta, -slew, slew)
        delta = np.clip(delta, -self.max_delta_rad, self.max_delta_rad)
        base = out[self._arms]
        # Keep C1 residual bounded within joint stops without mutating an already out-of-range base command
        # when C1 is gated off (delta == 0 -> out == q_des_base exactly).
        lo_delta = np.minimum(0.0, self._lo - base)
        hi_delta = np.maximum(0.0, self._hi - base)
        delta = np.clip(delta, lo_delta, hi_delta)
        out[self._arms] = base + delta
        self._delta[:] = delta
        return out, {
            "alpha": self._alpha,
            "delta_q_arm": self._delta.copy(),
            "max_delta_rad": float(np.max(np.abs(self._delta))),
        }
