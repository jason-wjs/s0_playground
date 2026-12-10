"""AgiBot A3 AimRT / iceoryx T3.0 HAL deployment runner with fail-closed safety latching.

Consumes 4-group serial joint states + Pelvis IMU (quaternion + gyro) from ``/body_drive/*``,
runs the 50 Hz ``Sparse5RuntimePolicy`` + ``AgentCommandGovernor``, and publishes MIT-clamped
4-group commands (with ``neck[2]`` held at 0 and zero vel/effort on parallel ankle & waist pairs).

Any missing/stale feedback group, non-finite state or ONNX output, or excessive tilt
immediately latches zero-Kp damping across all 4 groups and exits cleanly.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from s0_assets.registry import S0RobotSpec, get_robot_spec
from s0_bridge.agent_api.governor import AgentCommandGovernor
from s0_bridge.agent_api.schema import AgentFeedback
from s0_bridge.agent_api.transport import Sparse5AgentServer
from s0_bridge.runtime.joint_mapper import JointMapper
from s0_bridge.runtime.math_utils import tilt_angle_rad
from s0_bridge.runtime.sparse5_policy import Sparse5PolicyConfig, Sparse5RuntimePolicy
from s0_bridge.sim2real.agibot_a3.hal_protocol import (
    DEFAULT_MIT_LIMITS,
    POLICY_29_JOINTS,
    TOPICS,
    A3BodyCommand,
    A3BodyState,
    A3HalTransport,
    AimRTA3HalTransport,
    MitLimits,
    MockA3HalTransport,
)

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"


def _default_standing_keypoints(pelvis_z: float) -> np.ndarray:
    kp = np.zeros((6, 7), dtype=np.float32)
    kp[:, 3] = 1.0
    kp[0, :3] = [0.0, 0.0, pelvis_z]
    kp[1, :3] = [0.0, 0.0, pelvis_z + 0.05]
    kp[2, :3] = [0.22, 0.25, pelvis_z + 0.12]
    kp[3, :3] = [0.22, -0.25, pelvis_z + 0.12]
    kp[4, :3] = [0.0, 0.12, 0.055]
    kp[5, :3] = [0.0, -0.12, 0.055]
    return kp


def _load_policy29_joint_limits(spec: S0RobotSpec) -> tuple[np.ndarray, np.ndarray]:
    m = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
    lo = np.empty(len(POLICY_29_JOINTS), dtype=np.float32)
    hi = np.empty(len(POLICY_29_JOINTS), dtype=np.float32)
    for i, jn in enumerate(POLICY_29_JOINTS):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0:
            raise ValueError(f"A3 joint {jn!r} not found in {spec.mjcf_path}")
        jlo, jhi = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])
        if jlo >= jhi:
            jlo, jhi = -3.141593, 3.141593
        lo[i], hi[i] = jlo, jhi
    return lo, hi


class A3AimRTDeployRunner:
    """50 Hz AgiBot A3 deployment controller over AimRT HAL (or offline mock HAL)."""

    def __init__(
        self,
        cfg: dict[str, Any],
        transport: A3HalTransport,
        *,
        policy: Sparse5RuntimePolicy | None = None,
        enable_zmq: bool = True,
        max_steps: int | None = None,
        realtime: bool = True,
    ) -> None:
        self.cfg = cfg
        self.transport = transport
        self.spec = get_robot_spec(str(cfg.get("robot", "agibot_a3")))
        if self.spec.name != "agibot_a3":
            raise ValueError(f"A3AimRTDeployRunner requires robot='agibot_a3', got {self.spec.name!r}")
        JointMapper(self.spec.joint_names, POLICY_29_JOINTS, strict=True)

        if policy is not None:
            if policy.cfg.robot != self.spec.name:
                raise ValueError(f"Policy robot {policy.cfg.robot!r} != {self.spec.name!r}")
            if tuple(policy.mapper.to_names) != POLICY_29_JOINTS:
                raise ValueError("Policy target_joint_names must match POLICY_29_JOINTS exactly")

        self.policy = policy
        self.control_freq_hz = float(cfg.get("control_freq_hz", 50.0))
        self.control_dt = 1.0 / self.control_freq_hz
        self.topics = dict(cfg.get("topics", TOPICS))
        self.safety = dict(cfg.get("safety", {}))
        self.max_tilt_deg = float(self.safety.get("max_tilt_deg", 55.0))
        self.damping_kd = float(self.safety.get("damping_kd", 8.0))
        self.feedback_timeout_s = float(self.safety.get("feedback_timeout_s", 0.15))
        self.startup_timeout_s = float(self.safety.get("startup_timeout_s", 10.0))
        self.neck_hold_kp = float(self.safety.get("neck_hold_kp", 20.0))
        self.neck_hold_kd = float(self.safety.get("neck_hold_kd", 2.0))
        self.max_steps = max_steps
        self.realtime = realtime

        self.default_qpos = np.asarray(cfg.get("default_qpos", self.spec.default_joint_pos_list()), dtype=np.float32)
        self.kps = np.asarray(cfg.get("joint_kp", self.spec.kp_list()), dtype=np.float32)
        self.kds = np.asarray(cfg.get("joint_kd", self.spec.kd_list()), dtype=np.float32)
        self.q_lower, self.q_upper = _load_policy29_joint_limits(self.spec)

        raw_mit = cfg.get("mit_limits", {})
        self.mit_limits: dict[str, MitLimits] = dict(DEFAULT_MIT_LIMITS)
        for jname, vals in raw_mit.items():
            self.mit_limits[jname] = MitLimits.from_list(vals)

        api_cfg = dict(cfg.get("agent_api", {}))
        win_steps = policy.W if policy is not None else 10
        self.governor = AgentCommandGovernor.from_robot_spec(
            self.spec,
            window_steps=win_steps,
            drift_kp=float(api_cfg.get("drift_kp", 1.0)),
            drift_vmax=float(api_cfg.get("drift_vmax", 0.4)),
            timeout_s=float(api_cfg.get("timeout_s", 0.25)),
        )
        self.governor.reset(_default_standing_keypoints(self.spec.morphology.standing_pelvis_z_m))
        self.agent_server = (
            Sparse5AgentServer(
                str(api_cfg.get("cmd_endpoint", "tcp://*:5555")),
                str(api_cfg.get("feedback_endpoint", "tcp://*:5556")),
            )
            if enable_zmq
            else None
        )
        self.steps_completed = 0
        self.fault_reason: str | None = None
        self._damping_latched: bool = False

    def _validate_state(self, state: A3BodyState | None) -> tuple[bool, float, str | None]:
        if state is None:
            return False, float("nan"), "feedback_timeout_or_stale"
        q29, qd29 = state.to_policy_29()
        quat = np.asarray(state.pelvis_imu.quat_wxyz, dtype=np.float32)
        gyro = np.asarray(state.pelvis_imu.angular_velocity, dtype=np.float32)
        if not (
            np.all(np.isfinite(q29))
            and np.all(np.isfinite(qd29))
            and np.all(np.isfinite(quat))
            and np.linalg.norm(quat) > 1e-4
            and np.all(np.isfinite(gyro))
        ):
            return False, float("nan"), "non_finite_state"
        tilt_deg = float(np.degrees(tilt_angle_rad(quat)))
        if not np.isfinite(tilt_deg) or tilt_deg > self.max_tilt_deg:
            return False, tilt_deg, f"excessive_tilt({tilt_deg:.1f}deg>{self.max_tilt_deg:.1f}deg)"
        return True, tilt_deg, None

    def _send_damping(self) -> None:
        zeros = np.zeros(29, dtype=np.float32)
        kd_damp = np.full(29, self.damping_kd, dtype=np.float32)
        cmd = A3BodyCommand.from_policy_29(
            zeros,
            zeros,
            zeros,
            kd_damp,
            neck_kp=0.0,
            neck_kd=2.0,
            mit_limits=self.mit_limits,
            topics=self.topics,
        )
        self.transport.send_command(cmd)

    def _latch_damping(self, reason: str) -> None:
        if not self._damping_latched:
            self.fault_reason = reason
            self._damping_latched = True
            if self.policy is not None:
                self.policy.enter_zero_torque()
        for _ in range(3):
            self._send_damping()

    def _summary(self, max_tilt_seen: float) -> dict[str, Any]:
        return {
            "robot": self.spec.name,
            "steps_completed": self.steps_completed,
            "max_tilt_deg": round(max_tilt_seen, 3),
            "fault_reason": self.fault_reason,
            "damping_latched": self._damping_latched,
            "groups": {"waist": 3, "neck": 2, "arm": 14, "leg": 12},
            "topics": self.topics,
        }

    def run(self) -> dict[str, Any]:
        zeros = np.zeros(29, dtype=np.float32)
        max_tilt_seen = 0.0
        try:
            # 1. Wait for fresh, complete initial state within startup_timeout_s
            deadline = time.monotonic() + self.startup_timeout_s
            state: A3BodyState | None = None
            while state is None and time.monotonic() < deadline:
                state = self.transport.read_state(timeout_s=min(0.1, max(0.0, deadline - time.monotonic())))

            ok, tilt_deg, reason = self._validate_state(state)
            if not ok or state is None:
                self._latch_damping(reason or "startup_preflight_failed")
                return self._summary(max_tilt_seen)
            max_tilt_seen = max(max_tilt_seen, tilt_deg)

            # 2. Smooth transition ramp to default_qpos (checking freshness & tilt every tick)
            q_start, _ = state.to_policy_29()
            if self.policy is not None:
                self.policy.enter_default_pose(q_start)
            ramp_steps = max(1, int(round(float(self.safety.get("transition_duration_s", 2.0)) * self.control_freq_hz)))
            for s in range(ramp_steps):
                t0 = time.monotonic()
                alpha = float(s + 1) / float(ramp_steps)
                q_cmd = np.clip(q_start * (1.0 - alpha) + self.default_qpos * alpha, self.q_lower, self.q_upper)
                hal_cmd = A3BodyCommand.from_policy_29(
                    q_cmd,
                    zeros,
                    self.kps,
                    self.kds,
                    neck_kp=self.neck_hold_kp,
                    neck_kd=self.neck_hold_kd,
                    mit_limits=self.mit_limits,
                    topics=self.topics,
                )
                self.transport.send_command(hal_cmd)
                st = self.transport.read_state(timeout_s=self.feedback_timeout_s)
                ok, tilt_deg, reason = self._validate_state(st)
                if not ok or st is None:
                    self._latch_damping(f"ramp_{reason}")
                    return self._summary(max_tilt_seen)
                state = st
                max_tilt_seen = max(max_tilt_seen, tilt_deg)
                if self.realtime:
                    rem = self.control_dt - (time.monotonic() - t0)
                    if rem > 0.0:
                        time.sleep(rem)

            # 3. Active 50 Hz closed-loop control
            if self.policy is not None:
                self.policy.activate()

            while True:
                if self.max_steps is not None and self.steps_completed >= self.max_steps:
                    break
                t0 = time.monotonic()
                st = self.transport.read_state(timeout_s=self.feedback_timeout_s)
                ok, tilt_deg, reason = self._validate_state(st)
                if not ok or st is None:
                    self._latch_damping(f"active_{reason}")
                    break
                state = st
                max_tilt_seen = max(max_tilt_seen, tilt_deg)

                q29, qd29 = state.to_policy_29()
                quat_wxyz = state.pelvis_imu.quat_wxyz
                gyro = state.pelvis_imu.angular_velocity

                if self.agent_server is not None:
                    frame = self.agent_server.poll_command(drain_latest=True)
                    if frame is not None:
                        self.governor.ingest(frame)

                # Hardware HAL has no world-frame XY odometry; pass None so Eq.(2) drift is bypassed
                ref_win = self.governor.step(None)
                if self.policy is not None:
                    try:
                        cmd = self.policy.compute_command(
                            q29,
                            qd29,
                            quat_wxyz,
                            gyro,
                            ref_win,
                            hold=self.governor.last_hold,
                        )
                    except Exception as exc:
                        self._latch_damping(f"policy_fault:{exc}")
                        break
                    q_des = np.clip(cmd.q_des, self.q_lower, self.q_upper)
                    qd_des, kp_cmd, kd_cmd = cmd.qd_des, cmd.kp, cmd.kd
                else:
                    q_des = np.clip(self.default_qpos, self.q_lower, self.q_upper)
                    qd_des, kp_cmd, kd_cmd = zeros, self.kps, self.kds

                hal_cmd = A3BodyCommand.from_policy_29(
                    q_des,
                    qd_des,
                    kp_cmd,
                    kd_cmd,
                    neck_kp=self.neck_hold_kp,
                    neck_kd=self.neck_hold_kd,
                    mit_limits=self.mit_limits,
                    topics=self.topics,
                )
                self.transport.send_command(hal_cmd)

                if self.agent_server is not None:
                    kp_fb = np.full((6, 7), np.nan, dtype=np.float32)
                    kp_fb[0, 3:7] = quat_wxyz
                    self.agent_server.publish_feedback(
                        AgentFeedback(
                            keypoints=kp_fb,
                            pelvis_z=float("nan"),
                            tilt_rad=float(np.radians(tilt_deg)),
                            wrist_err_m=float("nan"),
                            ankle_err_m=float("nan"),
                            foot_contacts=(False, False),
                            alive=not self._damping_latched,
                            timestamp_s=time.monotonic(),
                            seq=self.steps_completed,
                            load_est=None if self.policy is None else self.policy.last_load_est,
                        )
                    )

                self.steps_completed += 1
                if self.realtime:
                    rem = self.control_dt - (time.monotonic() - t0)
                    if rem > 0.0:
                        time.sleep(rem)

            return self._summary(max_tilt_seen)
        except KeyboardInterrupt:
            self._latch_damping("keyboard_interrupt")
            return self._summary(max_tilt_seen)
        finally:
            self._send_damping()
            self.close()

    def close(self) -> None:
        if self.agent_server is not None:
            self.agent_server.close()
        self.transport.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="AgiBot A3 AimRT/iceoryx T3.0 HAL deployment runner")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="A3 bridge YAML config")
    parser.add_argument("--policy", type=Path, default=None, help="Exported DeploySparse5 policy YAML")
    parser.add_argument(
        "--transport",
        type=str,
        choices=("aimrt_iceoryx", "ros2_bridge"),
        default="aimrt_iceoryx",
        help="Live transport mode (default: aimrt_iceoryx; use ros2_bridge with an AimRT↔ROS 2 bridge).",
    )
    parser.add_argument("--no-zmq", action="store_true", help="Disable ZMQ Agent API server")
    parser.add_argument("--mock", action="store_true", help="Run offline loopback mock HAL without A3 middleware")
    parser.add_argument("--mock-steps", type=int, default=25, help="Active control steps in --mock mode")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.mock:
        cfg.setdefault("safety", {})["transition_duration_s"] = 0.06

    policy = (
        Sparse5RuntimePolicy(
            Sparse5PolicyConfig.from_yaml(args.policy),
            expected_robot=str(cfg.get("robot", "agibot_a3")),
            target_joint_names=POLICY_29_JOINTS,
            strict_joint_mapping=True,
        )
        if args.policy is not None
        else None
    )

    if args.mock:
        transport: A3HalTransport = MockA3HalTransport(
            np.asarray(cfg["default_qpos"], dtype=np.float32),
            dt=1.0 / float(cfg.get("control_freq_hz", 50.0)),
            topics=cfg.get("topics", TOPICS),
        )
    else:
        transport = AimRTA3HalTransport(
            topics=cfg.get("topics", TOPICS),
            mode=args.transport,
            max_state_age_s=float(cfg.get("safety", {}).get("feedback_timeout_s", 0.15)),
        )

    runner = A3AimRTDeployRunner(
        cfg,
        transport,
        policy=policy,
        enable_zmq=not args.no_zmq,
        max_steps=args.mock_steps if args.mock else None,
        realtime=not args.mock,
    )
    summary = runner.run()
    if isinstance(transport, MockA3HalTransport):
        summary["mock_commands_sent"] = len(transport.sent_commands)
        last_cmd = transport.sent_commands[-1] if transport.sent_commands else None
        if last_cmd is not None:
            summary["mock_neck_targets"] = [e.position for e in last_cmd.neck.joints]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
