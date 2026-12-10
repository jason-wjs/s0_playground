"""Unitree G1 real-robot UDP deployment runner (connects directly to g1_sim2real C++ bridge).

Matches ``motion_tracking/sim2real`` UDP protocol (ULDP v1 on ports 55001/55002),
wire joint order (``g1_bridge.yaml:policy_joint_names``), and fail-closed safety lifecycle:
    zero_torque (wait start) -> default_pose (2 s ramp + wait A) -> active (50 Hz Sparse5 ONNX) -> latched damping

Any feedback timeout, non-finite state/action, excessive tilt, or asserted stop button
immediately latches zero-Kp damping and requires an explicit restart/re-arm.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import mujoco
import numpy as np
import yaml

from s0_assets.registry import S0RobotSpec, get_robot_spec
from s0_bridge.agent_api.governor import AgentCommandGovernor
from s0_bridge.agent_api.schema import AgentFeedback
from s0_bridge.agent_api.transport import Sparse5AgentServer
from s0_bridge.runtime.joint_mapper import JointMapper
from s0_bridge.runtime.math_utils import quat_normalize, tilt_angle_rad
from s0_bridge.runtime.sparse5_policy import LifecycleState, Sparse5PolicyConfig, Sparse5RuntimePolicy
from s0_bridge.sim2real.unitree_g1.udp_transport import (
    UDPRobotHigh,
    UDPRobotHighConfig,
    UDPRobotLow,
    UDPRobotLowConfig,
)

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"


def _default_standing_keypoints(pelvis_z: float) -> np.ndarray:
    """Nominal world-frame standing Sparse5 keypoints [pelvis, torso, lw, rw, la, ra]."""
    kp = np.zeros((6, 7), dtype=np.float32)
    kp[:, 3] = 1.0  # identity wxyz
    kp[0, :3] = [0.0, 0.0, pelvis_z]
    kp[1, :3] = [0.0, 0.0, pelvis_z + 0.05]
    kp[2, :3] = [0.18, 0.22, pelvis_z + 0.10]
    kp[3, :3] = [0.18, -0.22, pelvis_z + 0.10]
    kp[4, :3] = [0.0, 0.11, 0.04]
    kp[5, :3] = [0.0, -0.11, 0.04]
    return kp


def _resolve_wire_vector(
    raw: Any,
    wire_joint_names: Sequence[str],
    spec: S0RobotSpec,
    fallback_spec_vals: Sequence[float],
    field_name: str,
) -> np.ndarray:
    """Resolve a per-joint parameter vector in exact wire joint order (by name when dict)."""
    if raw is None:
        mapper = JointMapper(spec.joint_names, wire_joint_names, strict=True)
        return mapper.map_action_from_to(np.asarray(fallback_spec_vals, dtype=np.float32))
    if isinstance(raw, dict):
        missing = [j for j in wire_joint_names if j not in raw]
        if missing:
            raise ValueError(f"G1 config {field_name} missing joints: {missing}")
        return np.array([float(raw[j]) for j in wire_joint_names], dtype=np.float32)
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    if arr.size != len(wire_joint_names):
        raise ValueError(f"G1 config {field_name} len {arr.size} != {len(wire_joint_names)}")
    return arr


def _load_wire_joint_limits(spec: S0RobotSpec, wire_joint_names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    m = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
    lo = np.empty(len(wire_joint_names), dtype=np.float32)
    hi = np.empty(len(wire_joint_names), dtype=np.float32)
    for i, jn in enumerate(wire_joint_names):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0:
            raise ValueError(f"Wire joint {jn!r} not found in {spec.mjcf_path}")
        jlo, jhi = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])
        if jlo >= jhi:
            jlo, jhi = -3.141593, 3.141593
        lo[i], hi[i] = jlo, jhi
    return lo, hi


class G1UdpDeployRunner:
    """Event-driven 50 Hz Unitree G1 deployment controller over ULDP UDP with fail-closed latching."""

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        policy: Sparse5RuntimePolicy | None = None,
        enable_zmq: bool = True,
        auto_start: bool = False,
        max_active_steps: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.spec = get_robot_spec(str(cfg.get("robot", "unitree_g1")))
        if self.spec.name != "unitree_g1":
            raise ValueError(f"G1UdpDeployRunner requires robot='unitree_g1', got {self.spec.name!r}")

        self.bridge_joint_names = list(cfg.get("bridge_joint_names") or [])
        if not self.bridge_joint_names:
            raise ValueError("G1 config must specify explicit bridge_joint_names matching g1_bridge.yaml")
        # Enforce exact bijection between wire order and S0RobotSpec joints
        JointMapper(self.spec.joint_names, self.bridge_joint_names, strict=True)
        self.dof = len(self.bridge_joint_names)

        if policy is not None:
            if policy.cfg.robot != self.spec.name:
                raise ValueError(f"Policy robot {policy.cfg.robot!r} != {self.spec.name!r}")
            if tuple(policy.mapper.to_names) != tuple(self.bridge_joint_names):
                raise ValueError("Policy target_joint_names must match bridge_joint_names exactly")

        self.control_freq_hz = float(cfg.get("control_freq_hz", 50.0))
        self.safety = dict(cfg.get("safety", {}))
        self.max_tilt_deg = float(self.safety.get("max_tilt_deg", 55.0))
        self.damping_kd = float(self.safety.get("damping_kd", 8.0))
        self.feedback_timeout_s = float(self.safety.get("feedback_timeout_s", 0.15))
        self.auto_start = auto_start
        self.max_active_steps = max_active_steps

        self.policy = policy
        self.default_qpos = _resolve_wire_vector(
            cfg.get("default_qpos"), self.bridge_joint_names, self.spec, self.spec.default_joint_pos_list(), "default_qpos"
        )
        self.kps = _resolve_wire_vector(
            cfg.get("joint_kp"), self.bridge_joint_names, self.spec, self.spec.kp_list(), "joint_kp"
        )
        self.kds = _resolve_wire_vector(
            cfg.get("joint_kd"), self.bridge_joint_names, self.spec, self.spec.kd_list(), "joint_kd"
        )
        self.q_lower, self.q_upper = _load_wire_joint_limits(self.spec, self.bridge_joint_names)

        udp_cfg = UDPRobotHighConfig.from_dict(cfg.get("udp", {}))
        self.transport = UDPRobotHigh(udp_cfg)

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

        # Latest state
        self.q = np.zeros(self.dof, dtype=np.float32)
        self.dq = np.zeros(self.dof, dtype=np.float32)
        self.raw_quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.gyro = np.zeros(3, dtype=np.float32)
        self.buttons = {"start": False, "stop": False, "A": False, "up": False, "down": False}
        self._prev_buttons: dict[str, bool] | None = None
        self.btn_rise = {k: False for k in self.buttons}
        self.last_seq: int | None = None
        self.last_state_rx_ns: int | None = None
        self.active_steps = 0
        self.fault_reason: str | None = None
        self._damping_latched: bool = False

    def _poll_state(self, timeout_s: float) -> bool:
        pkt = self.transport.read_next_state(after_seq=self.last_seq, timeout_s=timeout_s, with_meta=True)
        if pkt is None:
            return False
        self.last_seq = int(pkt.seq)
        msg = pkt.data
        self.q[:] = np.asarray(msg["q"], dtype=np.float32).reshape(self.dof)
        self.dq[:] = np.asarray(msg["dq"], dtype=np.float32).reshape(self.dof)
        self.raw_quat_wxyz[:] = np.asarray(msg["quat_wxyz"], dtype=np.float32).reshape(4)
        self.quat_wxyz[:] = (
            quat_normalize(self.raw_quat_wxyz)
            if np.all(np.isfinite(self.raw_quat_wxyz)) and np.linalg.norm(self.raw_quat_wxyz) > 1e-4
            else np.array([np.nan, np.nan, np.nan, np.nan], dtype=np.float32)
        )
        self.gyro[:] = np.asarray(msg["gyro"], dtype=np.float32).reshape(3)
        rx_ns = msg.get("state_receive_time_ns")
        self.last_state_rx_ns = None if rx_ns is None else int(rx_ns)

        raw_btn = msg.get("buttons", {})
        now_btn = {k: bool(raw_btn.get(k, False)) for k in self.buttons}
        if self._prev_buttons is None:
            self.btn_rise = {k: False for k in now_btn}
        else:
            self.btn_rise = {k: (not self._prev_buttons[k]) and now_btn[k] for k in now_btn}
        self._prev_buttons = now_btn
        self.buttons = now_btn
        return True

    def _check_safety(self) -> tuple[bool, float, str | None]:
        """Validate level-sensitive stop, finite state, valid attitude, and tilt bound."""
        if self.buttons["stop"]:
            return False, float("nan"), "stop_asserted"
        if not (
            np.all(np.isfinite(self.q))
            and np.all(np.isfinite(self.dq))
            and np.all(np.isfinite(self.raw_quat_wxyz))
            and np.linalg.norm(self.raw_quat_wxyz) > 1e-4
            and np.all(np.isfinite(self.gyro))
        ):
            return False, float("nan"), "non_finite_state"
        tilt_deg = float(np.degrees(tilt_angle_rad(self.quat_wxyz)))
        if not np.isfinite(tilt_deg) or tilt_deg > self.max_tilt_deg:
            return False, tilt_deg, f"excessive_tilt({tilt_deg:.1f}deg>{self.max_tilt_deg:.1f}deg)"
        return True, tilt_deg, None

    def _send_cmd(
        self,
        q_des: np.ndarray,
        qd_des: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        enable: int,
    ) -> None:
        if enable:
            q_des = np.clip(np.asarray(q_des, dtype=np.float32), self.q_lower, self.q_upper)
        self.transport.send_command(
            q_des=q_des,
            qd_des=qd_des,
            kp=kp,
            kd=kd,
            enable=enable,
            state_receive_time_ns=self.last_state_rx_ns,
        )

    def _send_damping(self) -> None:
        z = np.zeros(self.dof, dtype=np.float32)
        self._send_cmd(z, z, z, np.full(self.dof, self.damping_kd, dtype=np.float32), enable=0)

    def _latch_damping(self, reason: str) -> None:
        if not self._damping_latched:
            self.fault_reason = reason
            self._damping_latched = True
            if self.policy is not None:
                self.policy.enter_zero_torque()
        for _ in range(3):
            self._send_damping()

    def run(self) -> dict[str, Any]:
        zeros = np.zeros(self.dof, dtype=np.float32)
        max_tilt_seen = 0.0
        try:
            # 0. Wait for first valid low-state packet from g1_udp_bridge
            while not self._poll_state(timeout_s=1.0):
                pass

            # 1. ZERO_TORQUE state
            if self.policy is not None:
                self.policy.enter_zero_torque()
            while not (self.auto_start or self.buttons["start"]):
                if self._poll_state(timeout_s=1.0):
                    self._send_cmd(zeros, zeros, zeros, zeros, enable=0)

            # Preflight safety check BEFORE powering actuators for ramp
            ok, tilt_deg, reason = self._check_safety()
            if not ok:
                self._latch_damping(reason or "preflight_failed")
                return self._summary(max_tilt_seen)

            # 2. DEFAULT_POSE ramp + hold (fail-closed on timeout/stop/tilt/non-finite)
            if self.policy is not None:
                self.policy.enter_default_pose(self.q)
            ramp_steps = max(1, int(round(float(self.safety.get("transition_duration_s", 2.0)) * self.control_freq_hz)))
            q_start = self.q.copy()
            for s in range(ramp_steps):
                if not self._poll_state(timeout_s=self.feedback_timeout_s):
                    self._latch_damping("ramp_feedback_timeout")
                    return self._summary(max_tilt_seen)
                ok, tilt_deg, reason = self._check_safety()
                if not ok:
                    self._latch_damping(reason or "ramp_safety_fault")
                    return self._summary(max_tilt_seen)
                max_tilt_seen = max(max_tilt_seen, tilt_deg)
                alpha = float(s + 1) / float(ramp_steps)
                q_cmd = q_start * (1.0 - alpha) + self.default_qpos * alpha
                self._send_cmd(q_cmd, zeros, self.kps, self.kds, enable=1)

            while not (self.auto_start or self.btn_rise["A"]):
                if not self._poll_state(timeout_s=self.feedback_timeout_s):
                    self._latch_damping("hold_feedback_timeout")
                    return self._summary(max_tilt_seen)
                ok, tilt_deg, reason = self._check_safety()
                if not ok:
                    self._latch_damping(reason or "hold_safety_fault")
                    return self._summary(max_tilt_seen)
                max_tilt_seen = max(max_tilt_seen, tilt_deg)
                self._send_cmd(self.default_qpos, zeros, self.kps, self.kds, enable=1)

            # 3. ACTIVE 50 Hz loop
            if self.policy is not None:
                self.policy.activate()
            while True:
                if self.max_active_steps is not None and self.active_steps >= self.max_active_steps:
                    break
                if not self._poll_state(timeout_s=self.feedback_timeout_s):
                    self._latch_damping("active_feedback_timeout")
                    break
                ok, tilt_deg, reason = self._check_safety()
                if not ok:
                    self._latch_damping(reason or "active_safety_fault")
                    break
                max_tilt_seen = max(max_tilt_seen, tilt_deg)

                if self.agent_server is not None:
                    frame = self.agent_server.poll_command(drain_latest=True)
                    if frame is not None:
                        self.governor.ingest(frame)

                # Hardware has no world-frame XY odometry on ULDP; pass None so Eq.(2) drift is bypassed
                ref_win = self.governor.step(None)
                if self.policy is not None:
                    try:
                        cmd = self.policy.compute_command(
                            self.q,
                            self.dq,
                            self.quat_wxyz,
                            self.gyro,
                            ref_win,
                            hold=self.governor.last_hold,
                        )
                    except Exception as exc:
                        self._latch_damping(f"policy_fault:{exc}")
                        break
                    self._send_cmd(cmd.q_des, cmd.qd_des, cmd.kp, cmd.kd, enable=cmd.enable)
                else:
                    self._send_cmd(self.default_qpos, zeros, self.kps, self.kds, enable=1)

                if self.agent_server is not None:
                    kp_fb = np.full((6, 7), np.nan, dtype=np.float32)
                    kp_fb[0, 3:7] = self.quat_wxyz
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
                            seq=self.active_steps,
                            load_est=None if self.policy is None else self.policy.last_load_est,
                        )
                    )
                self.active_steps += 1

            return self._summary(max_tilt_seen)
        except KeyboardInterrupt:
            self._latch_damping("keyboard_interrupt")
            return self._summary(max_tilt_seen)
        finally:
            self._send_damping()
            self.close()

    def _summary(self, max_tilt_seen: float) -> dict[str, Any]:
        return {
            "robot": self.spec.name,
            "active_steps": self.active_steps,
            "last_state_seq": self.last_seq,
            "max_tilt_deg": round(max_tilt_seen, 3),
            "fault_reason": self.fault_reason,
            "damping_latched": self._damping_latched,
            "state": LifecycleState.ZERO_TORQUE.value if self._damping_latched else LifecycleState.ACTIVE.value,
        }

    def close(self) -> None:
        if self.agent_server is not None:
            self.agent_server.close()
        self.transport.close()


def _start_mock_g1_low(
    cfg: dict[str, Any],
    default_qpos_wire: np.ndarray,
    stop_evt: threading.Event,
) -> tuple[UDPRobotLow, threading.Thread]:
    udp = cfg.get("udp", {})
    low = UDPRobotLow(
        UDPRobotLowConfig(
            state_host="127.0.0.1",
            state_port=int(udp.get("state_port", 55001)),
            cmd_bind_host="127.0.0.1",
            cmd_port=int(udp.get("cmd_port", 55002)),
        )
    )
    q = default_qpos_wire.copy()
    dq = np.zeros_like(q)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    gyro = np.zeros(3, dtype=np.float32)
    dt = 1.0 / float(cfg.get("control_freq_hz", 50.0))

    def _loop() -> None:
        while not stop_evt.is_set():
            cmd = low.read_latest_command()
            if cmd is not None and int(cmd.get("enable", 0)) == 1:
                q_des = np.asarray(cmd["q_des"], dtype=np.float32)
                dq[:] = (q_des - q) * 5.0
                q[:] = q + dq * dt
            low.send_state(
                q=q,
                dq=dq,
                quat_wxyz=quat,
                gyro=gyro,
                buttons={"start": True, "stop": False, "A": True, "up": False, "down": False},
            )
            time.sleep(dt * 0.25)

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return low, t


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Unitree G1 ULDP UDP deployment runner")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Bridge YAML config")
    parser.add_argument("--policy", type=Path, default=None, help="Exported DeploySparse5 policy YAML")
    parser.add_argument("--no-zmq", action="store_true", help="Disable ZMQ Agent API server")
    parser.add_argument("--auto-start", action="store_true", help="Skip waiting for start/A remote buttons")
    parser.add_argument("--mock", action="store_true", help="Run with an in-process mock ULDP loopback bridge")
    parser.add_argument("--mock-steps", type=int, default=25, help="Active control steps in --mock mode")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.mock:
        cfg.setdefault("safety", {})["transition_duration_s"] = 0.06

    bridge_joints = list(cfg.get("bridge_joint_names", []))
    policy = (
        Sparse5RuntimePolicy(
            Sparse5PolicyConfig.from_yaml(args.policy),
            expected_robot=str(cfg.get("robot", "unitree_g1")),
            target_joint_names=bridge_joints or None,
            strict_joint_mapping=True,
        )
        if args.policy is not None
        else None
    )

    stop_evt = threading.Event()
    mock_low = None
    mock_thread = None
    try:
        runner = G1UdpDeployRunner(
            cfg,
            policy=policy,
            enable_zmq=not args.no_zmq,
            auto_start=args.auto_start or args.mock,
            max_active_steps=args.mock_steps if args.mock else None,
        )
        if args.mock:
            mock_low, mock_thread = _start_mock_g1_low(cfg, runner.default_qpos, stop_evt)
        summary = runner.run()
        if mock_low is not None:
            last_cmd = mock_low.read_latest_command()
            summary["mock_received_cmd"] = last_cmd is not None
        print(json.dumps(summary, indent=2))
    finally:
        stop_evt.set()
        if mock_thread is not None:
            mock_thread.join(timeout=1.0)
        if mock_low is not None:
            mock_low.close()


if __name__ == "__main__":
    main()
