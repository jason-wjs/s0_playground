"""AgiBot A3 T3.0 HAL protocol definitions, 4-group joint ordering, MIT clamping, and transports.

Matches ``aimrt_mujoco_sim_a3/docs/TOPICS.md`` and ``a3_t3d0.yaml`` exactly:
  - 4 serial joint groups over iceoryx (``hal_order: true``):
      waist[3], neck[2] (held at 0), arm[14], leg[12]
  - Pelvis IMU on ``/body_drive/pelvis_imu/data`` (wxyz quaternion + body-frame gyro rad/s)
  - Strict finite-value check and MIT command clamping per joint
  - Zero target velocity & zero feedforward effort enforced on parallel ankle/waist pitch+roll pairs
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from s0_bridge.runtime.math_utils import quat_normalize

# Exact iceoryx topic names from aimrt_mujoco_sim_a3/docs/TOPICS.md
TOPICS: dict[str, str] = {
    "waist_state": "/body_drive/waist_joint_state",
    "waist_cmd": "/body_drive/waist_joint_command",
    "neck_state": "/body_drive/neck_joint_state",
    "neck_cmd": "/body_drive/neck_joint_command",
    "arm_state": "/body_drive/arm_joint_state",
    "arm_cmd": "/body_drive/arm_joint_command",
    "leg_state": "/body_drive/leg_joint_state",
    "leg_cmd": "/body_drive/leg_joint_command",
    "pelvis_imu": "/body_drive/pelvis_imu/data",
    "torso_imu": "/body_drive/torso_imu/data",
}

WAIST_JOINTS: tuple[str, ...] = (
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
)

NECK_JOINTS: tuple[str, ...] = (
    "head_yaw_joint",
    "head_pitch_joint",
)

ARM_JOINTS: tuple[str, ...] = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

LEG_JOINTS: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)

# 29 active body joints in exact s0_assets/agibot_a3/robot.yaml order (waist 3 + arm 14 + leg 12)
POLICY_29_JOINTS: tuple[str, ...] = WAIST_JOINTS + ARM_JOINTS + LEG_JOINTS

# Serial slots backed by closed-chain parallel mechanisms (TOPICS.md requires vel=0, effort=0)
PARALLEL_SERIAL_JOINTS: frozenset[str] = frozenset(
    {
        "waist_roll_joint",
        "waist_pitch_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
    }
)


@dataclass(frozen=True)
class MitLimits:
    """Per-joint MIT command bounds matching a3_t3d0.yaml ``mit`` 10-tuples."""

    pos_min: float = -10.0
    pos_max: float = 10.0
    vel_min: float = -30.0
    vel_max: float = 30.0
    effort_min: float = -100.0
    effort_max: float = 100.0
    kp_min: float = 0.0
    kp_max: float = 1500.0
    kd_min: float = 0.0
    kd_max: float = 30.0

    @classmethod
    def from_list(cls, vals: Sequence[float]) -> MitLimits:
        if len(vals) != 10:
            raise ValueError(f"MIT limits must have 10 elements, got {len(vals)}")
        return cls(*(float(x) for x in vals))


# Default MIT limits extracted directly from aimrt_mujoco_sim_a3/src/models/bin/cfg/a3_t3d0.yaml
DEFAULT_MIT_LIMITS: dict[str, MitLimits] = {
    "waist_yaw_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -300.0, 300.0, 0.0, 1500.0, 0.0, 30.0),
    "waist_roll_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -100.0, 100.0, 0.0, 1500.0, 0.0, 30.0),
    "waist_pitch_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -100.0, 100.0, 0.0, 1500.0, 0.0, 30.0),
    "head_yaw_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -50.0, 50.0, 0.0, 600.0, 0.0, 30.0),
    "head_pitch_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -50.0, 50.0, 0.0, 600.0, 0.0, 30.0),
    "left_shoulder_pitch_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -100.0, 100.0, 0.0, 1500.0, 0.0, 30.0),
    "left_shoulder_roll_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -100.0, 100.0, 0.0, 1500.0, 0.0, 30.0),
    "left_shoulder_yaw_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -70.0, 70.0, 0.0, 600.0, 0.0, 30.0),
    "left_elbow_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -70.0, 70.0, 0.0, 600.0, 0.0, 30.0),
    "left_wrist_roll_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -70.0, 70.0, 0.0, 600.0, 0.0, 30.0),
    "left_wrist_pitch_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -50.0, 50.0, 0.0, 600.0, 0.0, 30.0),
    "left_wrist_yaw_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -50.0, 50.0, 0.0, 600.0, 0.0, 30.0),
    "right_shoulder_pitch_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -100.0, 100.0, 0.0, 1500.0, 0.0, 30.0),
    "right_shoulder_roll_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -100.0, 100.0, 0.0, 1500.0, 0.0, 30.0),
    "right_shoulder_yaw_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -70.0, 70.0, 0.0, 600.0, 0.0, 30.0),
    "right_elbow_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -70.0, 70.0, 0.0, 600.0, 0.0, 30.0),
    "right_wrist_roll_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -70.0, 70.0, 0.0, 600.0, 0.0, 30.0),
    "right_wrist_pitch_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -50.0, 50.0, 0.0, 600.0, 0.0, 30.0),
    "right_wrist_yaw_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -50.0, 50.0, 0.0, 600.0, 0.0, 30.0),
    "left_hip_pitch_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -300.0, 300.0, 0.0, 1500.0, 0.0, 30.0),
    "left_hip_roll_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -300.0, 300.0, 0.0, 1500.0, 0.0, 30.0),
    "left_hip_yaw_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -300.0, 300.0, 0.0, 1500.0, 0.0, 30.0),
    "left_knee_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -400.0, 400.0, 0.0, 2500.0, 0.0, 60.0),
    "left_ankle_pitch_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -100.0, 100.0, 0.0, 1500.0, 0.0, 30.0),
    "left_ankle_roll_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -100.0, 100.0, 0.0, 1500.0, 0.0, 30.0),
    "right_hip_pitch_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -300.0, 300.0, 0.0, 1500.0, 0.0, 30.0),
    "right_hip_roll_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -300.0, 300.0, 0.0, 1500.0, 0.0, 30.0),
    "right_hip_yaw_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -300.0, 300.0, 0.0, 1500.0, 0.0, 30.0),
    "right_knee_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -400.0, 400.0, 0.0, 2500.0, 0.0, 60.0),
    "right_ankle_pitch_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -100.0, 100.0, 0.0, 1500.0, 0.0, 30.0),
    "right_ankle_roll_joint": MitLimits(-10.0, 10.0, -30.0, 30.0, -100.0, 100.0, 0.0, 1500.0, 0.0, 30.0),
}


@dataclass(frozen=True)
class JointCommandEntry:
    """Single slot of ``joint_msgs/msg/JointCommand``."""

    name: str
    position: float
    velocity: float = 0.0
    effort: float = 0.0
    stiffness: float = 0.0
    damping: float = 0.0


@dataclass
class JointGroupCommand:
    topic: str
    joints: list[JointCommandEntry]
    stamp_ns: int = 0


@dataclass
class JointGroupState:
    topic: str
    names: tuple[str, ...]
    position: np.ndarray
    velocity: np.ndarray
    effort: np.ndarray
    sequence: int = 0
    stamp_ns: int = 0


@dataclass
class ImuData:
    """Consumed from ``/body_drive/pelvis_imu/data`` (``sensor_msgs/msg/Imu``)."""

    quat_wxyz: np.ndarray  # (4,) float32 [w, x, y, z]
    angular_velocity: np.ndarray  # (3,) float32 rad/s
    linear_acceleration: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    stamp_ns: int = 0


def _finite_or(val: float, fallback: float = 0.0) -> float:
    return float(val) if math.isfinite(val) else fallback


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def clamp_mit_entry(
    entry: JointCommandEntry,
    limits: MitLimits | None = None,
    *,
    is_parallel: bool | None = None,
) -> JointCommandEntry:
    """Clamp MIT command strictly within hardware bounds and enforce finite / parallel-pair rules."""
    lim = limits or DEFAULT_MIT_LIMITS.get(entry.name, MitLimits())
    parallel = (entry.name in PARALLEL_SERIAL_JOINTS) if is_parallel is None else is_parallel

    pos = _clamp(_finite_or(entry.position, 0.0), lim.pos_min, lim.pos_max)
    vel = 0.0 if parallel else _clamp(_finite_or(entry.velocity, 0.0), lim.vel_min, lim.vel_max)
    eff = 0.0 if parallel else _clamp(_finite_or(entry.effort, 0.0), lim.effort_min, lim.effort_max)
    kp = _clamp(_finite_or(entry.stiffness, 0.0), max(0.0, lim.kp_min), lim.kp_max)
    kd = _clamp(_finite_or(entry.damping, 0.0), max(0.0, lim.kd_min), lim.kd_max)
    return JointCommandEntry(
        name=entry.name,
        position=pos,
        velocity=vel,
        effort=eff,
        stiffness=kp,
        damping=kd,
    )


@dataclass
class A3BodyState:
    """Aggregated 4-group joint feedback + Pelvis IMU state."""

    waist: JointGroupState
    neck: JointGroupState
    arm: JointGroupState
    leg: JointGroupState
    pelvis_imu: ImuData
    torso_imu: ImuData | None = None

    def to_policy_29(self) -> tuple[np.ndarray, np.ndarray]:
        """Assemble 29-DoF ``(q, qd)`` in ``POLICY_29_JOINTS`` order (waist[3] + arm[14] + leg[12])."""
        q = np.concatenate([self.waist.position, self.arm.position, self.leg.position]).astype(np.float32)
        qd = np.concatenate([self.waist.velocity, self.arm.velocity, self.leg.velocity]).astype(np.float32)
        return q, qd


@dataclass
class A3BodyCommand:
    """Complete 4-group HAL command bundle ready for ``/body_drive/*_joint_command``."""

    waist: JointGroupCommand
    neck: JointGroupCommand
    arm: JointGroupCommand
    leg: JointGroupCommand

    @classmethod
    def from_policy_29(
        cls,
        q_des: np.ndarray,
        qd_des: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        *,
        effort: np.ndarray | None = None,
        neck_kp: float = 20.0,
        neck_kd: float = 2.0,
        mit_limits: Mapping[str, MitLimits] | None = None,
        topics: Mapping[str, str] | None = None,
        stamp_ns: int | None = None,
    ) -> A3BodyCommand:
        """Split 29-DoF policy arrays into clamped 4-group HAL commands with neck[2] held at 0."""
        q_arr = np.asarray(q_des, dtype=np.float64).reshape(29)
        qd_arr = np.asarray(qd_des, dtype=np.float64).reshape(29)
        kp_arr = np.asarray(kp, dtype=np.float64).reshape(29)
        kd_arr = np.asarray(kd, dtype=np.float64).reshape(29)
        eff_arr = np.zeros(29, dtype=np.float64) if effort is None else np.asarray(effort, dtype=np.float64).reshape(29)
        lim_map = mit_limits or DEFAULT_MIT_LIMITS
        t_map = topics or TOPICS
        ts = time.perf_counter_ns() if stamp_ns is None else int(stamp_ns)

        def _build_group(topic_key: str, names: Sequence[str], offset: int) -> JointGroupCommand:
            entries = [
                clamp_mit_entry(
                    JointCommandEntry(
                        name=name,
                        position=float(q_arr[offset + i]),
                        velocity=float(qd_arr[offset + i]),
                        effort=float(eff_arr[offset + i]),
                        stiffness=float(kp_arr[offset + i]),
                        damping=float(kd_arr[offset + i]),
                    ),
                    limits=lim_map.get(name),
                )
                for i, name in enumerate(names)
            ]
            return JointGroupCommand(topic=t_map[topic_key], joints=entries, stamp_ns=ts)

        neck_entries = [
            clamp_mit_entry(
                JointCommandEntry(
                    name=name,
                    position=0.0,
                    velocity=0.0,
                    effort=0.0,
                    stiffness=float(neck_kp),
                    damping=float(neck_kd),
                ),
                limits=lim_map.get(name),
            )
            for name in NECK_JOINTS
        ]
        return cls(
            waist=_build_group("waist_cmd", WAIST_JOINTS, 0),
            neck=JointGroupCommand(topic=t_map["neck_cmd"], joints=neck_entries, stamp_ns=ts),
            arm=_build_group("arm_cmd", ARM_JOINTS, 3),
            leg=_build_group("leg_cmd", LEG_JOINTS, 17),
        )


class A3HalTransport(ABC):
    """Abstract transport for AgiBot A3 T3.0 `/body_drive/*` topics."""

    @abstractmethod
    def read_state(self, timeout_s: float = 0.05) -> A3BodyState | None:
        ...

    @abstractmethod
    def send_command(self, cmd: A3BodyCommand) -> None:
        ...

    def close(self) -> None:
        return None


class MockA3HalTransport(A3HalTransport):
    """Offline loopback A3 HAL transport for hardware-free verification (``--mock``)."""

    def __init__(
        self,
        default_qpos_29: np.ndarray,
        *,
        dt: float = 0.02,
        topics: Mapping[str, str] | None = None,
    ) -> None:
        self.topics = dict(topics or TOPICS)
        self.dt = float(dt)
        self._q29 = np.asarray(default_qpos_29, dtype=np.float32).reshape(29).copy()
        self._qd29 = np.zeros(29, dtype=np.float32)
        self._q_neck = np.zeros(2, dtype=np.float32)
        self._qd_neck = np.zeros(2, dtype=np.float32)
        self._seq = 0
        self.sent_commands: list[A3BodyCommand] = []

    def send_command(self, cmd: A3BodyCommand) -> None:
        assert len(cmd.waist.joints) == 3, f"waist expects 3 joints, got {len(cmd.waist.joints)}"
        assert len(cmd.neck.joints) == 2, f"neck expects 2 joints, got {len(cmd.neck.joints)}"
        assert len(cmd.arm.joints) == 14, f"arm expects 14 joints, got {len(cmd.arm.joints)}"
        assert len(cmd.leg.joints) == 12, f"leg expects 12 joints, got {len(cmd.leg.joints)}"
        self.sent_commands.append(cmd)

        # Simple stable first-order response to commanded positions when Kp > 0
        all_29 = cmd.waist.joints + cmd.arm.joints + cmd.leg.joints
        q_des = np.array([e.position for e in all_29], dtype=np.float32)
        kp = np.array([e.stiffness for e in all_29], dtype=np.float32)
        active = kp > 0.0
        self._qd29[active] = np.clip((q_des[active] - self._q29[active]) * 8.0, -5.0, 5.0)
        self._qd29[~active] *= 0.8
        self._q29 += self._qd29 * self.dt

        q_neck_des = np.array([e.position for e in cmd.neck.joints], dtype=np.float32)
        self._qd_neck = (q_neck_des - self._q_neck) * 8.0
        self._q_neck += self._qd_neck * self.dt

    def read_state(self, timeout_s: float = 0.05) -> A3BodyState:
        self._seq += 1
        ts = time.perf_counter_ns()
        return A3BodyState(
            waist=JointGroupState(
                topic=self.topics["waist_state"],
                names=WAIST_JOINTS,
                position=self._q29[0:3].copy(),
                velocity=self._qd29[0:3].copy(),
                effort=np.zeros(3, dtype=np.float32),
                sequence=0,
                stamp_ns=ts,
            ),
            neck=JointGroupState(
                topic=self.topics["neck_state"],
                names=NECK_JOINTS,
                position=self._q_neck.copy(),
                velocity=self._qd_neck.copy(),
                effort=np.zeros(2, dtype=np.float32),
                sequence=0,
                stamp_ns=ts,
            ),
            arm=JointGroupState(
                topic=self.topics["arm_state"],
                names=ARM_JOINTS,
                position=self._q29[3:17].copy(),
                velocity=self._qd29[3:17].copy(),
                effort=np.zeros(14, dtype=np.float32),
                sequence=self._seq,
                stamp_ns=ts,
            ),
            leg=JointGroupState(
                topic=self.topics["leg_state"],
                names=LEG_JOINTS,
                position=self._q29[17:29].copy(),
                velocity=self._qd29[17:29].copy(),
                effort=np.zeros(12, dtype=np.float32),
                sequence=self._seq,
                stamp_ns=ts,
            ),
            pelvis_imu=ImuData(
                quat_wxyz=quat_normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)),
                angular_velocity=np.zeros(3, dtype=np.float32),
                linear_acceleration=np.array([0.0, 0.0, 9.81], dtype=np.float32),
                stamp_ns=ts,
            ),
        )


class AimRTA3HalTransport(A3HalTransport):
    """Live AgiBot A3 HAL transport for `/body_drive/*` topics.

    Important transport note (see ``aimrt_mujoco_sim_a3/docs/TOPICS.md``):
    - On stock A3 / A3 Ultra hardware and ``aimrt_mujoco_sim_a3``, ``/body_drive/*``
      channels run over **AimRT iceoryx** (not stock ROS 2).
    - This transport supports two explicit modes:
      1. ``mode="aimrt_iceoryx"`` (default): requires an AimRT Python runtime
         (``aimrt_py``) configured with the iceoryx channel backend and ``joint_msgs``
         ROS2/CDR type support (matching ``sonic_for_a3``'s AimRT backend).
      2. ``mode="ros2_bridge"``: connects via ``rclpy`` to an explicit AimRT↔ROS 2
         bridge exposing all 4 ``/body_drive/*_joint_{state,command}`` topics and
         ``/body_drive/pelvis_imu/data`` with ``joint_msgs/msg/{JointState,JointCommand,Command}``.

    For offline verification without A3 middleware, use ``MockA3HalTransport`` (``--mock``).
    """

    _REQUIRED_KEYS: tuple[str, ...] = ("waist", "neck", "arm", "leg", "pelvis_imu")
    _EXPECTED_COUNTS: dict[str, int] = {"waist": 3, "neck": 2, "arm": 14, "leg": 12}

    def __init__(
        self,
        topics: Mapping[str, str] | None = None,
        *,
        mode: str = "aimrt_iceoryx",
        node_name: str = "s0_a3_bridge",
        max_state_age_s: float = 0.15,
    ) -> None:
        self.topics = dict(topics or TOPICS)
        self.mode = str(mode)
        self.max_state_age_s = float(max_state_age_s)
        self._cmd_seq: int = 0
        self._latest: dict[str, Any] = {}
        self._rx_mono: dict[str, float] = {}
        self._rx_ns: dict[str, int] = {}

        if self.mode == "aimrt_iceoryx":
            try:
                import aimrt_py  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "AimRTA3HalTransport(mode='aimrt_iceoryx') requires the AgiBot A3 AimRT Python "
                    "runtime (`aimrt_py`) with iceoryx plugin because `/body_drive/*` topics are "
                    "iceoryx-only on A3 HAL (stock ROS 2 mirrors omit legs/neck). Either run inside "
                    "the A3 AimRT environment, configure an AimRT↔ROS 2 bridge for all 4 body groups "
                    "and pass `--transport ros2_bridge`, or pass `--mock` for offline loopback testing."
                ) from exc
            raise RuntimeError(
                f"Detected aimrt_py ({getattr(aimrt_py, '__file__', 'installed')}), but direct "
                "AimRT module bootstrapping requires launching inside the A3 AimRT YAML runtime "
                "(or using `--transport ros2_bridge` with an AimRT iceoryx↔ROS 2 channel bridge)."
            )

        if self.mode != "ros2_bridge":
            raise ValueError(f"Unsupported A3 transport mode {self.mode!r}; expected 'aimrt_iceoryx' or 'ros2_bridge'")

        try:
            import rclpy
            from joint_msgs.msg import Command, JointCommand, JointState  # type: ignore[import-not-found]
            from sensor_msgs.msg import Imu  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "AimRTA3HalTransport(mode='ros2_bridge') requires AgiBot A3 ROS 2 message packages "
                "('rclpy', 'joint_msgs.msg.{Command,JointCommand,JointState}', 'sensor_msgs.msg.Imu') "
                "plus an AimRT↔ROS 2 bridge exposing all 4 `/body_drive/*` groups. "
                "Source the A3 SDK workspace or pass `--mock`."
            ) from exc

        self._rclpy = rclpy
        self._JointCommand = JointCommand
        self._Command = Command
        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node(node_name)

        self._node.create_subscription(JointState, self.topics["waist_state"], self._mk_cb("waist"), 1)
        self._node.create_subscription(JointState, self.topics["neck_state"], self._mk_cb("neck"), 1)
        self._node.create_subscription(JointState, self.topics["arm_state"], self._mk_cb("arm"), 1)
        self._node.create_subscription(JointState, self.topics["leg_state"], self._mk_cb("leg"), 1)
        self._node.create_subscription(Imu, self.topics["pelvis_imu"], self._mk_cb("pelvis_imu"), 1)

        self._pubs = {
            "waist": self._node.create_publisher(JointCommand, self.topics["waist_cmd"], 1),
            "neck": self._node.create_publisher(JointCommand, self.topics["neck_cmd"], 1),
            "arm": self._node.create_publisher(JointCommand, self.topics["arm_cmd"], 1),
            "leg": self._node.create_publisher(JointCommand, self.topics["leg_cmd"], 1),
        }

    def _mk_cb(self, key: str):
        def _cb(msg: Any) -> None:
            self._latest[key] = msg
            self._rx_mono[key] = time.monotonic()
            self._rx_ns[key] = time.perf_counter_ns()

        return _cb

    @staticmethod
    def _unpack_group(msg: Any, topic: str, expected_names: tuple[str, ...], stamp_ns: int) -> JointGroupState | None:
        joints = list(getattr(msg, "joints", ()))
        if len(joints) != len(expected_names):
            return None
        pos = np.array([float(j.position) for j in joints], dtype=np.float32)
        vel = np.array([float(j.velocity) for j in joints], dtype=np.float32)
        eff = np.array([float(j.effort) for j in joints], dtype=np.float32)
        if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(vel)) and np.all(np.isfinite(eff))):
            return None
        seq = int(getattr(joints[0], "sequence", 0)) if joints else 0
        return JointGroupState(
            topic=topic,
            names=expected_names,
            position=pos,
            velocity=vel,
            effort=eff,
            sequence=seq,
            stamp_ns=stamp_ns,
        )

    def read_state(self, timeout_s: float = 0.05) -> A3BodyState | None:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        # Drain available callbacks up to deadline (at least one spin_once)
        self._rclpy.spin_once(self._node, timeout_sec=max(0.0, float(timeout_s)))
        while time.monotonic() < deadline and not all(k in self._latest for k in self._REQUIRED_KEYS):
            self._rclpy.spin_once(self._node, timeout_sec=min(0.005, max(0.0, deadline - time.monotonic())))

        now = time.monotonic()
        for k in self._REQUIRED_KEYS:
            if k not in self._latest or k not in self._rx_mono:
                return None
            if (now - self._rx_mono[k]) > self.max_state_age_s:
                return None

        imu_msg = self._latest["pelvis_imu"]
        o = imu_msg.orientation
        w = imu_msg.angular_velocity
        a = imu_msg.linear_acceleration
        raw_q = np.array([float(o.w), float(o.x), float(o.y), float(o.z)], dtype=np.float32)
        ang_v = np.array([float(w.x), float(w.y), float(w.z)], dtype=np.float32)
        lin_a = np.array([float(a.x), float(a.y), float(a.z)], dtype=np.float32)
        if not (
            np.all(np.isfinite(raw_q))
            and np.linalg.norm(raw_q) > 1e-4
            and np.all(np.isfinite(ang_v))
            and np.all(np.isfinite(lin_a))
        ):
            return None

        waist = self._unpack_group(self._latest["waist"], self.topics["waist_state"], WAIST_JOINTS, self._rx_ns["waist"])
        neck = self._unpack_group(self._latest["neck"], self.topics["neck_state"], NECK_JOINTS, self._rx_ns["neck"])
        arm = self._unpack_group(self._latest["arm"], self.topics["arm_state"], ARM_JOINTS, self._rx_ns["arm"])
        leg = self._unpack_group(self._latest["leg"], self.topics["leg_state"], LEG_JOINTS, self._rx_ns["leg"])
        if waist is None or neck is None or arm is None or leg is None:
            return None

        pelvis_imu = ImuData(
            quat_wxyz=quat_normalize(raw_q),
            angular_velocity=ang_v,
            linear_acceleration=lin_a,
            stamp_ns=self._rx_ns["pelvis_imu"],
        )
        return A3BodyState(waist=waist, neck=neck, arm=arm, leg=leg, pelvis_imu=pelvis_imu)

    def _publish_group(self, key: str, grp: JointGroupCommand) -> None:
        self._cmd_seq += 1
        msg = self._JointCommand()
        items = []
        for e in grp.joints:
            it = self._Command()
            it.name = e.name
            if hasattr(it, "sequence"):
                it.sequence = int(self._cmd_seq)
            it.position = float(e.position)
            it.velocity = float(e.velocity)
            it.effort = float(e.effort)
            it.stiffness = float(e.stiffness)
            it.damping = float(e.damping)
            items.append(it)
        msg.joints = items
        self._pubs[key].publish(msg)

    def send_command(self, cmd: A3BodyCommand) -> None:
        self._publish_group("waist", cmd.waist)
        self._publish_group("neck", cmd.neck)
        self._publish_group("arm", cmd.arm)
        self._publish_group("leg", cmd.leg)

    def close(self) -> None:
        self._node.destroy_node()
