"""DeploySparse5 runtime policy with rolling history buffers and safety lifecycle."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import yaml

from .joint_mapper import JointMapper
from .math_utils import projected_gravity_b, quat_normalize
from .onnx_module import ONNXModule


class LifecycleState(str, Enum):
    ZERO_TORQUE = "zero_torque"
    DEFAULT_POSE = "default_pose"
    ACTIVE = "active"
    FADE_OUT = "fade_out"


def _resolve_joint_vector(raw: Any, joint_names: Sequence[str], name: str) -> np.ndarray:
    if isinstance(raw, dict):
        return np.array([float(raw[j]) for j in joint_names], dtype=np.float32)
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    if arr.size != len(joint_names):
        raise ValueError(f"{name} length {arr.size} != num_joints {len(joint_names)}")
    return arr


@dataclass(frozen=True)
class Sparse5PolicyConfig:
    robot: str
    interface: str
    model_path: Path
    control_freq_hz: float
    history_steps: int
    future_steps: int
    joint_names: tuple[str, ...]
    hardware_joint_names: tuple[str, ...]
    sparse5_bodies: tuple[str, ...]
    default_joint_pos: np.ndarray
    action_scale: np.ndarray
    joint_kp: np.ndarray
    joint_kd: np.ndarray
    effort_limit: np.ndarray
    joint_pos_lower: np.ndarray | None = None
    joint_pos_upper: np.ndarray | None = None
    action_clip: float = 10.0
    grip: bool = False
    global_err: str = "none"
    transition_duration_s: float = 2.0
    fade_out_duration_s: float = 2.0
    damping_kd: float = 8.0
    stance_xy_filter: bool | Literal["innovation", "innovation_zero_vxy"] = False

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    @property
    def control_dt(self) -> float:
        return 1.0 / self.control_freq_hz

    @property
    def proprio_step_dim(self) -> int:
        return 3 * self.num_joints + 6

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> Sparse5PolicyConfig:
        p = Path(yaml_path).resolve()
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        joint_names = tuple(raw["joint_names"])
        hw_joint_names = tuple(raw.get("hardware_joint_names", joint_names))
        sparse5_bodies = tuple(raw["sparse5_bodies"])
        model_rel = Path(str(raw["model_path"]))
        model_path = model_rel if model_rel.is_absolute() else (p.parent / model_rel).resolve()

        inputs_cfg = raw.get("inputs", {})
        has_hold = "hold" in inputs_cfg if isinstance(inputs_cfg, dict) else ("hold" in inputs_cfg)
        has_gloc = "global_loc" in inputs_cfg if isinstance(inputs_cfg, dict) else ("global_loc" in inputs_cfg)
        global_err = str(raw.get("global_err", "anchor" if has_gloc else "none"))
        return cls(
            robot=str(raw["robot"]),
            interface=str(raw.get("interface", "sparse5")),
            model_path=model_path,
            control_freq_hz=float(raw.get("control_freq_hz", 50.0)),
            history_steps=int(raw["history_steps"]),
            future_steps=int(raw["future_steps"]),
            joint_names=joint_names,
            hardware_joint_names=hw_joint_names,
            sparse5_bodies=sparse5_bodies,
            default_joint_pos=_resolve_joint_vector(raw["default_joint_pos"], joint_names, "default_joint_pos"),
            action_scale=_resolve_joint_vector(raw["action_scale"], joint_names, "action_scale"),
            joint_kp=_resolve_joint_vector(raw["joint_kp"], joint_names, "joint_kp"),
            joint_kd=_resolve_joint_vector(raw["joint_kd"], joint_names, "joint_kd"),
            effort_limit=_resolve_joint_vector(raw["effort_limit"], joint_names, "effort_limit"),
            joint_pos_lower=(
                _resolve_joint_vector(raw["joint_pos_lower"], joint_names, "joint_pos_lower")
                if "joint_pos_lower" in raw and raw["joint_pos_lower"] is not None
                else None
            ),
            joint_pos_upper=(
                _resolve_joint_vector(raw["joint_pos_upper"], joint_names, "joint_pos_upper")
                if "joint_pos_upper" in raw and raw["joint_pos_upper"] is not None
                else None
            ),
            action_clip=float(raw.get("action_clip", 10.0)),
            grip=bool(raw.get("grip", has_hold)),
            global_err=global_err,
            stance_xy_filter=raw.get("stance_xy_filter", False),
            transition_duration_s=float(raw.get("transition_duration_s", 2.0)),
            fade_out_duration_s=float(raw.get("fade_out_duration_s", 2.0)),
            damping_kd=float(raw.get("damping_kd", 8.0)),
        )


@dataclass
class PolicyCommand:
    """Target command in target (hardware/sim) joint order."""

    q_des: np.ndarray
    qd_des: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    enable: int
    state: LifecycleState
    raw_action: np.ndarray
    load_est: np.ndarray | None = None


class _StanceXYFilter:
    """C4 experiment. Bound slow XY innovations during a quiet, fixed pose.

    Only current/previous policy observations are used. The 9-D packet is
    already expressed in the reference frame. A held target can still have a
    nonzero tracking error, so lock to the measured position, never the goal.
    This cannot distinguish a slow common-mode foot slide from odometry drift.
    """

    def __init__(self, mode: bool | str) -> None:
        self.innovation = mode in ("innovation", "innovation_zero_vxy")
        self.zero_vxy = mode == "innovation_zero_vxy"
        self.reset()

    def reset(self) -> None:
        self.last_ref: np.ndarray | None = None
        self.history = np.empty((10, 2), dtype=np.float64)
        self.quiet_ticks = 0
        self.anchor: np.ndarray | None = None
        self.delta = np.zeros(2)
        self.last_packet: np.ndarray | None = None

    def step(self, packet: np.ndarray, ref: np.ndarray, gyro: np.ndarray, qd: np.ndarray) -> np.ndarray:
        if packet[7] != 1.0:
            self.reset()
            return packet
        xy = packet[:2]
        # At 50 Hz a displacement of 6 mm in 200 ms is faster than the
        # slow-drift profile. Also release immediately on sensed movement,
        # including pushes before the delayed localization packet arrives.
        if self.innovation:
            # The B2 palm servo continuously revises wrist targets even in
            # idle. Test the commanded base, torso and both feet for stance.
            ref = ref[[0, 1, 4, 5]]
        fixed = self.last_ref is not None and np.array_equal(ref, self.last_ref)
        self.last_ref = ref.copy()
        moving = (np.linalg.norm(packet[3:6]) > .04 or np.linalg.norm(gyro) > .20
                  or np.mean(qd * qd) > .4 ** 2)
        if self.innovation:
            previous = self.last_packet
            self.last_packet = packet.copy()
            if not fixed or previous is None or np.linalg.norm(xy - previous[:2]) > .006:
                self.delta.fill(0.)
                self.quiet_ticks = 0
                self.history[:] = xy
                return packet
            # Keep a previously observed bias during a disturbance. Do not
            # learn the transient or lock the body to its recovery position.
            if moving or np.linalg.norm(xy - self.history[0]) > .006:
                self.quiet_ticks = 0
                self.history[:] = xy
            else:
                self.history[:-1] = self.history[1:]
                self.history[-1] = xy
                self.quiet_ticks += 1
                if self.quiet_ticks >= len(self.history):
                    # GlobalLocEstimator normally reports EMA(v_leg, .5).
                    # Undo the EMA for just this interval. Only integrate
                    # slow position increments unexplained by odometry.
                    leg_step = .02 * (2. * packet[3:5] - previous[3:5])
                    residual = xy - previous[:2] - leg_step
                    self.delta += residual * (.0005 / max(.0005, float(np.linalg.norm(residual))))
                    self.delta *= .012 / max(.012, float(np.linalg.norm(self.delta)))
            out = packet.copy()
            out[:2] -= self.delta
            if self.zero_vxy and self.quiet_ticks >= len(self.history):
                # C4d tests a zero-velocity stance prior at the actor only.
                # Keep raw odometry for bias estimation and motion detection.
                out[3:5] = 0.
            return out
        if not fixed or moving or np.linalg.norm(xy - self.history[0]) > .006:
            self.history[:] = xy
            self.quiet_ticks = 0
            self.anchor = None
            return packet
        self.history[:-1] = self.history[1:]
        self.history[-1] = xy
        self.quiet_ticks += 1
        if self.quiet_ticks < len(self.history):
            return packet
        if self.anchor is None:
            self.anchor = xy.copy()
            self.delta.fill(0.)
            return packet
        # Short-memory displacement from velocity. No indefinite integration
        # of bias. Never suppress more than 12 mm, even when stillness is
        # misclassified. Height, velocity, yaw, validity and age stay intact.
        self.delta = .85 * self.delta + .02 * packet[3:5]
        shift = self.anchor + self.delta - xy
        out = packet.copy()
        out[:2] += shift * (.012 / max(.012, float(np.linalg.norm(shift))))
        return out


class Sparse5RuntimePolicy:
    """Stateful DeploySparse5 ONNX runtime policy with rolling history & lifecycle state machine.

    ONNX input contract (matching PartyMimic DeploySparse5):
      - proprio:        [H * (3J + 6)] -> per step: [q - q0, qd, root_angvel_b, projected_gravity_b, prev_action]
      - root_quat_hist: [H * 8]        -> per step: [robot_root_quat_wxyz, ref_root_quat_wxyz]
      - ref_kp:         [(W+1)*6*7]    -> frames f..f+W, 6 keypoints (xyz + wxyz) in world frame
      - hold (opt.):    [H]            -> squeeze-hold flag per history step
    ONNX output:
      - action:         [J]
      - load_est (opt): [3]
    """

    def __init__(
        self,
        config: Sparse5PolicyConfig,
        *,
        expected_robot: str | None = None,
        target_joint_names: Sequence[str] | None = None,
        strict_joint_mapping: bool = True,
        joint_pos_lower: np.ndarray | None = None,
        joint_pos_upper: np.ndarray | None = None,
        cpu_affinity: Sequence[int] | None = None,
        intra_op_num_threads: int | None = None,
        onnx_module: ONNXModule | None = None,
    ) -> None:
        if expected_robot is not None and config.robot != expected_robot:
            raise ValueError(
                f"Policy robot mismatch: checkpoint is for {config.robot!r}, expected {expected_robot!r}"
            )
        if config.interface != "sparse5":
            raise ValueError(f"Sparse5RuntimePolicy requires interface='sparse5', got {config.interface!r}")

        self.cfg = config
        self.J = config.num_joints
        self.H = config.history_steps
        self.W = config.future_steps
        self.P = config.proprio_step_dim

        self.module = onnx_module or ONNXModule(
            config.model_path,
            cpu_affinity=cpu_affinity,
            intra_op_num_threads=intra_op_num_threads,
        )
        self._validate_onnx_signature()
        self.expects_hold = "hold" in self.module.input_names
        self.expects_global_loc = "global_loc" in self.module.input_names
        if not isinstance(config.stance_xy_filter, bool) and config.stance_xy_filter not in (
            "innovation", "innovation_zero_vxy",
        ):
            raise ValueError("stance_xy_filter must be a boolean, 'innovation' or 'innovation_zero_vxy'")
        if config.stance_xy_filter and (
            not self.expects_global_loc or config.robot != "unitree_g1_plus" or config.control_freq_hz != 50.
        ):
            raise ValueError("stance_xy_filter requires 50 Hz G1 Plus global_loc input")
        self._stance_filter = _StanceXYFilter(config.stance_xy_filter) if config.stance_xy_filter else None

        target_names = tuple(target_joint_names) if target_joint_names is not None else config.joint_names
        self.mapper = JointMapper(config.joint_names, target_names, strict=strict_joint_mapping)
        self.target_default_qpos = self.mapper.map_action_from_to(config.default_joint_pos)
        self.target_kp = self.mapper.map_action_from_to(config.joint_kp)
        self.target_kd = self.mapper.map_action_from_to(config.joint_kd)
        self.target_effort_limit = self.mapper.map_action_from_to(config.effort_limit)

        lo = joint_pos_lower if joint_pos_lower is not None else config.joint_pos_lower
        hi = joint_pos_upper if joint_pos_upper is not None else config.joint_pos_upper
        self.joint_pos_lower = None if lo is None else np.asarray(lo, dtype=np.float32).reshape(self.J)
        self.joint_pos_upper = None if hi is None else np.asarray(hi, dtype=np.float32).reshape(self.J)

        # Rolling observation buffers (oldest at index 0, newest at index H-1)
        self.proprio_hist = np.zeros((self.H, self.P), dtype=np.float32)
        self.root_quat_hist = np.zeros((self.H, 8), dtype=np.float32)
        self.hold_hist = np.zeros((self.H,), dtype=np.float32)
        self.prev_action = np.zeros((self.J,), dtype=np.float32)
        self.last_load_est: np.ndarray | None = None
        self._initialized = False

        # Lifecycle state machine: zero_torque -> default_pose -> active -> fade_out
        self.state: LifecycleState = LifecycleState.ZERO_TORQUE
        self._transition_start_q: np.ndarray | None = None
        self._transition_step: int = 0
        self._fade_start_q: np.ndarray | None = None
        self._fade_step: int = 0
        self._fade_deadline_s: float | None = None
        self._last_q_target: np.ndarray = config.default_joint_pos.copy()

    def _validate_onnx_signature(self) -> None:
        required_inputs = {
            "proprio": self.H * self.P,
            "root_quat_hist": self.H * 8,
            "ref_kp": (self.W + 1) * 6 * 7,
        }
        in_names = set(self.module.input_names)
        for name, expected_dim in required_inputs.items():
            if name not in in_names:
                raise ValueError(f"ONNX model missing required input {name!r}; got {self.module.input_names}")
            if hasattr(self.module, "input_shapes"):
                shape = self.module.input_shapes.get(name)
                if shape and len(shape) == 1 and isinstance(shape[0], int) and shape[0] != expected_dim:
                    raise ValueError(f"ONNX input {name!r} dim {shape[0]} != expected {expected_dim}")
        has_gloc = "global_loc" in in_names
        if (self.cfg.global_err == "anchor") != has_gloc:
            raise ValueError(
                f"YAML/ONNX global_err mismatch: yaml global_err={self.cfg.global_err!r} vs ONNX inputs={self.module.input_names}"
            )
        if has_gloc and hasattr(self.module, "input_shapes"):
            gshape = self.module.input_shapes.get("global_loc")
            if gshape is not None and (len(gshape) != 1 or (isinstance(gshape[0], int) and gshape[0] != 9)):
                raise ValueError(f"ONNX input 'global_loc' shape {gshape} != expected [9]")
        if "action" not in self.module.output_names:
            raise ValueError(f"ONNX model missing required output 'action'; got {self.module.output_names}")
        if hasattr(self.module, "output_shapes"):
            out_shape = self.module.output_shapes.get("action")
            if out_shape and len(out_shape) == 1 and isinstance(out_shape[0], int) and out_shape[0] != self.J:
                raise ValueError(f"ONNX output 'action' dim {out_shape[0]} != expected {self.J}")

    @classmethod
    def from_yaml(
        cls,
        yaml_path: str | Path,
        *,
        target_joint_names: Sequence[str] | None = None,
        cpu_affinity: Sequence[int] | None = None,
        intra_op_num_threads: int | None = None,
    ) -> Sparse5RuntimePolicy:
        return cls(
            Sparse5PolicyConfig.from_yaml(yaml_path),
            target_joint_names=target_joint_names,
            cpu_affinity=cpu_affinity,
            intra_op_num_threads=intra_op_num_threads,
        )

    # ---- Lifecycle transitions ---------------------------------------------
    def reset_localization(self) -> None:
        """Drop corrections in the old command frame without touching motor history."""
        if self._stance_filter is not None:
            self._stance_filter.reset()

    def reset(self) -> None:
        self.proprio_hist.fill(0.0)
        self.reset_localization()
        self.root_quat_hist.fill(0.0)
        self.root_quat_hist[:, 0] = 1.0
        self.root_quat_hist[:, 4] = 1.0
        self.hold_hist.fill(0.0)
        self.prev_action.fill(0.0)
        self.last_load_est = None
        self._initialized = False
        self._last_q_target = self.cfg.default_joint_pos.copy()

    def enter_zero_torque(self) -> None:
        self.state = LifecycleState.ZERO_TORQUE
        self._transition_start_q = None
        self._fade_start_q = None
        self._fade_deadline_s = None

    def enter_default_pose(self, current_q_target_order: np.ndarray | None = None) -> None:
        self.state = LifecycleState.DEFAULT_POSE
        self._transition_step = 0
        self._fade_deadline_s = None
        if current_q_target_order is not None:
            self._transition_start_q = self.mapper.map_state_to_from(current_q_target_order)
        else:
            self._transition_start_q = None

    def activate(self) -> None:
        self.reset()
        self.state = LifecycleState.ACTIVE
        self._fade_deadline_s = None

    def fade_out(self, current_q_policy: np.ndarray | None = None) -> float:
        self.state = LifecycleState.FADE_OUT
        self._fade_step = 0
        self._fade_start_q = (
            self._last_q_target.copy()
            if current_q_policy is None
            else np.asarray(current_q_policy, dtype=np.float32).copy()
        )
        self._fade_deadline_s = time.monotonic() + self.cfg.fade_out_duration_s
        return self._fade_deadline_s

    def is_default_pose_ready(self) -> bool:
        total_steps = max(1, int(round(self.cfg.transition_duration_s * self.cfg.control_freq_hz)))
        return self.state == LifecycleState.DEFAULT_POSE and self._transition_step >= total_steps

    def fading_done(self) -> bool:
        total_steps = max(1, int(round(self.cfg.fade_out_duration_s * self.cfg.control_freq_hz)))
        if self.state != LifecycleState.FADE_OUT:
            return False
        if self._fade_step >= total_steps:
            return True
        return self._fade_deadline_s is not None and time.monotonic() >= self._fade_deadline_s

    def damping_command(self, kd: float | None = None) -> PolicyCommand:
        n = len(self.mapper.to_names)
        kd_val = float(self.cfg.damping_kd if kd is None else kd)
        return PolicyCommand(
            q_des=np.zeros(n, dtype=np.float32),
            qd_des=np.zeros(n, dtype=np.float32),
            kp=np.zeros(n, dtype=np.float32),
            kd=np.full(n, kd_val, dtype=np.float32),
            enable=0,
            state=LifecycleState.ZERO_TORQUE,
            raw_action=np.zeros(self.J, dtype=np.float32),
            load_est=None,
        )

    # ---- Core inference ----------------------------------------------------
    def step(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        root_quat_wxyz: np.ndarray,
        root_angvel_b: np.ndarray,
        ref_kp: np.ndarray,
        *,
        hold: float = 0.0,
        global_loc: np.ndarray | None = None,
        input_in_target_order: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run one 50 Hz DeploySparse5 policy step.

        Args:
            q, qd: Joint positions & velocities (policy order by default, or target order if ``input_in_target_order``).
            root_quat_wxyz: Robot root orientation quaternion ``[w, x, y, z]``.
            root_angvel_b: Robot root angular velocity in body frame ``[wx, wy, wz]`` (rad/s).
            ref_kp: Reference keypoint window of shape ``(W+1, 6, 7)`` (or flat ``((W+1)*42,)``).
            hold: Optional squeeze-hold flag in ``[0, 1]`` for grip-enabled checkpoints.

        Returns:
            ``(q_target, raw_action)`` where ``q_target`` is in target order if ``input_in_target_order`` else policy order.
        """
        if input_in_target_order:
            q_pol = self.mapper.map_state_to_from(q)
            qd_pol = self.mapper.map_state_to_from(qd)
        else:
            q_pol = np.asarray(q, dtype=np.float32).reshape(self.J)
            qd_pol = np.asarray(qd, dtype=np.float32).reshape(self.J)

        raw_quat = np.asarray(root_quat_wxyz, dtype=np.float32).reshape(4)
        angvel_b = np.asarray(root_angvel_b, dtype=np.float32).reshape(3)
        ref_arr = np.asarray(ref_kp, dtype=np.float32).reshape(self.W + 1, 6, 7)
        if not (
            np.all(np.isfinite(q_pol))
            and np.all(np.isfinite(qd_pol))
            and np.all(np.isfinite(raw_quat))
            and np.linalg.norm(raw_quat) > 1e-4
            and np.all(np.isfinite(angvel_b))
            and np.all(np.isfinite(ref_arr))
        ):
            raise RuntimeError("Non-finite or degenerate state/reference input passed to Sparse5RuntimePolicy.step()")

        quat_rob = quat_normalize(raw_quat)
        g_b = projected_gravity_b(quat_rob)
        ref_root_quat = quat_normalize(ref_arr[0, 0, 3:7])

        step_proprio = np.concatenate(
            (q_pol - self.cfg.default_joint_pos, qd_pol, angvel_b, g_b, self.prev_action),
            axis=0,
        ).astype(np.float32)
        step_rq = np.concatenate((quat_rob, ref_root_quat), axis=0).astype(np.float32)

        if not self._initialized:
            self.proprio_hist[:] = step_proprio[None, :]
            self.root_quat_hist[:] = step_rq[None, :]
            self.hold_hist[:] = float(hold)
            self._initialized = True
        else:
            self.proprio_hist[:-1] = self.proprio_hist[1:]
            self.proprio_hist[-1] = step_proprio
            self.root_quat_hist[:-1] = self.root_quat_hist[1:]
            self.root_quat_hist[-1] = step_rq
            self.hold_hist[:-1] = self.hold_hist[1:]
            self.hold_hist[-1] = float(hold)

        feed: dict[str, np.ndarray] = {
            "proprio": self.proprio_hist.reshape(-1),
            "root_quat_hist": self.root_quat_hist.reshape(-1),
            "ref_kp": ref_arr.reshape(-1),
        }
        if self.expects_hold:
            feed["hold"] = self.hold_hist.reshape(-1)
        if self.expects_global_loc:
            if global_loc is None:
                # Fail-safe Re-locate fallback (loc_valid=0, age=1) when caller provides no localization
                gl_arr = np.zeros(9, dtype=np.float32)
                gl_arr[0:3] = ref_arr[0, 0, :3]
                gl_arr[7] = 0.0
                gl_arr[8] = 1.0
            else:
                gl_arr = np.asarray(global_loc, dtype=np.float32).reshape(9)
                if not np.all(np.isfinite(gl_arr)):
                    raise RuntimeError("Non-finite global_loc passed to Sparse5RuntimePolicy.step()")
            if self._stance_filter is not None:
                gl_arr = self._stance_filter.step(gl_arr, ref_arr[0], angvel_b, qd_pol)
            feed["global_loc"] = gl_arr

        out = self.module(feed)
        raw_action = np.asarray(out["action"], dtype=np.float32).reshape(self.J)
        if not np.all(np.isfinite(raw_action)):
            raise RuntimeError("Non-finite ONNX action output; caller must latch safety damping")
        action = np.clip(raw_action, -self.cfg.action_clip, self.cfg.action_clip)
        self.prev_action[:] = action
        if "load_est" in out:
            load_est = np.asarray(out["load_est"], dtype=np.float32).reshape(-1)
            self.last_load_est = load_est.copy() if np.all(np.isfinite(load_est)) else None

        q_target_pol = self.cfg.default_joint_pos + self.cfg.action_scale * action
        if self.joint_pos_lower is not None and self.joint_pos_upper is not None:
            q_target_pol = np.clip(q_target_pol, self.joint_pos_lower, self.joint_pos_upper).astype(np.float32)
        self._last_q_target = q_target_pol.copy()

        if input_in_target_order:
            q_target_out = self.mapper.map_action_from_to(q_target_pol, default_values=self.target_default_qpos)
            return q_target_out, action
        return q_target_pol, action

    def compute_command(
        self,
        q_target_order: np.ndarray,
        qd_target_order: np.ndarray,
        root_quat_wxyz: np.ndarray,
        root_angvel_b: np.ndarray,
        ref_kp: np.ndarray | None = None,
        *,
        hold: float = 0.0,
        global_loc: np.ndarray | None = None,
    ) -> PolicyCommand:
        """Compute lifecycle-managed low-level joint command in target (hardware/sim) order."""
        n_target = len(self.mapper.to_names)
        zeros_qd = np.zeros(n_target, dtype=np.float32)

        if self.state == LifecycleState.ZERO_TORQUE:
            return PolicyCommand(
                q_des=np.zeros(n_target, dtype=np.float32),
                qd_des=zeros_qd,
                kp=np.zeros(n_target, dtype=np.float32),
                kd=np.zeros(n_target, dtype=np.float32),
                enable=0,
                state=self.state,
                raw_action=np.zeros(self.J, dtype=np.float32),
            )

        if self.state == LifecycleState.DEFAULT_POSE:
            if self._transition_start_q is None:
                self._transition_start_q = self.mapper.map_state_to_from(q_target_order)
            total_steps = max(1, int(round(self.cfg.transition_duration_s * self.cfg.control_freq_hz)))
            alpha = min(1.0, float(self._transition_step) / float(total_steps))
            self._transition_step += 1
            q_pol = self._transition_start_q * (1.0 - alpha) + self.cfg.default_joint_pos * alpha
            self._last_q_target = q_pol.copy()
            q_des = self.mapper.map_action_from_to(q_pol, default_values=self.target_default_qpos)
            return PolicyCommand(
                q_des=q_des,
                qd_des=zeros_qd,
                kp=self.target_kp.copy(),
                kd=self.target_kd.copy(),
                enable=1,
                state=self.state,
                raw_action=np.zeros(self.J, dtype=np.float32),
            )

        if self.state == LifecycleState.ACTIVE:
            if ref_kp is None:
                raise ValueError("ref_kp is required while Sparse5RuntimePolicy is ACTIVE")
            q_des, action = self.step(
                q_target_order,
                qd_target_order,
                root_quat_wxyz,
                root_angvel_b,
                ref_kp,
                hold=hold,
                global_loc=global_loc,
                input_in_target_order=True,
            )
            return PolicyCommand(
                q_des=q_des,
                qd_des=zeros_qd,
                kp=self.target_kp.copy(),
                kd=self.target_kd.copy(),
                enable=1,
                state=self.state,
                raw_action=action,
                load_est=None if self.last_load_est is None else self.last_load_est.copy(),
            )

        # FADE_OUT: smoothly blend back to default_joint_pos
        if self._fade_start_q is None:
            self._fade_start_q = self._last_q_target.copy()
        total_steps = max(1, int(round(self.cfg.fade_out_duration_s * self.cfg.control_freq_hz)))
        alpha = min(1.0, float(self._fade_step) / float(total_steps))
        self._fade_step += 1
        q_pol = self._fade_start_q * (1.0 - alpha) + self.cfg.default_joint_pos * alpha
        q_des = self.mapper.map_action_from_to(q_pol, default_values=self.target_default_qpos)
        return PolicyCommand(
            q_des=q_des,
            qd_des=zeros_qd,
            kp=self.target_kp.copy(),
            kd=self.target_kd.copy(),
            enable=1,
            state=self.state,
            raw_action=np.zeros(self.J, dtype=np.float32),
        )
