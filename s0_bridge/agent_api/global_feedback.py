"""Route A: Frozen-tracker global root & wrist localization feedback with Sim-SuperOdom.

Provides:
  1. `LocalizationPacket` & `SimulatedLocalizationFeed`: strict sensor boundary
     owned by the simulator runtime (never by the controller), emulating onboard
     LiDAR-IMU localization (`superodom_nominal`, `superodom_stress`,
     `superodom_dropout`, `superodom_jump`) alongside a diagnostic-only `oracle_sim`
     upper bound (`deployable_b2_loc=False`).
  2. `GlobalFeedbackController`: packet-only frozen-T9 closed-loop conditioning
     upstream of `AgentCommandGovernor`, combining 50 Hz encoder/IMU leg-odometry
     with delay-compensated SuperOdom updates, 100 ms freshness gating, slew-clamped
     SLAM jump absorption, and two orthogonal control channels:
       - Channel 1 (`enable_root_feedback`): SparseToBody Eq. (2) world-frame pelvis
         XY correction active during both locomotion and stationary/idle hold.
       - Channel 2 (`enable_wrist_feedback`): delayed-reference, deadbanded,
         proprioceptive anti-windup world-frame palm position + orientation correction
         active during reach and stationary/idle hold, frozen during stepping, and
         cleanly retired on inactive/opening hands.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
from typing import Any

import mujoco as mj
import numpy as np

from s0_bridge.agent_api.motion_preview import (
    _StanceOdometry,
    _bleed_norm,
    _quat_to_rotvec,
    _rotvec_to_quat,
)
from s0_bridge.runtime.math_utils import quat_conj, quat_mul, quat_to_mat

DT = 0.02

LOCALIZATION_MODES = (
    "none",
    "oracle_sim",
    "superodom_nominal",
    "superodom_stress",
    "superodom_dropout",
    "superodom_jump",
)

# Unitree G1+ 29-DoF SDK body joint indices for left/right 7-DoF arms
# (0..11 legs, 12..14 waist, 15..21 left arm, 22..28 right arm).
LEFT_ARM_SLICE = slice(15, 22)
RIGHT_ARM_SLICE = slice(22, 29)


def _wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _rot2d(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _is_pure_open_command(command: dict[str, Any]) -> bool:
    """True iff command changes ONLY grip to 'open' on ALL specified hands (no mixed close)."""
    if not isinstance(command, dict):
        return False
    if (
        command.get("base_move") is not None
        or command.get("ankles") is not None
        or command.get("pelvis_z") is not None
        or command.get("torso_rpy_deg") is not None
        or command.get("recover", False)
        or command.get("arm_mode") == "recover"
    ):
        return False
    hands = command.get("hands")
    if not isinstance(hands, dict) or not hands:
        return False
    for h in hands.values():
        if not isinstance(h, dict):
            return False
        if h.get("waypoints") or h.get("home"):
            return False
        if h.get("grip") != "open":
            return False
    return True


def _is_pure_close_command(command: dict[str, Any]) -> bool:
    if not isinstance(command, dict):
        return False
    if (
        command.get("base_move") is not None
        or command.get("ankles") is not None
        or command.get("pelvis_z") is not None
        or command.get("torso_rpy_deg") is not None
        or command.get("recover", False)
        or command.get("arm_mode") == "recover"
    ):
        return False
    hands = command.get("hands")
    if not isinstance(hands, dict) or not hands:
        return False
    for h in hands.values():
        if not isinstance(h, dict):
            return False
        if h.get("waypoints") or h.get("home"):
            return False
        if h.get("grip") not in ("closed", "power", "pinch", "lateral"):
            return False
    return True


@dataclass(frozen=True)
class GlobalFeedbackConfig:
    """Explicit, serializable Route A global root & wrist feedback configuration."""

    localization_mode: str = "superodom_nominal"
    enable_root_feedback: bool = True
    enable_wrist_feedback: bool = True
    # Channel 1: Global root Eq. (2) horizontal feedback
    root_kp_walk: float = 2.6
    root_vmax_walk: float = 0.24
    root_kp_hold: float = 0.65
    root_vmax_hold: float = 0.05
    root_deadband_m: float = 0.0025
    root_lpf_alpha: float = 0.32
    root_lpf_alpha_hold: float = 0.14
    # Channel 2: Global wrist/palm closed-loop feedback
    wrist_gain_move: float = 3.6
    wrist_gain_hold: float = 2.2
    wrist_rot_gain_move: float = 2.8
    wrist_rot_gain_hold: float = 1.6
    wrist_delay_ticks: int = 3
    wrist_pos_limit_m: float = 0.042
    wrist_rot_limit_rad: float = 0.10
    wrist_deadband_m: float = 0.0012
    wrist_rot_deadband_rad: float = 0.018
    wrist_max_step_move_m: float = 0.0020
    wrist_max_step_hold_m: float = 0.0009
    wrist_max_step_rot_rad: float = 0.0050
    wrist_leak: float = 0.002
    # World-frame pelvis-lag feedforward anchoring for O-frame wrists during stepping only
    wrist_base_anchor_gain: float = 0.90
    wrist_base_anchor_limit_m: float = 0.060
    wrist_base_anchor_slew_m: float = 0.008
    # Proprioceptive contact anti-windup (zero simulator contact labels)
    anti_windup_enabled: bool = True
    anti_windup_qerr_rad: float = 0.32
    anti_windup_bleed_m: float = 0.0020
    anti_windup_rot_bleed_rad: float = 0.005
    # SuperOdom complementary fusion & safety bounds
    loc_freshness_ms: float = 100.0
    loc_alpha: float = 0.35
    loc_yaw_alpha: float = 0.25
    loc_max_jump_step_m: float = 0.004
    loc_max_yaw_step_rad: float = 0.015
    # Deterministic sensor noise seed offset (combined with episode seed)
    loc_seed_offset: int = 0
    # Optional explicit overrides for localization sensitivity sweeps
    loc_delay_ticks_override: int | None = None
    loc_xy_scale_override_m: float | None = None
    loc_yaw_bias_deg_override: float | None = None

    def __post_init__(self) -> None:
        if self.localization_mode not in LOCALIZATION_MODES:
            raise ValueError(
                f"Unknown localization_mode {self.localization_mode!r}; expected {LOCALIZATION_MODES}"
            )
        if (
            not isinstance(self.wrist_delay_ticks, int)
            or isinstance(self.wrist_delay_ticks, bool)
            or not (0 <= self.wrist_delay_ticks <= 15)
        ):
            raise ValueError("wrist_delay_ticks must be an integer in [0, 15]")
        if not (0.0 <= self.wrist_pos_limit_m <= 0.06):
            raise ValueError("wrist_pos_limit_m must be in [0.0, 0.06]")
        if not (0.0 <= self.wrist_rot_limit_rad <= 0.35):
            raise ValueError("wrist_rot_limit_rad must be in [0.0, 0.35]")
        if not (math.isfinite(self.loc_freshness_ms) and self.loc_freshness_ms > 0.0):
            raise ValueError("loc_freshness_ms must be finite positive")
        if not (0.0 < self.loc_alpha <= 1.0 and 0.0 < self.loc_yaw_alpha <= 1.0):
            raise ValueError("loc_alpha and loc_yaw_alpha must be in (0, 1]")
        if not (self.loc_max_jump_step_m > 0.0 and self.loc_max_yaw_step_rad > 0.0):
            raise ValueError("jump slew bounds must be positive")
        for name in (
            "root_kp_walk", "root_vmax_walk", "root_kp_hold", "root_vmax_hold",
            "root_deadband_m", "wrist_gain_move", "wrist_gain_hold",
            "wrist_rot_gain_move", "wrist_rot_gain_hold", "wrist_deadband_m",
            "wrist_rot_deadband_rad", "wrist_max_step_move_m", "wrist_max_step_hold_m",
            "wrist_max_step_rot_rad", "wrist_leak", "wrist_base_anchor_gain",
            "wrist_base_anchor_limit_m", "wrist_base_anchor_slew_m",
            "anti_windup_qerr_rad", "anti_windup_bleed_m", "anti_windup_rot_bleed_rad",
        ):
            val = float(getattr(self, name))
            if not (math.isfinite(val) and val >= 0.0):
                raise ValueError(f"{name} must be finite non-negative, got {val}")
        if self.loc_delay_ticks_override is not None and (
            not isinstance(self.loc_delay_ticks_override, int)
            or isinstance(self.loc_delay_ticks_override, bool)
            or self.loc_delay_ticks_override < 0
        ):
            raise ValueError("loc_delay_ticks_override must be a non-negative integer")
        if self.loc_xy_scale_override_m is not None and (
            not math.isfinite(self.loc_xy_scale_override_m) or self.loc_xy_scale_override_m < 0.0
        ):
            raise ValueError("loc_xy_scale_override_m must be finite non-negative")
        if self.loc_yaw_bias_deg_override is not None and (
            not math.isfinite(self.loc_yaw_bias_deg_override) or self.loc_yaw_bias_deg_override < 0.0
        ):
            raise ValueError("loc_yaw_bias_deg_override must be finite non-negative")

    @property
    def deployable_b2_loc(self) -> bool:
        """True iff this config uses zero unperturbed simulator world XY truth."""
        if self.localization_mode == "oracle_sim":
            return False
        if (
            self.loc_xy_scale_override_m is not None
            and self.loc_xy_scale_override_m == 0.0
            and (self.loc_delay_ticks_override is not None and self.loc_delay_ticks_override == 0)
        ):
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GlobalFeedbackConfig:
        if not isinstance(data, dict):
            raise ValueError("Expected global_feedback config dict")
        allowed = set(cls.__dataclass_fields__.keys())
        extra = set(data) - allowed
        if extra:
            raise ValueError(f"Unknown global_feedback fields: {sorted(extra)}")
        return cls(**data)


def route_a_arm_config(arm: str) -> GlobalFeedbackConfig | None:
    """Canonical Route A ablation presets (`A0` through `A4` + fault stress profiles)."""
    key = arm.strip().lower()
    if key in ("a0", "a0_base", "a0+", "a0_plus", "none"):
        return None
    if key in ("a1", "a1_oracle_root"):
        return GlobalFeedbackConfig(
            localization_mode="oracle_sim",
            enable_root_feedback=True,
            enable_wrist_feedback=False,
        )
    if key in ("a2", "a2_oracle_wrist"):
        return GlobalFeedbackConfig(
            localization_mode="oracle_sim",
            enable_root_feedback=False,
            enable_wrist_feedback=True,
        )
    if key in ("a3", "a3_oracle_both"):
        return GlobalFeedbackConfig(
            localization_mode="oracle_sim",
            enable_root_feedback=True,
            enable_wrist_feedback=True,
        )
    if key in ("a4", "a4_superodom", "a4_superodom_nominal"):
        return GlobalFeedbackConfig(
            localization_mode="superodom_nominal",
            enable_root_feedback=True,
            enable_wrist_feedback=True,
        )
    if key in ("a4_stress", "a4_superodom_stress"):
        return GlobalFeedbackConfig(
            localization_mode="superodom_stress",
            enable_root_feedback=True,
            enable_wrist_feedback=True,
        )
    if key in ("a4_dropout", "a4_superodom_dropout"):
        return GlobalFeedbackConfig(
            localization_mode="superodom_dropout",
            enable_root_feedback=True,
            enable_wrist_feedback=True,
        )
    if key in ("a4_jump", "a4_superodom_jump"):
        return GlobalFeedbackConfig(
            localization_mode="superodom_jump",
            enable_root_feedback=True,
            enable_wrist_feedback=True,
        )
    if key in ("a3_no_aw", "a3_oracle_no_antiwindup"):
        return GlobalFeedbackConfig(
            localization_mode="oracle_sim",
            enable_root_feedback=True,
            enable_wrist_feedback=True,
            anti_windup_enabled=False,
        )
    raise ValueError(f"Unknown Route A arm preset: {arm!r}")


@dataclass(frozen=True)
class LocalizationPacket:
    """Sanitized localization sensor packet crossing the runtime -> controller boundary."""

    pos_O: np.ndarray  # (3,) pelvis XYZ in episode control frame
    yaw_err_rad: float  # yaw measurement minus IMU yaw
    valid: bool
    age_ms: float
    seq: int
    timestamp_s: float = 0.0


class SimulatedLocalizationFeed:
    """Deterministic onboard LiDAR-IMU (SuperOdom) sensor simulator.

    Owned strictly by the simulator runtime boundary (`web/session.py` or
    `route_a_adapter.py`). Only this feed reads simulator pelvis world poses;
    `GlobalFeedbackController` consumes solely validated `LocalizationPacket` objects.
    """

    def __init__(self, cfg: GlobalFeedbackConfig) -> None:
        self.cfg = cfg
        self.reset(seed=0)

    def reset(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(int(seed) * 1009 + int(self.cfg.loc_seed_offset) + 17)
        self._tick = 0
        self._seq = 0
        self._queue: deque[tuple[float, np.ndarray, float]] = deque()
        self._last_emitted_pos: np.ndarray | None = None
        self._last_emitted_yaw_err: float = 0.0
        self._last_emitted_time_s: float | None = None
        self._ou_xy = np.zeros(2, dtype=np.float64)
        self._ou_z = 0.0
        self._ou_yaw = 0.0

        mode = self.cfg.localization_mode
        if mode == "oracle_sim":
            self._delay_ticks = 0
            self._period_ticks = 1
            self._bias_xy = np.zeros(2, dtype=np.float64)
            self._sigma_xy = 0.0
            self._sigma_z = 0.0
            self._tau_s = 15.0
            self._bias_yaw = 0.0
            self._neck_yaw_coupling = 0.0
        elif mode in ("superodom_nominal", "superodom_dropout", "superodom_jump"):
            self._delay_ticks = 2  # 40 ms @ 50 Hz
            self._period_ticks = 1  # 50 Hz
            ang = float(self._rng.uniform(0.0, 2.0 * math.pi))
            xy_scale = 0.007 if self.cfg.loc_xy_scale_override_m is None else float(self.cfg.loc_xy_scale_override_m) * 0.7
            self._bias_xy = xy_scale * np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
            self._sigma_xy = 0.0035 if self.cfg.loc_xy_scale_override_m is None else float(self.cfg.loc_xy_scale_override_m) * 0.35
            self._sigma_z = 0.0018 if xy_scale > 0.0 else 0.0
            self._tau_s = 15.0
            yaw_deg = 0.5 if self.cfg.loc_yaw_bias_deg_override is None else float(self.cfg.loc_yaw_bias_deg_override)
            sign = 1.0 if self._rng.random() >= 0.5 else -1.0
            self._bias_yaw = math.radians(sign * yaw_deg)
            self._neck_yaw_coupling = math.radians(0.15) if yaw_deg > 0.0 else 0.0
        elif mode == "superodom_stress":
            self._delay_ticks = 4  # 80 ms @ 50 Hz
            self._period_ticks = 3  # ~16.7 Hz (age reaches 80..120 ms)
            ang = float(self._rng.uniform(0.0, 2.0 * math.pi))
            xy_scale = 0.015 if self.cfg.loc_xy_scale_override_m is None else float(self.cfg.loc_xy_scale_override_m) * 0.75
            self._bias_xy = xy_scale * np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
            self._sigma_xy = 0.006 if self.cfg.loc_xy_scale_override_m is None else float(self.cfg.loc_xy_scale_override_m) * 0.30
            self._sigma_z = 0.0035 if xy_scale > 0.0 else 0.0
            self._tau_s = 12.0
            yaw_deg = 1.0 if self.cfg.loc_yaw_bias_deg_override is None else float(self.cfg.loc_yaw_bias_deg_override)
            sign = 1.0 if self._rng.random() >= 0.5 else -1.0
            self._bias_yaw = math.radians(sign * yaw_deg)
            self._neck_yaw_coupling = math.radians(0.30) if yaw_deg > 0.0 else 0.0
        else:  # "none"
            self._delay_ticks = 0
            self._period_ticks = 1
            self._bias_xy = np.zeros(2, dtype=np.float64)
            self._sigma_xy = 0.0
            self._sigma_z = 0.0
            self._tau_s = 15.0
            self._bias_yaw = 0.0
            self._neck_yaw_coupling = 0.0

        if self.cfg.loc_delay_ticks_override is not None:
            self._delay_ticks = max(0, int(self.cfg.loc_delay_ticks_override))

    def step(
        self,
        true_pelvis_pos_O: np.ndarray,
        *,
        neck_yaw_rad: float = 0.0,
        sim_time_s: float = 0.0,
    ) -> LocalizationPacket:
        """Advance sensor simulation by one 50 Hz control tick."""
        mode = self.cfg.localization_mode
        if mode == "none":
            return LocalizationPacket(
                pos_O=np.zeros(3, dtype=np.float64),
                yaw_err_rad=0.0,
                valid=False,
                age_ms=float("inf"),
                seq=0,
                timestamp_s=float(sim_time_s),
            )

        self._tick += 1
        pos = np.asarray(true_pelvis_pos_O, dtype=np.float64).copy()

        # Correlated Ornstein-Uhlenbeck drift + static bias + neck-sweep coupling
        if mode != "oracle_sim":
            decay = math.exp(-DT / max(1.0, self._tau_s))
            scale = math.sqrt(max(0.0, 1.0 - decay * decay))
            self._ou_xy = decay * self._ou_xy + scale * self._sigma_xy * self._rng.standard_normal(2)
            self._ou_z = decay * self._ou_z + scale * self._sigma_z * float(self._rng.standard_normal())
            ou_yaw_std = math.radians(0.12) if (self._bias_yaw != 0.0 or self._neck_yaw_coupling != 0.0) else 0.0
            self._ou_yaw = decay * self._ou_yaw + scale * ou_yaw_std * float(self._rng.standard_normal())
            ramp = min(1.0, self._tick / 50.0)
            pos[:2] += ramp * self._bias_xy + self._ou_xy
            pos[2] += self._ou_z
            yaw_err = ramp * self._bias_yaw + self._ou_yaw + self._neck_yaw_coupling * float(neck_yaw_rad)
        else:
            yaw_err = 0.0

        # Deterministic mid-episode relocalization jump (50 mm XY + 3 deg yaw)
        if mode == "superodom_jump" and self._tick >= 120:
            pos[0] += 0.040
            pos[1] += 0.030
            yaw_err += math.radians(3.0)

        self._queue.append((float(sim_time_s), pos, float(yaw_err)))
        # Strict FIFO delay: do NOT publish until `_delay_ticks` ticks have elapsed.
        if len(self._queue) <= self._delay_ticks:
            return LocalizationPacket(
                pos_O=np.zeros(3, dtype=np.float64),
                yaw_err_rad=0.0,
                valid=False,
                age_ms=float("inf"),
                seq=self._seq,
                timestamp_s=float(sim_time_s),
            )
        t_pkt, p_pkt, y_pkt = self._queue.popleft()

        # Deterministic 1.0 s blackout (ticks 90..140, repeating every 300 ticks)
        in_dropout = False
        if mode == "superodom_dropout":
            phase = self._tick % 300
            if 90 <= phase < 140:
                in_dropout = True

        # Decimated publish rate (e.g. ~16.7 Hz for stress profile)
        sample_idx = self._tick - self._delay_ticks
        publish = (not in_dropout) and (sample_idx == 1 or (sample_idx - 1) % self._period_ticks == 0)
        if publish:
            self._seq += 1
            self._last_emitted_pos = p_pkt.copy()
            self._last_emitted_yaw_err = float(y_pkt)
            self._last_emitted_time_s = float(t_pkt)

        if self._last_emitted_pos is None or self._last_emitted_time_s is None:
            return LocalizationPacket(
                pos_O=np.zeros(3, dtype=np.float64),
                yaw_err_rad=0.0,
                valid=False,
                age_ms=float("inf"),
                seq=self._seq,
                timestamp_s=float(sim_time_s),
            )

        age_ms = max(0.0, (float(sim_time_s) - self._last_emitted_time_s) * 1000.0)
        return LocalizationPacket(
            pos_O=self._last_emitted_pos.copy(),
            yaw_err_rad=self._last_emitted_yaw_err,
            valid=not in_dropout,
            age_ms=age_ms,
            seq=self._seq,
            timestamp_s=self._last_emitted_time_s,
        )


def _packet_is_valid_fresh(packet: LocalizationPacket, freshness_ms: float) -> bool:
    return bool(
        packet.valid
        and packet.seq > 0
        and np.all(np.isfinite(packet.pos_O))
        and math.isfinite(packet.yaw_err_rad)
        and math.isfinite(packet.age_ms)
        and 0.0 <= packet.age_ms <= freshness_ms + 1e-6
    )


class GlobalFeedbackController:
    """Packet-only frozen-T9 global root + wrist closed-loop controller upstream of governor."""

    def __init__(
        self,
        model: mj.MjModel,
        bodies: list[int] | tuple[int, ...],
        encoders: np.ndarray | list[int],
        *,
        config: GlobalFeedbackConfig,
        palm_offsets: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        self.cfg = config
        self.odom = _StanceOdometry(model, bodies, encoders)
        self.wrists = np.asarray(bodies[2:4], dtype=int)
        self.palm_offsets: np.ndarray | None = None
        if palm_offsets is not None:
            self.set_palm_offsets(palm_offsets)
        self.reset()

    def set_palm_offsets(self, offsets: list[tuple[np.ndarray, np.ndarray]]) -> None:
        self.palm_offsets = np.asarray([p for p, _ in offsets], dtype=np.float64).reshape(2, 3)

    @property
    def fused_pos_xy(self) -> np.ndarray | None:
        return None if self._fused_pos is None else self._fused_pos[:2].copy()

    def reset(self, seed: int = 0) -> None:
        del seed  # controller is deterministic and packet-driven; RNG belongs to the sensor feed
        self.odom.reset()
        self._fused_pos: np.ndarray | None = None
        self._fused_yaw_err: float = 0.0
        self._prev_leg_pos: np.ndarray | None = None
        self._leg_hist: deque[tuple[float, np.ndarray]] = deque(maxlen=64)
        self._last_loc_seq: int = -1
        self._loc_fresh: bool = False

        # Anchor pairs linking ref frame and fused global frame
        self._exposure_ref_xy: np.ndarray | None = None
        self._exposure_loc_xy: np.ndarray | None = None
        self._cmd_ref_origin_xy: np.ndarray | None = None
        self._cmd_loc_origin_xy: np.ndarray | None = None

        # Command state
        self._is_pure_open: bool = False
        self._is_pure_close: bool = False
        self._active_hands = np.array([True, True], dtype=bool)
        self._o_frame_hands = np.array([True, True], dtype=bool)
        self._needs_cmd_anchor: bool = True

        # Channel 1 state (root Eq. 2 velocity)
        self._root_vel = np.zeros(2, dtype=np.float64)

        # Channel 2 state (wrist integral correction + stepping pelvis-lag anchor + delayed nominal history)
        self._was_stepping: bool = False
        self._base_anchor_xy = np.zeros(2, dtype=np.float64)
        self._wrist_pos_corr = np.zeros((2, 3), dtype=np.float64)
        self._wrist_rot_corr = np.zeros((2, 3), dtype=np.float64)
        self._ref_history: deque[np.ndarray] = deque(maxlen=max(2, self.cfg.wrist_delay_ticks + 2))
        self._prev_palm_est: np.ndarray | None = None
        self._prev_palm_vel: np.ndarray | None = None
        self._osc_ema = np.zeros(2, dtype=np.float64)
        self._stall_ticks = np.zeros(2, dtype=int)

        # Diagnostic telemetry counters
        self.stats: dict[str, Any] = {
            "ticks": 0,
            "loc_fresh_ticks": 0,
            "loc_dropout_ticks": 0,
            "loc_jump_clamps": 0,
            "anti_windup_ticks": 0,
            "anti_windup_hand_ticks": 0,
            "max_root_vel_mps": 0.0,
            "max_wrist_corr_mm": 0.0,
            "max_wrist_rot_corr_deg": 0.0,
            "max_loc_innovation_mm": 0.0,
        }

    def on_exposure(self, ref_pelvis_xy: np.ndarray | None = None) -> None:
        """Record fused global pose at visual observation exposure so pre-command idle drift is captured."""
        if self._fused_pos is not None:
            self._exposure_loc_xy = self._fused_pos[:2].copy()
            self._exposure_ref_xy = (
                None if ref_pelvis_xy is None else np.asarray(ref_pelvis_xy, dtype=np.float64).copy()
            )

    def set_exposure_anchor(self, loc_xy: np.ndarray | None, ref_xy: np.ndarray | None) -> None:
        """Explicitly restore an exposure anchor pair (used for bit-exact Web cold replay)."""
        self._exposure_loc_xy = None if loc_xy is None else np.asarray(loc_xy, dtype=np.float64).copy()
        self._exposure_ref_xy = None if ref_xy is None else np.asarray(ref_xy, dtype=np.float64).copy()

    def begin(
        self,
        command: dict[str, Any],
        *,
        use_exposure_anchor: bool = False,
        preserve_wrist_corr: bool = True,
    ) -> None:
        """Update command phase metadata at the first active tick of a new DSL command."""
        cmd = command if isinstance(command, dict) else {}
        pure_open = _is_pure_open_command(cmd)
        pure_close = _is_pure_close_command(cmd)
        step = cmd.get("base_move") is not None or cmd.get("ankles") is not None
        pure_gaze = (
            cmd.get("gaze") is not None
            and set(cmd.keys()) <= {"gaze", "duration_s", "wait_s", "observe_at", "pause_after_observe"}
        )

        if pure_gaze:
            return

        self._is_pure_open = pure_open
        self._is_pure_close = pure_close

        if not preserve_wrist_corr:
            # v6.2 pure-grip smoothing already starts from the governed pose (which has
            # `_wrist_pos_corr` baked in); clear stored bias to prevent double-application.
            self._wrist_pos_corr.fill(0.0)
            self._wrist_rot_corr.fill(0.0)
            self._base_anchor_xy.fill(0.0)
            self._stall_ticks.fill(0)
            self._osc_ema.fill(0.0)
            return

        if pure_open or pure_close:
            return

        hands = cmd.get("hands") or {}
        if hands:
            self._active_hands = np.array(
                [
                    isinstance(hands.get(side), dict) and not hands[side].get("home", False)
                    for side in ("left", "right")
                ],
                dtype=bool,
            )
            self._o_frame_hands = np.array(
                [
                    isinstance(hands.get(side), dict)
                    and bool(hands[side].get("waypoints"))
                    and hands[side].get("frame", "O") == "O"
                    for side in ("left", "right")
                ],
                dtype=bool,
            )
        else:
            self._active_hands = np.array([True, True], dtype=bool)
            self._o_frame_hands = np.array([True, True], dtype=bool)

        had_stall = bool(np.any(self._stall_ticks > 0))
        self._ref_history.clear()
        self._stall_ticks.fill(0)
        self._osc_ema.fill(0.0)
        self._base_anchor_xy.fill(0.0)
        self._prev_palm_est = None
        self._prev_palm_vel = None

        if use_exposure_anchor and self._exposure_loc_xy is not None:
            self._cmd_loc_origin_xy = self._exposure_loc_xy.copy()
            self._cmd_ref_origin_xy = (
                None if self._exposure_ref_xy is None else self._exposure_ref_xy.copy()
            )
            self._needs_cmd_anchor = self._cmd_ref_origin_xy is None
            self._exposure_loc_xy = None
            self._exposure_ref_xy = None
        else:
            self._cmd_loc_origin_xy = None
            self._cmd_ref_origin_xy = None
            self._needs_cmd_anchor = True

        if step or had_stall:
            self._wrist_pos_corr *= 0.25
            self._wrist_rot_corr *= 0.25

    def _leg_pos_at_time(self, timestamp_s: float, fallback: np.ndarray) -> np.ndarray:
        """Look up historical leg-odometry position closest to `timestamp_s` for delay compensation."""
        if not self._leg_hist:
            return fallback
        best_pos = fallback
        best_dt = float("inf")
        for t_h, p_h in self._leg_hist:
            dt = abs(t_h - timestamp_s)
            if dt < best_dt:
                best_dt = dt
                best_pos = p_h
        return best_pos

    def _update_fusion(
        self,
        q_29: np.ndarray,
        attitude: np.ndarray,
        packet: LocalizationPacket,
        *,
        sim_time_s: float,
    ) -> tuple[np.ndarray, float]:
        """Delay-compensated 50 Hz complementary fusion of leg-FK/IMU with SuperOdom packets."""
        leg_pos = self.odom.update(q_29, attitude).copy()
        self._leg_hist.append((float(sim_time_s), leg_pos.copy()))

        fresh = _packet_is_valid_fresh(packet, self.cfg.loc_freshness_ms)
        was_fresh = self._loc_fresh
        self._loc_fresh = fresh

        if self._fused_pos is None:
            if fresh:
                self._fused_pos = packet.pos_O.copy()
                self._fused_yaw_err = float(packet.yaw_err_rad)
                self._last_loc_seq = packet.seq
            else:
                self._fused_pos = leg_pos.copy()
                self._fused_yaw_err = 0.0
            self._prev_leg_pos = leg_pos.copy()
        else:
            assert self._prev_leg_pos is not None
            d_leg_xy = leg_pos[:2] - self._prev_leg_pos[:2]
            self._fused_pos[:2] += d_leg_xy
            self._fused_pos[2] = leg_pos[2]
            self._prev_leg_pos = leg_pos.copy()

        if fresh:
            self.stats["loc_fresh_ticks"] += 1
            is_new_packet = packet.seq != self._last_loc_seq
            if self.cfg.localization_mode == "oracle_sim":
                self._fused_pos = packet.pos_O.copy()
                self._fused_yaw_err = 0.0
                self._last_loc_seq = packet.seq
            elif is_new_packet:
                # Delay-compensate packet to current time using intervening 50 Hz leg-odometry
                leg_at_pkt = self._leg_pos_at_time(packet.timestamp_s, leg_pos)
                d_leg_since_pkt = leg_pos[:2] - leg_at_pkt[:2]
                pred_pos_now = packet.pos_O.copy()
                pred_pos_now[:2] += d_leg_since_pkt

                innov = pred_pos_now - self._fused_pos
                innov_xy_mm = float(np.linalg.norm(innov[:2]) * 1000.0)
                if innov_xy_mm > self.stats["max_loc_innovation_mm"]:
                    self.stats["max_loc_innovation_mm"] = round(innov_xy_mm, 3)

                # A >30 mm delay-compensated innovation while already fresh cannot be
                # real physical displacement — it is a SLAM relocalization frame jump.
                if was_fresh and innov_xy_mm > 30.0:
                    self.stats["loc_jump_clamps"] += 1
                    self._fused_pos[:2] = pred_pos_now[:2].copy()
                    if self._cmd_loc_origin_xy is not None:
                        self._cmd_loc_origin_xy = self._cmd_loc_origin_xy + innov[:2]
                    if self._exposure_loc_xy is not None:
                        self._exposure_loc_xy = self._exposure_loc_xy + innov[:2]
                else:
                    alpha = self.cfg.loc_alpha
                    step_xy = alpha * innov[:2]
                    step_norm = float(np.linalg.norm(step_xy))
                    if step_norm > self.cfg.loc_max_jump_step_m:
                        step_xy *= self.cfg.loc_max_jump_step_m / step_norm
                        self.stats["loc_jump_clamps"] += 1
                    self._fused_pos[:2] += step_xy
                    self._fused_pos[2] += float(np.clip(0.25 * innov[2], -0.002, 0.002))

                # Always slew-clamp yaw updates (even on a relocalization jump)
                dyaw = _wrap_angle(float(packet.yaw_err_rad) - self._fused_yaw_err)
                dyaw_step = float(
                    np.clip(
                        self.cfg.loc_yaw_alpha * dyaw,
                        -self.cfg.loc_max_yaw_step_rad,
                        self.cfg.loc_max_yaw_step_rad,
                    )
                )
                self._fused_yaw_err = _wrap_angle(self._fused_yaw_err + dyaw_step)
                self._last_loc_seq = packet.seq
        else:
            self.stats["loc_dropout_ticks"] += 1
            self._fused_yaw_err *= 0.96

        return self._fused_pos.copy(), self._fused_yaw_err

    def condition(
        self,
        window: np.ndarray,
        q_29: np.ndarray,
        attitude: np.ndarray,
        *,
        idle: bool,
        loc_packet: LocalizationPacket,
        sim_time_s: float = 0.0,
        q_des_prev: np.ndarray | None = None,
        nominal_window: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply global root and/or anti-windup global wrist feedback using only `loc_packet`."""
        self.stats["ticks"] += 1
        if idle:
            self._is_pure_close = False

        fused_pos, fused_yaw_err = self._update_fusion(
            q_29, attitude, loc_packet, sim_time_s=sim_time_s
        )

        raw = np.asarray(window, dtype=np.float64)
        nom = raw if nominal_window is None else np.asarray(nominal_window, dtype=np.float64)
        has_upstream_anchor = nominal_window is not None
        result = raw.copy()

        # Bind command anchor on first tick of command (or episode init hold)
        if self._needs_cmd_anchor or self._cmd_ref_origin_xy is None or self._cmd_loc_origin_xy is None:
            self._cmd_ref_origin_xy = nom[0, 0, :2].copy()
            if self._cmd_loc_origin_xy is None:
                self._cmd_loc_origin_xy = fused_pos[:2].copy()
            self._needs_cmd_anchor = False

        foot_step_xy = float(np.linalg.norm(nom[-1, 4:, :2] - nom[0, 4:, :2], axis=-1).max())
        is_stepping = bool((not idle) and foot_step_xy > 0.0025)

        ref_delta_xy = nom[0, 0, :2] - self._cmd_ref_origin_xy
        loc_delta_xy = fused_pos[:2] - self._cmd_loc_origin_xy
        e_root_xy = ref_delta_xy - loc_delta_xy

        # ------------------------------------------------------------------
        # Channel 1: Global Root Horizontal Drift Feedback (SparseToBody Eq. 2)
        # ------------------------------------------------------------------
        if self.cfg.enable_root_feedback:
            if self._loc_fresh:
                err_norm = float(np.linalg.norm(e_root_xy))
                if err_norm > self.cfg.root_deadband_m:
                    eff_err = e_root_xy * ((err_norm - self.cfg.root_deadband_m) / err_norm)
                else:
                    eff_err = np.zeros(2, dtype=np.float64)
                kp = self.cfg.root_kp_walk if is_stepping else self.cfg.root_kp_hold
                vmax = self.cfg.root_vmax_walk if is_stepping else self.cfg.root_vmax_hold
                v_tgt = kp * eff_err
                v_norm = float(np.linalg.norm(v_tgt))
                if v_norm > vmax:
                    v_tgt *= vmax / v_norm
            else:
                v_tgt = np.zeros(2, dtype=np.float64)

            alpha_v = self.cfg.root_lpf_alpha if is_stepping else self.cfg.root_lpf_alpha_hold
            self._root_vel += alpha_v * (v_tgt - self._root_vel)
            rv_norm = float(np.linalg.norm(self._root_vel))
            if rv_norm > self.stats["max_root_vel_mps"]:
                self.stats["max_root_vel_mps"] = round(rv_norm, 4)

            if rv_norm > 1e-6:
                k_steps = np.arange(1, len(result), dtype=np.float64)[:, None, None] * DT
                result[1:, :, :2] += k_steps * self._root_vel[None, None, :]

        # ------------------------------------------------------------------
        # Channel 2: Global Wrist/Palm Closed-Loop Feedback (Anti-Windup)
        # ------------------------------------------------------------------
        if self.cfg.enable_wrist_feedback and self.palm_offsets is not None:
            self._ref_history.append(nom[0].copy())
            delay_idx = min(self.cfg.wrist_delay_ticks, len(self._ref_history) - 1)
            ref_delayed = self._ref_history[-(delay_idx + 1)] if (not idle and not is_stepping) else nom[0]

            # Pelvis-lag feedforward ONLY when no upstream `_WristAnchor` is present (e.g. HRD Dojo);
            # bumplessly transfer `_base_anchor_xy` into `_wrist_pos_corr` at touchdown so arrival never dips.
            if has_upstream_anchor:
                self._base_anchor_xy.fill(0.0)
            elif is_stepping:
                if self._loc_fresh and not self._is_pure_open:
                    tgt_anchor = self.cfg.wrist_base_anchor_gain * e_root_xy
                    an = float(np.linalg.norm(tgt_anchor))
                    if an > self.cfg.wrist_base_anchor_limit_m:
                        tgt_anchor *= self.cfg.wrist_base_anchor_limit_m / an
                    d_anc = tgt_anchor - self._base_anchor_xy
                    dn = float(np.linalg.norm(d_anc))
                    if dn > self.cfg.wrist_base_anchor_slew_m:
                        d_anc *= self.cfg.wrist_base_anchor_slew_m / dn
                    self._base_anchor_xy += d_anc
                else:
                    # Dropout or pure-open during continued stepping: bleed smoothly, NEVER transfer mid-step
                    self._base_anchor_xy = _bleed_norm(self._base_anchor_xy, 0.0, 0.0020)
            else:
                if self._was_stepping and np.any(self._base_anchor_xy):
                    # True stepping -> stationary touchdown: transfer bumplessly up to wrist_pos_limit_m
                    # and retain any excess in `_base_anchor_xy` for smooth bleed (0.0 mm discontinuity).
                    max_transfer = self._base_anchor_xy.copy()
                    transferred_xy = np.zeros(2, dtype=np.float64)
                    active_o = [idx for idx in (0, 1) if self._o_frame_hands[idx] and self._active_hands[idx]]
                    if active_o:
                        # Compute maximum common transfer that stays within wrist_pos_limit_m for all active O hands
                        frac = 1.0
                        for idx in active_o:
                            cur = self._wrist_pos_corr[idx]
                            cand = cur.copy()
                            cand[:2] += max_transfer
                            cn = float(np.linalg.norm(cand))
                            if cn > self.cfg.wrist_pos_limit_m and np.linalg.norm(max_transfer) > 1e-9:
                                # Scale down transfer fraction conservatively so cand stays inside limit
                                rem = max(0.0, self.cfg.wrist_pos_limit_m - float(np.linalg.norm(cur)))
                                frac = min(frac, rem / float(np.linalg.norm(max_transfer)))
                        transferred_xy = max_transfer * frac
                        for idx in active_o:
                            self._wrist_pos_corr[idx, :2] += transferred_xy
                    self._base_anchor_xy = max_transfer - transferred_xy
                else:
                    self._base_anchor_xy = _bleed_norm(self._base_anchor_xy, 0.0, 0.0020)
            self._was_stepping = is_stepping

            # Build SuperOdom-estimated global palm pose via pelvis + fused yaw error + arm FK
            R_yaw_err = _rot2d(fused_yaw_err)
            q_yaw_err = _rotvec_to_quat(np.array([0.0, 0.0, fused_yaw_err], dtype=np.float64))
            est_palms_rel = np.empty((2, 3), dtype=np.float64)
            est_wrist_quats = np.empty((2, 4), dtype=np.float64)
            for idx in (0, 1):
                bid = int(self.wrists[idx])
                p_off = self.palm_offsets[idx]
                palm_in_pelvis = self.odom.fk.xpos[bid] + self.odom.fk.xmat[bid].reshape(3, 3) @ p_off
                palm_xy_rot = R_yaw_err @ palm_in_pelvis[:2]
                est_palms_rel[idx, :2] = loc_delta_xy + palm_xy_rot
                est_palms_rel[idx, 2] = fused_pos[2] + palm_in_pelvis[2]
                est_wrist_quats[idx] = quat_mul(q_yaw_err, self.odom.fk.xquat[bid])

            # Proprioceptive arm oscillation monitor
            palm_vel = np.zeros((2, 3), dtype=np.float64)
            if self._prev_palm_est is not None:
                palm_vel = (est_palms_rel - self._prev_palm_est) / DT
                if self._prev_palm_vel is not None:
                    for idx in (0, 1):
                        v_cur = palm_vel[idx]
                        v_prv = self._prev_palm_vel[idx]
                        vn = float(np.linalg.norm(v_cur))
                        pvn = float(np.linalg.norm(v_prv))
                        reversing = pvn > 0.08 and vn > 0.08 and float(np.dot(v_cur, v_prv)) < 0.0
                        excess = max(0.0, vn - 0.08) if reversing else 0.0
                        self._osc_ema[idx] = 0.75 * self._osc_ema[idx] + 0.25 * excess
                self._prev_palm_vel = palm_vel.copy()
            self._prev_palm_est = est_palms_rel.copy()

            # Arm joint tracking residual for 100% deployable contact/stall anti-windup
            arm_qerr = np.zeros(2, dtype=np.float64)
            if q_des_prev is not None and len(q_des_prev) >= 29 and len(q_29) >= 29:
                dq_arm = np.asarray(q_des_prev, dtype=np.float64) - np.asarray(q_29, dtype=np.float64)
                arm_qerr[0] = float(np.linalg.norm(dq_arm[LEFT_ARM_SLICE]))
                arm_qerr[1] = float(np.linalg.norm(dq_arm[RIGHT_ARM_SLICE]))

            if self._is_pure_open:
                for idx in (0, 1):
                    self._wrist_pos_corr[idx] = _bleed_norm(self._wrist_pos_corr[idx], 0.0, 0.0006)
                    self._wrist_rot_corr[idx] = _bleed_norm(self._wrist_rot_corr[idx], 0.0, 0.0025)
            elif not self._loc_fresh:
                for idx in (0, 1):
                    self._wrist_pos_corr[idx] = _bleed_norm(self._wrist_pos_corr[idx], 0.0, 0.0003)
                    self._wrist_rot_corr[idx] = _bleed_norm(self._wrist_rot_corr[idx], 0.0, 0.0015)
            elif is_stepping or self._is_pure_close:
                # Smoothly retire stale corrections on inactive/home hands even during stepping
                for idx in (0, 1):
                    if not self._active_hands[idx]:
                        self._wrist_pos_corr[idx] = _bleed_norm(self._wrist_pos_corr[idx], 0.0, 0.0010)
                        self._wrist_rot_corr[idx] = _bleed_norm(self._wrist_rot_corr[idx], 0.0, 0.0030)
            else:
                aw_any_this_tick = False
                for idx in (0, 1):
                    if not self._active_hands[idx]:
                        # Smoothly retire stale corrections on inactive/home hands
                        self._wrist_pos_corr[idx] = _bleed_norm(self._wrist_pos_corr[idx], 0.0, 0.0010)
                        self._wrist_rot_corr[idx] = _bleed_norm(self._wrist_rot_corr[idx], 0.0, 0.0030)
                        continue
                    b = 2 + idx
                    p_off = self.palm_offsets[idx]

                    ref_p = ref_delayed[b, :3].copy()
                    ref_p[:2] -= self._cmd_ref_origin_xy
                    ref_palm_rel = ref_p + quat_to_mat(ref_delayed[b, 3:]) @ p_off

                    err_pos = ref_palm_rel - est_palms_rel[idx]
                    err_norm = float(np.linalg.norm(err_pos))

                    corr_norm = float(np.linalg.norm(self._wrist_pos_corr[idx]))
                    palm_speed = float(np.linalg.norm(palm_vel[idx]))
                    pushing_same_dir = (
                        corr_norm > 0.004
                        and err_norm > 0.005
                        and float(np.dot(self._wrist_pos_corr[idx], err_pos)) > 0.4 * corr_norm * err_norm
                    )
                    stalled_contact = (
                        self.cfg.anti_windup_enabled
                        and (
                            arm_qerr[idx] > self.cfg.anti_windup_qerr_rad
                            or (
                                arm_qerr[idx] > 0.27
                                and pushing_same_dir
                                and palm_speed < 0.020
                                and err_norm > 0.008
                            )
                        )
                    )
                    if stalled_contact:
                        self._stall_ticks[idx] += 1
                    else:
                        self._stall_ticks[idx] = max(0, int(self._stall_ticks[idx]) - 1)

                    if self.cfg.anti_windup_enabled and self._stall_ticks[idx] >= 3:
                        aw_any_this_tick = True
                        self.stats["anti_windup_hand_ticks"] += 1
                        safe_cap = max(0.0, corr_norm - self.cfg.anti_windup_bleed_m)
                        self._wrist_pos_corr[idx] = _bleed_norm(
                            self._wrist_pos_corr[idx], safe_cap, self.cfg.anti_windup_bleed_m
                        )
                        self._wrist_rot_corr[idx] = _bleed_norm(
                            self._wrist_rot_corr[idx], 0.0, self.cfg.anti_windup_rot_bleed_rad
                        )
                        self._base_anchor_xy = _bleed_norm(self._base_anchor_xy, 0.0, 0.003)
                        continue

                    u_osc = float(np.clip((0.18 - self._osc_ema[idx]) / 0.10, 0.0, 1.0))
                    g_osc = u_osc * u_osc * (3.0 - 2.0 * u_osc)

                    hand_ref_speed = float(np.linalg.norm(nom[-1, b, :3] - nom[0, b, :3])) / (len(nom) * DT)
                    holding = idle or hand_ref_speed < 0.02
                    gain_p = self.cfg.wrist_gain_hold if holding else self.cfg.wrist_gain_move
                    gain_r = self.cfg.wrist_rot_gain_hold if holding else self.cfg.wrist_rot_gain_move
                    max_step_p = self.cfg.wrist_max_step_hold_m if holding else self.cfg.wrist_max_step_move_m

                    if err_norm > self.cfg.wrist_deadband_m:
                        eff_p = err_pos * ((err_norm - self.cfg.wrist_deadband_m) / err_norm)
                    else:
                        eff_p = np.zeros(3, dtype=np.float64)

                    dp = g_osc * (gain_p * DT) * eff_p - self.cfg.wrist_leak * self._wrist_pos_corr[idx]
                    dp_norm = float(np.linalg.norm(dp))
                    if dp_norm > max_step_p:
                        dp *= max_step_p / dp_norm
                    cand_p = self._wrist_pos_corr[idx] + dp
                    cp_norm = float(np.linalg.norm(cand_p))
                    lim_p = self.cfg.wrist_pos_limit_m * max(0.25, g_osc)
                    if cp_norm > lim_p:
                        cand_p *= lim_p / cp_norm
                    self._wrist_pos_corr[idx] = cand_p

                    q_err = quat_mul(ref_delayed[b, 3:], quat_conj(est_wrist_quats[idx]))
                    rv = _quat_to_rotvec(q_err)
                    rn = float(np.linalg.norm(rv))
                    if rn > self.cfg.wrist_rot_deadband_rad:
                        eff_r = rv * ((rn - self.cfg.wrist_rot_deadband_rad) / rn)
                    else:
                        eff_r = np.zeros(3, dtype=np.float64)
                    dr = g_osc * (gain_r * DT) * eff_r - self.cfg.wrist_leak * self._wrist_rot_corr[idx]
                    dr_norm = float(np.linalg.norm(dr))
                    if dr_norm > self.cfg.wrist_max_step_rot_rad:
                        dr *= self.cfg.wrist_max_step_rot_rad / dr_norm
                    cand_r = self._wrist_rot_corr[idx] + dr
                    cr_norm = float(np.linalg.norm(cand_r))
                    lim_r = self.cfg.wrist_rot_limit_rad * max(0.25, g_osc)
                    if cr_norm > lim_r:
                        cand_r *= lim_r / cr_norm
                    self._wrist_rot_corr[idx] = cand_r
                if aw_any_this_tick:
                    self.stats["anti_windup_ticks"] += 1

            # Apply bounded wrist correction + stepping O-frame pelvis-lag anchor around palm center
            for idx in (0, 1):
                b = 2 + idx
                if np.any(self._wrist_rot_corr[idx]):
                    dq = _rotvec_to_quat(self._wrist_rot_corr[idx])
                    old_q = result[:, b, 3:].copy()
                    new_q = quat_mul(dq[None], old_q)
                    pivot = (quat_to_mat(old_q) - quat_to_mat(new_q)) @ self.palm_offsets[idx]
                    result[:, b, :3] += pivot
                    result[:, b, 3:] = new_q
                result[:, b, :3] += self._wrist_pos_corr[idx]
                if self._o_frame_hands[idx] and np.any(self._base_anchor_xy):
                    result[:, b, :2] += self._base_anchor_xy

            w_mm = float(np.linalg.norm(self._wrist_pos_corr, axis=-1).max() * 1000.0)
            w_deg = float(np.degrees(np.linalg.norm(self._wrist_rot_corr, axis=-1).max()))
            if w_mm > self.stats["max_wrist_corr_mm"]:
                self.stats["max_wrist_corr_mm"] = round(w_mm, 3)
            if w_deg > self.stats["max_wrist_rot_corr_deg"]:
                self.stats["max_wrist_rot_corr_deg"] = round(w_deg, 3)

        return result.astype(np.float32)


def build_localization_feed(
    config: GlobalFeedbackConfig | dict[str, Any] | None,
) -> SimulatedLocalizationFeed | None:
    if config is None:
        return None
    cfg = config if isinstance(config, GlobalFeedbackConfig) else GlobalFeedbackConfig.from_dict(config)
    if cfg.localization_mode == "none" or (not cfg.enable_root_feedback and not cfg.enable_wrist_feedback):
        return None
    return SimulatedLocalizationFeed(cfg)


def build_global_feedback(
    model: mj.MjModel,
    bodies: list[int] | tuple[int, ...],
    encoders: np.ndarray | list[int],
    *,
    config: GlobalFeedbackConfig | dict[str, Any] | None,
    palm_offsets: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> GlobalFeedbackController | None:
    if config is None:
        return None
    cfg = config if isinstance(config, GlobalFeedbackConfig) else GlobalFeedbackConfig.from_dict(config)
    if cfg.localization_mode == "none" or (not cfg.enable_root_feedback and not cfg.enable_wrist_feedback):
        return None
    return GlobalFeedbackController(model, bodies, encoders, config=cfg, palm_offsets=palm_offsets)
