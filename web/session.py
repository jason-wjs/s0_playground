"""One writer for MuJoCo state. Preview, rendering and Viser read snapshots."""

from __future__ import annotations

import json
import math
import queue
import threading
import time
from collections import deque
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path

import mujoco as mj
import numpy as np

from harness.mcp_server import GAZE_CAPABILITIES
from harness.public_schema import public_response
from s0_bridge.agent_api.gaze import (
    G1_PLUS_CAMERA,
    PITCH_LIMITS_DEG,
    PITCH_ORIGIN,
    YAW_LIMITS_DEG,
    CameraMount,
    GazeController,
    camera_pose,
    look_at,
)
from s0_bridge.agent_api.governor import AgentCommandGovernor, GovernorConfig
from s0_bridge.agent_api.odometry import G1Odometry
from s0_bridge.agent_api.schema import Sparse5Frame
from s0_bridge.runtime.b2_s0_adapter import (
    REFERENCE_MODES,
    RELEASE_PROFILES,
    B2S0AdapterConfig,
    build_g1_plus_preview,
    resolve_release_variant,
)
from s0_bridge.runtime.sparse5_policy import Sparse5PolicyConfig, Sparse5RuntimePolicy
from s0_data.agent_synth.core.geometry import quat_continuity_wxyz, quat_from_yaw, quat_rotate_vec
from s0_data.agent_synth.online import (
    CommandRejectedError,
    ObsFrameO,
    OnlineSparse5Compiler,
    OnlineStartState,
    Sparse5Command,
    _measure_peak_speeds,
    _shoulder_offset_in_torso,
    palm_axes_from_quat,
    parse_command,
    pelvis_z_bounds,
    quat_angle_rad,
    resolve_measured_waypoints,
    se2_from_pelvis,
    wrist_reach_limit,
    wrist_to_palm_pose,
    yaw_from_quat_wxyz,
)

from .composer import HEAD_TILT_DEG, BodyControl, ComposedWorld, compose_world
from .recording import digest
from .registry import HANDS, ROOT, discover_trackers
from .scenes.empty_sandbox import b1_commands

DT = 0.02
SIDES = ("left", "right")
BODY_FIELDS = {"base_move", "pelvis_z", "torso_rpy_deg", "hands", "ankles"}


@dataclass(frozen=True)
class _Exposure:
    rgb: np.ndarray
    depth: np.ndarray
    camera: dict
    control: ObsFrameO
    judge: ObsFrameO
    tick: int
    points: dict[str, tuple] = field(default_factory=dict)


class _WristAnchor:
    """Compensate base lag for O waypoints and open-hand recovery.

    Sparse5 tracks the hands relative to its moving root. Express each requested
    wrist in the current root frame and map it back to the planned root, before
    the Governor applies its speed and reach limits. Never shift the goal used
    for holding, receipts, or scoring.
    """

    def __init__(self, hands, *, recover_open=False):
        self.indices = [2, 3] if recover_open else [
            i for i, side in enumerate(SIDES, 2)
            if (hand := hands.get(side)) and hand.get("waypoints") and hand.get("frame", "O") == "O"
        ]
        self.trim = np.zeros(3) if recover_open else None
        self.trim_ticks = round(0.5 / DT) if recover_open else 0
        self.offset = np.zeros(3)
        self.yaw = 0.0

    def apply(self, window, pose):
        if not self.indices:
            return window
        # During swing, keep the original relative arm track for balance.
        # Resume anchoring as planned ankle travel in the preview subsides.
        if self.trim is not None and np.linalg.norm(window[-1, 4:, :3] - window[0, 4:, :3]) >= 0.04:
            return window
        pelvis = pose[0]
        root = window[0, 0]
        error = (root[:3] - pelvis[:3]) * 0.85
        error[2] = 0  # Ankle loading and knee flexion change the estimated floor height.
        # A lagging low-pass filter moves the hand again *after* touchdown.
        # Limit excursion and slew instead, up to 6 cm and 1 cm per tick.
        error *= 0.06 / max(0.06, np.linalg.norm(error))
        delta = error - self.offset
        step = 0.5 * DT
        self.offset += delta * (step / max(step, np.linalg.norm(delta)))
        yaw = yaw_from_quat_wxyz(root[3:]) - yaw_from_quat_wxyz(pelvis[3:])
        yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
        limit = math.radians(6.0)
        step = math.radians(50.0) * DT
        target = min(limit, max(-limit, yaw))
        self.yaw += min(step, max(-step, target - self.yaw))
        rot = ObsFrameO(np.zeros(3), self.yaw)
        out = window.copy()
        arm = window[:, self.indices]
        out[:, self.indices, :3] = root[:3] + rot.O_to_world_vec(arm[..., :3] - root[:3] + self.offset)
        out[:, self.indices, 3:] = rot.O_to_world_quat(arm[..., 3:])
        if self.trim is None:
            return out
        if self.trim_ticks and np.array_equal(window[0], window[-1]):
            # At rest the two open wrists share a small residual even after
            # base compensation. Use the unmodified reference and encoder FK.
            # Stop integrating after 0.5 s, even during a long thinking pause.
            residual = (arm[0, :, :3] - pose[2:4, :3]).mean(axis=0)
            # Per-axis limits keep vertical compensation independent of XY.
            self.trim += np.clip(0.2 * residual, -0.002, 0.002)
            np.clip(self.trim, -0.012, 0.012, out=self.trim)
            self.trim_ticks -= 1
        out[:, 2:4, :3] += self.trim
        return out


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _finite_vec(value, length):
    return isinstance(value, list) and len(value) == length and all(_finite_number(x) for x in value)


def _validate_strict_orientation(value, *, depth=0):
    if depth > 4:
        raise CommandRejectedError("INVALID_SCHEMA", "Orientation nesting too deep.")
    if isinstance(value, str) or _finite_vec(value, 4):
        return
    if not isinstance(value, dict) or set(value) not in ({"normal", "fingers"}, {"quat_wxyz"}, {"palm"}):
        raise CommandRejectedError("INVALID_SCHEMA", "Invalid palm orientation fields.")
    for key, item in value.items():
        if key == "palm":
            _validate_strict_orientation(item, depth=depth + 1)
        elif not _finite_vec(item, 4 if key == "quat_wxyz" else 3):
            raise CommandRejectedError("INVALID_SCHEMA", f"Invalid orientation.{key}.")


def _validate_strict_b2_command(command, gaze_capability):
    """Fail-closed validation matching frozen HRD Iter8 validate_public_command before depth or budget handling."""
    if not isinstance(command, dict) or not command:
        raise CommandRejectedError("INVALID_SCHEMA", "Expected a non-empty command object.")
    allowed_top = BODY_FIELDS | {"duration_s", "wait_s", "auto_slow", "gaze"}
    extra_top = set(command) - allowed_top
    if extra_top:
        raise CommandRejectedError("INVALID_SCHEMA", f"Unsupported strict B2 command fields: {sorted(extra_top)}")
    if "gaze" in command:
        if gaze_capability == "locked":
            raise CommandRejectedError("INVALID_SCHEMA", "Neck is locked.")
        gaze = command["gaze"]
        allowed_gaze = {"yaw_deg", "pitch_deg", "target_O", "stabilize", "max_rate_deg_s", "frame"}
        if not isinstance(gaze, dict) or not gaze or (set(gaze) - allowed_gaze):
            raise CommandRejectedError("INVALID_SCHEMA", "Invalid or unknown gaze fields.")
        if "stabilize" in gaze:
            if type(gaze["stabilize"]) is not bool or gaze_capability not in ("stabilize", "full") or "target_O" not in gaze:
                raise CommandRejectedError("INVALID_SCHEMA", "gaze.stabilize requires boolean and target_O.")
        if "max_rate_deg_s" in gaze:
            rate = gaze["max_rate_deg_s"]
            if not _finite_number(rate) or not 0 < float(rate) <= 360:
                raise CommandRejectedError("INVALID_SCHEMA", "Invalid gaze.max_rate_deg_s.")
        angles = {"yaw_deg", "pitch_deg"} & set(gaze)
        if "target_O" in gaze:
            target = gaze["target_O"]
            if (
                gaze_capability == "angle"
                or angles
                or gaze.get("frame", "O") != "O"
                or not _finite_vec(target, 3)
                or not all(abs(float(x)) <= 8.0 for x in target)
                or not 0.10 <= math.hypot(*target) <= 8.0
            ):
                raise CommandRejectedError("INVALID_SCHEMA", "Invalid strict B2 gaze.target_O.")
        else:
            if not angles or gaze.get("frame", "torso") != "torso":
                raise CommandRejectedError("INVALID_SCHEMA", "Expected torso-frame gaze angles.")
            for key, lo, hi in (("yaw_deg", -110.0, 110.0), ("pitch_deg", -25.0, 36.0)):
                if key in gaze and (not _finite_number(gaze[key]) or not lo <= float(gaze[key]) <= hi):
                    raise CommandRejectedError("OUT_OF_RANGE", f"Invalid gaze.{key}; expected [{lo:g}, {hi:g}].")
    motion = {k: v for k, v in command.items() if k != "gaze"}
    if "gaze" in command and set(motion) <= {"duration_s"}:
        if "duration_s" in motion:
            dur = motion["duration_s"]
            if not _finite_number(dur) or not 0.1 <= float(dur) <= 10.0:
                raise CommandRejectedError("OUT_OF_RANGE", "Gaze-only duration_s must be in [0.1, 10.0] s.")
        return
    if not (set(motion) & BODY_FIELDS):
        raise CommandRejectedError("INVALID_SCHEMA", "Command has no actionable body motion fields.")
    if "auto_slow" in motion and type(motion["auto_slow"]) is not bool:
        raise CommandRejectedError("INVALID_SCHEMA", "auto_slow must be a boolean.")
    if "duration_s" in motion and (not _finite_number(motion["duration_s"]) or not 0.4 <= float(motion["duration_s"]) <= 8.0):
        raise CommandRejectedError("OUT_OF_RANGE", "Body duration_s must be in [0.4, 8.0] s.")
    if "wait_s" in motion and (not _finite_number(motion["wait_s"]) or not 0.0 <= float(motion["wait_s"]) <= 4.0):
        raise CommandRejectedError("OUT_OF_RANGE", "wait_s must be in [0.0, 4.0] s.")
    if "pelvis_z" in motion and not _finite_number(motion["pelvis_z"]):
        raise CommandRejectedError("INVALID_SCHEMA", "pelvis_z must be finite.")
    if "torso_rpy_deg" in motion and not _finite_vec(motion["torso_rpy_deg"], 3):
        raise CommandRejectedError("INVALID_SCHEMA", "torso_rpy_deg must be a 3-element numeric list.")
    if "base_move" in motion:
        bm = motion["base_move"]
        allowed_bm = {"target_xy", "xy", "turn_deg", "yaw_deg", "lin_vel", "ang_vel", "footsteps"}
        if not isinstance(bm, dict) or not bm or (set(bm) - allowed_bm):
            raise CommandRejectedError("INVALID_SCHEMA", "Invalid base_move block.")
        for k in ("target_xy", "xy"):
            if k in bm and not _finite_vec(bm[k], 2):
                raise CommandRejectedError("INVALID_SCHEMA", f"base_move.{k} must be a 2-element numeric list.")
        for k in ("turn_deg", "yaw_deg", "lin_vel", "ang_vel"):
            if k in bm and not _finite_number(bm[k]):
                raise CommandRejectedError("INVALID_SCHEMA", f"Invalid base_move.{k}.")
        if "footsteps" in bm:
            steps = bm["footsteps"]
            if not isinstance(steps, list) or not steps:
                raise CommandRejectedError("INVALID_SCHEMA", "base_move.footsteps must be non-empty.")
            for step in steps:
                if (
                    not isinstance(step, dict)
                    or (set(step) - {"side", "xy", "yaw_deg"})
                    or not isinstance(step.get("side"), str)
                    or not _finite_vec(step.get("xy"), 2)
                    or ("yaw_deg" in step and not _finite_number(step["yaw_deg"]))
                ):
                    raise CommandRejectedError("INVALID_SCHEMA", "Invalid base_move.footsteps entry.")
    if "hands" in motion:
        hands = motion["hands"]
        if not isinstance(hands, dict) or not hands or (set(hands) - {"left", "right"}):
            raise CommandRejectedError("INVALID_SCHEMA", "Invalid or empty hands block.")
        for side, hand in hands.items():
            allowed_hand = {"frame", "waypoints", "home", "grip", "grip_at"}
            if not isinstance(hand, dict) or not hand or (set(hand) - allowed_hand):
                raise CommandRejectedError("INVALID_SCHEMA", f"Invalid hands.{side} block.")
            if "home" in hand and type(hand["home"]) is not bool:
                raise CommandRejectedError("INVALID_SCHEMA", f"hands.{side}.home must be a boolean.")
            for k in ("frame", "grip", "grip_at"):
                if k in hand and not isinstance(hand[k], str):
                    raise CommandRejectedError("INVALID_SCHEMA", f"Invalid hands.{side}.{k}.")
            if "grip_at" in hand and hand["grip_at"] not in ("start", "end"):
                raise CommandRejectedError("INVALID_SCHEMA", f"Strict B2 hands.{side}.grip_at must be 'start' or 'end'.")
            if "waypoints" in hand:
                wps = hand["waypoints"]
                if not isinstance(wps, list) or not 1 <= len(wps) <= 12:
                    raise CommandRejectedError("INVALID_SCHEMA", f"hands.{side}.waypoints must have 1..12 items.")
                for wp in wps:
                    if not isinstance(wp, dict) or (set(wp) - {"pos", "t_frac", "duration_s", "orientation", "palm", "quat_wxyz"}):
                        raise CommandRejectedError("INVALID_SCHEMA", f"Invalid hands.{side} waypoint fields.")
                    if not _finite_vec(wp.get("pos"), 3):
                        raise CommandRejectedError("INVALID_SCHEMA", "Strict B2 waypoint.pos must be numeric [x, y, z].")
                    for k in ("t_frac", "duration_s"):
                        if k in wp and not _finite_number(wp[k]):
                            raise CommandRejectedError("INVALID_SCHEMA", f"Invalid waypoint.{k}.")
                    if "quat_wxyz" in wp and not _finite_vec(wp["quat_wxyz"], 4):
                        raise CommandRejectedError("INVALID_SCHEMA", "Invalid waypoint.quat_wxyz.")
                    for k in ("orientation", "palm"):
                        if k in wp:
                            _validate_strict_orientation(wp[k])
    if "ankles" in motion:
        ankles = motion["ankles"]
        if not isinstance(ankles, dict) or not ankles or (set(ankles) - {"left", "right"}):
            raise CommandRejectedError("INVALID_SCHEMA", "Invalid or empty ankles block.")
        for side, wps in ankles.items():
            if not isinstance(wps, list) or not 1 <= len(wps) <= 12:
                raise CommandRejectedError("INVALID_SCHEMA", f"ankles.{side} must have 1..12 items.")
            for wp in wps:
                if not isinstance(wp, dict) or (set(wp) - {"pos", "t_frac", "duration_s", "quat_wxyz", "rpy_deg"}):
                    raise CommandRejectedError("INVALID_SCHEMA", f"Invalid ankles.{side} waypoint fields.")
                if not _finite_vec(wp.get("pos"), 3):
                    raise CommandRejectedError("INVALID_SCHEMA", "Ankle waypoint.pos must be numeric [x, y, z].")
                for k in ("t_frac", "duration_s"):
                    if k in wp and not _finite_number(wp[k]):
                        raise CommandRejectedError("INVALID_SCHEMA", f"Invalid ankle waypoint.{k}.")
                if "quat_wxyz" in wp and not _finite_vec(wp["quat_wxyz"], 4):
                    raise CommandRejectedError("INVALID_SCHEMA", "Invalid ankle waypoint.quat_wxyz.")
                if "rpy_deg" in wp and not _finite_vec(wp["rpy_deg"], 3):
                    raise CommandRejectedError("INVALID_SCHEMA", "Invalid ankle waypoint.rpy_deg.")
    # Enforce the exact same compiler/schema bounds as frozen HRD isolation._validate_sparse5
    # (e.g. base_move distance <= 5 m, torso_rpy bounds, duration_s + wait_s <= 10 s, preset enums)
    # BEFORE budget-exhausted handling so invalid commands are always rejected, never 'stopped'.
    try:
        parse_command(motion, waypoint_release=False)
    except (ValueError, TypeError) as exc:
        if isinstance(exc, CommandRejectedError):
            raise
        raise CommandRejectedError("INVALID_SCHEMA", f"Invalid strict B2 command: {exc}") from exc


def _min_jerk(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _quat_slerp_vec_wxyz(q0: np.ndarray, q1: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Vectorized unit-quaternion slerp over array u of shape (N,) -> (N, 4)."""
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    q0 = q0 / max(1e-12, float(np.linalg.norm(q0)))
    q1 = q1 / max(1e-12, float(np.linalg.norm(q1)))
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    u_col = np.asarray(u, dtype=np.float64)[:, None]
    if dot > 0.9995:
        out = (1.0 - u_col) * q0[None, :] + u_col * q1[None, :]
        return out / np.maximum(1e-12, np.linalg.norm(out, axis=-1, keepdims=True))
    theta = math.acos(min(1.0, max(-1.0, dot)))
    return (np.sin((1.0 - u_col) * theta) * q0[None, :] + np.sin(u_col * theta) * q1[None, :]) / math.sin(theta)


def _is_pure_grip_command(body, *, waypoint_release: bool = False) -> bool:
    """True iff the canonical parsed Sparse5Command only changes grip in place."""
    if not isinstance(body, (dict, Sparse5Command)):
        return False
    try:
        cmd = parse_command(body, waypoint_release=waypoint_release)
    except (ValueError, TypeError):
        return False
    if (
        cmd.base_move is not None
        or cmd.pelvis_z is not None
        or cmd.torso_rpy_deg is not None
        or cmd.ankles is not None
        or cmd.recover
        or cmd.arm_mode != "auto"
        or not cmd.hands
    ):
        return False
    return all(
        (not hand.waypoints) and (not hand.home) and (hand.grip is not None)
        for hand in cmd.hands.values()
    )


def _is_pure_release_command(body, *, waypoint_release: bool = False) -> bool:
    """True iff a pure in-place grip command only opens commanded hand(s).

    Excludes pure closing commands (power/closed/pinch/lateral) and mixed open+close
    commands so grasp closures retain exact legacy wrist-anchor behavior.
    """
    if not _is_pure_grip_command(body, waypoint_release=waypoint_release):
        return False
    cmd = parse_command(body, waypoint_release=waypoint_release)
    return all(hand.grip == "open" for hand in cmd.hands.values())


def _stationary(command, grip):
    if command.get("arm_mode", "auto") != "auto" or any(command.get(k) for k in ("base_move", "ankles", "recover")):
        return False
    hands = command.get("hands", {})
    if not isinstance(hands, dict):
        return False
    for side, hand in hands.items():
        if not isinstance(hand, dict) or hand.get("home"):
            return False
        # Reaching with a grasp or release and lifting a held object both
        # depend on the measured start, including pelvis height.
        if hand.get("waypoints") or hand.get("frame") == "pelvis":
            if hand.get("grip") is not None or grip.get(side) != "open":
                return False
    return True


def _body_command(command, capability, *, yaw_limits_deg=YAW_LIMITS_DEG):
    """Validate active perception before compiling or changing any setpoint."""
    if not isinstance(command, dict):
        raise TypeError("Expected a command object")
    body = command.copy()
    if "observe_at" in body or "pause_after_observe" in body:
        if capability != "full":
            raise ValueError("Intermediate observations are disabled")
        fractions = body.pop("observe_at", [])
        if (not isinstance(fractions, list) or len(fractions) > 4
                or not all(_finite_number(x) and 0 < x < 1 for x in fractions)):
            raise ValueError("Expected up to four observation fractions strictly between 0 and 1")
        if not isinstance(body.pop("pause_after_observe", False), bool):
            raise ValueError("Expected a boolean pause flag")
    if "gaze" not in body:
        return body
    gaze = body.pop("gaze")
    if capability == "locked":
        raise ValueError("Neck is locked")
    if not isinstance(gaze, dict) or not gaze:
        raise ValueError("Expected a nonempty gaze object")
    gaze = gaze.copy()
    frame = "O" if "target_O" in gaze else "torso"
    if gaze.pop("frame", frame) != frame:
        raise ValueError(f"Expected gaze.frame={frame} for this target")
    if "max_rate_deg_s" in gaze:
        rate = gaze.pop("max_rate_deg_s")
        if not _finite_number(rate) or not 0 < rate <= 360:
            raise ValueError("Expected 0 < gaze.max_rate_deg_s <= 360")
    if not gaze:
        raise ValueError("Set a gaze angle or target_O")
    if "target_O" in gaze:
        if capability == "angle" or gaze.keys() - {"target_O", "stabilize"}:
            raise ValueError("Invalid spatial gaze request")
        target = gaze["target_O"]
        if not isinstance(target, list) or len(target) != 3 or not all(map(_finite_number, target)):
            raise ValueError("Expected three finite coordinates in O")
        if "stabilize" in gaze and (capability == "target" or not isinstance(gaze["stabilize"], bool)):
            raise ValueError("Invalid or unavailable stabilization option")
    else:
        limits = {"pitch_deg": PITCH_LIMITS_DEG, "yaw_deg": yaw_limits_deg}
        for key, value in gaze.items():
            if key not in limits or not _finite_number(value) or not limits[key][0] <= value <= limits[key][1]:
                raise ValueError("Invalid gaze angle or field")
    return body


def _reject(exc):
    return {
        "status": "rejected",
        "reason": getattr(exc, "reason", "INVALID_SCHEMA"),
        "message": getattr(exc, "message", str(exc)),
        "details": getattr(exc, "details", {}),
    }


def _yaw(pose):
    return math.degrees(yaw_from_quat_wxyz(pose[0, 3:]))


def _errors(ref, meas, grip, frame=None):
    yaw = _yaw(ref)
    actual = _yaw(meas)
    if frame is not None:
        yaw -= math.degrees(frame.yaw_w)
        actual -= math.degrees(frame.yaw_w)
    errors = {
        "pelvis_yaw_cmd_deg": (yaw + 180) % 360 - 180,
        "pelvis_yaw_meas_deg": (actual + 180) % 360 - 180,
        "pelvis_yaw_err_deg": abs((actual - yaw + 180) % 360 - 180),
        "grip": grip.copy(),
    }
    for idx, name in [(0, "pelvis"), (2, "left_palm"), (3, "right_palm")]:
        cmd, real = ref[idx, :3], meas[idx, :3]
        field = "pelvis_pos" if idx == 0 else name
        errors[field + "_err_m"] = float(np.linalg.norm(cmd - real))
        if frame is not None:
            errors[name + "_cmd_O"] = frame.world_to_O_point(cmd).tolist()
            errors[name + "_meas_O"] = frame.world_to_O_point(real).tolist()
    return errors


class WebSimSession:
    _prefix = ""

    def _bind_robot(self, **options):
        """Bind the plant once. Mounted robots can supply an existing simulator and PD step."""
        body = BodyControl(self.world, **options)
        return mj.MjData(self.model), body, [self.model.body(b).id for b in self.spec.sparse5_bodies]

    def _policy_reference(self, window):
        """Express governed poses in the tracker skeleton. Web uses that skeleton directly."""
        return window

    def __init__(
        self,
        world: ComposedWorld | None = None,
        *,
        robot="unitree_g1",
        scene="empty_sandbox",
        hand_id="none",
        closed_chain=None,
        seed=None,
        policy_yaml=None,
        paused=True,
        legacy_dex3=False,
        neck_mode=None,
        gaze_capability: str | None = None,
        encoder_noise_std_rad: float = 0.0,
        pd_source="policy",
        effort_source="policy",
        allow_cross_robot=False,
        feedback_mode="b0",
        governor_drift_feedback: bool | None = None,
        neck_rotation_only: bool | None = None,
        strict_b2_contract: bool = False,
        sim_time_budget_s: float | None = None,
        waypoint_release: bool | None = None,
        release_mode: str | None = None,
        release_mode_variant: str | None = None,
        reference_mode: str | None = None,
        g1_plus_flow: bool | None = None,
        b2_s0_adapter: B2S0AdapterConfig | None = None,
        policy_loc_mode: str | None = None,
        policy_loc_sensor_config=None,
    ):
        if world is not None and neck_mode is not None and world.neck_mode != neck_mode:
            raise ValueError("Requested neck mode differs from the composed world")
        if b2_s0_adapter is not None:
            if not isinstance(b2_s0_adapter, B2S0AdapterConfig):
                raise TypeError(f"Expected B2S0AdapterConfig, got {type(b2_s0_adapter).__name__}")
            if feedback_mode != "b2" or not strict_b2_contract:
                raise ValueError("b2_s0_adapter requires feedback_mode='b2' and strict_b2_contract=True")
            if release_mode_variant is not None and release_mode_variant != b2_s0_adapter.release_mode_variant:
                raise ValueError("Conflicting release_mode_variant and b2_s0_adapter")
            if release_mode is not None and release_mode != b2_s0_adapter.release_mode:
                raise ValueError("Conflicting release_mode and b2_s0_adapter")
            if reference_mode is not None and reference_mode != b2_s0_adapter.reference_mode:
                raise ValueError("Conflicting reference_mode and b2_s0_adapter")
            if g1_plus_flow is not None and bool(g1_plus_flow) != b2_s0_adapter.resolved_g1_plus_flow:
                raise ValueError("Conflicting g1_plus_flow and b2_s0_adapter")
            if policy_yaml is not None and b2_s0_adapter.policy_yaml is not None:
                if Path(policy_yaml).expanduser().resolve() != Path(b2_s0_adapter.policy_yaml).expanduser().resolve():
                    raise ValueError("Conflicting policy_yaml and b2_s0_adapter.policy_yaml")
            release_mode_variant = b2_s0_adapter.release_mode_variant
            reference_mode = b2_s0_adapter.reference_mode
            g1_plus_flow = b2_s0_adapter.resolved_g1_plus_flow
            if policy_yaml is None and b2_s0_adapter.policy_yaml is not None:
                policy_yaml = b2_s0_adapter.policy_yaml
        resolved_release, resolved_variant = resolve_release_variant(
            release_mode, release_mode_variant, strict_b2_contract=strict_b2_contract
        )
        resolved_ref_mode = "baseline" if reference_mode is None else str(reference_mode)
        if resolved_ref_mode not in REFERENCE_MODES:
            raise ValueError(f"Unknown reference_mode {resolved_ref_mode!r}; expected {REFERENCE_MODES}")
        resolved_g1_plus_flow = (
            (resolved_ref_mode in ("flow", "flow_odom", "flow_palm", "flow_palm_v3", "flow_palm_v4"))
            if g1_plus_flow is None
            else bool(g1_plus_flow)
        )
        if (resolved_ref_mode != "baseline" or resolved_g1_plus_flow) and (
            feedback_mode != "b2" or not strict_b2_contract
        ):
            raise ValueError(
                "Experimental flow/preview modes (reference_mode != 'baseline' or g1_plus_flow=True) "
                "require feedback_mode='b2' and strict_b2_contract=True"
            )
        if gaze_capability is None:
            gaze_capability = "stabilize" if strict_b2_contract else "full"
        self.world = world or compose_world(
            robot, hand_id, scene, seed or 0, closed_chain,
            legacy_dex3=legacy_dex3, neck_mode=neck_mode or "neutral_pd",
            release_mode=resolved_release,
            release_mode_variant=resolved_variant,
        )
        self.release_mode = resolved_release
        self.release_mode_variant = resolved_variant
        self._release_profile = RELEASE_PROFILES[resolved_variant]
        self.reference_mode = resolved_ref_mode
        self.g1_plus_flow = resolved_g1_plus_flow
        if world is not None and hasattr(self.world.hand_controller, "set_release_mode"):
            self.world.hand_controller.set_release_mode(resolved_release, variant=resolved_variant)
        self.model = self.world.model
        self.spec = self.world.robot_spec
        self.robot = self.spec.name
        self.task_prompt = self.world.scene.default_prompt
        self.seed = self.world.seed if seed is None else seed
        self.paused = paused
        self.data, self.body, self.bids = self._bind_robot(
            pd_source=pd_source, effort_source=effort_source,
            allow_cross_robot=allow_cross_robot, neck_locked=gaze_capability == "locked",
        )
        if gaze_capability not in GAZE_CAPABILITIES:
            raise ValueError("Unknown gaze capability")
        if not _finite_number(encoder_noise_std_rad) or encoder_noise_std_rad < 0:
            raise ValueError("Expected finite nonnegative encoder noise")
        self.encoder_noise_std_rad = encoder_noise_std_rad
        self.has_neck = self.body.aux_names == ("neck_pitch_joint", "neck_yaw_joint")
        self.gaze_capability = (
            gaze_capability if self.has_neck and self.world.neck_mode == "neutral_pd" else "locked"
        )
        root = self.model.body_rootid[self.bids[0]]
        self._robot_bodies = set(np.flatnonzero(self.model.body_rootid == root))
        self.robot_geoms = self.model.body_rootid[self.model.geom_bodyid] == root
        self._same_hand_sets = tuple(getattr(self.world.hand_controller, "_fingers", {}).values())
        self.policy_yaml = Path(policy_yaml).expanduser().resolve() if policy_yaml else None
        self.policy = None

        self.tracker_sha256 = None
        self.yaml_sha256 = digest(self.policy_yaml)
        self.window = 10
        if self.policy_yaml:
            cfg = Sparse5PolicyConfig.from_yaml(self.policy_yaml)
            self.tracker_sha256 = digest(cfg.model_path)
            if cfg.control_freq_hz != 50 or tuple(cfg.sparse5_bodies) != self.spec.sparse5_bodies:
                raise ValueError("Expected 50 Hz tracker with matching Sparse5 bodies")
            self.policy = Sparse5RuntimePolicy(
                cfg,
                target_joint_names=self.spec.joint_names,
                intra_op_num_threads=1,
            )
            self.window = self.policy.W
            self.body.configure(self.policy)
        if feedback_mode not in ("b0", "b1", "b2"):
            raise ValueError("Expected feedback_mode b0, b1 or b2")
        if feedback_mode != "b0" and (
            self.robot != "unitree_g1_plus" or not self.has_neck or not self.policy or allow_cross_robot
        ):
            raise ValueError("B1/B2 require a native G1+ tracker and neck encoders")
        if strict_b2_contract and feedback_mode != "b2":
            raise ValueError("strict_b2_contract requires feedback_mode='b2'")
        enable_drift_feedback = (
            feedback_mode != "b2" if governor_drift_feedback is None else bool(governor_drift_feedback)
        )
        if strict_b2_contract and enable_drift_feedback:
            raise ValueError("strict_b2_contract requires governor_drift_feedback=False")
        use_neck_rotation_only = (
            bool(strict_b2_contract) if neck_rotation_only is None else bool(neck_rotation_only)
        )
        if strict_b2_contract and not use_neck_rotation_only:
            raise ValueError("strict_b2_contract requires neck_rotation_only=True")
        if use_neck_rotation_only and feedback_mode == "b0":
            raise ValueError("neck_rotation_only requires B1/B2 odometry")
        if strict_b2_contract and self.gaze_capability == "full":
            raise ValueError("strict_b2_contract forbids gaze_capability='full' (intermediate_observations)")
        if strict_b2_contract and bool(waypoint_release):
            raise ValueError("strict_b2_contract requires waypoint_release=False")
        if strict_b2_contract and not (self.world.hand_id == "dex3_1" and not self.world.legacy_dex3):
            raise ValueError("strict_b2_contract requires articulated dex3_1 hands for complete proprio_receipt")
        self.feedback_mode = feedback_mode
        self.strict_b2_contract = bool(strict_b2_contract)
        self.neck_rotation_only = use_neck_rotation_only
        if sim_time_budget_s is None and self.strict_b2_contract:
            self.sim_time_budget_s: float | None = 600.0
        elif sim_time_budget_s is None:
            self.sim_time_budget_s = None
        else:
            if not _finite_number(sim_time_budget_s) or float(sim_time_budget_s) <= 0:
                raise ValueError("Expected finite positive sim_time_budget_s")
            self.sim_time_budget_s = float(sim_time_budget_s)
        self._budget_max_seq: int | None = (
            None if self.sim_time_budget_s is None else round(self.sim_time_budget_s / DT) + 25
        )
        self._yaw_limits_deg = (-110.0, 110.0) if self.strict_b2_contract else YAW_LIMITS_DEG
        self.odometry = G1Odometry(self.model, self.bids, prefix=self._prefix) if feedback_mode != "b0" else None
        self._measurement_refs = bool(self.odometry is not None and not self.strict_b2_contract)
        self._camera_mount = G1_PLUS_CAMERA
        if self.odometry is not None:
            # Fixed head calibration, never the live camera transform. Some
            # benchmarks preserve their original eye during the neck upgrade.
            eye = self.model.camera(self.world.head_cam_name)
            head = self.model.body(self._prefix + "head_link").id
            if eye.bodyid[0] != head or eye.mode[0] != mj.mjtCamLight.mjCAMLIGHT_FIXED:
                raise ValueError("B1/B2 require a camera rigidly mounted on the G1+ head")
            rot = np.empty(9)
            mj.mju_quat2Mat(rot, eye.quat)
            rot = rot.reshape(3, 3)
            # Keep native replay bit-exact across the XML axes -> quaternion
            # round trip. Tiny rotation roundoff can change a clipped IK step.
            if not (np.array_equal(eye.pos, G1_PLUS_CAMERA.pos)
                    and np.allclose(rot, G1_PLUS_CAMERA.rot, atol=1e-14, rtol=0)):
                self._camera_mount = CameraMount(eye.pos.copy(), rot)
        low, high = np.degrees(self.model.joint(self._prefix + "waist_pitch_joint").range)
        allow_waypoint_release = (
            bool(self.odometry is not None and self.world.hand_id != "none" and not self.strict_b2_contract)
            if waypoint_release is None
            else bool(waypoint_release)
        )
        self.preview = None
        if self.reference_mode != "baseline":
            if self.robot != "unitree_g1_plus" or self.window != 10:
                raise ValueError("Flow requires unitree_g1_plus with a 10-tick Sparse5 preview")
            self.preview = build_g1_plus_preview(
                self.model,
                self.bids,
                self.body.q,
                reference_mode=self.reference_mode,
                window=self.window,
            )
        self.global_fb = None
        self.loc_feed = None
        if b2_s0_adapter is not None and getattr(b2_s0_adapter, "global_feedback", None) is not None:
            if self.robot != "unitree_g1_plus" or self.window != 10:
                raise ValueError("global_feedback requires unitree_g1_plus with a 10-tick Sparse5 preview")
            from s0_bridge.agent_api.global_feedback import build_global_feedback, build_localization_feed

            self.global_fb = build_global_feedback(
                self.model,
                self.bids,
                self.body.q,
                config=b2_s0_adapter.global_feedback,
            )
            self.loc_feed = build_localization_feed(b2_s0_adapter.global_feedback)
        self.loc_estimator = None
        self.policy_loc_feed = None
        self._effective_policy_loc_mode: str | None = None
        if self.policy is not None and getattr(self.policy, "expects_global_loc", False):
            from s0_bridge.runtime.route_b_adapter import build_policy_loc_estimator

            if policy_loc_mode is not None:
                pl_mode = str(policy_loc_mode)
                pl_cfg = policy_loc_sensor_config
            elif b2_s0_adapter is not None and hasattr(b2_s0_adapter, "policy_loc_mode"):
                pl_mode = str(b2_s0_adapter.policy_loc_mode)
                pl_cfg = b2_s0_adapter.policy_loc_sensor_config
            else:
                pl_mode = "superodom_nominal"
                pl_cfg = None
            self._effective_policy_loc_mode = pl_mode
            self.loc_estimator, self.policy_loc_feed = build_policy_loc_estimator(
                self.model,
                self.bids,
                self.body.q,
                policy_loc_mode=pl_mode,
                config=pl_cfg,
            )
        self._episode_world_frame = None
        self._last_policy_target = None
        self._gfb_tick_anchors: dict[int, tuple[np.ndarray | None, np.ndarray]] = {}
        self._loc_tick_anchors: dict[int, tuple[np.ndarray | None, np.ndarray]] = {}
        self._replay_has_exposure_anchor = False
        self._adapter_config = (
            b2_s0_adapter
            if b2_s0_adapter is not None
            else B2S0AdapterConfig(
                release_mode_variant=self.release_mode_variant,
                reference_mode=self.reference_mode,
                g1_plus_flow=self.g1_plus_flow,
                policy_yaml=str(self.policy_yaml) if self.policy_yaml is not None else None,
            )
        )
        self._adapter_manifest = (
            self._adapter_config.manifest_metadata(policy_yaml_override=self.policy_yaml)
            if self.policy_yaml is not None
            else None
        )
        self.compiler = OnlineSparse5Compiler(
            waist_pitch_bounds_deg=(max(-15.0, float(low)), min(45.0, float(high))),
            g1_plus_motion=feedback_mode == "b2" and not self.g1_plus_flow,
            g1_plus_flow=self.g1_plus_flow,
            g1_plus_flow_stance=self.reference_mode == "flow_palm_v2",
            g1_plus_flow_turn_preserve=self.reference_mode == "flow_palm_v3",
            g1_plus_flow_diag_preserve=self.reference_mode == "flow_palm_v4",
            enable_com_balance=feedback_mode == "b2",
            waypoint_release=allow_waypoint_release,
        )
        self.grip_modes = () if self.world.hand_id == "none" else ("open", "closed", "power", "pinch")
        self.governor = AgentCommandGovernor(
            GovernorConfig(
                window_steps=self.window,
                drift_kp=0.5,
                drift_vmax=0.25,
                walking_forward_kp=3.0 if feedback_mode == "b2" else None,
                arm_reach_m=0.72 * self.spec.morphology.height_m / 1.29,
                max_lin_vel_mps=2.5,
                max_ang_vel_radps=8.0,
                enable_drift_feedback=enable_drift_feedback,
            )
        )
        # Use the same virtual grasp centers as the G1 B1 command set. No added mass.
        self.hand_spec = None
        self.dex3_pocket = self.world.hand_id == "dex3_1" and not self.world.legacy_dex3
        if self.dex3_pocket and self.odometry is not None:
            self.grip_modes += ("lateral",)
        if self.dex3_pocket or (self.world.hand_id == "none" and self.robot in ("unitree_g1", "unitree_g1_plus")):
            from harness.env_adapter import DEX3_GRASP_POCKET_IN_WRIST

            # The training virtual_palm site stays inside the hand. The DSL and its
            # observations instead refer to the center of an enclosed object.
            pocket = DEX3_GRASP_POCKET_IN_WRIST["left"]
            self.hand_spec = {"palm_offset_m": pocket["pos"], "palm_quat_wxyz": pocket["quat"]}
        elif self.world.hand_id != "none":
            mount = self.world.hand_controller.hand.supported_robots[self.robot]
            self.hand_spec = {
                "palm_offset_m": mount["palm_offset_left"],
                "palm_quat_wxyz": mount["palm_quat_wxyz"],
            }
        self._renderer = None
        self._requests = queue.Queue()
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._cancel = threading.Event()
        self._obs_count = 0
        self._reset(self.seed)
        self._thread = threading.Thread(target=self._owner, daemon=True, name="web-sim")
        self._thread.start()

    @property
    def adapter_manifest(self):
        """Private S0/adapter provenance manifest; never exposed in public B2 observations."""
        return None if self._adapter_manifest is None else dict(self._adapter_manifest)

    @property
    def runtime_meta(self):
        """Truthful live runtime certification metadata; never edited post-hoc."""
        return {
            "obs_audit_mode": self.feedback_mode.upper(),
            "governor_drift_feedback": bool(self.governor.cfg.enable_drift_feedback),
            "neck_world_stabilize": bool(
                self.gaze_capability in ("stabilize", "full") and not self.neck_rotation_only
            ),
            "privileged_receipt_fields_stripped": bool(self.feedback_mode in ("b1", "b2")),
        }

    @property
    def agent_prompt_options(self):
        timing = (
            "Physics pauses between calls."
            if self.paused
            else "Physics continues at 50 Hz while you think. Observe again before acting on old coordinates."
        )
        if self.feedback_mode == "b2" and self.dex3_pocket:
            timing += (
                ' To raise a held object as you stand, specify pelvis_z and repeat the current grip on each '
                'carrying hand with frame="pelvis" and no waypoints. This keeps each palm offset relative to '
                'the pelvis. Omit the hand to keep its contact height. When rising or backing away after '
                'release, set home=true on empty hands once they are clear of obstacles. '
                'If a pull would end beside or behind the hip, check for clear ground behind you. '
                'A small backward base_move during the pull can keep the target in front. '
                'Keep the held target in frame="O" and follow its path.'
            )
        return dict(
            robot=self.robot,
            hand_id=self.world.hand_id,
            grip_modes=self.grip_modes,
            dex3_pocket=self.dex3_pocket,
            camera=self.world.head_cam_name,
            camera_tilt_deg=(
                round(math.degrees(math.asin(float(self._camera_mount.rot[2, 2]))), 2)
                if self.has_neck else HEAD_TILT_DEG
            ),
            gaze_capability=self.gaze_capability,
            measurement_refs=self._measurement_refs,
            waypoint_release=self.compiler.waypoint_release,
            yaw_limits_deg=self._yaw_limits_deg,
            strict_b2_contract=self.strict_b2_contract,
            pitch_bounds_deg=self.compiler.waist_pitch_bounds_deg,
            pelvis_bounds_m=pelvis_z_bounds(self.spec.morphology.height_m),
            timing=(
                f"{timing} Omitted arm and torso targets can persist. For a stationary reach, "
                "step closer first, keep the unused arm at home and avoid holding both arms "
                "extended while crouched or leaning. Return upright before a long hold."
            ),
        )

    def _tick_deadline(self, due, now):
        # Allow one physics substep of wake-up jitter without moving the 50 Hz
        # clock. After a longer stall, start a fresh interval at this tick.
        return now if now - due > self.model.opt.timestep else due

    def _budget_exhausted(self):
        """Enforce finite episode physics budget when configured (default 600 s in strict B2)."""
        return self._budget_max_seq is not None and self._seq >= self._budget_max_seq

    def _owner(self):
        deadline = time.monotonic() + DT
        try:
            while not self._closed.is_set():
                now = time.monotonic()
                running = not self.paused and not self.fell and not self._budget_exhausted()
                overdue = running and now >= deadline
                if overdue:
                    if self.feedback_mode == "b2":
                        deadline = self._tick_deadline(deadline, now)
                    self._idle()
                    deadline = max(deadline + DT, time.monotonic())
                timeout = (
                    0.0
                    if overdue
                    else (max(0.0, deadline - now) if running else None)
                )
                try:
                    request = self._requests.get(timeout=timeout)
                except queue.Empty:
                    continue
                if request is None:
                    return
                fn, result = request
                try:
                    before = len(self.history)
                    was_paused = self.paused
                    self._next_tick = deadline
                    value = fn()
                    if self._next_tick != deadline:
                        # A paced B2 request already accounts for its last interval.
                        deadline = self._next_tick
                    elif before != len(self.history) or (was_paused and not self.paused):
                        deadline = time.monotonic() + DT
                    result.set_result(value)
                except Exception as exc:  # noqa: BLE001 - propagate the original exception to the caller
                    result.set_exception(exc)
        finally:
            # A failed idle tick must never leave an RPC blocked on an orphaned Future.
            with self._lock:
                self._closed.set()
                while not self._requests.empty():
                    pending = self._requests.get_nowait()
                    if pending is not None:
                        pending[1].set_exception(RuntimeError("Simulation owner stopped"))
            if self._renderer is not None:
                self._renderer.close()

    def _call(self, fn):
        result = Future()
        with self._lock:
            if self._closed.is_set() or not self._thread.is_alive():
                raise RuntimeError("Session closed")
            self._requests.put((fn, result))
        return result.result()

    def close(self):
        with self._lock:
            self._closed.set()
            self._requests.put(None)
        self._thread.join()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def cancel(self) -> None:
        """Interrupt the owner directly, even while execute is blocking its queue."""
        self._cancel.set()

    def clear_cancel(self) -> None:
        self._cancel.clear()

    def set_paused(self, paused: bool, *, warm_camera: bool = False) -> None:
        """Change the clock on its owner thread. Prepare RGB-D before a live camera run."""

        def _apply() -> None:
            if warm_camera and self.paused and not paused and self._renderer is None:
                # Upload meshes and initialize both render passes before the first
                # deadline. Do not issue an exposure ID or sample encoder noise.
                self._render_camera()
            self.paused = bool(paused)

        self._call(_apply)

    def reset(self, seed=None):
        return self._call(lambda: self._reset(self.seed if seed is None else seed))

    def _measure(self):
        """Simulator evidence for independent evaluation, never a B2 control input."""
        return np.column_stack((self.data.xpos[self.bids], self.data.xquat[self.bids]))

    def _update_measurements(self):
        self.sparse5_meas = self._measure()
        if self.odometry is not None:
            self._estimated = self.odometry.update(self.data.qpos[self.odometry.encoders])

    @property
    def _control_pose(self):
        return self._estimated if self.feedback_mode == "b2" else self.sparse5_meas

    def _torso(self, *, observation=False):
        if self.odometry is not None and (observation or self.feedback_mode == "b2"):
            return self._estimated[1, :3], self.odometry.body_rotation(self.bids[1])
        torso = self.data.body(self.bids[1])
        return torso.xpos, torso.xmat.reshape(3, 3)

    def _gaze_target(self, point, *, first):
        """Reproject a stationary point into the current torso frame, or latch rotation-only ray."""
        if self.neck_rotation_only and self.odometry is not None:
            rot = self.odometry.body_rotation(self.bids[1])
            if first:
                self._ray = point - (self._control_pose[1, :3] + rot @ PITCH_ORIGIN)
            return PITCH_ORIGIN + rot.T @ self._ray
        pos, rot = self._torso()
        return rot.T @ (point - pos)

    def _judge_frame(self):
        """Offline scoring only. Freeze the physical target at exposure, never at arrival."""
        return se2_from_pelvis(self.sparse5_meas[0, :3], self.sparse5_meas[0, 3:])

    def _anchor_judge(self, frame, physical):
        # The fixed transform lets the judge score odometric references in world
        # coordinates. It must never be applied to the policy or its references.
        rotation = ObsFrameO(np.zeros(3), physical.yaw_w - frame.yaw_w)
        self._judge_transform = ObsFrameO(
            physical.origin_w - rotation.O_to_world_vec(frame.origin_w), rotation.yaw_w
        )

    def judge_reference(self, ref):
        if self.feedback_mode != "b2":
            return ref
        pos, quat = self._judge_transform.O_to_world_pose(ref[:, :3], ref[:, 3:])
        return np.column_stack((pos, quat))

    def _reset(self, seed):
        # Clear prior cancellation only once the owner actually begins resetting.
        self._cancel.clear()
        self.seed = seed
        self.body.reset(self.data, seed)
        self._encoder_rng = np.random.default_rng(seed)
        self._gaze = GazeController()
        self._gaze_mode = "locked" if self.gaze_capability == "locked" else "angles"
        self.history = []
        self.commands = []
        self.frames = []
        self._obs: dict[str, _Exposure] = {}
        self.latest_observation_id = None
        self.fell = False
        self.idle_ticks = 0
        self.idle_pelvis_drift_m = self.idle_palm_drift_m = 0.0
        self._idle_start = None
        self.idle_grip_drop = False
        self._touch_history = {side: deque(maxlen=10) for side in SIDES}
        self._last_touch_loss = np.full(2, -1.0)
        self.drift_windows = {}
        self.grip = dict.fromkeys(SIDES, "open")
        self._grip_change = dict.fromkeys(SIDES, 0)
        self._anchor = None
        self._continue_posture = False
        self._ray = np.zeros(3)
        self._seq = 0
        if self.preview is not None:
            self.preview.reset()
        if self.global_fb is not None:
            self.global_fb.reset(seed=seed)
        if self.loc_feed is not None:
            self.loc_feed.reset(seed=seed)
        if self.loc_estimator is not None:
            self.loc_estimator.reset(seed=seed)
        if self.policy_loc_feed is not None:
            self.policy_loc_feed.reset(seed=seed)
        self._gfb_tick_anchors = {}
        self._loc_tick_anchors = {}
        self._replay_has_exposure_anchor = False
        self._last_policy_target = None
        if self.policy:
            self.policy.reset()
            self.policy.activate()
        if self.odometry is not None:
            self.odometry.reset()
        self._update_measurements()
        self.sparse5_ref = self._control_pose.astype(np.float32)
        self.governor.reset(self.sparse5_ref, now_s=self.data.time)
        for _ in range(25):
            if self._closed.is_set():
                break
            self._tick(self._hold(), settle=True)
        self.sparse5_ref = self._control_pose.astype(np.float32)
        self.governor.reset(self.sparse5_ref, now_s=self.data.time)
        self._initial_qpos = self.data.qpos.copy()
        self._initial_qvel = self.data.qvel.copy()
        start = self._start()
        if self.feedback_mode == "b2":
            self._anchor_judge(start.obs_frame, self._judge_frame())
            # Use exact reset-aligned heading (`self._judge_transform.yaw_w`) so sensor XY
            # shares the exact initial heading of `G1Odometry` with zero post-settle yaw skew.
            self._episode_world_frame = ObsFrameO(
                self.sparse5_meas[0, :3].copy(), float(self._judge_transform.yaw_w)
            )
        else:
            self._episode_world_frame = se2_from_pelvis(self.sparse5_meas[0, :3], self.sparse5_meas[0, 3:])
        self._offsets = [start.palm_offset_for_side(s) for s in SIDES]
        if self.preview is not None and self.preview.palm_feedback:
            self.preview.set_palm_offsets(self._offsets)
        if self.global_fb is not None:
            self.global_fb.set_palm_offsets(self._offsets)
            self.global_fb.reset(seed=seed)
        if self.loc_feed is not None:
            self.loc_feed.reset(seed=seed)
        if self.loc_estimator is not None:
            self.loc_estimator.reset(seed=seed)
        if self.policy_loc_feed is not None:
            self.policy_loc_feed.reset(seed=seed)
        self._clock_origin = time.monotonic()
        self._publish(0.0, False)
        if self.global_fb is not None:
            self._gfb_tick_anchors[0] = (self.global_fb.fused_pos_xy, self._control_pose[0, :2].copy())
        if self.loc_estimator is not None:
            self._loc_tick_anchors[0] = (self.loc_estimator.fused_pos_xy, self._control_pose[0, :2].copy())

    def _start(self, frame=None, *, observation=False):
        pose = self._estimated if observation and self.odometry is not None else self._control_pose
        pos, quat = pose[:, :3], pose[:, 3:]
        start = OnlineStartState.from_world(self.robot, pos, quat, hand_spec=self.hand_spec)
        if frame is not None:
            if (
                np.linalg.norm(frame.origin_w - start.obs_frame.origin_w) > 0.1
                or abs((math.degrees(frame.yaw_w - start.obs_frame.yaw_w) + 180) % 360 - 180) > 10
            ):
                raise CommandRejectedError("OBSERVATION_STALE", "Pelvis moved. Observe again.")
            start.obs_frame = frame
            start.sparse5_pos_O, start.sparse5_quat_O = frame.world_to_O_pose(pos, quat)
        return start

    def _palms(self, pose):
        result = pose.astype(float, copy=True)
        for i, offset in enumerate(self._offsets, 2):
            result[i, :3], result[i, 3:] = wrist_to_palm_pose(pose[i, :3], pose[i, 3:], *offset)
        return result

    def _hold_pose(self):
        if self.preview is not None and self.preview.landing is not None:
            pose = self.preview.previous[0].copy()
            if self.preview.palm_feedback and np.any(self.preview.origin_shift):
                pose[:, :2] -= self.preview.origin_shift
            return pose
        return self.sparse5_ref

    def _hold(self):
        return np.repeat(self._hold_pose()[None], self.window + 1, axis=0)

    def _hold_cancelled_step(self, command):
        """Choose a supported idle target from the last command actually sent.

        A surprise stop has no braking horizon. Lower the swing foot in place
        and reduce the pelvis offset over the new support. Let the regular
        governor limit the transition, without advancing time or the grip plan.
        """
        ref = self.sparse5_ref.copy()
        feet = ref[4:]
        shift = 0.5 * (feet[:, :2].mean(axis=0) - ref[0, :2])
        ref[:2, :2] += shift
        for idx, side in enumerate(SIDES, 2):
            hand = command.get("hands", {}).get(side, {})
            if not hand.get("waypoints") or hand.get("frame", "O") != "O":
                ref[idx, :2] += shift
        high = feet[np.argmax(feet[:, 2])]
        floor = feet[:, 2].min()
        if high[2] > floor + 0.001:
            high[2] = floor
            high[3:] = quat_from_yaw(yaw_from_quat_wxyz(high[3:]))
        self.sparse5_ref = ref

    def _idle(self):
        if self._idle_start is None:
            self._idle_start = self._palms(self.sparse5_meas)
        self.idle_ticks += 1
        if self.preview is None and self.global_fb is None and self.loc_estimator is None:
            self._tick(self._hold())
        else:
            self._tick(self._hold(), idle=True)
        drift = np.linalg.norm((self._palms(self.sparse5_meas) - self._idle_start)[:, :3], axis=1)
        self.idle_pelvis_drift_m = max(self.idle_pelvis_drift_m, float(drift[0]))
        self.idle_palm_drift_m = max(self.idle_palm_drift_m, float(max(drift[2:4])))

        # Project measured finger closure onto the requested preset, as in the B1 hold gate.
        for side, mode in self.grip.items():
            if self.world.hand_id == "none" or mode == "open":
                continue
            if self._seq - self._grip_change[side] < 25:
                continue
            preset = {"closed": "close", "power": "power_grasp"}.get(mode, mode)
            target = self.world.hand_controller.hand.presets[preset][side]
            angles = np.array([self.data.joint(self._prefix + name).qpos[0] for name in target])
            desired = np.array(list(target.values()))
            if angles @ desired < 0.35 * (desired @ desired):
                self.idle_grip_drop = True
        if self.idle_ticks in (1500, 3000):
            self.drift_windows[self.idle_ticks // 50] = (
                self.idle_pelvis_drift_m,
                self.idle_palm_drift_m,
            )

    def _monitor_finger_contact(self):
        """Operator-only tactile warning. A loss of contact does not prove a drop."""
        for index, side in enumerate(SIDES):
            history = self._touch_history[side]
            if self.grip[side] == "open":
                history.clear()
                continue
            force = self.world.hand_controller.get_finger_contact_force(
                self.data, side, exclude_body_ids=self._robot_bodies
            )
            history.append(force > 0.1)
            # Require 100 ms of sustained pressure followed by 100 ms without it.
            if self._idle_start is not None and list(history) == [True] * 5 + [False] * 5:
                self._last_touch_loss[index] = self.data.time - 4 * DT

    def _tick(self, window, settle=False, *, idle=False):
        d, b = self.data, self.body
        self.sparse5_ref = window[0].copy()
        pose = self._control_pose
        nominal_window = window
        if self.preview is not None and not settle:
            window = self.preview.condition(window, d.qpos[b.q], pose[0, 3:], idle=idle)
        elif self._anchor is not None:
            window = self._anchor.apply(window, pose)
        if self.global_fb is not None and self.loc_feed is not None and not settle:
            ep_frame = self._episode_world_frame
            true_p_o = (
                ep_frame.world_to_O_point(self.sparse5_meas[0, :3])
                if ep_frame is not None
                else self.sparse5_meas[0, :3].copy()
            )
            neck_yaw = float(d.qpos[b.aux_q[1]]) if len(b.aux_q) >= 2 else 0.0
            pkt = self.loc_feed.step(
                true_p_o,
                neck_yaw_rad=neck_yaw,
                sim_time_s=float(d.time),
            )
            window = self.global_fb.condition(
                window,
                d.qpos[b.q],
                pose[0, 3:],
                idle=idle,
                loc_packet=pkt,
                sim_time_s=float(d.time),
                q_des_prev=self._last_policy_target,
                nominal_window=nominal_window,
            )
        self._seq += 1
        self.governor.ingest(
            Sparse5Frame(window[0], d.time, self._seq, future_keypoints=window),
            now_s=d.time,
        )
        xy = None if self.preview is not None else pose[0, :2]
        governed = self.governor.step(xy, now_s=d.time)
        if self.policy:
            if self.feedback_mode == "b2":
                gyro = self.odometry.angular_velocity(d.sensor(self._prefix + "imu-pelvis-angular-velocity").data)
            else:
                gyro = d.qvel[3:6]
            pol_ref = self._policy_reference(governed)
            global_loc = None
            if self.loc_estimator is not None and self.policy_loc_feed is not None:
                if settle:
                    global_loc = np.zeros(9, dtype=np.float32)
                    global_loc[0:3] = pol_ref[0, 0, :3].astype(np.float32)
                    global_loc[7] = 0.0
                    global_loc[8] = 1.0
                else:
                    ep_frame = self._episode_world_frame
                    true_p_o = (
                        ep_frame.world_to_O_point(self.sparse5_meas[0, :3])
                        if ep_frame is not None
                        else self.sparse5_meas[0, :3].copy()
                    )
                    neck_yaw = float(d.qpos[b.aux_q[1]]) if len(b.aux_q) >= 2 else 0.0
                    pkt = self.policy_loc_feed.step(
                        true_p_o,
                        neck_yaw_rad=neck_yaw,
                        sim_time_s=float(d.time),
                    )
                    yaw_off = (
                        float(ep_frame.yaw_w)
                        if (self.feedback_mode == "b0" and ep_frame is not None)
                        else 0.0
                    )
                    global_loc = self.loc_estimator.step(
                        d.qpos[b.q],
                        pose[0, 3:],
                        pol_ref[0, 0, :3],
                        loc_packet=pkt,
                        sim_time_s=float(d.time),
                        frame_yaw_offset_rad=yaw_off,
                    )
            target, _ = self.policy.step(
                d.qpos[b.q],
                d.qvel[b.v],
                pose[0, 3:],
                gyro,
                pol_ref,
                global_loc=global_loc,
                input_in_target_order=True,
            )
            self._last_policy_target = np.asarray(target, dtype=np.float64).copy()
        else:
            target = b.standing_target(d)
        if self.gaze_capability != "locked":
            b.aux_target[:] = self._gaze.step(DT)
        sat = b.step(d, target, self.grip, odometry=self.odometry)
        if self.feedback_mode == "b2":
            # The simulator can auto-reset on invalid dynamics. Reject that
            # rollout before sampling encoders. A solver fault is neither a
            # fall label for the agent nor a valid reset for dead reckoning.
            if np.any(d.warning.number[mj.mjtWarning.mjWARN_BADQPOS:mj.mjtWarning.mjWARN_BADCTRL + 1]):
                self._closed.set()
                raise FloatingPointError("Invalid MuJoCo state or control during B2 rollout")
        self._update_measurements()
        root = self._control_pose[0]
        if self.feedback_mode == "b2":
            upright = 1 - 2 * (root[4] ** 2 + root[5] ** 2)
            finite = np.isfinite(self._control_pose).all()
        else:
            upright = d.xmat[self.bids[0], 8]
            finite = np.isfinite(d.qpos).all() and not d.warning.number[mj.mjtWarning.mjWARN_BADQACC]
        self.fell |= bool(
            root[2] < 0.45 * self.spec.morphology.standing_pelvis_z_m
            or upright < 0.5
            or not finite
        )
        if settle:
            return
        if self.dex3_pocket:
            self._monitor_finger_contact()
        collision = False
        for c in d.contact:
            if c.dist >= -0.005 or not self.robot_geoms[c.geom].all():
                continue
            b1, b2 = int(self.model.geom_bodyid[c.geom1]), int(self.model.geom_bodyid[c.geom2])
            # Exclude empty-fist contacts between fingers of the same hand; keep hand-to-body & cross-hand.
            if any(b1 in hand_set and b2 in hand_set for hand_set in self._same_hand_sets):
                continue
            collision = True
            break
        self.history.append({**self.world.scene.sample(self.model, d), "fell": self.fell})
        self._publish(sat, collision)
        self.frames.append(self.snapshot)
        if self.global_fb is not None:
            self._gfb_tick_anchors[len(self.frames)] = (
                self.global_fb.fused_pos_xy,
                self._control_pose[0, :2].copy(),
            )
        if self.loc_estimator is not None:
            self._loc_tick_anchors[len(self.frames)] = (
                self.loc_estimator.fused_pos_xy,
                self._control_pose[0, :2].copy(),
            )

    def _publish(self, sat, collision):
        d = self.data
        target = self.judge_reference(self.sparse5_ref)
        self.snapshot = {
            "sim_time_s": float(d.time),
            "clock_paused": self.paused,
            "wall_elapsed_s": time.monotonic() - self._clock_origin,
            "qpos": d.qpos.copy(),
            "qvel": d.qvel.copy(),
            "sparse5_ref_pos": self.sparse5_ref[:, :3],
            "sparse5_ref_quat": self.sparse5_ref[:, 3:],
            "sparse5_meas_pos": self.sparse5_meas[:, :3],
            "sparse5_meas_quat": self.sparse5_meas[:, 3:],
            "ctrl": d.ctrl.copy(),
            "torque_sat": sat,
            "self_coll": collision,
            "torque_sat_pct": float(sat * 100),
            "self_coll_pct": float(collision * 100),
            "cmd_vs_measured": _errors(
                self._palms(target), self._palms(self.sparse5_meas), self.grip
            ),
            "idle_ticks": self.idle_ticks,
            "idle_touch_loss_s": self._last_touch_loss.copy(),
            "fell": self.fell,
        }

    def _resolve(self, command, observation_id):
        if self.odometry is None:
            return command, {}
        exposure = self._obs.get(observation_id)
        current = exposure and observation_id == self.latest_observation_id

        def measure(xy):
            from harness.env_adapter import perceive_points_in_O

            point = perceive_points_in_O(exposure.depth, [xy], **exposure.camera)[0]
            if not point["valid"]:
                raise CommandRejectedError("INVALID_DEPTH", "No surface near this pixel. Choose another point.")
            return point["pos_O"]

        numeric, points = resolve_measured_waypoints(
            command, exposure.points if current else {}, observation_id=observation_id,
            measure=measure if current else None,
        )
        if not self._measurement_refs and points:
            raise CommandRejectedError("INVALID_SCHEMA", "Use numeric coordinates from the last observation.")
        return numeric, points

    def _check_points(self, exposure, points):
        """Veto a vanished surface after a live wait using only the head depth camera.

        The target remains the rounded public measurement. A new depth sample
        cannot silently move it. This detects occlusions, not object identity.
        """
        if exposure.tick == self._seq:
            return
        from harness.env_adapter import camera_intrinsics

        self._renderer.enable_depth_rendering()
        try:
            self._renderer.update_scene(self.data, camera=self.world.head_cam_name)
            depth = self._renderer.render()
        finally:
            self._renderer.disable_depth_rendering()
        height, width = depth.shape
        fx, fy, cx, cy = camera_intrinsics(width, height, exposure.camera["fovy_deg"])
        origin, rotation = camera_pose(*self.data.qpos[self.body.aux_q], mount=self._camera_mount)
        torso, axes = self._torso(observation=True)
        for point in points.values():
            target = exposure.camera["obs_frame"].O_to_world_point(point)
            x, y, z = rotation.T @ (axes.T @ (target - torso) - origin)
            if z < -0.05:
                u, v = round(cx - fx * x / z), round(cy + fy * y / z)
                if 2 <= u < width - 2 and 2 <= v < height - 2:
                    patch = depth[v - 2:v + 3, u - 2:u + 3]
                    if abs(float(np.median(patch)) + z) <= 0.025:
                        continue
            raise CommandRejectedError("STALE_MEASUREMENT", "Surface changed or out of view. Measure again.")

    def _smooth_pure_grip_trajectory(self, traj, body, start):
        """Rewrite a pure-grip trajectory smoothly from post-anchor governed pose to compiled rest.

        Runs BEFORE `control_intervals(stop)` so exact motion/wait counts, finger_schedule,
        observe_at / pause_after_observe truncation, compiler speed limits, auto_slow stretching,
        spherical wrist reachability, and both O-frame and W-frame coordinates stay 100% consistent.
        Pure / side-effect free (never mutates self._anchor).
        """
        comp = self.compiler
        fps = float(comp.fps)
        cmd = parse_command(body, waypoint_release=comp.waypoint_release)
        use_auto_slow = comp.auto_slow if cmd.auto_slow is None else bool(cmd.auto_slow)
        p0_w = self.governor._last_safe_frame.astype(np.float64).copy()
        if self.preview is not None and self.preview.palm_feedback and np.any(self.preview.origin_shift):
            p0_w[:, :2] -= self.preview.origin_shift
        p1_pos_w = traj.sparse5_pos_W[-1].astype(np.float64)
        p1_quat_w = traj.sparse5_quat_W[-1].astype(np.float64)
        n_wait = int(round(cmd.wait_s * fps)) if cmd.wait_s > 0.0 else 0
        wait_dur_s = n_wait / fps
        n_motion = max(2, len(traj.sparse5_pos_W) - n_wait)
        motion_dur_s = (n_motion - 1) / fps
        max_motion_dur = comp.max_duration_s - wait_dur_s
        stretched = bool(traj.notes.get("stretched", False))
        stretched_duration_s = traj.notes.get("stretched_duration_s")

        for _iter in range(7):
            u = np.linspace(0.0, 1.0, n_motion, dtype=np.float64)
            s_u = _min_jerk(u)
            pos_m_w = np.empty((n_motion, 6, 3), dtype=np.float64)
            quat_m_w = np.empty((n_motion, 6, 4), dtype=np.float64)
            for idx in range(6):
                pos_m_w[:, idx, :] = p0_w[idx, :3][None, :] + s_u[:, None] * (p1_pos_w[idx] - p0_w[idx, :3])[None, :]
                quat_m_w[:, idx, :] = _quat_slerp_vec_wxyz(p0_w[idx, 3:], p1_quat_w[idx], s_u)
            quat_m_w = quat_continuity_wxyz(quat_m_w)
            pos_m_O, quat_m_O = start.obs_frame.world_to_O_pose(pos_m_w, quat_m_w)
            quat_m_O = quat_continuity_wxyz(quat_m_O)

            speeds, _, _ = _measure_peak_speeds(pos_m_O, quat_m_O, cmd, fps)
            # Enforce BOTH pelvis-relative (from _measure_peak_speeds) AND world-frame wrist speeds.
            for w_idx in (2, 3):
                w_lin_w = float(np.linalg.norm(np.diff(pos_m_O[:, w_idx], axis=0), axis=-1).max() * fps)
                w_ang_w = float(quat_angle_rad(quat_m_O[:-1, w_idx], quat_m_O[1:, w_idx]).max() * fps)
                speeds["max_wrist_speed_mps"] = max(speeds["max_wrist_speed_mps"], w_lin_w)
                speeds["max_wrist_ang_speed_radps"] = max(speeds["max_wrist_ang_speed_radps"], w_ang_w)

            ratio = max(
                speeds["max_wrist_speed_mps"] / max(comp.max_wrist_speed_mps, 1e-6),
                speeds["max_wrist_ang_speed_radps"] / max(comp.max_wrist_ang_speed_radps, 1e-6),
                speeds["max_base_speed_mps"] / max(comp.max_base_speed_mps, 1e-6),
                speeds["max_base_yaw_speed_radps"] / max(comp.max_base_yaw_speed_radps, 1e-6),
                speeds["max_ankle_speed_mps"] / max(comp.max_ankle_speed_mps, 1e-6),
            )
            if ratio <= 1.0 + 1e-3:
                break

            raw_needed = motion_dur_s * ratio
            needed_dur = max(motion_dur_s, raw_needed * 1.03)
            if needed_dur > max_motion_dur + 1e-6 and raw_needed <= max_motion_dur + 1e-6:
                needed_dur = max_motion_dur
            if not use_auto_slow or _iter == 6 or needed_dur > max_motion_dur + 1e-6:
                raise CommandRejectedError(
                    "SPEED_LIMIT",
                    f"Pure-grip smooth transition exceeds compiler velocity limits ("
                    f"wrist={speeds['max_wrist_speed_mps']:.2f}/{comp.max_wrist_speed_mps:.2f} m/s, "
                    f"wrist_ang={speeds['max_wrist_ang_speed_radps']:.2f}/{comp.max_wrist_ang_speed_radps:.2f} rad/s, "
                    f"base={speeds['max_base_speed_mps']:.2f}/{comp.max_base_speed_mps:.2f} m/s, "
                    f"base_yaw={speeds['max_base_yaw_speed_radps']:.2f}/{comp.max_base_yaw_speed_radps:.2f} rad/s, "
                    f"ankle={speeds['max_ankle_speed_mps']:.2f}/{comp.max_ankle_speed_mps:.2f} m/s; "
                    f"needs {needed_dur:.2f} s, budget={max_motion_dur:.2f} s, auto_slow={use_auto_slow}).",
                    {
                        **{k: round(v, 4) for k, v in speeds.items()},
                        "needed_duration_s": round(needed_dur, 4),
                        "max_motion_dur_s": round(max_motion_dur, 4),
                        "auto_slow": use_auto_slow,
                    },
                )
            n_motion = max(n_motion + 1, int(math.ceil(needed_dur * fps)) + 1)
            if (n_motion - 1) / fps > max_motion_dur + 1e-6:
                n_motion = max(2, int(math.floor(max_motion_dur * fps + 1e-6)) + 1)
            motion_dur_s = (n_motion - 1) / fps
            stretched = True
            stretched_duration_s = round(motion_dur_s, 4)

        if motion_dur_s + wait_dur_s > comp.max_duration_s + 1e-6:
            raise CommandRejectedError(
                "DURATION_LIMIT",
                f"Compiled duration {motion_dur_s + wait_dur_s:.2f} s exceeds max_duration_s={comp.max_duration_s:.2f} s.",
                {"motion_duration_s": round(motion_dur_s, 4), "wait_s": round(wait_dur_s, 4), "max_duration_s": round(comp.max_duration_s, 4)},
            )

        # Validate spherical arm reachability for BOTH rewritten wrists along the smoothed path
        # (allow existing pre-anchor start offset without letting smoothing move either wrist further beyond max_reach).
        prof = start.profile
        max_reach = wrist_reach_limit(prof)
        torso_pos = pos_m_O[:, 1]
        torso_quat = quat_m_O[:, 1]
        for side, w_idx in (("left", 2), ("right", 3)):
            sh_local = np.broadcast_to(_shoulder_offset_in_torso(prof, side), (n_motion, 3))
            shoulder_pos = torso_pos + quat_rotate_vec(torso_quat, sh_local)
            dists = np.linalg.norm(pos_m_O[:, w_idx] - shoulder_pos, axis=-1)
            allowed = max(max_reach, float(dists[0]) + 1e-4)
            worst_idx = int(np.argmax(dists))
            if float(dists[worst_idx]) > allowed:
                raise CommandRejectedError(
                    "UNREACHABLE_WRIST",
                    f"{side} wrist at smoothed frame {worst_idx} is {dists[worst_idx]:.3f} m from shoulder "
                    f"(limit {allowed:.3f} m).",
                    {"side": side, "frame_index": worst_idx, "dist_m": round(float(dists[worst_idx]), 4), "max_reach_m": round(max_reach, 4)},
                )

        # Rebuild finger_schedule aligned with exact final n_motion (start=0, end=n_motion-1)
        finger_schedule: list[tuple[int, str, str]] = []
        for side in SIDES:
            hcmd = cmd.hands.get(side)
            if hcmd is not None and hcmd.grip is not None:
                f_idx = 0 if hcmd.grip_at == "start" else (n_motion - 1)
                finger_schedule.append((f_idx, side, hcmd.grip))
        finger_schedule.sort(key=lambda item: (item[0], item[1]))

        if n_wait > 0:
            pos_w = np.concatenate([pos_m_w, np.repeat(pos_m_w[-1:], n_wait, axis=0)], axis=0)
            quat_w = np.concatenate([quat_m_w, np.repeat(quat_m_w[-1:], n_wait, axis=0)], axis=0)
            pos_O = np.concatenate([pos_m_O, np.repeat(pos_m_O[-1:], n_wait, axis=0)], axis=0)
            quat_O = np.concatenate([quat_m_O, np.repeat(quat_m_O[-1:], n_wait, axis=0)], axis=0)
        else:
            pos_w, quat_w, pos_O, quat_O = pos_m_w, quat_m_w, pos_m_O, quat_m_O

        palm_pos_w = {}
        palm_quat_w = {}
        for i, side in enumerate(SIDES, 2):
            pp, pq = wrist_to_palm_pose(pos_w[:, i, :], quat_w[:, i, :], *self._offsets[i - 2])
            palm_pos_w[side] = pp.astype(np.float32)
            palm_quat_w[side] = quat_continuity_wxyz(pq).astype(np.float32)

        n_total = pos_w.shape[0]
        notes = {
            **traj.notes,
            "duration_s": round((n_total - 1) / fps, 4),
            "motion_duration_s": round(motion_dur_s, 4),
            "wait_s": round(n_wait / fps, 4),
            "stretched": stretched,
            "stretched_duration_s": stretched_duration_s,
            "num_frames": n_total,
            "max_wrist_speed_mps": round(speeds["max_wrist_speed_mps"], 4),
            "max_wrist_ang_speed_radps": round(speeds["max_wrist_ang_speed_radps"], 4),
            "max_base_speed_mps": round(speeds["max_base_speed_mps"], 4),
            "max_base_yaw_speed_radps": round(speeds["max_base_yaw_speed_radps"], 4),
            "max_ankle_speed_mps": round(speeds["max_ankle_speed_mps"], 4),
            "pure_grip_smooth": True,
        }
        return replace(
            traj,
            sparse5_pos_W=pos_w.astype(np.float32),
            sparse5_quat_W=quat_w.astype(np.float32),
            sparse5_pos_O=pos_O.astype(np.float32),
            sparse5_quat_O=quat_O.astype(np.float32),
            palm_target_pos_W=palm_pos_w,
            palm_target_quat_W=palm_quat_w,
            finger_schedule=finger_schedule,
            notes=notes,
        )

    def _compile(self, command, observation_id=None, frame=None, *, agent=False):
        if observation_id is not None:
            if observation_id not in self._obs or (
                self.feedback_mode == "b2" and observation_id != self.latest_observation_id
            ):
                raise CommandRejectedError("OBSERVATION_STALE", "Unknown observation. Observe again.")
            frame = self._obs[observation_id].control
        start = self._start(frame)
        if self.feedback_mode == "b2" and self.dex3_pocket:
            start.open_hands = tuple(side for side in SIDES if self.grip[side] == "open")
        body = _body_command(command, self.gaze_capability, yaw_limits_deg=self._yaw_limits_deg)
        gaze = command.get("gaze", {})
        target_w = None
        if "target_O" in gaze:
            # Reject overflow before recording or changing either controller.
            with np.errstate(over="ignore", invalid="ignore"):
                target_w = start.obs_frame.O_to_world_point(gaze["target_O"])
                pos, rot = self._torso()
                local = rot.T @ (target_w - pos)
            if not np.isfinite(local).all() or not math.isfinite(math.hypot(*target_w)):
                raise ValueError("Gaze target is outside the finite coordinate range")
        if gaze and self.odometry is not None and body.keys() <= {"duration_s"}:
            # HRD permits a short gaze-only exposure. Hold the body throughout.
            duration = body.get("duration_s", 0.6)
            if not _finite_number(duration) or not 0.1 <= duration <= 10:
                raise CommandRejectedError("OUT_OF_RANGE", "Gaze-only duration must be 0.1 to 10 s.")
            body = Sparse5Command(duration_s=duration)
        elif gaze and BODY_FIELDS.isdisjoint(body):
            body.setdefault("duration_s", 0.6)
        elif self.strict_b2_contract:
            if not (BODY_FIELDS & set(body)):
                raise CommandRejectedError("INVALID_SCHEMA", "Provide a body action or gaze command.")
            if "duration_s" in body:
                dur = body["duration_s"]
                if not _finite_number(dur) or not 0.4 <= float(dur) <= 8.0:
                    raise CommandRejectedError("OUT_OF_RANGE", "Body duration_s must be in [0.4, 8.0] s.")
        if self._continue_posture and _stationary(command, self.grip):
            # Repeated bending must not turn tracking error into a new stance
            # or hand target. Keep the observation frame and gaze target live.
            pos, quat = start.obs_frame.world_to_O_pose(self.sparse5_ref[:, :3], self.sparse5_ref[:, 3:])
            # A free reach still starts at the sensed wrist.
            for i, side in enumerate(SIDES, 2):
                if command.get("hands", {}).get(side, {}).get("waypoints"):
                    pos[i], quat[i] = start.sparse5_pos_O[i], start.sparse5_quat_O[i]
            start = replace(start, sparse5_pos_O=pos, sparse5_quat_O=quat, sparse5_pos_W=None, sparse5_quat_W=None)
        traj = self.compiler.compile(start, body)
        for _, _, mode in traj.finger_schedule:
            if self.grip_modes and mode not in self.grip_modes:
                raise CommandRejectedError("INVALID_GRIP", f"This hand has no {mode} preset.")
            # Manual bare-wrist benchmarks record logical intent without actuation.
            if not self.grip_modes and agent and mode != "open":
                raise CommandRejectedError(
                    "INVALID_GRIP", "Bare wrists cannot grasp. Select a hand in Session Setup and reset."
                )
        pure_grip_match = (
            _is_pure_release_command(body, waypoint_release=self.compiler.waypoint_release)
            if self._release_profile.smooth_open_only
            else _is_pure_grip_command(body, waypoint_release=self.compiler.waypoint_release)
        )
        if (
            self._release_profile.smooth_pure_grip
            and self.feedback_mode == "b2"
            and traj.notes["motion_duration_s"] > 0
            and self.governor._last_safe_frame is not None
            and pure_grip_match
        ):
            traj = self._smooth_pure_grip_trajectory(traj, body, start)
        if self.feedback_mode == "b2":
            fractions = command.get("observe_at", [])
            if not fractions and ("observe_at" in command or command.get("pause_after_observe")):
                raise CommandRejectedError("INVALID_SCHEMA", "Provide at least one observation fraction.")
            if fractions:
                total = len(traj.sparse5_pos_O) - 1
                ticks = [max(1, round(f * total)) for f in fractions]
                if ticks[-1] >= total or any(a >= b for a, b in zip(ticks, ticks[1:])):
                    raise CommandRejectedError(
                        "INVALID_SCHEMA", "Choose increasing, distinct 20 ms observation ticks before the last tick."
                    )
            stop = fractions[0] if command.get("pause_after_observe") else None
            traj = traj.control_intervals(stop)
        if traj.notes["motion_duration_s"] == 0:
            # The compiler includes both endpoints. Hold the previous reference
            # for exactly duration / DT ticks without integrating tracking drift.
            n = len(traj.sparse5_pos_W) - int(self.feedback_mode != "b2")
            held = self._hold_pose()
            traj.sparse5_pos_W = np.broadcast_to(held[:, :3], (n, 6, 3))
            traj.sparse5_quat_W = np.broadcast_to(held[:, 3:], (n, 6, 4))
            palms = self._palms(held)
            traj.palm_target_pos_W = {
                side: np.broadcast_to(palms[i, :3], (n, 3)) for i, side in enumerate(SIDES, 2)
            }
        return start.obs_frame, traj, target_w

    def preview_command(self, command_dict, observation_id=None):
        def preview():
            t = time.perf_counter()
            try:
                if self.strict_b2_contract:
                    _validate_strict_b2_command(command_dict, self.gaze_capability)
                body, _ = self._resolve(command_dict, observation_id)
                _, traj, _ = self._compile(body, observation_id, agent=observation_id is not None)
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                return _reject(exc)
            pos = traj.sparse5_pos_W
            return {
                "status": "ok",
                "compile_ms": (time.perf_counter() - t) * 1000,
                "duration_s": len(pos) * DT,
                "planned_steps": traj.notes.get("planned_steps", len(pos)),
                "positions": pos,
                "quaternions": traj.sparse5_quat_W,
                "pelvis": pos[:, 0],
                "wrists": pos[:, 2:4],
                "palms": traj.palm_target_pos_W,
            }

        return self._call(preview)

    def execute(
        self,
        command_dict,
        observation_id=None,
        *,
        source=None,
        observe=True,
        realtime=False,
    ):
        source = source or ("agent" if observation_id else "manual")
        if source not in ("agent", "manual"):
            raise ValueError("Unknown command source")

        def dispatch():
            result = self._execute(command_dict, observation_id, source, observe, realtime)
            if self.feedback_mode == "b0":
                return result
            if result["status"] == "rejected":
                return public_response(result, "execute", feedback_mode=self.feedback_mode)
            # _execute also feeds the offline judge. Never forward its position,
            # collision or drift measurements to the agent in the public arms.
            keys = (
                "status", "stop_reason", "steps_executed", "planned_steps", "duration_s", "sim_time_s",
                "fell", "observation", "intermediate_observations",
            )
            if not self.strict_b2_contract:
                keys = (*keys, "idle_ticks")
            public = {k: result[k] for k in keys if k in result}
            obs = public.get("observation")
            if obs is not None:
                if self._budget_max_seq is not None:
                    for bkey in ("sim_time_budget_s", "sim_time_remaining_s", "steps_remaining"):
                        if bkey in obs:
                            public[bkey] = obs[bkey]
                public["proprio_receipt"] = {
                    "grip": {side: obs["hands"][side]["grip"] for side in SIDES},
                    "neck_pitch_deg": obs["neck_state"]["pitch_deg"],
                    "neck_yaw_deg": obs["neck_state"]["yaw_deg"],
                    "pelvis_z_m": obs["pelvis_z_m"],
                    "upright": obs["upright"],
                    **{f"{side}_{key}": obs["hands"][side][key]
                       for side in SIDES for key in ("finger_closure", "finger_tracking_err_rad")
                       if key in obs["hands"][side]},
                }
            return public

        return self._call(dispatch)

    def _execute(
        self, command, observation_id, source, observe, realtime, frame=None, max_steps=None, judge_frame=None
    ):
        start_tick = len(self.frames)
        entry = {
            "source": source,
            "command": deepcopy(command),
            "start_tick": start_tick,
            "sim_time_s": self.data.time,
            "cmd_vs_measured": {},
            "error": None,
        }
        try:
            if self.fell:
                raise CommandRejectedError("FELL", "Reset before executing another command.")
            if self.strict_b2_contract:
                _validate_strict_b2_command(command, self.gaze_capability)
            if self._budget_exhausted():
                result = dict(self._metrics(start_tick), status="stopped", steps_executed=0,
                              duration_s=0.0, stop_reason="step_budget_exhausted")
                if observe:
                    result["observation"] = self._observe()
                return result
            exposure = self._obs.get(observation_id)
            if exposure is not None:
                entry.update(observation_id=observation_id, exposure_sim_step=exposure.tick)
            command, points = self._resolve(command, observation_id)
            if points:
                entry.update(requested_command=entry["command"], command=command, points_O=points)
                self._check_points(exposure, points)
            frame, traj, target_w = self._compile(command, observation_id, frame, agent=source == "agent")
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            rejected = _reject(exc)
            # Keep structured compiler rejections for replay diagnostics. Invalid
            # perception inputs may contain non-JSON numbers and never start a command.
            if isinstance(exc, CommandRejectedError):
                entry.update(status="rejected", error=rejected)
                self.commands.append(entry)
            return rejected
        entry["frame"] = [frame.origin_w.tolist(), frame.yaw_w]
        if self.feedback_mode == "b2":
            if observation_id is not None:
                judge_frame = self._obs[observation_id].judge
            judge_frame = judge_frame or self._judge_frame()
            self._anchor_judge(frame, judge_frame)
            entry["judge_frame"] = [judge_frame.origin_w.tolist(), judge_frame.yaw_w]
        self.commands.append(entry)
        self._idle_start = None
        poses = np.concatenate([traj.sparse5_pos_W, traj.sparse5_quat_W], axis=-1)
        limit = len(poses) if max_steps is None else min(len(poses), int(max_steps))
        gaze = command.get("gaze", {})
        ticks = {max(1, min(len(poses) - 1, round(f * len(poses)))) for f in command.get("observe_at", [])}
        if self.feedback_mode == "b2":
            entry["planned_steps"] = traj.notes["planned_steps"]
            if command.get("pause_after_observe"):
                ticks = {len(poses)} if len(poses) < entry["planned_steps"] else set()
        intermediate = []
        paused_for_replan = False
        live = self.feedback_mode == "b2" and not self.paused
        deadline = time.monotonic()
        if live and self.frames and deadline < self._next_tick:
            # A request can arrive partway through an idle control interval.
            deadline = self._next_tick
            self._cancel.wait(max(0, deadline - time.monotonic()))
        for t in range(limit):
            if self._cancel.is_set() or self._closed.is_set():
                break
            if t == 0 and self.preview is not None:
                # Defer preview state mutation until the first tick actually executes
                # so zero-tick cancellations match cold replay (which skips them).
                preview_cmd = {} if (traj.notes["motion_duration_s"] == 0 and command.get("gaze")) else command
                self.preview.begin(
                    preview_cmd,
                    retreat_rise=float(traj.notes.get("retreat_rise", 0.0)),
                    carry_release=traj.notes.get("carry_release"),
                    side_carry=bool(traj.notes.get("side_carry", False)),
                    yaw=float(frame.yaw_w),
                    preserve_palm_corr=not bool(traj.notes.get("pure_grip_smooth")),
                )
            if t == 0 and (self.global_fb is not None or self.loc_estimator is not None):
                use_exp = (observation_id is not None) or self._replay_has_exposure_anchor
                self._replay_has_exposure_anchor = False
                if self.global_fb is not None:
                    self.global_fb.begin(
                        command,
                        use_exposure_anchor=use_exp,
                        preserve_wrist_corr=not bool(traj.notes.get("pure_grip_smooth")),
                    )
                if self.loc_estimator is not None:
                    if self.loc_estimator.begin(command, use_exposure_anchor=use_exp):
                        self.policy.reset_localization()
            if t == 0 and self.feedback_mode == "b2" and (self.preview is not None or traj.notes.get("pure_grip_smooth")):
                # Either G1PlusPreview owns reference conditioning or the smooth
                # pure-grip trajectory already starts at the governed pose.
                self._anchor = None
            elif t == 0 and self.feedback_mode == "b2" and traj.notes["motion_duration_s"]:
                # With no hand instruction, a rising step can leave both
                # empty palms extended. Track their compiled contact-height
                # endpoints, never override a pelvis-relative carry or grip.
                recover_open = (
                    self.dex3_pocket and traj.notes["num_footsteps"] > 0
                    and len(poses) == entry["planned_steps"]
                    and command.get("pelvis_z") is not None
                    and poses[-1, 0, 2] - self._control_pose[0, 2] >= 0.01
                    and not command.get("hands") and command.get("arm_mode", "auto") == "auto"
                    and all(self.grip[side] == "open" and traj.notes["arm_intents"][side] == "contact"
                            for side in SIDES)
                )
                self._anchor = _WristAnchor(command.get("hands", {}), recover_open=recover_open)
            elif t == 0 and self._anchor is not None:
                # A new gaze or wait should hold the last correction.
                self._anchor.trim_ticks = 0
            if t == 0 and self.feedback_mode == "b2" and ticks and command.get("pause_after_observe"):
                self._gaze.stop_in_ticks = len(poses)
            if t == 0 and gaze:
                self._gaze.requested_rate = math.radians(gaze.get("max_rate_deg_s", math.inf))
            if target_w is not None and (t == 0 or gaze.get("stabilize")):
                aim = look_at(self._gaze_target(target_w, first=t == 0), mount=self._camera_mount)
                self._gaze.goal[:] = aim["pitch_rad"], aim["yaw_rad"]
                self._gaze_mode = "target_O"
            elif t == 0 and gaze:
                self._gaze_mode = "angles"
                for i, key in enumerate(("pitch_deg", "yaw_deg")):
                    if key in gaze:
                        self._gaze.goal[i] = math.radians(gaze[key])
            for idx, side, mode in traj.finger_schedule:
                if t == idx:
                    self.grip[side] = mode
                    self._grip_change[side] = self._seq
            if live:
                deadline = self._tick_deadline(deadline, time.monotonic())
            self._tick(poses[np.minimum(t + np.arange(self.window + 1), len(poses) - 1)])
            if self.fell or self._closed.is_set():
                break
            if self._budget_exhausted():
                # The native limiter takes precedence over a coincident replan.
                if live:
                    deadline += DT
                break
            if t + 1 in ticks:
                intermediate.append(self._observe())
                if command.get("pause_after_observe"):
                    if self.gaze_capability != "locked":
                        self._gaze.hold(self.data.qpos[self.body.aux_q], smooth=self.feedback_mode == "b2")
                        self._gaze_mode = "angles"
                    paused_for_replan = True
                    if self.feedback_mode != "b2":
                        break
            if not self.paused or realtime:
                deadline += DT
                if not live or t + 1 < limit:
                    # As in idle, retain each physical sample but do not
                    # compress subsequent ticks to repay a slow exposure.
                    now = time.monotonic()
                    if live:
                        deadline = max(deadline, now)
                    self._cancel.wait(max(0, deadline - now))
        count = len(self.frames) - start_tick
        errors = _errors(
            self._palms(self.judge_reference(self.sparse5_ref)),
            self._palms(self.sparse5_meas),
            self.grip,
            judge_frame or frame,
        )
        if self._budget_exhausted() and not self.fell:
            status = "stopped"
        elif paused_for_replan:
            status = "paused_for_replan"
        elif (self._cancel.is_set() or max_steps is not None) and count < len(poses) and not self.fell:
            status = "cancelled"
        else:
            status = "stopped" if self.fell or count != len(poses) else "ok"
        entry.update(status=status, cmd_vs_measured=errors, steps_executed=count)
        result = {
            **self._metrics(start_tick),
            "status": status,
            "steps_executed": count,
            "duration_s": count * DT,
            "cmd_vs_measured": errors,
            "stop_reason": "fell" if self.fell else "completed" if status == "ok" else status,
        }
        if self._budget_exhausted() and not self.fell:
            result["stop_reason"] = "step_budget_exhausted"
        if intermediate:
            result["intermediate_observations"] = intermediate
            entry["intermediate_observation_ids"] = [obs["observation_id"] for obs in intermediate]
        if self.feedback_mode == "b2":
            result["planned_steps"] = entry["planned_steps"]
            if count and traj.notes["motion_duration_s"]:
                self._continue_posture = status == "ok" and _stationary(command, self.grip) and (
                    self._continue_posture
                    or command.get("pelvis_z") is not None
                    or command.get("torso_rpy_deg") is not None
                )
            if count and status != "ok" and self._anchor is not None and self._anchor.trim is not None:
                self._anchor = None
            if status == "cancelled" and count:
                if traj.notes["num_footsteps"]:
                    self._hold_cancelled_step(command)
                if self.gaze_capability != "locked":
                    self._gaze.hold(self.data.qpos[self.body.aux_q], smooth=True)
                    self._gaze_mode = "angles"
            if paused_for_replan:
                result["stop_reason"] = "observe_at"
        if paused_for_replan:
            result["observation"] = intermediate[0]
        elif observe and status != "cancelled" and not self._closed.is_set():
            result["observation"] = self._observe()
        if live and count:
            # Render the final exposure within the last interval. Never wait
            # another DT after rendering or run a burst to repay a slow frame.
            self._next_tick = max(deadline, time.monotonic())
            self._cancel.wait(max(0, deadline - time.monotonic()))
        return result

    def _metrics(self, start=0):
        steps = self.frames[start:]
        return {
            "fell": self.fell,
            "idle_ticks": self.idle_ticks,
            "idle_grip_drop": self.idle_grip_drop,
            "sim_time_s": float(self.data.time),
            "idle_pelvis_drift_m": self.idle_pelvis_drift_m,
            "idle_palm_drift_m": self.idle_palm_drift_m,
            "torque_sat_pct": 100 * sum(row["torque_sat"] for row in steps) / max(1, len(steps)),
            "self_coll_pct": 100 * sum(row["self_coll"] for row in steps) / max(1, len(steps)),
            "total_ticks": len(steps),
            "min_pelvis_z_m": float(
                min(
                    (r["sparse5_meas_pos"][0, 2] for r in steps),
                    default=self.sparse5_meas[0, 2],
                )
            ),
            "cmd_vs_measured": self.snapshot["cmd_vs_measured"],
        }

    def apply_push(self, force_xyz, duration_s=0.2):
        force = np.asarray(force_xyz, dtype=float).reshape(3)
        if not np.all(np.isfinite(force)) or not math.isfinite(duration_s) or duration_s <= 0:
            raise ValueError("Expected finite force and positive duration")

        def push():
            if self._anchor is not None:
                self._anchor.trim_ticks = 0
            entry = {
                "source": "manual",
                "operation": "push",
                "start_tick": len(self.frames),
                "sim_time_s": self.data.time,
                "command": {"force_xyz": force.tolist(), "duration_s": duration_s},
                "status": "ok",
                "error": None,
            }
            self.commands.append(entry)
            deadline = time.monotonic()
            self._idle_start = None
            self.data.xfrc_applied[self.bids[1], :3] = force
            executed = 0
            try:
                for _ in range(max(1, round(duration_s / DT))):
                    if self._budget_exhausted():
                        break
                    if self.preview is None:
                        self._tick(self._hold())
                    else:
                        self._tick(self._hold(), idle=True)
                    executed += 1
                    if self.fell or self._closed.is_set():
                        break
                    if not self.paused:
                        deadline += DT
                        self._closed.wait(max(0, deadline - time.monotonic()))
            finally:
                self.data.xfrc_applied[:] = 0
            entry["steps_executed"] = executed
            entry["command"]["duration_s"] = executed * DT
            if executed == 0 and self._budget_exhausted():
                entry["status"] = "stopped"
            entry["cmd_vs_measured"] = self.snapshot["cmd_vs_measured"]
            return self._metrics(entry["start_tick"])

        return self._call(push)

    def finish(self, status=None, summary=""):
        return self._call(
            lambda: {
                **self._metrics(),
                "reported_status": status,
                "summary": summary,
                "verifier": self.world.scene.verify(self.model, self.data, self.history),
            }
        )

    def save_episode(self, episode_dir=None):
        from .recording import save_episode

        return save_episode(self, episode_dir)

    def _render_camera(self):
        if self._renderer is None:
            self._renderer = mj.Renderer(self.model, height=360, width=480)
        return render_rgbd(self._renderer, self.data, self.world.head_cam_name)

    def _observe(self):
        from harness.env_adapter import add_axis_ticks

        rgb, depth = self._render_camera()
        observation, exposure = self._sample_observation()
        observation["rgb"] = add_axis_ticks(rgb)
        self._publish_observation(observation["observation_id"], exposure, rgb, depth)
        return observation

    def _publish_observation(self, oid, exposure, rgb, depth):
        self.latest_observation_id = oid
        self._obs[oid] = _Exposure(rgb, depth, *exposure)
        if len(self._obs) > 16:
            self._obs.pop(next(iter(self._obs)))

    def _sample_observation(self):
        from scipy.spatial.transform import Rotation

        from harness.env_adapter import camera_intrinsics

        cam = self.data.camera(self.world.head_cam_name)
        fovy = float(self.model.cam_fovy[cam.id])
        start = self._start(observation=True)
        if self.global_fb is not None:
            self.global_fb.on_exposure(start.obs_frame.origin_w[:2])
        if self.loc_estimator is not None:
            ep_frame = self._episode_world_frame
            yaw_off = (
                float(ep_frame.yaw_w)
                if (self.feedback_mode == "b0" and ep_frame is not None)
                else 0.0
            )
            self.loc_estimator.on_exposure(
                start.obs_frame.origin_w[:2],
                q_29=self.data.qpos[self.body.q],
                attitude=self._control_pose[0, 3:],
                frame_yaw_offset_rad=yaw_off,
            )
        params = {
            "fovy_deg": fovy,
            "obs_frame": start.obs_frame,
        }
        proprioception = {}
        if self.has_neck:
            angles = self.data.qpos[self.body.aux_q] + self._encoder_rng.normal(0, self.encoder_noise_std_rad, 2)
            pos, rot = camera_pose(*angles, mount=self._camera_mount)
            torso_pos, torso_w = self._torso(observation=True)
            # Use the same encoder estimate for public pose and RGB-D unprojection.
            params["cam_pos_w"] = torso_pos + torso_w @ pos
            params["cam_rot_w"] = torso_w @ rot
            neck = {"pitch_deg": math.degrees(angles[0]), "yaw_deg": math.degrees(angles[1])}
            camera_pose_O = {
                "pos": start.obs_frame.world_to_O_point(params["cam_pos_w"]).tolist(),
                "forward": start.obs_frame.world_to_O_vec(-params["cam_rot_w"][:, 2]).tolist(),
            }
            if self.odometry is None:
                proprioception["neck"] = dict(
                    neck, pitch_limits_deg=list(PITCH_LIMITS_DEG), yaw_limits_deg=list(YAW_LIMITS_DEG),
                    cam_pose_O=camera_pose_O, locked=self.body.neck_locked,
                )
            else:
                # Sample all H3 fields at exposure, including encoder velocities.
                vp, vy = self.data.qvel[self.body.aux_v]
                proprioception.update(
                    obs_audit_mode=self.feedback_mode.upper(), cam_pose_O=camera_pose_O,
                    exposure_sim_step=self._seq,
                    neck_state=dict(neck, mode=self._gaze_mode,
                                    pitch_vel_deg_s=math.degrees(vp), yaw_vel_deg_s=math.degrees(vy)),
                )
        else:
            params["cam_pos_w"] = cam.xpos.copy()
            params["cam_rot_w"] = cam.xmat.reshape(3, 3).copy()
        self._obs_count += 1
        oid = f"obs_{self._obs_count:06d}"
        # B1 keeps historical execution feedback for the paired ablation.
        # RGB-D unprojection uses the encoder estimate in both B1/B2.
        control_frame = self._start().obs_frame if self.feedback_mode == "b1" else start.obs_frame
        exposure = (params, control_frame, self._judge_frame(), self._seq)
        hands = {}
        for side in SIDES:
            pos, quat = start.palm_pose_O(side)
            normal, fingers, thumb = palm_axes_from_quat(quat, side)
            if self.dex3_pocket:
                # Distal thumb links point along local -Y (left) and +Y (right).
                thumb_id = self.model.body(f"{self._prefix}{side}_hand_thumb_2_link").id
                axis = (self.odometry.body_rotation(thumb_id) if self.odometry is not None
                        else self.data.xmat[thumb_id].reshape(3, 3))[:, 1]
                thumb = start.obs_frame.world_to_O_vec(-axis if side == "left" else axis)
            hands[side] = {
                "palm_pos_O": pos.tolist(),
                "palm_normal_O": normal.tolist(),
                "fingers_dir_O": fingers.tolist(),
                "thumb_dir_O": thumb.tolist(),
                "grip": self.grip[side],
            }
            if self.odometry is not None and self.dex3_pocket:
                hands[side].update(self.world.hand_controller.proprioception(self.data, side, self.grip[side]))
        torso = Rotation.from_quat(np.roll(start.sparse5_quat_O[1], -1))
        camera = {"width": 480, "height": 360, "fovy_deg": fovy, "coord_range": [0, 1000]}
        if self.odometry is None:
            camera["intrinsics"] = camera_intrinsics(480, 360, fovy)
        budget = {}
        if self._budget_max_seq is not None:
            steps_left = max(0, self._budget_max_seq - self._seq)
            budget = {
                "sim_time_budget_s": self.sim_time_budget_s,
                "sim_time_remaining_s": round(steps_left * DT, 4),
                "steps_remaining": steps_left,
            }
        return {
            **proprioception,
            **budget,
            "observation_id": oid,
            "task_prompt": self.task_prompt,
            "sim_time_s": self.data.time,
            "fell": self.fell,
            "hands": hands,
            "upright": bool(not self.fell and 1 - 2 * np.sum(start.sparse5_quat_O[0, 1:3] ** 2) >= 0.75),
            "pelvis_z_m": float(start.sparse5_pos_O[0, 2]),
            "torso_rpy_deg": torso.as_euler("xyz", degrees=True).tolist(),
            "camera": camera,
        }, exposure

    def observe(self):
        return self._call(self._observe)

    def _perceive(self, values, observation_id, regions):
        from harness.env_adapter import (
            perceive_points_in_O,
            perceive_regions_in_O,
            render_marked_rgb,
        )

        oid = observation_id or self.latest_observation_id
        if oid not in self._obs:
            return {
                "status": "rejected",
                "reason": "STALE_OBSERVATION_ID",
                "message": "Observe again.",
            }
        exposure = self._obs[oid]
        rgb, depth, params = exposure.rgb, exposure.depth, exposure.camera
        if regions:
            result = {
                "regions": perceive_regions_in_O(depth, values, **params),
                "rgb": render_marked_rgb(rgb, [], boxes_0_1000=values),
            }
        else:
            result = {
                "points": perceive_points_in_O(depth, values, **params),
                "rgb": render_marked_rgb(rgb, values),
            }
            if self._measurement_refs:
                for point in result["points"]:
                    if point["valid"]:
                        key = f"{oid}/p{len(exposure.points) + 1}"
                        exposure.points[key] = tuple(point["pos_O"])
                        point["measurement_id"] = key
        return {"status": "ok", "observation_id": oid, **result}

    def perceive(self, points_px, observation_id=None):
        """Broker coordinates are normalized to [0,1000] along each image axis."""
        return self._call(lambda: self._perceive(points_px, observation_id, False))

    def perceive_region(self, boxes, observation_id=None):
        return self._call(lambda: self._perceive(boxes, observation_id, True))


def render_rgbd(renderer, data, camera):
    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera=camera)
    rgb = renderer.render()
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=camera)
    depth = renderer.render()
    renderer.disable_depth_rendering()
    return rgb, depth


def _run_b1_scenarios(s, hold_s):
    spec = s.world.robot_spec
    scale = 1.0 if spec.name == "unitree_g1" else float(spec.morphology.height_m) / 1.29
    scenarios = {}
    for name, commands in b1_commands(scale=scale).items():
        s.set_paused(True)
        s.reset()
        unpaused = name.startswith("4_")
        if unpaused:
            s.set_paused(False)
        for command in commands:
            receipt = s.execute(command, observe=False)
            if receipt["status"] != "ok":
                break
        if unpaused:
            time.sleep(hold_s)
        # These scenarios use the harness tracking gates, with command waits as short as 0.3 s.
        # The separate sandbox verifier requires a full 0.5 s of stationary ground contact.
        result = s._call(s._metrics)
        result.update(
            status=receipt["status"],
            steps_executed=result["total_ticks"] - result["idle_ticks"],
            cmd_vs_measured=receipt.get("cmd_vs_measured", {}) if s.feedback_mode == "b0" else (
                s.commands[-1]["cmd_vs_measured"] if receipt["status"] == "ok" else {}
            ),
        )
        if unpaused:
            result.update(
                hold_seconds_requested=hold_s,
                idle_grip_drop=s.grip["right"] != "closed" or result["idle_grip_drop"],
                idle_pelvis_drift_mm=result["idle_pelvis_drift_m"] * 1000,
                idle_palm_drift_mm=result["idle_palm_drift_m"] * 1000,
            )
            for seconds, (pelvis, palm) in s.drift_windows.items():
                result[f"idle_pelvis_drift_{seconds}s_mm"] = pelvis * 1000
                result[f"idle_palm_drift_{seconds}s_mm"] = palm * 1000
        scenarios[name] = result
    return scenarios


def run_b1_parity_benchmark(
    policy_yaml,
    robot="unitree_g1",
    hold_s=5.0,
    output_json=None,
    *,
    hand_id: str = "none",
    feedback_mode: str = "b0",
):
    """Run the original harness commands and evaluate the unchanged B1 gates."""
    from harness.cli import evaluate_b1_empty_gates

    if not policy_yaml or not math.isfinite(hold_s) or hold_s <= 0:
        raise ValueError("Parity requires a tracker and a positive, finite hold duration")
    with WebSimSession(robot=robot, policy_yaml=policy_yaml, hand_id=hand_id, feedback_mode=feedback_mode) as s:
        scenarios = _run_b1_scenarios(s, hold_s)
    gates_passed = evaluate_b1_empty_gates(scenarios)
    baseline = ROOT / "outputs/harness_eval/empty_env_baseline.json"
    baseline_compared = bool(baseline.is_file() and robot == "unitree_g1")
    report = {
        "suite": "B-Web-0",
        "feedback_mode": feedback_mode,
        "robot": robot,
        "hand": hand_id,
        "grip_measurement": "command intent only" if hand_id == "none" else "measured finger closure",
        "policy_yaml": str(Path(policy_yaml).resolve()),
        "gates_passed": gates_passed,
        "baseline_status": "compared" if baseline_compared else "unavailable",
        "baseline_path": str(baseline) if baseline_compared else None,
        "all_passed": gates_passed,
        "scenarios": scenarios,
    }
    if baseline_compared:
        previous = json.loads(baseline.read_text())["scenarios"]
        for name, row in scenarios.items():
            old = previous[name]
            if name.startswith("4_"):
                keys = ["idle_pelvis_drift_mm", "idle_palm_drift_mm"]
                delta = {k: row[k] - old[k] for k in keys}
            else:
                keys = ["pelvis_pos_err_m", "left_palm_err_m", "right_palm_err_m"]
                a, b = row["cmd_vs_measured"], old["cmd_vs_measured"]
                delta = {k: a[k] - b[k] for k in keys if k in a}
                if "pelvis_yaw_err_deg" in a:
                    delta["pelvis_yaw_err_deg"] = a["pelvis_yaw_err_deg"] - abs(
                        b["pelvis_yaw_meas_deg"] - b["pelvis_yaw_cmd_deg"]
                    )
            row["delta_from_baseline"] = delta
    return _write_report(report, output_json)


def _write_report(report, output_json):
    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def _standing_sweep(s):
    """Exercise both hands while the body controller holds the initial stance."""

    def errors(preset):
        return np.array(
            [
                np.linalg.norm([s.data.joint(name).qpos[0] - angle for name, angle in preset[side].items()])
                for side in SIDES
            ]
        )

    for mode in ("open", "close", "pinch", "power_grasp", "relaxed", "open"):
        preset = s.world.hand_controller.hand.presets[mode]
        initial = errors(preset)
        s.grip = dict.fromkeys(SIDES, mode)
        for _ in range(20):
            s._tick(s._hold())
            if s.fell:
                return False
        # Match the attached-hand test's joint-space convergence criterion on both sides.
        if not np.all(errors(preset) <= np.maximum(0.1, 0.5 * initial)):
            return False
    return True


def _hand_benchmark_row(robot, hand_id, policy):
    from harness.cli import evaluate_b1_empty_gates

    closed = robot == "agibot_a3"
    with WebSimSession(robot=robot, hand_id=hand_id, policy_yaml=policy, closed_chain=closed) as s:
        # compose_world already audited both distal subtrees and wrist-relative palm sites.
        audit = s.world.audit_info
        if closed and (s.model.neq < 6 or np.count_nonzero(s.model.eq_type == mj.mjtEq.mjEQ_CONNECT) < 6):
            raise AssertionError("Missing A3 closed-chain constraints")
        row = {
            "robot": robot,
            "hand": hand_id,
            "closed_chain": closed,
            "mode": "onnx_tracker" if policy else "pd_standing_no_local_onnx",
            "policy_yaml": str(policy) if policy else None,
            **{
                k: audit[k]
                for k in (
                    "mass_err_pct",
                    "active_collision_geoms",
                    "palm_pos_err_mm",
                    "palm_ori_err_deg",
                    "neq",
                )
            },
        }
        if policy:
            scenarios = _run_b1_scenarios(s, hold_s=5.0)
            passed = evaluate_b1_empty_gates(scenarios)
            row["b1_all_passed"] = passed
            row["scenarios"] = scenarios
            metrics = scenarios.values()
        else:
            row["presets_verified"] = s._call(lambda: _standing_sweep(s))
            result = s.finish()
            row["standing_verified"] = result["verifier"]["passed"]
            passed = row["standing_verified"] and row["presets_verified"]
            metrics = [result]
        row["fell"] = any(m["fell"] for m in metrics)
        for key in ("self_coll_pct", "torque_sat_pct"):
            row[key] = max(m[key] for m in metrics)
        row["functional_passed"] = bool(passed and not row["fell"])
        row["physical_passed"] = bool(
            row["functional_passed"]
            and row["self_coll_pct"] <= 1.0
            and row["torque_sat_pct"] <= 5.0
        )
        row["passed"] = row["physical_passed"]
        return row


def run_b1_hands_benchmark(deploy_root=None, *, policy_yaml=None, output_json=None) -> dict:
    """Evaluate every physical robot/hand pair, reporting unavailable trackers explicitly."""
    policies = {t.robot: t.yaml_path for t in discover_trackers(deploy_root)}
    if policy_yaml:
        custom = discover_trackers(policy_yaml)
        if not custom or not Path(policy_yaml).expanduser().is_file():
            raise ValueError(f"Expected a policy YAML and matching ONNX model at {policy_yaml}")
        policies[custom[0].robot] = custom[0].yaml_path

    pairs = []
    for robot, hands in HANDS.items():
        for hand_id in hands:
            if hand_id == "none":
                continue
            try:
                row = _hand_benchmark_row(robot, hand_id, policies.get(robot))
            except (AssertionError, KeyError, ValueError, OSError) as exc:
                row = {
                    "robot": robot,
                    "hand": hand_id,
                    "passed": False,
                    "error": str(exc),
                }
            pairs.append(row)
    report = {
        "suite": "B-Web-1",
        "pairs": pairs,
        "all_passed": all(r["passed"] for r in pairs),
    }
    return _write_report(report, output_json)
