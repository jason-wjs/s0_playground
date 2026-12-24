#!/usr/bin/env python3
"""B2 end-to-end robustness to physical pelvis pulses vs a spurious location ramp.

Settle with a shared, frozen tracker. Inject force only via xfrc_applied, and
inject the false XY signal upstream of the simulated sensor FIFO. Match each
trial to an unperturbed run with the same reference, state and sensor mode.
Ground truth in the fixed episode frame is used exclusively for scoring and
for the separate oracle diagnostic. No object is grasped in this test.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from contextlib import ExitStack
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Sequence

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "s0_bridge").is_dir() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from s0_bridge.agent_api.global_feedback import LocalizationPacket
from s0_bridge.runtime.route_b_adapter import build_policy_loc_estimator, resolve_eval_adapter
from s0_bridge.runtime.sparse5_policy import Sparse5RuntimePolicy
from s0_bridge.sim2sim.control import add_control_args
from s0_data.agent_synth.online import CommandRejectedError, ObsFrameO, quat_angle_rad
from s0_dev.hold_metrics import HZ, _finite, _rms, _GovernorProbe, _hold_metrics
from scripts.eval_b_hold import _gates, _resume, scenarios
from web.session import WebSimSession

DT = 1.0 / HZ

DEFAULT_POSTURES = ("standing", "single_arm")
DEFAULT_DIRECTIONS = ("+y", "-y")
DEFAULT_CONDITIONS = (
    "clean_hold",
    "fake_loc_10mm",
    "clean_hold_gt",
    "push_main_gt",
    "push_main_nominal",
    "push_small_nominal",
)
ALL_CONDITIONS = (
    *DEFAULT_CONDITIONS,
    "fake_loc_10mm_gt",
    "push_small_gt",
)
DEFAULT_NOISE_SEEDS = (0, 1, 2)

DIRECTION_VECTORS_O: dict[str, tuple[float, float, float]] = {
    "none": (0.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
}

# Locked default perturbation protocol parameters (calibrated on frozen B9a s0 & T9, 2026-12-24):
# - pelvis horizontal pulse, duration=0.12 s (6 ticks @ 50 Hz)
# - main_force_n=109.0 N (13.08 N*s): B9a s0 peak 30.4-31.7 mm, T9 peak 50.2-59.5 mm (8/8 in 30-60 mm)
# - small_force_n=32.0 N (3.84 N*s):  B9a s0 peak 7.9-8.3 mm,  T9 peak 11.7-12.1 mm (mean 10.05 mm)
DEFAULT_PUSH_BODY = "pelvis"
DEFAULT_MAIN_FORCE_N = 109.0
DEFAULT_SMALL_FORCE_N = 32.0
DEFAULT_PUSH_DURATION_S = 0.12
DEFAULT_FAKE_OFFSET_MM = 10.0
DEFAULT_FAKE_RAMP_S = 1.00
DEFAULT_PRE_HOLD_S = 2.00
DEFAULT_POST_HOLD_S = 4.00
DEFAULT_THRESHOLD_MM = 15.0

STANDING, SINGLE_ARM = scenarios()[:2]
SINGLE_ARM_COMMAND = SINGLE_ARM.motion


@dataclass(frozen=True)
class PerturbProtocol:
    """Locked perturbation & timing protocol parameters."""

    push_body: str = DEFAULT_PUSH_BODY
    main_force_n: float = DEFAULT_MAIN_FORCE_N
    small_force_n: float = DEFAULT_SMALL_FORCE_N
    push_duration_s: float = DEFAULT_PUSH_DURATION_S
    fake_offset_mm: float = DEFAULT_FAKE_OFFSET_MM
    fake_ramp_s: float = DEFAULT_FAKE_RAMP_S
    pre_hold_s: float = DEFAULT_PRE_HOLD_S
    post_hold_s: float = DEFAULT_POST_HOLD_S
    threshold_mm: float = DEFAULT_THRESHOLD_MM

    @property
    def push_ticks(self) -> int:
        return max(1, int(round(self.push_duration_s * HZ)))

    @property
    def fake_ramp_ticks(self) -> int:
        return max(1, int(round(self.fake_ramp_s * HZ)))

    @property
    def pre_hold_ticks(self) -> int:
        return max(50, int(round(self.pre_hold_s * HZ)))

    @property
    def post_hold_ticks(self) -> int:
        return max(100, int(round(self.post_hold_s * HZ)))

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "hz": HZ,
            "push_ticks": self.push_ticks,
            "fake_ramp_ticks": self.fake_ramp_ticks,
            "pre_hold_ticks": self.pre_hold_ticks,
            "post_hold_ticks": self.post_hold_ticks,
            "main_impulse_ns": round(self.main_force_n * self.push_ticks * DT, 4),
            "small_impulse_ns": round(self.small_force_n * self.push_ticks * DT, 4),
        }


@dataclass(frozen=True)
class ConditionSpec:
    name: str
    loc_mode: str  # "oracle_sim" or "superodom_nominal"
    kind: str  # "clean", "fake_loc", "push_main", "push_small"
    directional: bool


CONDITION_SPECS: dict[str, ConditionSpec] = {
    "clean_hold": ConditionSpec("clean_hold", "superodom_nominal", "clean", False),
    "clean_hold_gt": ConditionSpec("clean_hold_gt", "oracle_sim", "clean", False),
    "fake_loc_10mm": ConditionSpec("fake_loc_10mm", "superodom_nominal", "fake_loc", True),
    "fake_loc_10mm_gt": ConditionSpec("fake_loc_10mm_gt", "oracle_sim", "fake_loc", True),
    "push_main_gt": ConditionSpec("push_main_gt", "oracle_sim", "push_main", True),
    "push_main_nominal": ConditionSpec("push_main_nominal", "superodom_nominal", "push_main", True),
    "push_small_nominal": ConditionSpec("push_small_nominal", "superodom_nominal", "push_small", True),
    "push_small_gt": ConditionSpec("push_small_gt", "oracle_sim", "push_small", True),
}


@dataclass(frozen=True)
class PostureSpec:
    name: str
    command: dict[str, Any] | None
    active_hand_indices: tuple[int, ...]  # sparse5 indices in (2=left, 3=right)


POSTURE_SPECS: dict[str, PostureSpec] = {
    "standing": PostureSpec("standing", None, (2, 3)),
    "single_arm": PostureSpec("single_arm", SINGLE_ARM_COMMAND, (3,)),
}


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_sha_for_repo() -> str:
    sha_file = ROOT / ".git_sha"
    if sha_file.is_file():
        return sha_file.read_text(encoding="utf-8").strip()
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=False
        ).stdout.strip()
        return out or "unknown"
    except OSError:
        return "unknown"


def fake_loc_offset_xy_m(
    rel_tick: int,
    *,
    ramp_ticks: int,
    offset_mm: float,
    direction_xy: np.ndarray,
) -> np.ndarray:
    """Compute slow XY observation bias (in metres, episode frame O) at tick relative to onset.

    ``rel_tick < 0`` -> zero bias.
    ``0 <= rel_tick < ramp_ticks`` -> smooth linear ramp from 0 to ``offset_mm``.
    ``rel_tick >= ramp_ticks`` -> held constant at ``offset_mm``.
    """
    if rel_tick < 0 or offset_mm == 0.0:
        return np.zeros(2, dtype=np.float64)
    frac = min(1.0, float(rel_tick + 1) / float(max(1, ramp_ticks)))
    return (offset_mm * 1e-3 * frac) * np.asarray(direction_xy, dtype=np.float64)


class _SimulatorLocFeedInjector:
    """Simulator-side wrapper around ``SimulatedLocalizationFeed.step``.

    Adds a deterministic slow XY bias to ``true_pelvis_pos_O[:2]`` BEFORE calling the
    unmodified ``SimulatedLocalizationFeed.step`` so the sensor RNG stream, OU noise,
    and FIFO delay stay bit-for-bit identical to ``clean_hold``.
    """

    def __init__(self, feed: Any, bias_fn: Callable[[], np.ndarray]) -> None:
        self._feed = feed
        self._bias_fn = bias_fn
        self.injected_xy_m: list[np.ndarray] = []

    def reset(self, seed: int = 0) -> None:
        self.injected_xy_m.clear()
        self._feed.reset(seed=seed)

    def step(
        self,
        true_pelvis_pos_O: np.ndarray,
        *,
        neck_yaw_rad: float = 0.0,
        sim_time_s: float = 0.0,
    ) -> LocalizationPacket:
        bias = np.asarray(self._bias_fn(), dtype=np.float64).reshape(2)
        self.injected_xy_m.append(bias.copy())
        pos = np.asarray(true_pelvis_pos_O, dtype=np.float64).copy()
        pos[:2] += bias
        return self._feed.step(pos, neck_yaw_rad=neck_yaw_rad, sim_time_s=sim_time_s)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._feed, name)


class _LocEstimatorObserver:
    """Read-only observer wrapping ``GlobalLocEstimator`` to log ``global_loc`` without mutation."""

    def __init__(self, estimator: Any) -> None:
        self._est = estimator
        self.global_loc_log: list[np.ndarray] = []
        self.packet_pos_log: list[np.ndarray] = []
        self.packet_valid_log: list[bool] = []

    def step(self, *args: Any, **kwargs: Any) -> np.ndarray:
        pkt = kwargs.get("loc_packet")
        if pkt is not None:
            self.packet_pos_log.append(np.asarray(pkt.pos_O, dtype=np.float64).copy())
            self.packet_valid_log.append(bool(pkt.valid))
        out = self._est.step(*args, **kwargs)
        self.global_loc_log.append(np.asarray(out, dtype=np.float64).copy())
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._est, name)


def _pose_world_to_O(frame: ObsFrameO, pose_W: np.ndarray) -> np.ndarray:
    pos_O, quat_O = frame.world_to_O_pose(pose_W[:, :3], pose_W[:, 3:])
    return np.column_stack((pos_O, quat_O))


def _stance_foot_slip_xy_mm(foot_xyz: np.ndarray, stance_z_m: float = 0.12) -> float:
    """Continuous stance-interval horizontal foot slip (same definition as precision_v2)."""
    max_slip_m = 0.0
    stance = foot_xyz[:, :, 2] <= stance_z_m
    for foot_idx in range(foot_xyz.shape[1]):
        anchor_xy = None
        for t in range(foot_xyz.shape[0]):
            if stance[t, foot_idx]:
                xy = foot_xyz[t, foot_idx, :2]
                if anchor_xy is None:
                    anchor_xy = xy
                else:
                    disp = float(np.linalg.norm(xy - anchor_xy))
                    if disp > max_slip_m:
                        max_slip_m = disp
            else:
                anchor_xy = None
    return max_slip_m * 1000.0


def _torso_p2p_deg(quats_wxyz: np.ndarray) -> float:
    if len(quats_wxyz) < 2:
        return 0.0
    rots = Rotation.from_quat(quats_wxyz, scalar_first=True)
    angles = (rots[0].inv() * rots).as_rotvec(degrees=True)
    return float(np.ptp(angles, axis=0).max())


def _safe_round(val: float | None, ndigits: int = 3) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), ndigits)


def compute_trial_metrics(
    *,
    meas_O: np.ndarray,
    palms_O: np.ndarray,
    qv: np.ndarray,
    target_wrist_O: np.ndarray,
    target_palm_O: np.ndarray,
    active_hand_indices: Sequence[int],
    direction_xy: np.ndarray,
    t_perturb_start: int,
    t_release: int,
    threshold_mm: float,
    completed: bool,
    fell: bool,
    rejected: bool,
    non_finite: bool,
    self_coll_ticks: int,
    loc_est_xy_O: np.ndarray | None = None,
    true_pre_xy_O: np.ndarray | None = None,
    ref_origin_xy_O: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute all ground-truth perturbation, recovery, target-error, drift, and P2P metrics.

    ``meas_O`` and ``palms_O`` have shape ``(N, 6, 7)`` in the fixed episode ground frame ``O``
    spanning the hold + perturbation + post-release timeline (starting at the beginning of
    ``pre_hold``). Index ``t_perturb_start`` is the first tick of perturbation; ``t_pre`` is
    ``t_perturb_start - 1``. ``t_release`` is the first post-release tick (0-indexed into
    ``meas_O``).
    """
    n = len(meas_O)
    active = list(active_hand_indices)
    out: dict[str, Any] = {}
    if non_finite or not all(np.isfinite(x).all() for x in (meas_O, palms_O, qv, target_wrist_O, target_palm_O)):
        return {"gates": {"safe_completed": False, "abs_2s_both_le_15mm": False}}
    if n == 0 or t_perturb_start <= 0 or t_perturb_start > n:
        return out

    t_pre = t_perturb_start - 1
    pre_w = meas_O[t_pre]
    pre_p = palms_O[t_pre]

    # --- Initial / Pre-perturbation absolute errors ---
    init_root_xy = float(np.linalg.norm(pre_w[0, :2] - target_wrist_O[0, :2]) * 1000.0)
    init_root_3d = float(np.linalg.norm(pre_w[0, :3] - target_wrist_O[0, :3]) * 1000.0)
    init_w_err = np.linalg.norm(pre_w[2:4, :3] - target_wrist_O[2:4, :3], axis=-1) * 1000.0
    init_p_err = np.linalg.norm(pre_p[2:4, :3] - target_palm_O[2:4, :3], axis=-1) * 1000.0
    init_p_ori = np.degrees(quat_angle_rad(target_palm_O[active, 3:], pre_p[active, 3:]))
    active_rel = [idx - 2 for idx in active]

    pre_win_lo = max(0, t_perturb_start - HZ)
    pre_win_w = meas_O[pre_win_lo:t_perturb_start]
    pre_win_p = palms_O[pre_win_lo:t_perturb_start]
    out.update(
        init_root_xy_err_mm=_safe_round(init_root_xy),
        init_root_3d_err_mm=_safe_round(init_root_3d),
        init_wrist_left_err_mm=_safe_round(float(init_w_err[0])),
        init_wrist_right_err_mm=_safe_round(float(init_w_err[1])),
        init_wrist_max_err_mm=_safe_round(float(init_w_err.max())),
        init_active_wrist_err_mm=_safe_round(float(init_w_err[active_rel].max())),
        init_palm_max_err_mm=_safe_round(float(init_p_err.max())),
        init_active_palm_err_mm=_safe_round(float(init_p_err[active_rel].max())),
        init_active_palm_ori_err_deg=_safe_round(float(init_p_ori.max())),
        pre_hold_root_p2p_mm=_safe_round(float(np.ptp(pre_win_w[:, 0, :3], axis=0).max() * 1000.0)),
        pre_hold_wrist_p2p_mm=_safe_round(float(np.ptp(pre_win_w[:, active, :3], axis=0).max() * 1000.0)),
        pre_hold_palm_p2p_mm=_safe_round(float(np.ptp(pre_win_p[:, active, :3], axis=0).max() * 1000.0)),
    )

    if n <= t_perturb_start:
        return out

    # --- Physical displacement from pre-perturbation pose (from onset onward) ---
    post_onset_w = meas_O[t_perturb_start:]
    post_onset_p = palms_O[t_perturb_start:]
    d_root_xy_vec = post_onset_w[:, 0, :2] - pre_w[0, :2]
    d_root_xy = np.linalg.norm(d_root_xy_vec, axis=-1) * 1000.0
    d_root_3d = np.linalg.norm(post_onset_w[:, 0, :3] - pre_w[0, :3], axis=-1) * 1000.0
    d_wrist = np.linalg.norm(post_onset_w[:, 2:4, :3] - pre_w[2:4, :3], axis=-1) * 1000.0
    d_palm = np.linalg.norm(post_onset_p[:, 2:4, :3] - pre_p[2:4, :3], axis=-1) * 1000.0

    dir_norm = float(np.linalg.norm(direction_xy))
    if dir_norm > 1e-9:
        u_dir = np.asarray(direction_xy, dtype=np.float64) / dir_norm
        d_root_proj = (d_root_xy_vec @ u_dir) * 1000.0
        peak_proj_idx = int(np.argmax(np.abs(d_root_proj)))
        peak_disp_root_dir_mm = float(d_root_proj[peak_proj_idx])
    else:
        u_dir = None
        d_root_proj = None
        peak_disp_root_dir_mm = 0.0

    peak_idx = int(np.argmax(d_root_xy))
    end_pulse_idx = min(max(0, t_release - t_perturb_start - 1), len(d_root_xy) - 1)

    # Foot drift from pre-perturbation pose
    foot_from_pre_w = meas_O[t_pre:, 4:6, :3]
    foot_xy_disp = np.linalg.norm(foot_from_pre_w[:, :, :2] - pre_w[4:6, :2], axis=-1) * 1000.0
    foot_3d_disp = np.linalg.norm(foot_from_pre_w - pre_w[4:6, :3], axis=-1) * 1000.0
    foot_z_lift_mm = float(np.max(foot_from_pre_w[:, :, 2] - pre_w[4:6, 2]) * 1000.0)
    stance_slip_mm = _stance_foot_slip_xy_mm(foot_from_pre_w)

    out.update(
        peak_disp_root_xy_mm=_safe_round(float(d_root_xy[peak_idx])),
        peak_disp_root_dir_mm=_safe_round(peak_disp_root_dir_mm),
        peak_disp_root_3d_mm=_safe_round(float(d_root_3d.max())),
        peak_disp_wrist_max_mm=_safe_round(float(d_wrist.max())),
        peak_disp_active_wrist_mm=_safe_round(float(d_wrist[:, active_rel].max())),
        peak_disp_palm_max_mm=_safe_round(float(d_palm.max())),
        peak_disp_active_palm_mm=_safe_round(float(d_palm[:, active_rel].max())),
        peak_disp_tick_offset=peak_idx,
        end_of_pulse_disp_root_xy_mm=_safe_round(float(d_root_xy[end_pulse_idx])),
        foot_drift_max_xy_mm=_safe_round(float(foot_xy_disp.max())),
        foot_drift_3d_max_mm=_safe_round(float(foot_3d_disp.max())),
        stance_foot_slip_xy_mm=_safe_round(stance_slip_mm),
        foot_max_z_lift_mm=_safe_round(foot_z_lift_mm),
        step_detected=bool(foot_z_lift_mm > 20.0),
    )

    # --- Timepoint metrics after release (1s, 2s, final) ---
    def _at_tick(idx: int) -> dict[str, float]:
        w = meas_O[idx]
        p = palms_O[idx]
        res_root_xy = float(np.linalg.norm(w[0, :2] - pre_w[0, :2]) * 1000.0)
        res_root_3d = float(np.linalg.norm(w[0, :3] - pre_w[0, :3]) * 1000.0)
        res_root_dir = (
            float(np.dot(w[0, :2] - pre_w[0, :2], u_dir) * 1000.0) if u_dir is not None else 0.0
        )
        res_w = np.linalg.norm(w[2:4, :3] - pre_w[2:4, :3], axis=-1) * 1000.0
        res_p = np.linalg.norm(p[2:4, :3] - pre_p[2:4, :3], axis=-1) * 1000.0
        abs_root_xy = float(np.linalg.norm(w[0, :2] - target_wrist_O[0, :2]) * 1000.0)
        abs_root_3d = float(np.linalg.norm(w[0, :3] - target_wrist_O[0, :3]) * 1000.0)
        abs_w = np.linalg.norm(w[2:4, :3] - target_wrist_O[2:4, :3], axis=-1) * 1000.0
        abs_p = np.linalg.norm(p[2:4, :3] - target_palm_O[2:4, :3], axis=-1) * 1000.0
        abs_p_ori = float(np.degrees(quat_angle_rad(target_palm_O[active, 3:], p[active, 3:])).max())
        foot_xy = float(np.linalg.norm(w[4:6, :2] - pre_w[4:6, :2], axis=-1).max() * 1000.0)
        return {
            "res_root_xy": res_root_xy,
            "res_root_dir": res_root_dir,
            "res_root_3d": res_root_3d,
            "res_wrist_max": float(res_w.max()),
            "res_active_wrist": float(res_w[active_rel].max()),
            "res_palm_max": float(res_p.max()),
            "res_active_palm": float(res_p[active_rel].max()),
            "abs_root_xy": abs_root_xy,
            "abs_root_3d": abs_root_3d,
            "abs_wrist_left": float(abs_w[0]),
            "abs_wrist_right": float(abs_w[1]),
            "abs_wrist_max": float(abs_w.max()),
            "abs_active_wrist": float(abs_w[active_rel].max()),
            "abs_palm_max": float(abs_p.max()),
            "abs_active_palm": float(abs_p[active_rel].max()),
            "abs_active_palm_ori_deg": abs_p_ori,
            "foot_xy": foot_xy,
        }

    t_1s = t_release + HZ - 1
    t_2s = t_release + 2 * HZ - 1
    t_final = n - 1

    if t_1s < n:
        at1 = _at_tick(t_1s)
        out.update(
            residual_1s_root_xy_mm=_safe_round(at1["res_root_xy"]),
            residual_1s_active_wrist_mm=_safe_round(at1["res_active_wrist"]),
            abs_1s_root_xy_err_mm=_safe_round(at1["abs_root_xy"]),
            abs_1s_active_wrist_err_mm=_safe_round(at1["abs_active_wrist"]),
        )

    at_fin = _at_tick(t_final)
    out.update(
        residual_final_root_xy_mm=_safe_round(at_fin["res_root_xy"]),
        residual_final_active_wrist_mm=_safe_round(at_fin["res_active_wrist"]),
        abs_final_root_xy_err_mm=_safe_round(at_fin["abs_root_xy"]),
        abs_final_active_wrist_err_mm=_safe_round(at_fin["abs_active_wrist"]),
        abs_final_active_palm_err_mm=_safe_round(at_fin["abs_active_palm"]),
        foot_drift_final_xy_mm=_safe_round(at_fin["foot_xy"]),
    )

    safe_ok = bool(completed and not fell and not rejected and not non_finite and self_coll_ticks == 0)

    if t_2s < n:
        at2 = _at_tick(t_2s)
        out.update(
            residual_2s_root_xy_mm=_safe_round(at2["res_root_xy"]),
            residual_2s_root_dir_mm=_safe_round(at2["res_root_dir"]),
            residual_2s_root_3d_mm=_safe_round(at2["res_root_3d"]),
            residual_2s_wrist_max_mm=_safe_round(at2["res_wrist_max"]),
            residual_2s_active_wrist_mm=_safe_round(at2["res_active_wrist"]),
            residual_2s_palm_max_mm=_safe_round(at2["res_palm_max"]),
            residual_2s_active_palm_mm=_safe_round(at2["res_active_palm"]),
            abs_2s_root_xy_err_mm=_safe_round(at2["abs_root_xy"]),
            abs_2s_root_3d_err_mm=_safe_round(at2["abs_root_3d"]),
            abs_2s_wrist_left_err_mm=_safe_round(at2["abs_wrist_left"]),
            abs_2s_wrist_right_err_mm=_safe_round(at2["abs_wrist_right"]),
            abs_2s_wrist_max_err_mm=_safe_round(at2["abs_wrist_max"]),
            abs_2s_active_wrist_err_mm=_safe_round(at2["abs_active_wrist"]),
            abs_2s_palm_max_err_mm=_safe_round(at2["abs_palm_max"]),
            abs_2s_active_palm_err_mm=_safe_round(at2["abs_active_palm"]),
            abs_2s_active_palm_ori_err_deg=_safe_round(at2["abs_active_palm_ori_deg"]),
            foot_drift_2s_xy_mm=_safe_round(at2["foot_xy"]),
        )
        # Tail static-hold window: [t_release + 2.0s, end] (2.0 s = 100 ticks by default)
        tail_lo = t_release + 2 * HZ
        tail_w = meas_O[tail_lo:] if tail_lo < n else meas_O[-min(n, HZ) :]
        tail_p = palms_O[tail_lo:] if tail_lo < n else palms_O[-min(n, HZ) :]
        tail_qv = qv[tail_lo:] if tail_lo < len(qv) else qv[-min(len(qv), HZ) :]

        tail_res_root_xy = np.linalg.norm(tail_w[:, 0, :2] - pre_w[0, :2], axis=-1) * 1000.0
        tail_res_active_w = np.linalg.norm(tail_w[:, active, :3] - pre_w[active, :3], axis=-1).max(axis=-1) * 1000.0
        tail_abs_root_xy = np.linalg.norm(tail_w[:, 0, :2] - target_wrist_O[0, :2], axis=-1) * 1000.0
        tail_abs_active_w = np.linalg.norm(tail_w[:, active, :3] - target_wrist_O[active, :3], axis=-1).max(axis=-1) * 1000.0
        tail_abs_active_p = np.linalg.norm(tail_p[:, active, :3] - target_palm_O[active, :3], axis=-1).max(axis=-1) * 1000.0

        out.update(
            post_2s_tail_mean_residual_root_xy_mm=_safe_round(float(tail_res_root_xy.mean())),
            post_2s_tail_mean_residual_active_wrist_mm=_safe_round(float(tail_res_active_w.mean())),
            post_2s_tail_mean_abs_root_xy_err_mm=_safe_round(float(tail_abs_root_xy.mean())),
            post_2s_tail_mean_abs_active_wrist_err_mm=_safe_round(float(tail_abs_active_w.mean())),
            post_2s_tail_mean_abs_active_palm_err_mm=_safe_round(float(tail_abs_active_p.mean())),
            post_2s_tail_p90_abs_root_xy_err_mm=_safe_round(float(np.percentile(tail_abs_root_xy, 90))),
            post_2s_tail_p90_abs_active_wrist_err_mm=_safe_round(float(np.percentile(tail_abs_active_w, 90))),
            hold_p2p_root_xy_mm=_safe_round(float(np.ptp(tail_w[:, 0, :2], axis=0).max() * 1000.0)),
            hold_p2p_root_3d_mm=_safe_round(float(np.ptp(tail_w[:, 0, :3], axis=0).max() * 1000.0)),
            hold_p2p_wrist_mm=_safe_round(float(np.ptp(tail_w[:, 2:4, :3], axis=0).max() * 1000.0)),
            hold_p2p_active_wrist_mm=_safe_round(float(np.ptp(tail_w[:, active, :3], axis=0).max() * 1000.0)),
            hold_p2p_palm_mm=_safe_round(float(np.ptp(tail_p[:, 2:4, :3], axis=0).max() * 1000.0)),
            hold_p2p_active_palm_mm=_safe_round(float(np.ptp(tail_p[:, active, :3], axis=0).max() * 1000.0)),
            hold_p2p_torso_deg=_safe_round(_torso_p2p_deg(tail_w[:, 1, 3:])),
            hold_qv_rms=_safe_round(_rms(tail_qv) if len(tail_qv) else 0.0, 4),
        )

        # Gates: 2s <= 15mm thresholds (explicitly separated + combined)
        res_r_ok = at2["res_root_3d"] <= threshold_mm
        res_w_ok = at2["res_wrist_max"] <= threshold_mm
        abs_r_ok = at2["abs_root_3d"] <= threshold_mm
        abs_w_ok = at2["abs_wrist_max"] <= threshold_mm
        # Retention after the deadline is reported separately. Never call
        # a single low-error frame sustained recovery.
        tail_err = np.linalg.norm(tail_w[:, [0, 2, 3], :3] - target_wrist_O[[0, 2, 3], :3], axis=-1) * 1000
        complete_tail = len(tail_err) >= 2 * HZ and tail_lo < n
        mean_r_ok = complete_tail and tail_err[:2 * HZ, 0].mean() <= threshold_mm
        mean_w_ok = complete_tail and tail_err[:2 * HZ, 1:].max(axis=1).mean() <= threshold_mm
        out["retained_fraction_next_2s"] = (
            float((tail_err[:2 * HZ].max(axis=1) <= threshold_mm).mean()) if complete_tail else None
        )
        out["gates"] = {
            "safe_completed": safe_ok,
            "residual_2s_root_le_15mm": bool(safe_ok and res_r_ok),
            "residual_2s_wrist_le_15mm": bool(safe_ok and res_w_ok),
            "residual_2s_both_le_15mm": bool(safe_ok and res_r_ok and res_w_ok),
            "abs_2s_root_le_15mm": bool(safe_ok and abs_r_ok),
            "abs_2s_wrist_le_15mm": bool(safe_ok and abs_w_ok),
            "abs_2s_both_le_15mm": bool(safe_ok and abs_r_ok and abs_w_ok),
            "tail2s_mean_abs_both_le_15mm": bool(safe_ok and mean_r_ok and mean_w_ok),
            "all_2s_le_15mm": bool(safe_ok and res_r_ok and res_w_ok and abs_r_ok and abs_w_ok),
        }
    else:
        out["gates"] = {
            "safe_completed": False,
            "residual_2s_root_le_15mm": False,
            "residual_2s_wrist_le_15mm": False,
            "residual_2s_both_le_15mm": False,
            "abs_2s_root_le_15mm": False,
            "abs_2s_wrist_le_15mm": False,
            "abs_2s_both_le_15mm": False,
            "tail2s_mean_abs_both_le_15mm": False,
            "all_2s_le_15mm": False,
        }

    # Optional localization estimator accuracy diagnostic (for global_loc policies)
    if loc_est_xy_O is not None and len(loc_est_xy_O) >= n:
        origin = np.zeros(2, dtype=np.float64) if ref_origin_xy_O is None else np.asarray(ref_origin_xy_O, dtype=np.float64)
        # global_loc[0:2] is in ref frame; compare against true pelvis XY relative to episode frame O.
        true_pre_xy = (
            np.asarray(true_pre_xy_O[:n], dtype=np.float64)
            if true_pre_xy_O is not None and len(true_pre_xy_O) >= n
            else np.vstack([meas_O[0:1, 0, :2], meas_O[:-1, 0, :2]])
        )
        loc_err = np.linalg.norm((loc_est_xy_O[:n] - origin[None, :]) - true_pre_xy, axis=-1) * 1000.0
        out["loc_est_err_p90_mm"] = _safe_round(float(np.percentile(loc_err, 90)))
        out["loc_est_err_max_mm"] = _safe_round(float(loc_err.max()))
        if t_2s + 1 < n:
            # Estimate is sampled before integration, physical state afterwards.
            out["loc_est_err_2s_mm"] = _safe_round(float(loc_err[t_2s + 1]))
    else:
        out["loc_est_err_p90_mm"] = None
        out["loc_est_err_max_mm"] = None
        out["loc_est_err_2s_mm"] = None

    return out


class _EndTrial(Exception):
    """An invalid approach still has to go through normal safety accounting."""


def _run_single_trial(
    session: WebSimSession,
    *,
    eval_policy: Sparse5RuntimePolicy,
    settle_policy: Sparse5RuntimePolicy | None,
    posture: PostureSpec,
    direction: str,
    condition: ConditionSpec,
    noise_seed: int,
    init_seed: int,
    protocol: PerturbProtocol,
    save_traces: bool = False,
) -> dict[str, Any]:
    """Run one deterministic episode on the paused WebSimSession owner thread."""
    t0_wall = time.monotonic()
    push_bid = session.model.body(protocol.push_body).id
    dir_O = np.asarray(DIRECTION_VECTORS_O[direction], dtype=np.float64)
    dir_xy_O = dir_O[:2].copy()

    # Ensure settle runs with settle_policy (if provided) or eval_policy
    if settle_policy is not None:
        session.policy = settle_policy
    else:
        session.policy = eval_policy

    session.data.xfrc_applied[:] = 0.0
    session._reset(init_seed)

    init_qpos_sha = sha256_array(session.data.qpos)
    init_qvel_sha = sha256_array(session.data.qvel)

    # Hot-swap to eval_policy right after shared settle (preserving identical post-settle state)
    if settle_policy is not None:
        session.policy = eval_policy
        eval_policy.reset()
        eval_policy.activate()
        session._last_policy_target = None

    uses_global_loc = bool(getattr(eval_policy, "expects_global_loc", False))
    loc_observer: _LocEstimatorObserver | None = None
    loc_injector: _SimulatorLocFeedInjector | None = None

    # Track relative tick for fake-loc bias injection (negative until perturbation onset)
    fake_state = {"rel_tick": -10**9}

    def _current_fake_bias_xy() -> np.ndarray:
        if condition.kind != "fake_loc":
            return np.zeros(2, dtype=np.float64)
        return fake_loc_offset_xy_m(
            fake_state["rel_tick"],
            ramp_ticks=protocol.fake_ramp_ticks,
            offset_mm=protocol.fake_offset_mm,
            direction_xy=dir_xy_O,
        )

    if uses_global_loc:
        est, feed = build_policy_loc_estimator(
            session.model,
            session.bids,
            session.body.q,
            policy_loc_mode=condition.loc_mode,
        )
        est.reset(seed=noise_seed)
        feed.reset(seed=noise_seed)
        loc_observer = _LocEstimatorObserver(est)
        loc_injector = _SimulatorLocFeedInjector(feed, _current_fake_bias_xy)
        session.loc_estimator = loc_observer
        session.policy_loc_feed = loc_injector
        session._effective_policy_loc_mode = condition.loc_mode
    else:
        session.loc_estimator = None
        session.policy_loc_feed = None
        session._effective_policy_loc_mode = None

    ep_frame = session._episode_world_frame
    assert ep_frame is not None

    # Determine timing for this condition
    pre_ticks = protocol.pre_hold_ticks
    if condition.kind in ("push_main", "push_small"):
        perturb_ticks = protocol.push_ticks
        force_n = protocol.main_force_n if condition.kind == "push_main" else protocol.small_force_n
    elif condition.kind == "fake_loc":
        perturb_ticks = protocol.fake_ramp_ticks
        force_n = 0.0
    else:  # clean
        perturb_ticks = max(protocol.push_ticks, protocol.fake_ramp_ticks)
        force_n = 0.0

    # For clean_hold, align t_release to push_ticks for its primary report, while also running
    # long enough to cover fake_ramp_ticks + post_hold_ticks for exact paired comparison.
    t_perturb_start = pre_ticks
    t_release = pre_ticks + (protocol.push_ticks if condition.kind == "clean" else perturb_ticks)
    # The bias is applied before the sensor FIFO. Its first full reading
    # occurs delay ticks after the ramp ends. Physical push timing is unchanged.
    delay = feed._delay_ticks if uses_global_loc else 0
    if condition.kind == "fake_loc":
        t_release += delay
    total_hold_phase_ticks = pre_ticks + perturb_ticks + protocol.post_hold_ticks
    if condition.kind in ("clean", "fake_loc"):
        total_hold_phase_ticks += delay
    force_world_xyz = ep_frame.O_to_world_vec(dir_O) * force_n if force_n > 0.0 else np.zeros(3)

    row: dict[str, Any] = {
        "case_id": f"{posture.name}__{condition.name}__{direction}__seed{noise_seed}",
        "posture": posture.name,
        "condition": condition.name,
        "condition_kind": condition.kind,
        "direction": direction,
        "direction_O": [float(x) for x in dir_O],
        "noise_seed": int(noise_seed),
        "init_seed": int(init_seed),
        "uses_global_loc": uses_global_loc,
        "loc_mode": condition.loc_mode if uses_global_loc else "none_policy_no_gloc",
        "force_n": float(force_n),
        "push_duration_s": float(protocol.push_ticks * DT) if force_n > 0.0 else 0.0,
        "push_impulse_ns": round(float(force_n * protocol.push_ticks * DT), 4) if force_n > 0.0 else 0.0,
        "fake_loc_offset_mm": float(protocol.fake_offset_mm) if condition.kind == "fake_loc" else 0.0,
        "fake_loc_ramp_s": float(protocol.fake_ramp_ticks * DT) if condition.kind == "fake_loc" else 0.0,
        "init_qpos_sha256": init_qpos_sha,
        "init_qvel_sha256": init_qvel_sha,
        "pre_qpos_sha256": None,
        "ref_sha256": None,
        "status": "error",
        "completed": False,
        "rejected": False,
        "fell": False,
        "non_finite": False,
        "error": None,
        "approach_ticks": 0,
        "hold_phase_ticks": 0,
        "expected_hold_phase_ticks": total_hold_phase_ticks,
        "sensor_delay_ticks": delay,
        "release_tick": t_release,
        "self_coll_ticks": 0,
        "self_coll_pct": 0.0,
        "has_self_coll": False,
        "torque_sat_pct": 0.0,
    }

    meas_list: list[np.ndarray] = []
    palm_list: list[np.ndarray] = []
    qv_list: list[np.ndarray] = []
    loc_xy_list: list[np.ndarray] = []
    true_pre_xy_list: list[np.ndarray] = []
    ref_origin_xy_O: np.ndarray | None = session.sparse5_ref[0, :2].copy()

    probe = _GovernorProbe(session.governor)
    session.governor = probe
    scenario = STANDING if posture.command is None else SINGLE_ARM
    check_static = condition.kind in ("fake_loc", "clean")
    row.update(scenario=scenario.name, resume_1s_ok=scenario.resume is None, resume_ticks=0)
    try:
        # Phase 1: Approach (only for single_arm)
        if posture.command is not None:
            try:
                _, traj, _ = session._compile(posture.command)
            except (CommandRejectedError, TypeError, KeyError, ValueError) as exc:
                row.update(status="rejected", rejected=True, error=str(exc))
                raise _EndTrial
            raw_end = np.column_stack((traj.sparse5_pos_W[-1], traj.sparse5_quat_W[-1]))
            target_wrist_W = session.judge_reference(raw_end)
            target_palm_W = session._palms(target_wrist_W)
            row["ref_sha256"] = sha256_array(np.concatenate([traj.sparse5_pos_W, traj.sparse5_quat_W], axis=-1))

            receipt = session._execute(posture.command, None, "manual", False, False)
            row["approach_ticks"] = int(receipt.get("steps_executed", 0))
            if receipt["status"] == "rejected":
                row.update(status="rejected", rejected=True, error=str(receipt.get("message", "rejected")))
                raise _EndTrial
            if not _finite(session):
                row.update(status="non_finite", non_finite=True, error="non_finite_during_approach")
                raise _EndTrial
            if session.fell:
                row.update(status="fell", fell=True, error="fell_during_approach")
                raise _EndTrial
            if receipt["status"] != "ok":
                row.update(status="error", error=f"unexpected_approach_status:{receipt}")
                raise _EndTrial
        else:
            target_wrist_W = session.judge_reference(session.sparse5_ref)
            target_palm_W = session._palms(target_wrist_W)
            row["ref_sha256"] = sha256_array(session.sparse5_ref)

        probe.phase = "hold"
        target_wrist_O = _pose_world_to_O(ep_frame, target_wrist_W)
        target_palm_O = _pose_world_to_O(ep_frame, target_palm_W)

        # Phase 2 + 3 + 4: Pre-hold -> Perturb -> Post-release hold
        hold_loc_start = len(loc_observer.global_loc_log) if loc_observer is not None else 0
        for step_idx in range(total_hold_phase_ticks):
            if step_idx == t_perturb_start:
                row["pre_qpos_sha256"] = sha256_array(session.data.qpos)
                row["pre_qvel_sha256"] = sha256_array(session.data.qvel)

            # Set external force strictly on MuJoCo xfrc_applied (never teleport qpos)
            if force_n > 0.0 and t_perturb_start <= step_idx < t_perturb_start + protocol.push_ticks:
                session.data.xfrc_applied[push_bid, :3] = force_world_xyz
                session.data.xfrc_applied[push_bid, 3:6] = 0.0
            else:
                session.data.xfrc_applied[push_bid, :] = 0.0

            # Set fake localization ramp counter (negative before onset -> 0 bias)
            if condition.kind == "fake_loc":
                fake_state["rel_tick"] = step_idx - t_perturb_start
            else:
                fake_state["rel_tick"] = -10**9

            true_pre_xy_list.append(ep_frame.world_to_O_point(session.sparse5_meas[0, :3])[:2].copy())
            session._idle()
            row["hold_phase_ticks"] += 1

            if not _finite(session):
                row.update(status="non_finite", non_finite=True, error=f"non_finite_at_hold_tick_{step_idx}")
                break
            meas_list.append(_pose_world_to_O(ep_frame, session.sparse5_meas))
            palm_list.append(_pose_world_to_O(ep_frame, session._palms(session.sparse5_meas)))
            qv_list.append(session.data.qvel[session.body.v].copy())
            if loc_observer is not None and len(loc_observer.global_loc_log) > hold_loc_start + step_idx:
                loc_xy_list.append(loc_observer.global_loc_log[hold_loc_start + step_idx][:2].copy())

            if session.fell:
                row.update(status="fell", fell=True, error=f"fell_at_hold_tick_{step_idx}")
                break
        else:
            row.update(status="completed", completed=True)
            if check_static and scenario.resume:
                probe.phase = "resume"
                _resume(session, scenario.resume, row)
                if session.fell or not _finite(session) or row["rejected"]:
                    row.update(status="resume_failed", completed=False, non_finite=not _finite(session))

    except _EndTrial:
        pass
    except FloatingPointError as exc:
        row.update(status="non_finite", non_finite=True, error=str(exc))
    except CommandRejectedError as exc:
        row.update(status="rejected", rejected=True, error=str(exc))
    finally:
        session.data.xfrc_applied[:] = 0.0
        row["governor_clip_mm"] = probe.reach_clip_mm
        probe.restore()
        session.governor = probe.governor

    # Aggregate safety stats over all frames executed in this episode
    n_frames = len(session.frames)
    self_coll_ticks = int(sum(1 for f in session.frames if f.get("self_coll", False)))
    # Each frame stores a joint/substep fraction, not a binary saturation event.
    torque_sat = sum(float(f["torque_sat"]) for f in session.frames)
    row.update(
        total_episode_ticks=n_frames,
        self_coll_ticks=self_coll_ticks,
        self_coll_pct=round(100.0 * self_coll_ticks / max(1, n_frames), 3),
        has_self_coll=bool(self_coll_ticks > 0),
        torque_sat_pct=round(100.0 * torque_sat / max(1, n_frames), 3),
        fell=bool(row["fell"] or session.fell),
        wall_s=round(time.monotonic() - t0_wall, 3),
    )

    if loc_observer is not None:
        row["loc_stats"] = dict(loc_observer.stats)
    else:
        row["loc_stats"] = None

    if meas_list and not row["non_finite"]:
        meas_arr = np.asarray(meas_list, dtype=np.float64)
        palm_arr = np.asarray(palm_list, dtype=np.float64)
        qv_arr = np.asarray(qv_list, dtype=np.float64)
        loc_arr = np.asarray(loc_xy_list, dtype=np.float64) if len(loc_xy_list) == len(meas_arr) else None
        true_pre_arr = np.asarray(true_pre_xy_list, dtype=np.float64) if len(true_pre_xy_list) == len(meas_arr) else None

        metrics = compute_trial_metrics(
            meas_O=meas_arr,
            palms_O=palm_arr,
            qv=qv_arr,
            target_wrist_O=target_wrist_O,
            target_palm_O=target_palm_O,
            active_hand_indices=posture.active_hand_indices,
            direction_xy=dir_xy_O,
            t_perturb_start=t_perturb_start,
            t_release=t_release,
            threshold_mm=protocol.threshold_mm,
            completed=bool(row["completed"]),
            fell=bool(row["fell"]),
            rejected=bool(row["rejected"]),
            non_finite=bool(row["non_finite"]),
            self_coll_ticks=self_coll_ticks,
            loc_est_xy_O=loc_arr,
            true_pre_xy_O=true_pre_arr,
            ref_origin_xy_O=ref_origin_xy_O,
        )
        row.update(metrics)
        # Same limits, probe, measurements and one-second resume command as
        # B-Hold. A short paired test is distinct from a full 26s/15s hold.
        if check_static and row["completed"] and len(palm_arr) - pre_ticks >= 5 * HZ:
            row.update(_hold_metrics(palm_arr[pre_ticks - 1:], qv_arr[pre_ticks:], target_palm_O))
            row["static_gates"] = _gates(row)
            row["static_passed"] = row["static_gates"]["all_passed"] and self_coll_ticks == 0

        # Save lightweight sampled trajectory for paired delta computation (always kept in memory,
        # optionally written to JSON with --save-traces)
        row["_root_xy_trace_mm"] = (meas_arr[:, 0, :2] * 1000.0).tolist()
        row["_active_wrist_xyz_trace_mm"] = (meas_arr[:, list(posture.active_hand_indices), :3] * 1000.0).tolist()
        row["_t_perturb_start"] = t_perturb_start
        row["_t_release"] = t_release
        if save_traces:
            row["trace"] = {
                "t_perturb_start": t_perturb_start,
                "t_release": t_release,
                "root_xy_mm": np.round(meas_arr[:, 0, :2] * 1000.0, 2).tolist(),
                "active_wrist_xyz_mm": np.round(
                    meas_arr[:, list(posture.active_hand_indices), :3] * 1000.0, 2
                ).tolist(),
                "foot_xy_mm": np.round(meas_arr[:, 4:6, :2] * 1000.0, 2).tolist(),
            }

    return row


def attach_paired_clean_deltas(rows: list[dict[str, Any]]) -> None:
    """Match within sensor mode. Never subtract a noisy control from an oracle trial."""
    def key(row):
        return row["posture"], row["noise_seed"], row["loc_mode"]
    fields = ("init_qpos_sha256", "init_qvel_sha256", "ref_sha256", "pre_qpos_sha256", "pre_qvel_sha256")
    controls = {key(r): r for r in rows if r["condition"].startswith("clean_hold") and r["completed"]}
    for r in rows:
        r.update(paired_vs_clean_peak_root_xy_mm=None, paired_vs_clean_2s_root_xy_mm=None,
                 paired_vs_clean_2s_active_wrist_mm=None)
        if not r["completed"] or r["condition"].startswith("clean_hold"):
            continue
        base = controls.get(key(r))
        if base is None or "_root_xy_trace_mm" not in r or "_root_xy_trace_mm" not in base:
            r["pair_status"] = "missing_control_or_trace"
            continue
        if any(not r.get(k) or base.get(k) != r[k] for k in fields):
            r["pair_status"] = "prestate_mismatch"
            continue
        r.update(pair_status="matched", control_case_id=base["case_id"])
        r_root = np.asarray(r["_root_xy_trace_mm"], dtype=np.float64)
        b_root = np.asarray(base["_root_xy_trace_mm"], dtype=np.float64)
        r_w = np.asarray(r["_active_wrist_xyz_trace_mm"], dtype=np.float64)
        b_w = np.asarray(base["_active_wrist_xyz_trace_mm"], dtype=np.float64)
        n_common = min(len(r_root), len(b_root))
        t0 = int(r["_t_perturb_start"])
        t2 = int(r["_t_release"]) + 2 * HZ - 1
        if n_common > t0:
            diff_root = np.linalg.norm(r_root[t0:n_common] - b_root[t0:n_common], axis=-1)
            r["paired_vs_clean_peak_root_xy_mm"] = _safe_round(float(diff_root.max()))
        else:
            r["paired_vs_clean_peak_root_xy_mm"] = None
        if t2 < n_common:
            r["paired_vs_clean_2s_root_xy_mm"] = _safe_round(float(np.linalg.norm(r_root[t2] - b_root[t2])))
            r["paired_vs_clean_2s_active_wrist_mm"] = _safe_round(
                float(np.linalg.norm(r_w[t2] - b_w[t2], axis=-1).max())
            )
        else:
            r["paired_vs_clean_2s_root_xy_mm"] = None
            r["paired_vs_clean_2s_active_wrist_mm"] = None

    # Strip internal trace buffers before serialization
    for r in rows:
        r.pop("_root_xy_trace_mm", None)
        r.pop("_active_wrist_xyz_trace_mm", None)
        r.pop("_t_perturb_start", None)
        r.pop("_t_release", None)


def _stat_block(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "max": None, "min": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean": round(float(arr.mean()), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "max": round(float(arr.max()), 3),
        "min": round(float(arr.min()), 3),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize outcomes by condition and (posture, condition), retaining all failures."""
    metric_keys = (
        "init_root_xy_err_mm",
        "init_active_wrist_err_mm",
        "peak_disp_root_xy_mm",
        "peak_disp_active_wrist_mm",
        "residual_2s_root_xy_mm",
        "residual_2s_active_wrist_mm",
        "abs_2s_root_xy_err_mm",
        "abs_2s_active_wrist_err_mm",
        "abs_2s_root_3d_err_mm",
        "abs_2s_wrist_max_err_mm",
        "abs_2s_active_palm_err_mm",
        "post_2s_tail_mean_abs_root_xy_err_mm",
        "post_2s_tail_mean_abs_active_wrist_err_mm",
        "foot_drift_max_xy_mm",
        "foot_drift_2s_xy_mm",
        "stance_foot_slip_xy_mm",
        "hold_p2p_root_3d_mm",
        "hold_p2p_active_wrist_mm",
        "hold_p2p_active_palm_mm",
        "paired_vs_clean_peak_root_xy_mm",
        "paired_vs_clean_2s_root_xy_mm",
    )
    gate_keys = (
        "safe_completed",
        "residual_2s_both_le_15mm",
        "abs_2s_both_le_15mm",
        "tail2s_mean_abs_both_le_15mm",
        "all_2s_le_15mm",
    )

    def _agg(group: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(group)
        completed = [r for r in group if r.get("completed")]
        entry: dict[str, Any] = {
            "total": total,
            "completed": len(completed),
            "incomplete": total - len(completed),
            "fell": int(sum(bool(r.get("fell")) for r in group)),
            "rejected": int(sum(bool(r.get("rejected")) for r in group)),
            "non_finite": int(sum(bool(r.get("non_finite")) for r in group)),
            "self_coll_cases": int(sum(bool(r.get("has_self_coll")) for r in group)),
            "step_detected_cases": int(sum(bool(r.get("step_detected")) for r in completed)),
            "failed_case_ids": [
                r["case_id"]
                for r in group
                if not r.get("completed") or r.get("fell") or r.get("rejected") or r.get("non_finite") or r.get("has_self_coll")
            ],
        }
        entry["failed"] = len(entry["failed_case_ids"])
        if all(r.get("condition_kind") in ("fake_loc", "clean") for r in group):
            entry["static_passed"] = sum(bool(r.get("static_passed")) for r in group)
        entry["gates"] = {}
        for gk in gate_keys:
            passed = int(sum(bool((r.get("gates") or {}).get(gk, False)) for r in group))
            entry["gates"][gk] = {
                "passed": passed,
                "total": total,
                "pct": round(100.0 * passed / max(1, total), 2),
            }
        entry["metrics"] = {}
        for mk in metric_keys:
            vals = [float(r[mk]) for r in completed if r.get(mk) is not None and math.isfinite(float(r[mk]))]
            entry["metrics"][mk] = _stat_block(vals)
        return entry

    by_condition: dict[str, Any] = {}
    for cond in dict.fromkeys(r["condition"] for r in rows):
        by_condition[cond] = _agg([r for r in rows if r["condition"] == cond])

    by_posture_condition: dict[str, Any] = {}
    for posture in dict.fromkeys(r["posture"] for r in rows):
        for cond in dict.fromkeys(r["condition"] for r in rows if r["posture"] == posture):
            key = f"{posture}__{cond}"
            by_posture_condition[key] = _agg(
                [r for r in rows if r["posture"] == posture and r["condition"] == cond]
            )

    return {
        "overall": _agg(rows),
        "by_condition": by_condition,
        "by_posture_condition": by_posture_condition,
    }


def run_route_c_perturb(
    policy_yaml: str | Path,
    *,
    settle_policy_yaml: str | Path | None = None,
    postures: Sequence[str] = DEFAULT_POSTURES,
    directions: Sequence[str] = DEFAULT_DIRECTIONS,
    conditions: Sequence[str] = DEFAULT_CONDITIONS,
    noise_seeds: Sequence[int] = DEFAULT_NOISE_SEEDS,
    init_seed: int = 0,
    protocol: PerturbProtocol | None = None,
    robot: str = "unitree_g1_plus",
    hand_id: str = "dex3_1",
    pd_source: str = "robot",
    effort_source: str = "robot",
    neck_mode: str = "neutral_pd",
    allow_cross_robot: bool = False,
    route_a_arm: str = "A0",
    reference_mode: str = "baseline",
    save_traces: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the Route C paired physical perturbation & fake-loc benchmark."""
    t_start = time.monotonic()
    proto = protocol if protocol is not None else PerturbProtocol()
    policy_path = Path(policy_yaml).expanduser().resolve(strict=True)
    settle_path = (
        Path(settle_policy_yaml).expanduser().resolve(strict=True)
        if settle_policy_yaml is not None
        else None
    )
    if settle_path is not None and (pd_source == "policy" or effort_source == "policy"):
        raise ValueError(
            "--settle-policy-yaml requires --pd-source robot --effort-source robot so PD/effort gains are invariant."
        )

    for p in postures:
        if p not in POSTURE_SPECS:
            raise ValueError(f"Unknown posture {p!r}; expected {tuple(POSTURE_SPECS)}")
    for d in directions:
        if d not in DIRECTION_VECTORS_O or d == "none":
            raise ValueError(f"Unknown direction {d!r}; expected one of +y, -y, +x, -x")
    for c in conditions:
        if c not in CONDITION_SPECS:
            raise ValueError(f"Unknown condition {c!r}; expected {ALL_CONDITIONS}")
    if not postures or not directions or not conditions or not noise_seeds:
        raise ValueError("Empty trial schedule")
    if any(len(set(values)) != len(values) for values in (postures, directions, conditions, noise_seeds)):
        raise ValueError("Duplicate cases in schedule")
    if proto.threshold_mm != 15.0:
        raise ValueError("The 2 s gates require exactly 15 mm")

    # Build adapter & session
    session_policy_path = settle_path if settle_path is not None else policy_path
    eval_adapter = resolve_eval_adapter(
        policy_yaml=policy_path,
        reference_mode=reference_mode,
        route_a_arm=route_a_arm,
        policy_loc_mode=None,
    )
    session_adapter = resolve_eval_adapter(
        policy_yaml=session_policy_path,
        reference_mode=reference_mode,
        route_a_arm=route_a_arm,
        policy_loc_mode=None,
    )

    sess_kwargs: dict[str, Any] = dict(
        robot=robot,
        policy_yaml=session_policy_path,
        hand_id=hand_id,
        paused=True,
        pd_source=pd_source,
        effort_source=effort_source,
        neck_mode=neck_mode,
        allow_cross_robot=allow_cross_robot,
        feedback_mode="b2",
        strict_b2_contract=(hand_id == "dex3_1"),
        governor_drift_feedback=False,
        neck_rotation_only=True,
        b2_s0_adapter=session_adapter,
    )

    rows: list[dict[str, Any]] = []
    with ExitStack() as stack:
        session = stack.enter_context(WebSimSession(**sess_kwargs))
        if settle_path is not None:
            settle_policy = session.policy
            eval_policy = Sparse5RuntimePolicy.from_yaml(
                policy_path,
                target_joint_names=session.spec.joint_names,
                intra_op_num_threads=1,
            )
        else:
            settle_policy = None
            eval_policy = session.policy

        assert eval_policy is not None
        eval_onnx_path = eval_policy.cfg.model_path
        eval_onnx_sha = sha256_file(eval_onnx_path)
        eval_yaml_sha = sha256_file(policy_path)
        body_meta = session.body.metadata()

        # Build explicit trial schedule
        schedule: list[tuple[PostureSpec, ConditionSpec, str, int]] = []
        for p_name in postures:
            p_spec = POSTURE_SPECS[p_name]
            for c_name in conditions:
                c_spec = CONDITION_SPECS[c_name]
                oracle = c_spec.loc_mode == "oracle_sim"
                if oracle and not eval_policy.expects_global_loc:
                    continue
                seeds = noise_seeds if not oracle and eval_policy.expects_global_loc else noise_seeds[:1]
                dirs_for_cond = directions if c_spec.directional else ("none",)
                for d_name in dirs_for_cond:
                    for seed in seeds:
                        schedule.append((p_spec, c_spec, d_name, int(seed)))

        for idx, (p_spec, c_spec, d_name, seed) in enumerate(schedule, 1):
            if session._closed.is_set():
                stack.close()
                session = stack.enter_context(WebSimSession(**sess_kwargs))
                if settle_path is None:
                    eval_policy = session.policy
                else:
                    settle_policy = session.policy
            row = session._call(
                partial(
                    _run_single_trial,
                    session,
                    eval_policy=eval_policy,
                    settle_policy=settle_policy,
                    posture=p_spec,
                    direction=d_name,
                    condition=c_spec,
                    noise_seed=seed,
                    init_seed=init_seed,
                    protocol=proto,
                    save_traces=save_traces,
                )
            )
            rows.append(row)
            if verbose:
                print(
                    f"[{idx:02d}/{len(schedule):02d}] {row['case_id']} status={row['status']} "
                    f"peak_r={row.get('peak_disp_root_xy_mm')}mm "
                    f"res2s_r={row.get('residual_2s_root_xy_mm')}mm "
                    f"abs2s_r={row.get('abs_2s_root_xy_err_mm')}mm "
                    f"abs2s_w={row.get('abs_2s_active_wrist_err_mm')}mm "
                    f"foot={row.get('foot_drift_max_xy_mm')}mm "
                    f"p2p_r={row.get('hold_p2p_root_3d_mm')}mm "
                    f"coll={row['self_coll_ticks']} ({row['wall_s']}s)",
                    flush=True,
                )

    if not rows:
        raise ValueError("No applicable trials for this policy")
    attach_paired_clean_deltas(rows)
    summary = summarize_rows(rows)

    return {
        "schema": "s0.route_c_perturb.v2",
        "git_sha": git_sha_for_repo(),
        "policy_yaml": str(policy_path),
        "policy_onnx": str(eval_onnx_path),
        "policy_onnx_sha256": eval_onnx_sha,
        "policy_yaml_sha256": eval_yaml_sha,
        "expects_global_loc": bool(getattr(eval_policy, "expects_global_loc", False)),
        "settle_policy_yaml": str(settle_path) if settle_path is not None else None,
        "settle_policy_yaml_sha256": sha256_file(settle_path) if settle_path is not None else None,
        "robot": robot,
        "hand_id": hand_id,
        "feedback_mode": "b2",
        "reference_mode": reference_mode,
        "route_a_arm": route_a_arm,
        "adapter_manifest": eval_adapter.manifest_metadata(policy_yaml_override=policy_path),
        "body_metadata": body_meta,
        "neck_mode": neck_mode,
        "grasped_object": False,
        "protocol": proto.to_dict(),
        "postures": list(postures),
        "directions": list(directions),
        "conditions": list(conditions),
        "noise_seeds": [int(s) for s in noise_seeds],
        "init_seed": int(init_seed),
        "total_wall_s": round(time.monotonic() - t_start, 3),
        "summary": summary,
        "cases": rows,
    }


def _parse_csv(raw: str) -> tuple[str, ...]:
    items = tuple(x.strip() for x in raw.split(",") if x.strip())
    if not items:
        raise ValueError("Expected non-empty comma-separated list")
    return items


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    items = tuple(int(x.strip()) for x in raw.split(",") if x.strip())
    if not items:
        raise ValueError("Expected non-empty comma-separated integer list")
    return items


def _parse_float_csv(raw: str) -> tuple[float, ...]:
    items = tuple(float(x.strip()) for x in raw.split(",") if x.strip())
    if not items:
        raise ValueError("Expected non-empty comma-separated float list")
    return items


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--policy-yaml", type=Path, required=True, help="Policy YAML to evaluate (B9a, T9, C1-3, ...)")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON report path")
    parser.add_argument(
        "--settle-policy-yaml",
        type=Path,
        default=None,
        help="Optional frozen settle policy YAML (e.g. T9) to share bit-exact post-settle qpos/qvel & compiled ref across policies",
    )
    parser.add_argument(
        "--postures",
        default=",".join(DEFAULT_POSTURES),
        help=f"Comma-separated postures from {tuple(POSTURE_SPECS)} (default: {','.join(DEFAULT_POSTURES)})",
    )
    parser.add_argument(
        "--directions",
        default=",".join(DEFAULT_DIRECTIONS),
        help="Comma-separated directions from +y,-y,+x,-x (default: +y,-y)",
    )
    parser.add_argument(
        "--conditions",
        default=",".join(DEFAULT_CONDITIONS),
        help=f"Comma-separated conditions from {ALL_CONDITIONS} (default: {','.join(DEFAULT_CONDITIONS)})",
    )
    parser.add_argument(
        "--noise-seeds",
        default=",".join(str(s) for s in DEFAULT_NOISE_SEEDS),
        help="Comma-separated localization noise seeds (default: 0,1,2)",
    )
    parser.add_argument("--init-seed", type=int, default=0, help="Fixed initial state reset seed (default: 0)")
    parser.add_argument("--push-body", default=DEFAULT_PUSH_BODY, help=f"MuJoCo body receiving force (default: {DEFAULT_PUSH_BODY})")
    parser.add_argument("--main-force-n", type=float, default=DEFAULT_MAIN_FORCE_N, help=f"Main push force in N (default: {DEFAULT_MAIN_FORCE_N})")
    parser.add_argument("--small-force-n", type=float, default=DEFAULT_SMALL_FORCE_N, help=f"Small (~10mm) push force in N (default: {DEFAULT_SMALL_FORCE_N})")
    parser.add_argument("--push-duration-s", type=float, default=DEFAULT_PUSH_DURATION_S, help=f"External force pulse duration in s (default: {DEFAULT_PUSH_DURATION_S})")
    parser.add_argument("--fake-offset-mm", type=float, default=DEFAULT_FAKE_OFFSET_MM, help=f"Fake slow XY localization offset in mm (default: {DEFAULT_FAKE_OFFSET_MM})")
    parser.add_argument("--fake-ramp-s", type=float, default=DEFAULT_FAKE_RAMP_S, help=f"Fake localization offset ramp duration in s (default: {DEFAULT_FAKE_RAMP_S})")
    parser.add_argument("--pre-hold-s", type=float, default=DEFAULT_PRE_HOLD_S, help=f"Pre-perturbation hold duration in s (default: {DEFAULT_PRE_HOLD_S})")
    parser.add_argument("--post-hold-s", type=float, default=DEFAULT_POST_HOLD_S, help=f"Post-release hold duration in s (default: {DEFAULT_POST_HOLD_S})")
    parser.add_argument("--threshold-mm", type=float, default=DEFAULT_THRESHOLD_MM, help=f"2s recovery threshold in mm (default: {DEFAULT_THRESHOLD_MM})")
    parser.add_argument("--robot", choices=("unitree_g1", "unitree_g1_plus"), default="unitree_g1_plus")
    parser.add_argument("--hand-id", choices=("dex3_1", "none"), default="dex3_1")
    parser.add_argument("--route-a-arm", default="A0")
    parser.add_argument("--reference-mode", default="baseline")
    parser.add_argument("--save-traces", action="store_true", help="Include per-tick root/wrist/foot XY traces in output JSON")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-case progress lines")
    parser.add_argument(
        "--calibrate-forces",
        default=None,
        help="Optional comma-separated force list (N) for quick push_main_gt force sweep calibration",
    )
    add_control_args(parser)
    parser.set_defaults(pd_source="robot", effort_source="robot", neck_mode="neutral_pd")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    # Enforce single-threaded BLAS/OpenMP safety if not already set by caller
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    parser = build_arg_parser()
    args = parser.parse_args(argv)
    postures = _parse_csv(args.postures)
    directions = _parse_csv(args.directions)
    conditions = _parse_csv(args.conditions)
    noise_seeds = _parse_int_csv(args.noise_seeds)

    if args.calibrate_forces is not None:
        forces = _parse_float_csv(args.calibrate_forces)
        sweep_reports = []
        for f_n in forces:
            proto = PerturbProtocol(
                push_body=args.push_body,
                main_force_n=f_n,
                small_force_n=args.small_force_n,
                push_duration_s=args.push_duration_s,
                fake_offset_mm=args.fake_offset_mm,
                fake_ramp_s=args.fake_ramp_s,
                pre_hold_s=args.pre_hold_s,
                post_hold_s=args.post_hold_s,
                threshold_mm=args.threshold_mm,
            )
            rep = run_route_c_perturb(
                args.policy_yaml,
                settle_policy_yaml=args.settle_policy_yaml,
                postures=postures,
                directions=directions,
                conditions=("push_main_gt",),
                noise_seeds=(noise_seeds[0],),
                init_seed=args.init_seed,
                protocol=proto,
                robot=args.robot,
                hand_id=args.hand_id,
                pd_source=args.pd_source,
                effort_source=args.effort_source,
                neck_mode=args.neck_mode,
                allow_cross_robot=args.allow_cross_robot,
                route_a_arm=args.route_a_arm,
                reference_mode=args.reference_mode,
                save_traces=False,
                verbose=not args.quiet,
            )
            sweep_reports.append({"force_n": f_n, "summary": rep["summary"], "cases": rep["cases"]})
        out = {
            "schema": "s0.route_c_perturb.calibration_sweep.v1",
            "policy_yaml": str(args.policy_yaml.expanduser().resolve()),
            "settle_policy_yaml": str(args.settle_policy_yaml.expanduser().resolve())
            if args.settle_policy_yaml
            else None,
            "push_body": args.push_body,
            "push_duration_s": args.push_duration_s,
            "forces_n": list(forces),
            "sweep": sweep_reports,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Calibration sweep written to {args.output}", flush=True)
        return 0

    proto = PerturbProtocol(
        push_body=args.push_body,
        main_force_n=args.main_force_n,
        small_force_n=args.small_force_n,
        push_duration_s=args.push_duration_s,
        fake_offset_mm=args.fake_offset_mm,
        fake_ramp_s=args.fake_ramp_s,
        pre_hold_s=args.pre_hold_s,
        post_hold_s=args.post_hold_s,
        threshold_mm=args.threshold_mm,
    )
    report = run_route_c_perturb(
        args.policy_yaml,
        settle_policy_yaml=args.settle_policy_yaml,
        postures=postures,
        directions=directions,
        conditions=conditions,
        noise_seeds=noise_seeds,
        init_seed=args.init_seed,
        protocol=proto,
        robot=args.robot,
        hand_id=args.hand_id,
        pd_source=args.pd_source,
        effort_source=args.effort_source,
        neck_mode=args.neck_mode,
        allow_cross_robot=args.allow_cross_robot,
        route_a_arm=args.route_a_arm,
        reference_mode=args.reference_mode,
        save_traces=args.save_traces,
        verbose=not args.quiet,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    ov = report["summary"]["overall"]
    print(
        f"Route-C Perturb complete: {ov['completed']}/{ov['total']} completed "
        f"(fell={ov['fell']} rej={ov['rejected']} non_finite={ov['non_finite']} coll={ov['self_coll_cases']}) "
        f"wall={report['total_wall_s']}s -> {args.output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
