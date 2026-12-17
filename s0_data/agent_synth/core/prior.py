"""Dimensionless gait fits. Phase zero is left liftoff, increasing by pi per step."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

_ASSETS = Path(__file__).resolve().parents[3] / "s0_assets"
_TAU = np.linspace(0.0, 1.0, 33)


@lru_cache(maxsize=32)
def load_motion_prior(robot: str) -> dict:
    """Load once per morphology. Missing assets use a generic, scale-free gait."""
    if robot == "unitree_g1_plus":
        # Same leg geometry and standing pose. Reuse the measured G1 gait fit.
        return dict(load_motion_prior("unitree_g1"), robot=robot, source_robot="unitree_g1")
    path = _ASSETS / robot / "motion_prior.json"
    if Path(robot).name == robot and path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    z = _TAU**2 * (1 - _TAU) ** 4
    return {
        "robot": robot,
        "source": "dimensionless_fallback",
        "gait": {
            "ref_froude": 0.28,
            "step_len_norm_min": 0.12,
            "swing_dur_norm_b0": 2.2,
            "swing_dur_norm_b1": -1.0,
            "ds_ratio_c0": 0.18,
            "ds_ratio_c1": -0.3,
        },
        "swing": {
            "lift_norm_c0": 0.028,
            "lift_norm_c1": 0.08,
            "lift_norm_c2": 0.08,
            "z_curve_33": z / z.max(),
            "pitch_curve_33_rad": 0.3 * z / z.max(),
        },
        "pelvis": {
            "z_wave_norm": {"mean": -0.02, "c2": -0.012, "s2": 0.0},
            "y_sway_norm": {"c1": 0.06, "s1": -0.35},
            "max_walk_drop_norm": 0.05,
        },
        "arm_swing": {
            "left_x_norm": {"c1": 0.21, "s1": 0.0},
            "left_z_norm": {"c1": 0.04, "s1": 0.0},
            "pitch_amp_rad": 0.35,
        },
        "torso": {"yaw_counter_rad": {"c1": -0.1, "s1": 0.0}, "turn_yaw_lead_gain": 0.08},
    }


def compute_swing_lift_m(prior, step_len_m, froude, leg_len):
    fit = prior["swing"]
    lift = leg_len * (fit["lift_norm_c0"] + fit["lift_norm_c2"] * froude) + fit["lift_norm_c1"] * step_len_m
    return np.clip(lift, fit.get("lift_min_m", 0.022 * leg_len), fit.get("lift_max_m", 0.18 * leg_len))


def _swing_curve(values, tau):
    # The detector sees the foot already airborne at its first sample. Taper
    # the edges to prevent the measurement threshold producing a takeoff spike.
    t = np.clip(tau, 0.0, 1.0)
    edge = np.minimum(1.0, np.minimum(t, 1.0 - t) / 0.14)
    return np.interp(t, _TAU, values) * edge**2 * (3.0 - 2.0 * edge)


def eval_swing_z_curve(prior, tau):
    return _swing_curve(prior["swing"]["z_curve_33"], tau)


def eval_swing_pitch_curve(prior, tau):
    return _swing_curve(prior["swing"]["pitch_curve_33_rad"], tau)


class GaitTiming(NamedTuple):
    swing_s: float
    ds_ratio: float
    froude: float

    @property
    def period_s(self):
        return self.swing_s / (1.0 - self.ds_ratio)


def compute_gait_timing(prior, step_len_m, leg_len, desired_speed_mps=None):
    """Step length is the displacement of one ankle across a swing."""
    gait = prior["gait"]
    scale = math.sqrt(leg_len / 9.81)
    speed = step_len_m / (4.5 * scale) if desired_speed_mps is None else desired_speed_mps
    fr = min(0.55, max(0.0, speed / math.sqrt(9.81 * leg_len)))
    swing = scale * (gait["swing_dur_norm_b0"] + gait["swing_dur_norm_b1"] * fr)
    ds = gait["ds_ratio_c0"] + gait["ds_ratio_c1"] * (fr - gait["ref_froude"])
    return GaitTiming(swing, min(0.24, max(0.14, ds)), fr)


def eval_pelvis_wave(prior, phase_rad, walk_env, leg_len, half_stance_y):
    fit = prior["pelvis"]
    y, z = fit["y_sway_norm"], fit["z_wave_norm"]
    sway = y["c1"] * np.cos(phase_rad) + y["s1"] * np.sin(phase_rad)
    # Suppress positive standing-height bias on robots with flexed nominal knees.
    dz = min(z["mean"], 0.0) + z["c2"] * np.cos(2 * phase_rad) + z["s2"] * np.sin(2 * phase_rad)
    return half_stance_y * sway * walk_env, leg_len * np.maximum(dz, -fit["max_walk_drop_norm"]) * walk_env


def eval_upper_body_walk(prior, phase_rad, walk_env, arm_reach, turn_rate_radps):
    """Return contralateral wrist X, Z and pitch deltas, and torso yaw."""
    arm, torso = prior["arm_swing"], prior["torso"]
    c, s = np.cos(phase_rad), np.sin(phase_rad)

    def first(fit):
        return fit["c1"] * c + fit["s1"] * s

    dx = arm_reach * first(arm["left_x_norm"])
    dz = arm_reach * first(arm["left_z_norm"])
    pitch = -0.5 * arm["pitch_amp_rad"] * c
    counter = torso["yaw_counter_rad"]
    # Limit the harmonic to a comfortable 14-degree peak-to-peak turn.
    yaw = first(counter) * 0.12 / max(0.12, math.hypot(counter["c1"], counter["s1"]))
    lead = max(0.08, torso["turn_yaw_lead_gain"]) * turn_rate_radps
    return dx * walk_env, dz * walk_env, pitch * walk_env, (yaw + lead) * walk_env
