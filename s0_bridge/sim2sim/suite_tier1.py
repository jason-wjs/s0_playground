"""Automated SparseToBody Tier-1 showcase test generator and evaluator.

Tasks:
  1. static_hold      - quiet bipedal standing
  2. wrist_shift      - independent left/right wrist target shifts within arm reach
  3. torso_bow        - forward torso pitch bow and recovery
  4. crouch           - vertical pelvis crouch and stand-up
  5. push_disturbance - external horizontal push impulse on pelvis during stance
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from s0_assets.registry import S0RobotSpec
from s0_bridge.runtime.math_utils import axis_angle_to_quat, quat_mul

if TYPE_CHECKING:
    from s0_bridge.runtime.sparse5_policy import Sparse5RuntimePolicy
    from s0_bridge.sim2sim.runner import Sim2SimEvaluator


@dataclass
class Tier1Task:
    name: str
    description: str
    trajectory: np.ndarray  # (T, 6, 7) world-frame sparse5 keypoints
    max_pelvis_err_m: float = 0.25
    max_wrist_err_m: float = 0.30
    max_ankle_err_m: float = 0.20
    max_tilt_deg: float = 35.0
    max_torso_ori_err_deg: float | None = None
    push_step_range: tuple[int, int] | None = None
    push_force_world: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def make_disturbance_fn(self, pelvis_body_id: int) -> Callable[[int, Any, Any], None] | None:
        if self.push_step_range is None:
            return None
        s0, s1 = self.push_step_range
        fx, fy, fz = self.push_force_world

        def _apply(step_idx: int, _model: Any, data: Any) -> None:
            if s0 <= step_idx < s1:
                data.xfrc_applied[pelvis_body_id, 0] += fx
                data.xfrc_applied[pelvis_body_id, 1] += fy
                data.xfrc_applied[pelvis_body_id, 2] += fz

        return _apply


def _smooth_pulse(n: int, start: int, peak_start: int, peak_end: int, end: int) -> np.ndarray:
    """Smooth C1 raised-cosine envelope in [0, 1]."""
    w = np.zeros(n, dtype=np.float32)
    for t in range(n):
        if start <= t < peak_start and peak_start > start:
            u = (t - start) / float(peak_start - start)
            w[t] = 0.5 * (1.0 - np.cos(np.pi * u))
        elif peak_start <= t < peak_end:
            w[t] = 1.0
        elif peak_end <= t < end and end > peak_end:
            u = (t - peak_end) / float(end - peak_end)
            w[t] = 0.5 * (1.0 + np.cos(np.pi * u))
    return w


def generate_tier1_tasks(
    spec: S0RobotSpec,
    standing_kp: np.ndarray,
    *,
    fps: float = 50.0,
) -> list[Tier1Task]:
    """Generate the 5 SparseToBody Tier-1 reference trajectories anchored to ``standing_kp (6, 7)``."""
    base = np.asarray(standing_kp, dtype=np.float32).reshape(6, 7)
    reach = float(spec.morphology.arm_reach_m)
    z0 = float(spec.morphology.standing_pelvis_z_m)
    mass = float(spec.morphology.total_mass_kg)

    # 1. Static hold (3.0 s)
    t_hold = int(round(3.0 * fps))
    traj_hold = np.repeat(base[None, :, :], t_hold, axis=0)

    # 2. Independent wrist shift (4.0 s): left wrist forward+up, then right wrist lateral+up
    t_wrist = int(round(4.0 * fps))
    traj_wrist = np.repeat(base[None, :, :], t_wrist, axis=0)
    w_left = _smooth_pulse(t_wrist, int(0.3 * fps), int(1.0 * fps), int(1.6 * fps), int(2.2 * fps))
    w_right = _smooth_pulse(t_wrist, int(1.8 * fps), int(2.5 * fps), int(3.1 * fps), int(3.7 * fps))
    amp = 0.35 * reach
    traj_wrist[:, 2, 0] += w_left * amp  # left wrist +X
    traj_wrist[:, 2, 2] += w_left * (0.6 * amp)  # left wrist +Z
    traj_wrist[:, 3, 1] -= w_right * (0.7 * amp)  # right wrist -Y (outward)
    traj_wrist[:, 3, 2] += w_right * (0.6 * amp)  # right wrist +Z

    # 3. Torso bow (4.0 s): 20 deg forward pitch on torso
    t_bow = int(round(4.0 * fps))
    traj_bow = np.repeat(base[None, :, :], t_bow, axis=0)
    w_bow = _smooth_pulse(t_bow, int(0.5 * fps), int(1.5 * fps), int(2.3 * fps), int(3.3 * fps))
    max_pitch_rad = float(np.radians(20.0))
    for t in range(t_bow):
        ang = float(w_bow[t]) * max_pitch_rad
        dq = axis_angle_to_quat(np.array([0.0, 1.0, 0.0], dtype=np.float32), ang)
        traj_bow[t, 1, 3:7] = quat_mul(dq, base[1, 3:7])
        # Slight forward shift of wrists to remain natural with bow
        traj_bow[t, 2:4, 0] += float(w_bow[t]) * 0.05
        traj_bow[t, 2:4, 2] -= float(w_bow[t]) * 0.03

    # 4. Crouch (4.0 s): vertical pelvis + upper body squat
    t_crouch = int(round(4.0 * fps))
    traj_crouch = np.repeat(base[None, :, :], t_crouch, axis=0)
    w_crouch = _smooth_pulse(t_crouch, int(0.5 * fps), int(1.5 * fps), int(2.3 * fps), int(3.3 * fps))
    dz = min(0.14, 0.14 * z0)
    traj_crouch[:, 0:4, 2] -= w_crouch[:, None] * dz  # pelvis, torso, both wrists lower; ankles fixed

    # 5. Push disturbance (4.0 s): lateral impulse on pelvis at t = 1.0..1.2 s
    t_push = int(round(4.0 * fps))
    traj_push = np.repeat(base[None, :, :], t_push, axis=0)
    push_force_n = 1.2 * mass  # ~42 N for G1 (35 kg), ~68 N for A3 (56.8 kg)

    return [
        Tier1Task(
            name="static_hold",
            description="Quiet bipedal standing hold (3.0 s)",
            trajectory=traj_hold,
            max_pelvis_err_m=0.15,
            max_wrist_err_m=0.20,
            max_ankle_err_m=0.15,
            max_tilt_deg=25.0,
        ),
        Tier1Task(
            name="wrist_shift",
            description="Independent left/right wrist shifts within arm reach (4.0 s)",
            trajectory=traj_wrist,
            max_pelvis_err_m=0.20,
            max_wrist_err_m=0.25,
            max_ankle_err_m=0.15,
            max_tilt_deg=30.0,
        ),
        Tier1Task(
            name="torso_bow",
            description="20 deg forward torso pitch bow and recovery (4.0 s)",
            trajectory=traj_bow,
            max_pelvis_err_m=0.20,
            max_wrist_err_m=0.25,
            max_ankle_err_m=0.15,
            max_tilt_deg=40.0,
            max_torso_ori_err_deg=15.0,
        ),
        Tier1Task(
            name="crouch",
            description=f"Vertical pelvis crouch (-{dz:.2f} m) and stand-up (4.0 s)",
            trajectory=traj_crouch,
            max_pelvis_err_m=0.25,
            max_wrist_err_m=0.25,
            max_ankle_err_m=0.15,
            max_tilt_deg=35.0,
        ),
        Tier1Task(
            name="push_disturbance",
            description=f"Lateral push ({push_force_n:.1f} N for 0.2 s) during stance (4.0 s)",
            trajectory=traj_push,
            max_pelvis_err_m=0.35,
            max_wrist_err_m=0.35,
            max_ankle_err_m=0.25,
            max_tilt_deg=40.0,
            push_step_range=(int(1.0 * fps), int(1.2 * fps)),
            push_force_world=(0.0, push_force_n, 0.0),
        ),
    ]


def run_tier1_suite(
    evaluator: Sim2SimEvaluator,
    policy: Sparse5RuntimePolicy | None = None,
    *,
    wrist_payload_kg: float = 0.0,
    task_names: list[str] | None = None,
) -> dict[str, Any]:
    """Run all (or selected) SparseToBody Tier-1 tasks and return structured pass/fail report."""
    evaluator.configure(policy)
    standing_kp = evaluator.get_standing_keypoints()
    tasks = generate_tier1_tasks(evaluator.spec, standing_kp, fps=evaluator.control_freq_hz)
    if task_names:
        selected = set(task_names)
        tasks = [t for t in tasks if t.name in selected]

    results: dict[str, Any] = {}
    num_passed = 0
    for task in tasks:
        disturb_fn = task.make_disturbance_fn(evaluator.pelvis_body_id)
        metrics = evaluator.eval_trajectory(
            task.trajectory,
            policy=policy,
            wrist_payload_kg=wrist_payload_kg,
            disturbance_fn=disturb_fn,
        )
        passed = (
            (not metrics["fell"])
            and metrics["completion_ratio"] >= 1.0
            and metrics["max_tilt_deg"] <= task.max_tilt_deg
            and metrics["pelvis_pos_err_m"] <= task.max_pelvis_err_m
            and metrics["wrist_pos_err_m"] <= task.max_wrist_err_m
            and metrics["ankle_pos_err_m"] <= task.max_ankle_err_m
            and (
                task.max_torso_ori_err_deg is None
                or metrics.get("torso_ori_err_deg", 0.0) <= task.max_torso_ori_err_deg
            )
        )
        if passed:
            num_passed += 1
        thresholds: dict[str, Any] = {
            "max_tilt_deg": task.max_tilt_deg,
            "max_pelvis_err_m": task.max_pelvis_err_m,
            "max_wrist_err_m": task.max_wrist_err_m,
            "max_ankle_err_m": task.max_ankle_err_m,
        }
        if task.max_torso_ori_err_deg is not None:
            thresholds["max_torso_ori_err_deg"] = task.max_torso_ori_err_deg
        results[task.name] = {
            "description": task.description,
            "passed": bool(passed),
            "thresholds": thresholds,
            "metrics": metrics,
        }

    return {
        **evaluator.metadata(),
        "closed_chain": evaluator.closed_chain,
        "wrist_payload_kg": float(wrist_payload_kg),
        "all_passed": num_passed == len(tasks) and len(tasks) > 0,
        "num_passed": num_passed,
        "num_tasks": len(tasks),
        "tasks": results,
    }
