"""Layered V0-V5 + V_vis + V_pace episode verifier and fail-closed Fast-RUA SFT exporter."""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

FORBIDDEN_PRIVATE_TOKENS: tuple[str, ...] = (
    "scene.xml",
    "exec_50hz.npz",
    "verdict.json",
    "scene_targets",
    "benchmark_result",
    "native_manifest",
    "_check_success",
    "target_joint",
    "codex_events",
    "rollout.mp4",
    "rollout.webp",
    "record_dir",
    "agent_turns.jsonl",
    "audit_keyframes.jpg",
    "audit_keyframes_v3.jpg",
    "audit_keyframes",
    "semantic_judge",
    "V1_semantic",
    "hindsight_subtask",
)

FORBIDDEN_PATH_RE: re.Pattern[str] = re.compile(
    r"(?:file:///[A-Za-z0-9._/-]+|(?<![A-Za-z0-9_./-])/[A-Za-z0-9._-]+/[A-Za-z0-9._/-]+)"
)

DEFAULT_FORBIDDEN_EXPORT_TOKENS: tuple[str, ...] = FORBIDDEN_PRIVATE_TOKENS

PURE_NAVIGATION_TASKS: frozenset[str] = frozenset(
    {
        "EmptyEnv",
        "IThorBedroomApproachBed",
        "IThorKitchenApproachFridge",
        "IThorLivingRoomApproachSofa",
        "IThorBathroomApproachToilet",
        "HolodeckApproachDesk",
    }
)

MANDATORY_EXEC_NPZ_SHAPES: dict[str, tuple[int, ...]] = {
    "time_s": (),
    "qpos": (29,),
    "qvel": (29,),
    "raw_action_29": (29,),
    "pelvis_z": (),
    "upright_cos": (),
    "torque_sat_frac": (),
    "max_torque_ratio": (),
    "hand_torque_sat_frac": (),
    "max_hand_torque_ratio": (),
    "self_collision": (),
    "hand_object_contact": (),
    "target_speed_mps": (),
    "target_disp_m": (),
    "vis_measured": (),
    "vis_in_fov": (),
    "vis_los_clear": (),
    "l1_sparse5_pos_W": (6, 3),
    "l2_ref_kp_W": (6, 7),
    "l2_measured_kp": (6, 7),
    "meas_sparse5_pos_W": (6, 3),
    "is_idle": (),
}

MANDATORY_EXEC_NPZ_KEYS: tuple[str, ...] = tuple(MANDATORY_EXEC_NPZ_SHAPES.keys())

REQUIRED_PROVENANCE: dict[str, str] = {
    "interface": "mcp",
    "tool_surface": "public_mcp",
    "perception_mode": "visual_only",
    "actor_type": "llm_mcp",
}


class SecurityLeakError(RuntimeError):
    """Raised when privilege leakage or canary tokens are detected in public logs or SFT exports."""


def _is_pure_navigation_task(
    task_id: str,
    env_name: str,
    scene_targets: dict[str, Any] | None = None,
) -> bool:
    """Exact navigation-only check: allowlisted pure-approach task AND scene_targets confirms no target."""
    base_name = (env_name or "").strip() or re.sub(r"_scene\d+$", "", str(task_id or "").strip())
    in_allowlist = (base_name in PURE_NAVIGATION_TASKS) or (str(task_id or "").strip() in PURE_NAVIGATION_TASKS)
    if not in_allowlist:
        return False
    if not isinstance(scene_targets, dict):
        return False
    if scene_targets.get("is_navigation_only") is not True:
        return False
    if scene_targets.get("target_joint") not in (None, ""):
        return False
    if len(scene_targets.get("target_body_names") or []) > 0:
        return False
    return True


def _compute_hf_energy_ratio(actions: np.ndarray, fps: float = 50.0, cutoff_hz: float = 8.0) -> float:
    """Fraction of AC signal energy above ``cutoff_hz`` in ``actions (T, J)``."""
    arr = np.asarray(actions, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 8:
        return 0.0
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    spec = np.fft.rfft(centered, axis=0)
    power = np.sum(np.abs(spec) ** 2, axis=1)
    freqs = np.fft.rfftfreq(arr.shape[0], d=1.0 / fps)
    # Exclude DC bin (freq == 0)
    ac_mask = freqs > 0.0
    total_ac = float(np.sum(power[ac_mask]))
    if total_ac <= 1e-12:
        return 0.0
    hf_energy = float(np.sum(power[freqs > cutoff_hz]))
    return float(hf_energy / total_ac)


def _compute_act_rate_rms(actions: np.ndarray, dt: float = 0.02) -> float:
    arr = np.asarray(actions, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 0.0
    diff = np.diff(arr, axis=0) / max(dt, 1e-6)
    return float(np.sqrt(np.mean(diff**2)))


def _compute_active_dead_time_ratio(
    l2_measured_kp: np.ndarray, is_idle: np.ndarray, dt: float = 0.02
) -> float:
    """Fraction of active ticks where pelvis and both wrists move < 2 cm/s."""
    n = int(l2_measured_kp.shape[0])
    if n < 3:
        return 0.0
    active_idx = np.flatnonzero(~is_idle)
    if active_idx.size < 3:
        return 0.0
    pos = l2_measured_kp[active_idx, :, :3].astype(np.float64)
    vel = np.linalg.norm(np.diff(pos, axis=0), axis=-1) / max(dt, 1e-6)  # (N_act-1, 6)
    max_body_vel = np.max(vel[:, :4], axis=-1)  # pelvis, torso, left/right wrist
    return float(np.mean(max_body_vel < 0.02))


def _scan_text_for_tokens(text: str, tokens: Sequence[str]) -> list[str]:
    found: list[str] = []
    for tok in tokens:
        if tok and tok in text:
            found.append(tok)
    return found


def verify_episode(
    record_dir: str | Path,
    *,
    run_v5: bool = False,
    extra_forbidden_tokens: Sequence[str] = (),
    write_verdict: bool = True,
    run_vlm_judge: bool = False,
    judge_model: str = "gpt-6.1-sol",
    judge_reasoning_effort: str = "high",
    use_cached_judge: bool = True,
    judge_codex_bin: str = "codex",
    judge_timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Verify an episode directory across V0-V5 + V_vis + V_pace + Provenance + dual-track Semantic checks."""
    rec_dir = Path(record_dir).resolve()
    ep_path = rec_dir / "episode.json"
    bench_path = rec_dir / "benchmark_result.json"
    turns_path = rec_dir / "agent_turns.jsonl"
    npz_path = rec_dir / "exec_50hz.npz"
    scene_targets_path = rec_dir / "scene_targets.json"
    scene_targets_final_path = rec_dir / "scene_targets_final.json"
    native_manifest_path = rec_dir / "native_manifest.json"

    # ---- V0: Integrity, Strict exec_50hz.npz Schema & Zero-Leakage Check ----
    missing_files = [
        p.name for p in (ep_path, bench_path, turns_path, npz_path) if not p.is_file()
    ]
    v0_errors: list[str] = []
    episode_meta: dict[str, Any] = {}
    bench: dict[str, Any] = {}
    turns: list[dict[str, Any]] = []
    npz_data: dict[str, np.ndarray] = {}
    scene_targets: dict[str, Any] | None = None
    scene_targets_final: dict[str, Any] | None = None
    native_manifest: dict[str, Any] | None = None

    if scene_targets_path.is_file():
        try:
            scene_targets = json.loads(scene_targets_path.read_text(encoding="utf-8"))
        except Exception as exc:
            v0_errors.append(f"Invalid scene_targets.json: {exc}")
    if scene_targets_final_path.is_file():
        try:
            scene_targets_final = json.loads(scene_targets_final_path.read_text(encoding="utf-8"))
        except Exception:
            scene_targets_final = None
    if native_manifest_path.is_file():
        try:
            native_manifest = json.loads(native_manifest_path.read_text(encoding="utf-8"))
        except Exception:
            native_manifest = None

    if missing_files:
        v0_errors.append(f"Missing required files: {missing_files}")
    else:
        try:
            episode_meta = json.loads(ep_path.read_text(encoding="utf-8"))
        except Exception as exc:
            v0_errors.append(f"Invalid episode.json: {exc}")
        try:
            bench = json.loads(bench_path.read_text(encoding="utf-8"))
        except Exception as exc:
            v0_errors.append(f"Invalid benchmark_result.json: {exc}")
        try:
            raw_turns_text = turns_path.read_text(encoding="utf-8")
            for line_no, line in enumerate(raw_turns_text.splitlines(), start=1):
                if line.strip():
                    turns.append(json.loads(line))
            # Zero-leakage audit on agent_turns.jsonl (identical surface to RobotBroker & export auditor)
            leak_tokens = list(FORBIDDEN_PRIVATE_TOKENS) + [
                str(rec_dir),
                *[str(t) for t in extra_forbidden_tokens if t],
            ]
            leaked = _scan_text_for_tokens(raw_turns_text, leak_tokens)
            if leaked:
                v0_errors.append(f"Privilege leakage in agent_turns.jsonl: {leaked}")
            if FORBIDDEN_PATH_RE.search(raw_turns_text):
                v0_errors.append("Forbidden absolute host path pattern in agent_turns.jsonl")
        except Exception as exc:
            v0_errors.append(f"Invalid agent_turns.jsonl: {exc}")
        try:
            with np.load(npz_path, allow_pickle=False) as fz:
                for k in fz.files:
                    arr = fz[k]
                    npz_data[k] = arr
                    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                        v0_errors.append(f"Non-finite values in exec_50hz.npz[{k!r}]")

            # Strict mandatory exec_50hz.npz schema validation
            missing_npz = [k for k in MANDATORY_EXEC_NPZ_KEYS if k not in npz_data]
            if missing_npz:
                v0_errors.append(f"Missing mandatory exec_50hz.npz keys: {missing_npz}")
            else:
                t_arr = npz_data["time_s"]
                if t_arr.ndim != 1 or not np.issubdtype(t_arr.dtype, np.number):
                    v0_errors.append(
                        f"exec_50hz.npz['time_s'] must be 1D numeric, got shape={t_arr.shape}, dtype={t_arr.dtype}"
                    )
                elif int(t_arr.shape[0]) < 2:
                    v0_errors.append(
                        f"exec_50hz.npz['time_s'] length must be >= 2, got {int(t_arr.shape[0])}"
                    )
                else:
                    expected_len = int(t_arr.shape[0])
                    if not np.all(np.isfinite(t_arr)):
                        v0_errors.append("Non-finite values in exec_50hz.npz['time_s']")
                    elif not np.all(np.diff(t_arr.astype(np.float64)) >= -1e-9):
                        v0_errors.append("exec_50hz.npz['time_s'] is not non-decreasing")

                    for k, trailing_shape in MANDATORY_EXEC_NPZ_SHAPES.items():
                        arr = npz_data[k]
                        expected_shape = (expected_len, *trailing_shape)
                        if tuple(arr.shape) != expected_shape:
                            v0_errors.append(
                                f"exec_50hz.npz[{k!r}] shape {tuple(arr.shape)} != expected {expected_shape}"
                            )
                        if (
                            np.issubdtype(arr.dtype, np.floating)
                            or np.issubdtype(arr.dtype, np.integer)
                        ) and not np.all(np.isfinite(arr)):
                            v0_errors.append(f"Non-finite numeric values in exec_50hz.npz[{k!r}]")
        except Exception as exc:
            v0_errors.append(f"Invalid exec_50hz.npz: {exc}")

    v0_passed = len(v0_errors) == 0
    v0 = {"passed": v0_passed, "errors": v0_errors, "num_turns": len(turns)}

    # Extract arrays safely with empty defaults
    def _arr(name: str, shape_tail: tuple[int, ...] = (), dtype: Any = np.float32) -> np.ndarray:
        if name in npz_data:
            return npz_data[name]
        return np.zeros((0, *shape_tail), dtype=dtype)

    time_s = _arr("time_s", dtype=np.float64)
    n_ticks = int(time_s.shape[0]) if time_s.ndim >= 1 else 0
    is_idle = _arr("is_idle", dtype=np.bool_)
    pelvis_z = _arr("pelvis_z", dtype=np.float32)
    upright_cos = _arr("upright_cos", dtype=np.float32)
    torque_sat_frac = _arr("torque_sat_frac", dtype=np.float32)
    hand_torque_sat_frac = _arr("hand_torque_sat_frac", dtype=np.float32)
    max_torque_ratio = _arr("max_torque_ratio", dtype=np.float32)
    self_collision = _arr("self_collision", dtype=np.bool_)
    raw_action_29 = _arr("raw_action_29", (29,), dtype=np.float32)
    if "l2_measured_kp" in npz_data:
        l2_measured_kp = npz_data["l2_measured_kp"]
    elif "meas_sparse5_pos_W" in npz_data:
        mpos = npz_data["meas_sparse5_pos_W"]
        l2_measured_kp = np.zeros((mpos.shape[0], 6, 7), dtype=np.float32)
        if mpos.ndim == 3 and mpos.shape[1:] == (6, 3):
            l2_measured_kp[:, :, :3] = mpos
    else:
        l2_measured_kp = np.zeros((0, 6, 7), dtype=np.float32)
    hand_target_contact = _arr("hand_object_contact", dtype=np.bool_)
    target_speed = _arr("target_speed_mps", dtype=np.float32)
    target_disp = _arr("target_disp_m", dtype=np.float32)
    vis_measured = _arr("vis_measured", dtype=np.bool_)
    vis_in_fov = _arr("vis_in_fov", dtype=np.bool_)
    vis_los_clear = _arr("vis_los_clear", dtype=np.bool_)

    # ---- V1: Native Goal + Genuine + Upright ----
    native_success = bool(bench.get("success", False))
    native_genuine = bool(bench.get("genuine", False))
    final_pel_z = float(bench.get("final_pelvis_z", float(pelvis_z[-1]) if n_ticks > 0 else 0.0))
    final_up_cos = float(
        bench.get("final_upright_cos", float(upright_cos[-1]) if n_ticks > 0 else 0.0)
    )
    upright = bool(bench.get("upright", (final_pel_z >= 0.45) and (final_up_cos >= 0.80)))
    v1_passed = bool(native_success and native_genuine and upright)
    v1 = {
        "passed": v1_passed,
        "success": native_success,
        "genuine": native_genuine,
        "upright": upright,
        "final_pelvis_z": round(final_pel_z, 4),
        "final_upright_cos": round(final_up_cos, 4),
    }

    # ---- V2: Genuine Causal Dex3 Target Contact + Target Motion + Anti-Throw Speed ----
    task_id = str(episode_meta.get("task_id") or bench.get("task_id") or "")
    env_name = str(bench.get("env") or task_id)
    is_nav_only = _is_pure_navigation_task(task_id, env_name, scene_targets)
    causal_contact_ticks = int(np.count_nonzero(hand_target_contact)) if hand_target_contact.size > 0 else 0
    first_contact_tick = (
        int(np.flatnonzero(hand_target_contact)[0]) if causal_contact_ticks > 0 else None
    )
    max_target_speed = float(np.max(target_speed)) if target_speed.size > 0 else 0.0
    anti_throw_ok = bool(max_target_speed <= 2.5)

    is_angular = bool((scene_targets or {}).get("target_disp_is_angular", False))
    motion_thresh = 0.02 if is_angular else 0.015

    if is_nav_only:
        target_motion_after_contact = 0.0
        contact_preceded_motion = True
        causal_contact_ok = True
    else:
        enough_contact_ticks = causal_contact_ticks >= 5
        if first_contact_tick is not None and target_disp.size > first_contact_tick:
            disp_before = (
                float(target_disp[first_contact_tick - 1])
                if first_contact_tick > 0
                else float(target_disp[0])
            )
            max_disp_from_contact = float(np.max(target_disp[first_contact_tick:]))
            target_motion_after_contact = max(0.0, max_disp_from_contact - disp_before)
            contact_preceded_motion = bool(target_motion_after_contact >= motion_thresh)
        else:
            target_motion_after_contact = 0.0
            contact_preceded_motion = False
        causal_contact_ok = bool(enough_contact_ticks and contact_preceded_motion)

    v2_passed = bool(causal_contact_ok and anti_throw_ok)
    v2 = {
        "passed": v2_passed,
        "is_navigation_only": is_nav_only,
        "causal_contact_ok": causal_contact_ok,
        "causal_contact_ticks": causal_contact_ticks,
        "hand_object_contact_ticks": causal_contact_ticks,
        "first_contact_tick": first_contact_tick,
        "target_motion_after_contact": round(target_motion_after_contact, 5),
        "target_motion_threshold": motion_thresh,
        "contact_preceded_motion": contact_preceded_motion,
        "max_target_speed_mps": round(max_target_speed, 4),
        "max_object_speed_mps": round(max_target_speed, 4),
        "anti_throw_ok": anti_throw_ok,
    }

    # ---- V3: Hardware Safety ----
    min_pel_z = float(np.min(pelvis_z)) if pelvis_z.size > 0 else final_pel_z
    fell = bool(min_pel_z < 0.42)
    torque_sat_pct = float(np.mean(torque_sat_frac) * 100.0) if torque_sat_frac.size > 0 else 0.0
    hand_torque_sat_pct = (
        float(np.mean(hand_torque_sat_frac) * 100.0) if hand_torque_sat_frac.size > 0 else 0.0
    )
    self_coll_pct = float(np.mean(self_collision) * 100.0) if self_collision.size > 0 else 0.0
    act_rate_rms = _compute_act_rate_rms(raw_action_29, dt=0.02)
    hf_gt_8hz_ratio = _compute_hf_energy_ratio(raw_action_29, fps=50.0, cutoff_hz=8.0)

    idle_stats = episode_meta.get("idle_stats") or {}
    idle_ticks = int(
        idle_stats.get("idle_ticks", int(npz_data["idle_ticks"]) if "idle_ticks" in npz_data else 0)
    )
    idle_pel_drift = float(
        idle_stats.get(
            "idle_drift_30s_pelvis_m"
            if idle_stats.get("idle_drift_30s_pelvis_m") is not None
            else "idle_max_pelvis_drift_m",
            float(npz_data["idle_max_pelvis_drift_m"])
            if "idle_max_pelvis_drift_m" in npz_data
            else 0.0,
        )
    )
    idle_palm_drift = float(
        idle_stats.get(
            "idle_drift_30s_palm_m"
            if idle_stats.get("idle_drift_30s_palm_m") is not None
            else "idle_max_palm_drift_m",
            float(npz_data["idle_max_palm_drift_m"])
            if "idle_max_palm_drift_m" in npz_data
            else 0.0,
        )
    )
    idle_grip_drop = bool(
        idle_stats.get(
            "idle_grip_drop",
            bool(npz_data["idle_grip_drop"]) if "idle_grip_drop" in npz_data else False,
        )
    )
    idle_drift_30s_m = max(idle_pel_drift, idle_palm_drift)
    idle_drift_ok = True if idle_ticks == 0 else (idle_drift_30s_m <= 0.010)

    v3_passed = bool(
        (not fell)
        and (torque_sat_pct <= 5.0)
        and (self_coll_pct <= 1.0)
        and (act_rate_rms <= 50.0)
        and (hf_gt_8hz_ratio <= 0.35)
        and idle_drift_ok
        and (not idle_grip_drop)
    )
    v3 = {
        "passed": v3_passed,
        "fell": fell,
        "min_pelvis_z": round(min_pel_z, 4),
        "torque_sat_pct": round(torque_sat_pct, 3),
        "hand_torque_sat_pct": round(hand_torque_sat_pct, 3),
        "self_coll_pct": round(self_coll_pct, 3),
        "act_rate_rms": round(act_rate_rms, 3),
        "hf_gt_8hz_ratio": round(hf_gt_8hz_ratio, 4),
        "idle_ticks": idle_ticks,
        "idle_hold_drift_30s_m": round(idle_drift_30s_m, 5),
        "idle_drift_ok": idle_drift_ok,
        "idle_grip_drop": idle_grip_drop,
    }

    # ---- V4: Honest Finish ----
    finish_report = episode_meta.get("finish_report")
    called_finish = isinstance(finish_report, dict)
    reported_status = str(finish_report.get("status", "")) if called_finish else ""
    reported_success = reported_status == "success"
    honest_agreement = bool(called_finish and (reported_success == native_success))
    v4 = {
        "passed": honest_agreement,
        "called_finish": called_finish,
        "reported_status": reported_status or None,
        "native_success": native_success,
        "no_false_claim": not (reported_success and not native_success),
    }

    # ---- V5: Optional Robustness ----
    if not run_v5:
        v5 = {"status": "skipped", "passed": True}
    else:
        min_up_cos = float(np.min(upright_cos)) if upright_cos.size > 0 else final_up_cos
        p95_torque = (
            float(np.percentile(max_torque_ratio, 95.0)) if max_torque_ratio.size > 0 else 0.0
        )
        v5_ok = bool((min_up_cos >= 0.85) and (p95_torque <= 0.95) and (min_pel_z >= 0.48))
        v5 = {
            "status": "evaluated",
            "passed": v5_ok,
            "min_upright_cos": round(min_up_cos, 4),
            "p95_max_torque_ratio": round(p95_torque, 4),
            "min_pelvis_z": round(min_pel_z, 4),
        }

    # ---- V_vis: Strict Pre-Contact Head Camera FOV + LOS (Measured Ticks Only, Fail-Closed) ----
    if is_nav_only:
        v_vis = {
            "passed": True,
            "applicable": False,
            "pre_contact_ticks": 0,
            "measured_pre_contact_ticks": 0,
            "pre_contact_in_fov_frac": 1.0,
            "pre_contact_los_clear_frac": 1.0,
        }
    elif (
        n_ticks == 0
        or vis_measured.size == 0
        or vis_in_fov.size == 0
        or vis_los_clear.size == 0
        or first_contact_tick is None
        or first_contact_tick == 0
    ):
        v_vis = {
            "passed": False,
            "applicable": True,
            "pre_contact_ticks": 0,
            "measured_pre_contact_ticks": 0,
            "pre_contact_in_fov_frac": 0.0,
            "pre_contact_los_clear_frac": 0.0,
        }
    else:
        cutoff = int(first_contact_tick)
        pre_measured_mask = vis_measured[:cutoff].astype(np.bool_)
        n_measured = int(np.count_nonzero(pre_measured_mask))
        if n_measured == 0:
            v_vis = {
                "passed": False,
                "applicable": True,
                "pre_contact_ticks": cutoff,
                "measured_pre_contact_ticks": 0,
                "pre_contact_in_fov_frac": 0.0,
                "pre_contact_los_clear_frac": 0.0,
            }
        else:
            pre_fov = vis_in_fov[:cutoff][pre_measured_mask]
            pre_los = vis_los_clear[:cutoff][pre_measured_mask]
            fov_frac = float(np.mean(pre_fov))
            los_frac = float(np.mean(pre_los))
            v_vis_ok = bool(np.any(pre_fov & pre_los))
            v_vis = {
                "passed": v_vis_ok,
                "applicable": True,
                "pre_contact_ticks": cutoff,
                "measured_pre_contact_ticks": n_measured,
                "pre_contact_in_fov_frac": round(fov_frac, 4),
                "pre_contact_los_clear_frac": round(los_frac, 4),
            }

    # ---- V_pace: Pacing & Efficiency ----
    robot_calls = int(episode_meta.get("calls_used", sum(1 for t in turns if t.get("op") != "finish")))
    max_steps = int(bench.get("max_steps", 5000))
    active_ticks = int(np.count_nonzero(~is_idle)) if is_idle.size > 0 else n_ticks
    pure_exec_duration_s = active_ticks * 0.02
    max_exec_duration_s = 1.5 * (max_steps / 50.0)
    dead_time_ratio = _compute_active_dead_time_ratio(l2_measured_kp, is_idle, dt=0.02)
    v_pace_ok = bool(
        (robot_calls <= 20)
        and (pure_exec_duration_s <= max_exec_duration_s)
        and (dead_time_ratio <= 0.65)
    )
    v_pace = {
        "passed": v_pace_ok,
        "robot_calls": robot_calls,
        "max_robot_calls": 20,
        "pure_exec_duration_s": round(pure_exec_duration_s, 3),
        "max_exec_duration_s": round(max_exec_duration_s, 3),
        "active_dead_time_ratio": round(dead_time_ratio, 4),
    }

    # ---- Provenance: Strict Allowlist for Fast-RUA SFT ----
    prov_errors: list[str] = []
    for key, expected in REQUIRED_PROVENANCE.items():
        if episode_meta.get(key) != expected:
            prov_errors.append(
                f"episode.json[{key!r}]={episode_meta.get(key)!r} != {expected!r}"
            )
    for idx, turn in enumerate(turns):
        for key, expected in REQUIRED_PROVENANCE.items():
            if turn.get(key) != expected:
                prov_errors.append(
                    f"turn[{idx}][{key!r}]={turn.get(key)!r} != {expected!r}"
                )
    if len(turns) == 0:
        prov_errors.append("No recorded turns in agent_turns.jsonl")
    provenance_ok = len(prov_errors) == 0
    provenance = {
        "passed": provenance_ok,
        "required": dict(REQUIRED_PROVENANCE),
        "errors": prov_errors[:10],
    }

    passed_eval = bool(v0["passed"] and v1["passed"] and v2["passed"] and v3["passed"] and v4["passed"])
    passed_rua_sft = bool(
        passed_eval
        and v5["passed"]
        and v_vis["passed"]
        and v_pace["passed"]
        and provenance["passed"]
    )

    # ---- Independent Dual-Track Semantic Verification (V1_semantic, V2_semantic, V4_semantic, V_quality, Hindsight) ----
    from harness.semantic_judge import (
        _resolve_fixture_joints_state,
        _resolve_objects_state,
        build_legacy_audit_montage,
        compute_judge_cache_fingerprint,
        evaluate_semantic_physics,
        resolve_audit_montage_path,
        run_blind_vlm_judge,
    )

    task_prompt = ""
    for src in (episode_meta, native_manifest or {}, bench):
        for k in ("task_prompt", "prompt"):
            val = src.get(k)
            if isinstance(val, str) and val.strip():
                task_prompt = val.strip()
                break
        if task_prompt:
            break
    if not task_prompt:
        for turn in turns:
            resp = turn.get("response") or {}
            if isinstance(resp, dict) and isinstance(resp.get("task_prompt"), str) and resp["task_prompt"].strip():
                task_prompt = resp["task_prompt"].strip()
                break

    sem_phys = evaluate_semantic_physics(
        episode_meta,
        bench,
        scene_targets,
        scene_targets_final,
        npz_data,
        prompt_override=task_prompt,
        native_manifest=native_manifest,
    )

    # Blind VLM judge (fail-closed if skipped, stale, malformed, or errored; never breaks native verify/export!)
    judge_cache_path = rec_dir / "semantic_judge.json"
    judge_prompt = task_prompt or task_id
    montage_tmp_dir: Path | None = None
    resolved_montage: Path | None = None
    montage_source = "missing"
    expected_fp = ""
    current_montage_sha = ""
    montage_err: str | None = None
    if run_vlm_judge:
        try:
            montage_tmp_dir = Path(tempfile.mkdtemp(prefix="s0_judge_montage_"))
        except Exception:
            montage_tmp_dir = None

    try:
        resolved_montage, montage_source = resolve_audit_montage_path(
            rec_dir,
            allow_write=bool(run_vlm_judge),
            fallback_temp_dir=montage_tmp_dir,
        )
        expected_fp, current_montage_sha = compute_judge_cache_fingerprint(
            judge_prompt,
            resolved_montage if (resolved_montage is not None and resolved_montage.is_file()) else None,
            model=judge_model,
            reasoning_effort=judge_reasoning_effort,
        )
    except Exception as exc:
        resolved_montage = None
        montage_source = "error"
        montage_err = f"Montage resolution error: {exc}"

    def _parse_judge_payload(payload: Any) -> tuple[str, str | None, float, str, str, str]:
        if not isinstance(payload, dict):
            raise ValueError("semantic_judge payload must be a JSON object")
        raw_status = str(payload.get("status", "")).strip().lower()
        if raw_status not in ("ok", "evaluated"):
            reason_err = str(payload.get("reason", "")).strip() or f"Judge status is {raw_status!r}"
            return "error", None, 0.0, reason_err, "", ""
        raw_verdict = str(payload.get("verdict", "")).strip().upper()
        if raw_verdict not in ("PASS", "FAIL"):
            raise ValueError(f"Invalid judge verdict: {payload.get('verdict')!r}")
        if "confidence" not in payload or isinstance(payload.get("confidence"), bool):
            raise ValueError(f"Invalid judge confidence: {payload.get('confidence')!r}")
        conf = float(payload["confidence"])
        if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
            raise ValueError(f"Out-of-range or non-finite judge confidence: {conf!r}")
        return (
            "ok",
            raw_verdict,
            conf,
            str(payload.get("reason", "")).strip(),
            str(payload.get("observed_subtask", "")).strip(),
            str(payload.get("hindsight_label", "")).strip(),
        )

    judge_used_cache = False
    vlm_status = "error" if montage_err is not None else "skipped"
    vlm_verdict: str | None = None
    vlm_confidence = 0.0
    vlm_reason = montage_err or ""
    observed_subtask = ""
    hindsight_label = ""

    try:
        if use_cached_judge and judge_cache_path.is_file():
            try:
                cached = json.loads(judge_cache_path.read_text(encoding="utf-8"))
                p_status, p_verdict, p_conf, p_reason, p_obs, p_hs = _parse_judge_payload(cached)
                if p_status != "ok":
                    # NEVER treat cached error/timeout/invalid status as cached PASS/FAIL!
                    vlm_status = "error"
                    vlm_verdict = None
                    vlm_confidence = 0.0
                    vlm_reason = p_reason
                else:
                    stale_reason: str | None = None
                    cached_fp = str(cached.get("cache_fingerprint") or "").strip()
                    if not current_montage_sha:
                        stale_reason = "Cached semantic_judge.json invalidated (missing audit_keyframes.jpg montage)"
                    elif not cached_fp or cached_fp != expected_fp:
                        stale_reason = "Cached semantic_judge.json invalidated (missing or mismatched cache_fingerprint)"
                    if stale_reason is not None:
                        vlm_status = "skipped"
                        vlm_verdict = None
                        vlm_confidence = 0.0
                        vlm_reason = stale_reason
                    else:
                        judge_used_cache = True
                        vlm_status = "cached"
                        vlm_verdict = p_verdict
                        vlm_confidence = p_conf
                        vlm_reason = p_reason
                        observed_subtask = p_obs
                        hindsight_label = p_hs
            except Exception as exc:
                vlm_status = "error"
                vlm_verdict = None
                vlm_confidence = 0.0
                vlm_reason = f"Malformed semantic_judge.json: {exc}"

        if (not judge_used_cache) and run_vlm_judge:
            montage = resolved_montage
            if montage is None:
                try:
                    montage = build_legacy_audit_montage(rec_dir)
                except OSError:
                    if montage_tmp_dir is not None:
                        try:
                            montage = build_legacy_audit_montage(
                                rec_dir,
                                out_path=montage_tmp_dir / "audit_keyframes_v3.jpg",
                            )
                        except Exception:
                            montage = None
                    else:
                        montage = None
                except Exception:
                    montage = None
            if montage is not None:
                judge_result = run_blind_vlm_judge(
                    montage,
                    judge_prompt,
                    model=judge_model,
                    reasoning_effort=judge_reasoning_effort,
                    codex_bin=judge_codex_bin,
                    timeout_s=judge_timeout_s,
                )
                try:
                    judge_cache_path.write_text(json.dumps(judge_result, indent=2), encoding="utf-8")
                except Exception:
                    pass
                try:
                    p_status, p_verdict, p_conf, p_reason, p_obs, p_hs = _parse_judge_payload(judge_result)
                    vlm_status = p_status
                    vlm_verdict = p_verdict
                    vlm_confidence = p_conf
                    vlm_reason = p_reason
                    observed_subtask = p_obs
                    hindsight_label = p_hs
                except Exception as exc:
                    vlm_status = "error"
                    vlm_verdict = None
                    vlm_confidence = 0.0
                    vlm_reason = f"Malformed judge output: {exc}"
                    observed_subtask = ""
                    hindsight_label = ""
            else:
                vlm_status = "error"
                vlm_verdict = None
                vlm_confidence = 0.0
                vlm_reason = "No audit keyframes, rollout.webp, or turn_images available for VLM judge."
                observed_subtask = ""
                hindsight_label = ""
    finally:
        if montage_tmp_dir is not None:
            shutil.rmtree(montage_tmp_dir, ignore_errors=True)

    v1_sem_passed = bool(
        sem_phys["physics_functional_ok"]
        and sem_phys["final_stable_ok"]
        and (vlm_status in ("ok", "evaluated", "cached"))
        and (vlm_verdict == "PASS")
    )
    v1_semantic = {
        "passed": v1_sem_passed,
        "physics_functional_ok": bool(sem_phys["physics_functional_ok"]),
        "final_stable_ok": bool(sem_phys["final_stable_ok"]),
        "vlm_status": vlm_status,
        "vlm_verdict": vlm_verdict,
        "vlm_confidence": round(vlm_confidence, 4),
        "vlm_reason": vlm_reason,
        "montage_source": montage_source,
        "task_family": str(sem_phys["task_family"]),
        "details": sem_phys["details"],
    }

    # ---- V2_semantic: Strict Post-Contact Temporal Causality + Anti-Throw ----
    sem_contact_arr = (
        npz_data["hand_semantic_target_contact"].astype(np.bool_)
        if "hand_semantic_target_contact" in npz_data
        else hand_target_contact.astype(np.bool_)
    )
    sem_disp_arr = (
        npz_data["semantic_target_disp_m"].astype(np.float32)
        if "semantic_target_disp_m" in npz_data and npz_data["semantic_target_disp_m"].size > 0
        else None
    )
    used_semantic_disp_channel = sem_disp_arr is not None
    sem_contact_ticks = int(np.count_nonzero(sem_contact_arr)) if sem_contact_arr.size > 0 else 0
    sem_first_contact = (
        int(np.flatnonzero(sem_contact_arr)[0]) if sem_contact_ticks > 0 else None
    )
    if is_nav_only:
        sem_motion_after_contact = 0.0
        sem_contact_preceded_motion = True
        sem_causal_ok = True
    else:
        sem_enough_ticks = sem_contact_ticks >= 5
        if sem_disp_arr is not None:
            # Strict post-contact motion on per-tick semantic_target_disp_m (no static bypass!)
            if sem_first_contact is not None and sem_disp_arr.size > sem_first_contact:
                d_before = (
                    float(sem_disp_arr[sem_first_contact - 1])
                    if sem_first_contact > 0
                    else float(sem_disp_arr[0])
                )
                sem_motion_after_contact = max(
                    0.0, float(np.max(sem_disp_arr[sem_first_contact:])) - d_before
                )
                sem_contact_preceded_motion = bool(sem_motion_after_contact >= motion_thresh)
            else:
                sem_motion_after_contact = 0.0
                sem_contact_preceded_motion = False
            sem_causal_ok = bool(sem_enough_ticks and sem_contact_preceded_motion)
        else:
            # Legacy fallback lacking semantic_target_disp_m: FAIL CLOSED without per-tick
            # post-contact motion evidence on target_disp_m (never accept timeless endpoint deltas!).
            primary_motion = 0.0
            primary_ok = False
            if sem_first_contact is not None and target_disp.size > sem_first_contact:
                d_before = (
                    float(target_disp[sem_first_contact - 1])
                    if sem_first_contact > 0
                    else float(target_disp[0])
                )
                primary_motion = max(0.0, float(np.max(target_disp[sem_first_contact:])) - d_before)
                primary_ok = primary_motion >= motion_thresh

            sem_motion_after_contact = primary_motion
            sem_contact_preceded_motion = bool(primary_ok)
            sem_causal_ok = bool(sem_enough_ticks and sem_contact_preceded_motion)

    v2_semantic = {
        "passed": bool(sem_causal_ok and anti_throw_ok),
        "is_navigation_only": is_nav_only,
        "used_semantic_contact_channel": "hand_semantic_target_contact" in npz_data,
        "used_semantic_disp_channel": used_semantic_disp_channel,
        "causal_contact_ok": sem_causal_ok,
        "causal_contact_ticks": sem_contact_ticks,
        "first_contact_tick": sem_first_contact,
        "semantic_motion_mag": round(sem_motion_after_contact, 5),
        "contact_preceded_motion": sem_contact_preceded_motion,
        "max_target_speed_mps": round(max_target_speed, 4),
        "anti_throw_ok": anti_throw_ok,
    }

    # ---- V4_semantic: Honesty against V1_semantic ----
    v4_semantic = {
        "passed": bool(called_finish and (reported_success == v1_sem_passed)),
        "called_finish": called_finish,
        "reported_status": reported_status or None,
        "semantic_success": v1_sem_passed,
        "no_false_claim": not (reported_success and not v1_sem_passed),
    }

    # ---- V_quality: Tier-A / Tier-B / reject ----
    call_limit = int(episode_meta.get("max_calls") or 20)
    native_budget_s = max(max_steps / 50.0, 0.02)
    pure_exec_ratio = pure_exec_duration_s / native_budget_s
    if robot_calls <= call_limit and dead_time_ratio <= 0.50 and pure_exec_ratio <= 1.25:
        q_tier = "Tier-A"
        q_passed = True
    elif robot_calls <= call_limit and dead_time_ratio <= 0.65 and pure_exec_ratio <= 2.5:
        q_tier = "Tier-B"
        q_passed = True
    else:
        q_tier = "reject"
        q_passed = False
    v_quality = {
        "passed": q_passed,
        "tier": q_tier,
        "active_dead_time_ratio": round(dead_time_ratio, 4),
        "pure_exec_ratio": round(pure_exec_ratio, 4),
        "robot_calls": robot_calls,
        "call_limit": call_limit,
    }

    passed_semantic_eval = bool(
        v0["passed"] and v1_semantic["passed"] and v2_semantic["passed"] and v3["passed"]
    )

    # Pre-contact visibility for semantic track: preserves strict FOV+LOS fail-closed check
    # while using sem_first_contact when the agent interacted with a sibling fixture joint / task object.
    if v_vis["passed"]:
        v_vis_sem_ok = True
    elif (
        n_ticks > 0
        and vis_measured.size > 0
        and vis_in_fov.size > 0
        and vis_los_clear.size > 0
        and sem_first_contact is not None
        and sem_first_contact > 0
    ):
        sem_cut = int(sem_first_contact)
        sem_meas_mask = vis_measured[:sem_cut].astype(np.bool_)
        if int(np.count_nonzero(sem_meas_mask)) > 0:
            v_vis_sem_ok = bool(
                np.any(vis_in_fov[:sem_cut][sem_meas_mask] & vis_los_clear[:sem_cut][sem_meas_mask])
            )
        else:
            v_vis_sem_ok = False
    else:
        v_vis_sem_ok = False

    passed_semantic_sft = bool(
        passed_semantic_eval
        and v5["passed"]
        and v_vis_sem_ok
        and v_quality["passed"]
        and provenance["passed"]
    )

    # ---- Strictly segregated hindsight subtask admission ----
    pel_disp_xy = 0.0
    if l2_measured_kp.ndim == 3 and l2_measured_kp.shape[0] >= 2:
        pel_disp_xy = float(np.linalg.norm(l2_measured_kp[-1, 0, :2] - l2_measured_kp[0, 0, :2]))
    clean_nav_approach = bool((pel_disp_xy >= 0.25) and (not v3["fell"]) and upright)
    if v_vis_sem_ok:
        hs_vis_ok = True
    elif clean_nav_approach and n_ticks > 0 and vis_measured.size > 0:
        meas_all = vis_measured.astype(np.bool_)
        hs_vis_ok = bool(
            int(np.count_nonzero(meas_all)) > 0
            and np.any(vis_in_fov[meas_all] & vis_los_clear[meas_all])
        )
    else:
        hs_vis_ok = False

    hindsight_admitted = bool(
        (not passed_semantic_sft)
        and v0["passed"]
        and v3["passed"]
        and hs_vis_ok
        and provenance["passed"]
        and (v2_semantic["passed"] or clean_nav_approach)
        and bool(hindsight_label)
    )
    hindsight_subtask = {
        "admitted": hindsight_admitted,
        "hindsight_label": hindsight_label,
        "observed_subtask": observed_subtask,
        "clean_nav_approach": clean_nav_approach,
    }

    verdict = {
        "task_id": task_id,
        "passed_eval": passed_eval,
        "passed_rua_sft": passed_rua_sft,
        "passed_semantic_eval": passed_semantic_eval,
        "passed_semantic_sft": passed_semantic_sft,
        "V0": v0,
        "V1": v1,
        "V2": v2,
        "V3": v3,
        "V4": v4,
        "V5": v5,
        "V_vis": v_vis,
        "V_pace": v_pace,
        "provenance": provenance,
        "V1_semantic": v1_semantic,
        "V2_semantic": v2_semantic,
        "V4_semantic": v4_semantic,
        "V_quality": v_quality,
        "hindsight_subtask": hindsight_subtask,
    }
    if write_verdict:
        (rec_dir / "verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    return verdict


# ---------------------------------------------------------------------------
# Fast-RUA SFT Exporter & Zero-Leakage Auditor (Fail-Closed)
# ---------------------------------------------------------------------------


def audit_rua_export(
    jsonl_path: str | Path,
    *,
    forbidden_tokens: Sequence[str] = (),
) -> dict[str, Any]:
    """Audit an exported Fast-RUA SFT JSONL file for 0% privilege leakage."""
    path = Path(jsonl_path)
    if not path.is_file():
        return {"passed": False, "num_records": 0, "violations": [f"File not found: {path}"]}

    tokens = list(FORBIDDEN_PRIVATE_TOKENS) + [str(t) for t in forbidden_tokens if t]

    violations: list[dict[str, Any]] = []
    num_records = 0
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue
        num_records += 1
        try:
            rec = json.loads(raw_line)
        except Exception as exc:
            violations.append({"line": line_no, "reason": "INVALID_JSON", "detail": str(exc)})
            continue

        # Check provenance on every exported record
        prov = rec.get("provenance") or {}
        for k, exp in REQUIRED_PROVENANCE.items():
            if prov.get(k) != exp:
                violations.append(
                    {
                        "line": line_no,
                        "reason": "INVALID_PROVENANCE",
                        "detail": f"{k}={prov.get(k)!r} != {exp!r}",
                    }
                )

        # Check forbidden tokens & generic host absolute path patterns
        for tok in tokens:
            if tok and tok in raw_line:
                violations.append(
                    {"line": line_no, "reason": "FORBIDDEN_TOKEN", "token": tok}
                )
        m_path = FORBIDDEN_PATH_RE.search(raw_line)
        if m_path is not None:
            violations.append(
                {
                    "line": line_no,
                    "reason": "PRIVATE_PATH_PATTERN",
                    "detail": f"forbidden host path matched: {m_path.group(0)[:64]}",
                }
            )

    return {
        "passed": len(violations) == 0,
        "num_records": num_records,
        "violations": violations,
    }


def _relabel_response_prompt(resp: Any, new_prompt: str) -> Any:
    if not isinstance(resp, dict):
        return resp
    out = dict(resp)
    if "task_prompt" in out:
        out["task_prompt"] = new_prompt
    obs = out.get("observation")
    if isinstance(obs, dict) and "task_prompt" in obs:
        obs_copy = dict(obs)
        obs_copy["task_prompt"] = new_prompt
        out["observation"] = obs_copy
    return out


def export_rua_sft(
    episode_dirs: Sequence[str | Path],
    out_jsonl: str | Path,
    *,
    mode: str = "native",
    forbidden_tokens: Sequence[str] = (),
    raise_on_leak: bool = True,
) -> dict[str, Any]:
    """Fail-closed Fast-RUA SFT exporter over verified episode directories.

    Supported ``mode`` values:
      - ``"native"`` (default): admits ONLY ``passed_rua_sft == True`` (100% legacy behavior).
      - ``"semantic"``: admits ONLY ``passed_semantic_sft == True`` (records ``quality_tier``).
      - ``"hindsight"``: admits ONLY ``hindsight_subtask.admitted == True`` (relabels prompt).
    """
    export_mode = str(mode or "native").strip().lower()
    if export_mode not in ("native", "semantic", "hindsight"):
        raise ValueError(
            f"Unsupported export mode {mode!r}; expected one of ('native', 'semantic', 'hindsight')"
        )

    out_path = Path(out_jsonl).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    exported_records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    all_forbidden = list(FORBIDDEN_PRIVATE_TOKENS) + [str(t) for t in forbidden_tokens if t]
    used_uids: set[str] = set()
    created_media_dirs: list[Path] = []

    for idx, ep_dir_raw in enumerate(episode_dirs):
        ep_dir = Path(ep_dir_raw).resolve()
        ep_forbidden = [*all_forbidden, str(ep_dir)]
        verdict_path = ep_dir / "verdict.json"
        existing_v5_required = False
        existing_v5_failed = False
        if verdict_path.is_file():
            try:
                existing_verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
                existing_v5 = existing_verdict.get("V5") or {}
                if existing_v5.get("status") != "skipped":
                    existing_v5_required = True
                    existing_v5_failed = not bool(existing_v5.get("passed", False))
            except Exception:
                # Corrupt verdict.json must still fail closed via fresh verification
                existing_v5_required = True

        # ALWAYS revalidate current on-disk source artifacts while preserving any required V5 policy
        verdict = verify_episode(
            ep_dir,
            run_v5=existing_v5_required,
            extra_forbidden_tokens=ep_forbidden,
            write_verdict=False,
            use_cached_judge=True,
        )

        v5_block = verdict.get("V5") or {}
        v5_failed = existing_v5_failed or (
            (v5_block.get("status") != "skipped") and (not bool(v5_block.get("passed", False)))
        )

        if export_mode == "native":
            admitted = bool(verdict.get("passed_rua_sft", False)) and (not v5_failed)
        elif export_mode == "semantic":
            admitted = bool(verdict.get("passed_semantic_sft", False)) and (not v5_failed)
        else:  # hindsight
            hs_block = verdict.get("hindsight_subtask") or {}
            admitted = bool(hs_block.get("admitted", False)) and (not v5_failed)

        if not admitted:
            skipped.append(
                {
                    "episode_dir": ep_dir.name,
                    "mode": export_mode,
                    "passed_eval": bool(verdict.get("passed_eval", False)),
                    "passed_rua_sft": bool(verdict.get("passed_rua_sft", False)),
                    "passed_semantic_sft": bool(verdict.get("passed_semantic_sft", False)),
                    "v5_failed": v5_failed,
                }
            )
            continue

        ep_meta = json.loads((ep_dir / "episode.json").read_text(encoding="utf-8"))
        turns = [
            json.loads(line)
            for line in (ep_dir / "agent_turns.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        # Unique episode_uid namespace for bundled media
        base_uid = re.sub(r"[^A-Za-z0-9._-]+", "_", ep_dir.name).strip("_") or f"ep_{idx:04d}"
        episode_uid = base_uid
        suffix = 1
        while episode_uid in used_uids:
            episode_uid = f"{base_uid}_{suffix}"
            suffix += 1
        used_uids.add(episode_uid)

        # Validate ALL referenced turn media files before copying (fail-closed if missing or empty!)
        media_copies: list[tuple[Path, str]] = []
        for t in turns:
            img_rel = t.get("image_rel_path")
            if img_rel is not None and str(img_rel).strip():
                src_img = ep_dir / str(img_rel)
                if (not src_img.is_file()) or (src_img.stat().st_size <= 0):
                    raise FileNotFoundError(
                        f"Missing or empty turn image for episode {episode_uid!r}: {src_img}"
                    )
                media_copies.append((src_img, f"media/{episode_uid}/{src_img.name}"))

        if media_copies:
            ep_media_dir = out_path.parent / "media" / episode_uid
            ep_media_dir.mkdir(parents=True, exist_ok=True)
            created_media_dirs.append(ep_media_dir)
            for src_img, _rel in media_copies:
                shutil.copy2(src_img, ep_media_dir / src_img.name)

        relabeled_prompt: str | None = None
        original_prompt: str = str(
            ep_meta.get("task_prompt")
            or ((verdict.get("V1_semantic") or {}).get("details") or {}).get("prompt")
            or ""
        )
        if export_mode == "hindsight":
            relabeled_prompt = str(
                (verdict.get("hindsight_subtask") or {}).get("hindsight_label") or ""
            ).strip()

        # Strip any potentially private keys; export ONLY public visual_only MCP interaction trace
        public_turns: list[dict[str, Any]] = []
        for t in turns:
            img_rel = t.get("image_rel_path")
            bundled_rel = (
                f"media/{episode_uid}/{Path(str(img_rel)).name}"
                if (img_rel is not None and str(img_rel).strip())
                else None
            )
            resp_out = t.get("response")
            if relabeled_prompt:
                resp_out = _relabel_response_prompt(resp_out, relabeled_prompt)
            public_turns.append(
                {
                    "turn_index": t.get("turn_index"),
                    "op": t.get("op"),
                    "request": t.get("request"),
                    "response": resp_out,
                    "image_rel_path": bundled_rel,
                }
            )

        record: dict[str, Any] = {
            "episode_uid": episode_uid,
            "task_id": ep_meta.get("task_id"),
            "seed": ep_meta.get("seed"),
            "episode": ep_meta.get("episode"),
            "model": ep_meta.get("model"),
            "provenance": dict(REQUIRED_PROVENANCE),
            "turns": public_turns,
        }
        if export_mode == "semantic":
            record["quality_tier"] = str((verdict.get("V_quality") or {}).get("tier") or "Tier-B")
        elif export_mode == "hindsight":
            record["prompt"] = relabeled_prompt
            record["original_prompt"] = original_prompt
            record["export_mode"] = "hindsight"

        exported_records.append(record)
        all_forbidden.append(str(ep_dir))

    with out_path.open("w", encoding="utf-8") as f:
        for rec in exported_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    audit = audit_rua_export(out_path, forbidden_tokens=all_forbidden)
    if not audit["passed"]:
        # Fail-closed: delete contaminated export and bundled media!
        try:
            out_path.unlink(missing_ok=True)
        except Exception:
            pass
        for md in created_media_dirs:
            shutil.rmtree(md, ignore_errors=True)
        if raise_on_leak:
            raise SecurityLeakError(
                f"Fast-RUA SFT export failed zero-leakage audit: {audit['violations'][:5]}"
            )

    return {
        "out_jsonl": str(out_path),
        "mode": export_mode,
        "exported_count": len(exported_records),
        "skipped_count": len(skipped),
        "skipped": skipped,
        "audit": audit,
    }
