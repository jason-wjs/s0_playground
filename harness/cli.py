"""CLI entrypoint for the LocoManiLab Sparse5 evaluation & Fast-RUA SFT harness.

Subcommands:
  - ``b1-empty``: Run 4 deterministic ``online.py -> sparse5`` trajectories on ``EmptyEnv``
    (including 60 s ``--unpaused`` standing + raised-hand hold).
  - ``run-episode``: Run a single zero-leakage Codex MCP episode + layered verification.
  - ``run-eval``: Run a multi-task / multi-episode evaluation sweep and aggregate results.
  - ``export-rua``: Fail-closed Fast-RUA SFT JSONL export + zero-leakage audit.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from harness.env_adapter import DEFAULT_POLICY_YAML
from harness.task_suites import (
    SUITE_REGISTRY,
    get_suite_tasks,
    is_anchor_task,
    is_atomic_task,
)


def _wrap_deg(angle_deg: float) -> float:
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def evaluate_b1_empty_gates(scenarios: dict[str, Any]) -> bool:
    """Evaluate per-scenario tracking, grip, drift, and safety gates and set ``passed`` on each."""

    def _safety_ok(sc: dict[str, Any]) -> bool:
        return bool(
            (sc.get("status") == "ok")
            and (not sc.get("fell", True))
            and (float(sc.get("torque_sat_pct", 100.0)) <= 5.0)
            and (float(sc.get("self_coll_pct", 100.0)) <= 1.0)
        )

    if "1_walk_turn_90" in scenarios:
        sc = scenarios["1_walk_turn_90"]
        cvm = sc.get("cmd_vs_measured") or {}
        yaw_err = abs(_wrap_deg(float(cvm.get("pelvis_yaw_meas_deg", 0.0)) - 90.0))
        sc["passed"] = bool(
            _safety_ok(sc)
            and (float(cvm.get("pelvis_pos_err_m", 999.0)) <= 0.08)
            and (yaw_err <= 10.0)
        )

    if "2_crouch_bimanual_reach" in scenarios:
        sc = scenarios["2_crouch_bimanual_reach"]
        cvm = sc.get("cmd_vs_measured") or {}
        sc["passed"] = bool(
            _safety_ok(sc)
            and (float(cvm.get("pelvis_pos_err_m", 999.0)) <= 0.08)
            and (float(cvm.get("left_palm_err_m", 999.0)) <= 0.08)
            and (float(cvm.get("right_palm_err_m", 999.0)) <= 0.08)
        )

    if "3_stepback_arc_pull_dex3" in scenarios:
        sc = scenarios["3_stepback_arc_pull_dex3"]
        cvm = sc.get("cmd_vs_measured") or {}
        grip = cvm.get("grip") or {}
        sc["passed"] = bool(
            _safety_ok(sc)
            and (float(cvm.get("pelvis_pos_err_m", 999.0)) <= 0.08)
            and (float(cvm.get("right_palm_err_m", 999.0)) <= 0.08)
            and (grip.get("right") == "closed")
        )

    if "4_unpaused_standing_raised_hold" in scenarios:
        sc = scenarios["4_unpaused_standing_raised_hold"]
        hold_s = float(sc.get("hold_seconds_requested", 0.0))
        min_idle_ticks = int(0.95 * hold_s * 50)
        pelvis_30s_ok = (
            float(sc.get("idle_pelvis_drift_30s_mm", 999.0)) <= 10.0
            if hold_s >= 30.0
            else True
        )
        pelvis_60s_ok = (
            float(sc.get("idle_pelvis_drift_60s_mm", 999.0)) <= 10.0
            if hold_s >= 60.0
            else True
        )
        palm_30s_ok = (
            float(sc.get("idle_palm_drift_30s_mm", 999.0)) <= 10.0
            if hold_s >= 30.0
            else True
        )
        palm_60s_ok = (
            float(sc.get("idle_palm_drift_60s_mm", 999.0)) <= 10.0
            if hold_s >= 60.0
            else True
        )
        sc["passed"] = bool(
            _safety_ok(sc)
            and (int(sc.get("idle_ticks", 0)) >= min_idle_ticks)
            and pelvis_30s_ok
            and pelvis_60s_ok
            and (float(sc.get("idle_pelvis_drift_mm", 999.0)) <= 10.0)
            and palm_30s_ok
            and palm_60s_ok
            and (float(sc.get("idle_palm_drift_mm", 999.0)) <= 10.0)
            and (sc.get("idle_grip_drop") is False)
        )

    return bool(scenarios) and all(bool(sc.get("passed", False)) for sc in scenarios.values())


def _summarize_npz(npz_path: Path) -> dict[str, Any]:
    with np.load(npz_path, allow_pickle=False) as d:
        pel_z = d["pelvis_z"]
        tsat = d["torque_sat_frac"]
        scoll = d["self_collision"]
        return {
            "total_ticks": int(pel_z.shape[0]),
            "min_pelvis_z_m": round(float(np.min(pel_z)), 4) if pel_z.size else 0.0,
            "fell": bool(np.any(pel_z < 0.42)) if pel_z.size else False,
            "torque_sat_pct": round(float(np.mean(tsat) * 100.0), 3) if tsat.size else 0.0,
            "self_coll_pct": round(float(np.mean(scoll) * 100.0), 3) if scoll.size else 0.0,
        }


def run_b1_empty(
    out_json: str | Path,
    *,
    policy_yaml: str | Path = DEFAULT_POLICY_YAML,
    hold_seconds: float = 60.0,
    record_video: bool = False,
    work_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the 4 B1 deterministic ``online.py -> sparse5`` trajectories on ``EmptyEnv``."""
    from harness.session import HarnessSession

    out_path = Path(out_json).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base_dir = (
        Path(work_dir).resolve()
        if work_dir is not None
        else Path(tempfile.mkdtemp(prefix="s0_b1_empty_"))
    )
    base_dir.mkdir(parents=True, exist_ok=True)

    scenarios: dict[str, Any] = {}

    # 1. Walk + stop + 90 deg turn
    d1 = base_dir / "s1_walk_turn"
    s1 = HarnessSession(
        "EmptyEnv",
        d1,
        paused=True,
        policy_yaml=policy_yaml,
        record_video=record_video,
        ignore_step_budget=True,
    )
    try:
        obs = s1.observe()
        rec = s1.execute(
            {"base_move": {"target_xy": [0.6, 0.0], "turn_deg": 90.0}, "wait_s": 0.4},
            observation_id=obs["observation_id"],
        )
    finally:
        s1.close()
    hw1 = _summarize_npz(d1 / "exec_50hz.npz")
    scenarios["1_walk_turn_90"] = {
        "status": rec["status"],
        "fell": rec["fell"] or hw1["fell"],
        "steps_executed": rec["steps_executed"],
        "cmd_vs_measured": rec["cmd_vs_measured"],
        **hw1,
    }

    # 2. Crouch + bimanual forward reach (inward & down)
    d2 = base_dir / "s2_crouch_bimanual"
    s2 = HarnessSession(
        "EmptyEnv",
        d2,
        paused=True,
        policy_yaml=policy_yaml,
        record_video=record_video,
        ignore_step_budget=True,
    )
    try:
        obs = s2.observe()
        rec = s2.execute(
            {
                "duration_s": 2.2,
                "pelvis_z": 0.58,
                "torso_rpy_deg": [0.0, 15.0, 0.0],
                "hands": {
                    "left": {
                        "frame": "O",
                        "waypoints": [{"pos": [0.36, 0.18, 0.72], "orientation": "inward"}],
                    },
                    "right": {
                        "frame": "O",
                        "waypoints": [{"pos": [0.36, -0.18, 0.72], "orientation": "down"}],
                    },
                },
                "wait_s": 0.4,
            },
            observation_id=obs["observation_id"],
        )
    finally:
        s2.close()
    hw2 = _summarize_npz(d2 / "exec_50hz.npz")
    scenarios["2_crouch_bimanual_reach"] = {
        "status": rec["status"],
        "fell": rec["fell"] or hw2["fell"],
        "steps_executed": rec["steps_executed"],
        "cmd_vs_measured": rec["cmd_vs_measured"],
        **hw2,
    }

    # 3. Simultaneous step-back + right hand frame="O" arc pull + Dex3 closed grip
    d3 = base_dir / "s3_stepback_arc_pull"
    s3 = HarnessSession(
        "EmptyEnv",
        d3,
        paused=True,
        policy_yaml=policy_yaml,
        record_video=record_video,
        ignore_step_budget=True,
    )
    try:
        obs = s3.observe()
        # First reach forward & close Dex3 grip, then simultaneously step back & arc-pull in O
        rec_a = s3.execute(
            {
                "duration_s": 1.4,
                "hands": {
                    "right": {
                        "frame": "O",
                        "waypoints": [{"pos": [0.35, -0.14, 0.88], "orientation": "inward"}],
                        "grip": "closed",
                        "grip_at": "end",
                    }
                },
                "wait_s": 0.3,
            },
            observation_id=obs["observation_id"],
        )
        obs2 = rec_a["observation"]
        rec_b = s3.execute(
            {
                "duration_s": 2.5,
                "base_move": {"target_xy": [-0.30, 0.0], "turn_deg": 0.0},
                "hands": {
                    "right": {
                        "frame": "O",
                        "waypoints": [
                            {"pos": [0.22, -0.10, 0.88], "t_frac": 0.5, "orientation": "inward"},
                            {"pos": [0.06, -0.06, 0.88], "t_frac": 1.0, "orientation": "inward"},
                        ],
                        "grip": "closed",
                        "grip_at": "start",
                    }
                },
                "wait_s": 0.3,
            },
            observation_id=obs2["observation_id"],
        )
    finally:
        s3.close()
    hw3 = _summarize_npz(d3 / "exec_50hz.npz")
    scenarios["3_stepback_arc_pull_dex3"] = {
        "status": rec_b["status"],
        "fell": rec_a["fell"] or rec_b["fell"] or hw3["fell"],
        "steps_executed": rec_a["steps_executed"] + rec_b["steps_executed"],
        "cmd_vs_measured": rec_b["cmd_vs_measured"],
        **hw3,
    }

    # 4. 60 s --unpaused standing + raised-hand hold
    d4 = base_dir / "s4_unpaused_hold"
    s4 = HarnessSession(
        "EmptyEnv",
        d4,
        paused=False,
        policy_yaml=policy_yaml,
        record_video=record_video,
        ignore_step_budget=True,
    )
    try:
        obs = s4.observe()
        rec_raise = s4.execute(
            {
                "duration_s": 1.4,
                "hands": {
                    "right": {
                        "frame": "O",
                        "waypoints": [{"pos": [0.30, -0.18, 0.96], "orientation": "inward"}],
                        "grip": "closed",
                        "grip_at": "end",
                    }
                },
                "wait_s": 0.4,
            },
            observation_id=obs["observation_id"],
        )
        # Hold continuously in --unpaused real-time 50 Hz mode
        t_hold_start = time.monotonic()
        target_hold = max(1.0, float(hold_seconds))
        while (time.monotonic() - t_hold_start) < target_hold:
            time.sleep(0.25)
        idle_stats = s4.get_idle_stats()
    finally:
        s4.close()
    hw4 = _summarize_npz(d4 / "exec_50hz.npz")

    p30_m = (
        idle_stats["idle_drift_30s_pelvis_m"]
        if idle_stats["idle_drift_30s_pelvis_m"] is not None
        else idle_stats["idle_max_pelvis_drift_m"]
    )
    h30_m = (
        idle_stats["idle_drift_30s_palm_m"]
        if idle_stats["idle_drift_30s_palm_m"] is not None
        else idle_stats["idle_max_palm_drift_m"]
    )
    p60_m = (
        idle_stats["idle_drift_60s_pelvis_m"]
        if idle_stats["idle_drift_60s_pelvis_m"] is not None
        else idle_stats["idle_max_pelvis_drift_m"]
    )
    h60_m = (
        idle_stats["idle_drift_60s_palm_m"]
        if idle_stats["idle_drift_60s_palm_m"] is not None
        else idle_stats["idle_max_palm_drift_m"]
    )

    scenarios["4_unpaused_standing_raised_hold"] = {
        "status": rec_raise["status"],
        "hold_seconds_requested": target_hold,
        "idle_ticks": idle_stats["idle_ticks"],
        "idle_pelvis_drift_30s_mm": round(p30_m * 1000.0, 3),
        "idle_palm_drift_30s_mm": round(h30_m * 1000.0, 3),
        "idle_pelvis_drift_60s_mm": round(p60_m * 1000.0, 3),
        "idle_palm_drift_60s_mm": round(h60_m * 1000.0, 3),
        "idle_pelvis_drift_mm": round(idle_stats["idle_max_pelvis_drift_m"] * 1000.0, 3),
        "idle_palm_drift_mm": round(idle_stats["idle_max_palm_drift_m"] * 1000.0, 3),
        "idle_grip_drop": idle_stats["idle_grip_drop"],
        **hw4,
    }

    all_passed = evaluate_b1_empty_gates(scenarios)

    report = {
        "suite": "b1-empty",
        "policy_yaml": str(Path(policy_yaml).resolve()),
        "all_passed": all_passed,
        "scenarios": scenarios,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _cmd_b1_empty(args: argparse.Namespace) -> int:
    report = run_b1_empty(
        args.out,
        policy_yaml=args.policy_yaml,
        hold_seconds=args.hold_seconds,
        record_video=args.record_video,
        work_dir=args.work_dir,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["all_passed"] else 1


def _cmd_run_episode(args: argparse.Namespace) -> int:
    from harness.broker import run_codex_episode
    from harness.verifier import verify_episode

    ep = run_codex_episode(
        task_id=args.task,
        record_dir=args.record_dir,
        seed=args.seed,
        episode=args.episode,
        paused=not args.unpaused,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        max_calls=args.max_calls,
        wall_clock_budget_s=args.wall_clock_budget_s,
        record_video=args.record_video,
        policy_yaml=args.policy_yaml,
        ignore_step_budget=args.ignore_step_budget,
        step_budget_multiplier=getattr(args, "step_budget_mult", 1.0),
    )
    verdict = verify_episode(
        args.record_dir,
        run_v5=args.run_v5,
        run_vlm_judge=bool(getattr(args, "run_vlm_judge", False)),
        judge_model=str(getattr(args, "judge_model", "gpt-6.1-sol")),
        judge_reasoning_effort=str(getattr(args, "judge_reasoning_effort", "high")),
    )
    summary = {"episode": ep, "verdict": verdict}
    print(json.dumps(summary, indent=2))
    return 0 if verdict["passed_eval"] else 1


def _cmd_run_eval(args: argparse.Namespace) -> int:
    from harness.broker import run_codex_episode
    from harness.verifier import verify_episode

    out_root = Path(args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    results: list[dict[str, Any]] = []
    for task_id in tasks:
        for ep_idx in range(args.episodes):
            ep_dir = out_root / f"{task_id}_ep{ep_idx:03d}"
            ep = run_codex_episode(
                task_id=task_id,
                record_dir=ep_dir,
                seed=args.seed + ep_idx,
                episode=ep_idx,
                paused=not args.unpaused,
                model=args.model,
                reasoning_effort=args.reasoning_effort,
                max_calls=args.max_calls,
                wall_clock_budget_s=args.wall_clock_budget_s,
                record_video=args.record_video,
                policy_yaml=args.policy_yaml,
            )
            verdict = verify_episode(ep_dir, run_v5=args.run_v5)
            results.append(
                {
                    "task_id": task_id,
                    "episode": ep_idx,
                    "record_dir": str(ep_dir),
                    "passed_eval": verdict["passed_eval"],
                    "passed_rua_sft": verdict["passed_rua_sft"],
                    "success": verdict["V1"]["success"],
                    "calls_used": ep["calls_used"],
                }
            )

    n = len(results)
    n_eval = sum(1 for r in results if r["passed_eval"])
    n_sft = sum(1 for r in results if r["passed_rua_sft"])
    summary = {
        "total_episodes": n,
        "passed_eval": n_eval,
        "passed_rua_sft": n_sft,
        "eval_rate": round(n_eval / max(n, 1), 4),
        "rua_sft_rate": round(n_sft / max(n, 1), 4),
        "results": results,
    }
    (out_root / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_export_rua(args: argparse.Namespace) -> int:
    from harness.verifier import export_rua_sft

    ep_dirs: list[Path] = []
    for raw in args.episode_dirs:
        p = Path(raw).resolve()
        if (p / "episode.json").is_file():
            ep_dirs.append(p)
        elif p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_dir() and (child / "episode.json").is_file():
                    ep_dirs.append(child)

    res = export_rua_sft(
        ep_dirs,
        args.out,
        mode=str(getattr(args, "mode", "native")),
        forbidden_tokens=args.forbid or (),
        raise_on_leak=True,
    )
    print(json.dumps(res, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Wave 0 Batch Runner, Task Prober & Dev Backtester
# ---------------------------------------------------------------------------


def should_skip_resume_episode(
    ep_dir: str | Path,
    *,
    require_vlm_judge: bool = False,
) -> bool:
    """Return True ONLY if ``ep_dir`` completed cleanly with valid ``episode.json`` & ``verdict.json``."""
    ep_root = Path(ep_dir)
    ep_path = ep_root / "episode.json"
    vp = ep_root / "verdict.json"
    if not ep_path.is_file() or not vp.is_file():
        return False

    try:
        ep = json.loads(ep_path.read_text(encoding="utf-8"))
        v = json.loads(vp.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(ep, dict) or not isinstance(v, dict):
        return False

    # (a) Codex subprocess exited cleanly with zero error
    codex_rc = ep.get("codex_returncode")
    if isinstance(codex_rc, bool) or codex_rc != 0:
        return False
    if ep.get("codex_error") not in (None, ""):
        return False

    # (b) Execution terminated cleanly (finish_report, step budget exhausted, or call budget exhausted)
    finish_ok = isinstance(ep.get("finish_report"), dict)
    calls_used = ep.get("calls_used")
    max_calls = ep.get("max_calls")
    calls_exhausted = bool(
        isinstance(calls_used, (int, float))
        and not isinstance(calls_used, bool)
        and isinstance(max_calls, (int, float))
        and not isinstance(max_calls, bool)
        and max_calls > 0
        and calls_used >= max_calls
    )
    steps_exhausted = False
    bench_data: dict[str, Any] | None = None
    bench_path = ep_root / "benchmark_result.json"
    if bench_path.is_file():
        try:
            parsed_b = json.loads(bench_path.read_text(encoding="utf-8"))
            if isinstance(parsed_b, dict):
                bench_data = parsed_b
        except Exception:
            bench_data = None
    if bench_data is None and isinstance(ep.get("final_score"), dict):
        bench_data = ep["final_score"]
    if isinstance(bench_data, dict):
        steps = bench_data.get("steps")
        eff_max = bench_data.get("effective_max_steps", bench_data.get("max_steps"))
        if (
            isinstance(steps, (int, float))
            and not isinstance(steps, bool)
            and isinstance(eff_max, (int, float))
            and not isinstance(eff_max, bool)
            and eff_max > 0
            and steps >= eff_max
        ):
            steps_exhausted = True

    if not (finish_ok or steps_exhausted or calls_exhausted):
        return False

    # (c) V0 integrity passed
    if not bool((v.get("V0") or {}).get("passed", False)):
        return False

    # (d) If VLM judge is required, judge must have succeeded (NOT skipped and NOT error)
    if require_vlm_judge:
        v1s = v.get("V1_semantic") or {}
        if v1s.get("vlm_status") not in ("ok", "evaluated", "cached"):
            return False
        if v1s.get("vlm_verdict") not in ("PASS", "FAIL"):
            return False
    return True


def _classify_failure_mode(verdict: dict[str, Any] | None) -> str:
    if not isinstance(verdict, dict):
        return "subprocess_error"
    if bool(verdict.get("passed_semantic_eval", False)):
        return "passed_semantic"
    if not bool((verdict.get("V0") or {}).get("passed", False)):
        return "v0_integrity"
    v3 = verdict.get("V3") or {}
    if bool(v3.get("fell", False)):
        return "fell"
    if not bool(v3.get("passed", False)):
        return "safety_violation"
    v2s = verdict.get("V2_semantic") or {}
    if not bool(v2s.get("passed", False)):
        return "no_causal_contact"
    v1s = verdict.get("V1_semantic") or {}
    if not bool(v1s.get("final_stable_ok", False)):
        return "unstable_tail"
    if not bool(v1s.get("physics_functional_ok", False)):
        return "physics_incomplete"
    if v1s.get("vlm_status") == "skipped":
        return "vlm_skipped"
    if v1s.get("vlm_verdict") != "PASS":
        return "vlm_rejected"
    return "other"


def _aggregate_subset(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    denom = max(n, 1)
    n_native_eval = sum(1 for r in rows if r.get("passed_eval"))
    n_native_sft = sum(1 for r in rows if r.get("passed_rua_sft"))
    n_sem_eval = sum(1 for r in rows if r.get("passed_semantic_eval"))
    n_sem_sft = sum(1 for r in rows if r.get("passed_semantic_sft"))
    n_hindsight = sum(1 for r in rows if r.get("hindsight_admitted"))
    n_tier_a = sum(1 for r in rows if r.get("quality_tier") == "Tier-A")
    n_tier_b = sum(1 for r in rows if r.get("quality_tier") == "Tier-B")
    n_reject = sum(1 for r in rows if r.get("quality_tier") not in ("Tier-A", "Tier-B"))
    n_fell = sum(1 for r in rows if r.get("fell"))
    taxonomy: dict[str, int] = {}
    for r in rows:
        k = str(r.get("failure_mode") or "other")
        taxonomy[k] = taxonomy.get(k, 0) + 1
    return {
        "total": n,
        "native_eval": n_native_eval,
        "native_eval_rate": round(n_native_eval / denom, 4),
        "native_sft": n_native_sft,
        "native_sft_rate": round(n_native_sft / denom, 4),
        "semantic_eval": n_sem_eval,
        "semantic_eval_rate": round(n_sem_eval / denom, 4),
        "semantic_sft": n_sem_sft,
        "semantic_sft_rate": round(n_sem_sft / denom, 4),
        "hindsight_admitted": n_hindsight,
        "hindsight_rate": round(n_hindsight / denom, 4),
        "tier_a": n_tier_a,
        "tier_b": n_tier_b,
        "tier_reject": n_reject,
        "falls": n_fell,
        "fall_rate": round(n_fell / denom, 4),
        "failure_taxonomy": dict(sorted(taxonomy.items())),
    }


def _render_batch_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# Batch Evaluation Report (`{summary.get('suite')}`)",
        "",
        f"- **Model**: `{summary.get('model')}` (reasoning: `{summary.get('reasoning_effort')}`)",
        f"- **Step budget multiplier**: `{summary.get('step_budget_multiplier')}x`",
        f"- **VLM Judge**: `{summary.get('judge_model') if summary.get('run_vlm_judge') else 'skipped'}`",
        "",
        "## Full-Denominator Breakdown",
        "",
        "| Slice | N | Native Eval | Native SFT | Semantic Eval | Semantic SFT | Hindsight | Tier-A | Tier-B | Falls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in (
        ("Overall", "overall"),
        ("Anchor", "anchor"),
        ("Held-Out", "held_out"),
        ("Atomic", "atomic"),
        ("Composite", "composite"),
    ):
        b = summary["breakdown"][key]
        lines.append(
            f"| {label} | {b['total']} | "
            f"{b['native_eval']}/{b['total']} ({b['native_eval_rate']*100:.1f}%) | "
            f"{b['native_sft']}/{b['total']} ({b['native_sft_rate']*100:.1f}%) | "
            f"{b['semantic_eval']}/{b['total']} ({b['semantic_eval_rate']*100:.1f}%) | "
            f"{b['semantic_sft']}/{b['total']} ({b['semantic_sft_rate']*100:.1f}%) | "
            f"{b['hindsight_admitted']}/{b['total']} | "
            f"{b['tier_a']} | {b['tier_b']} | {b['falls']} |"
        )
    lines.extend(["", "## Failure Taxonomy (Overall)", ""])
    for mode, cnt in (summary["breakdown"]["overall"].get("failure_taxonomy") or {}).items():
        lines.append(f"- `{mode}`: {cnt}")
    lines.append("")
    return "\n".join(lines)


def _probe_single_task_subprocess(
    task_id: str,
    policy_yaml: str,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    probe_code = (
        "import json, sys, tempfile\n"
        "import numpy as np\n"
        "from pathlib import Path\n"
        "from harness.env_adapter import NativeLocoManiLabEnv, get_dex3_preset\n"
        "task_id, pol = sys.argv[1], sys.argv[2]\n"
        "with tempfile.TemporaryDirectory(prefix='s0_probe_') as td:\n"
        "    env = NativeLocoManiLabEnv(task_id, Path(td), policy_yaml=pol)\n"
        "    try:\n"
        "        st = env._snapshot_scene_targets()\n"
        "        step = env.step_pd(env.default_qpos_29, env.default_kp_29, env.default_kd_29,\n"
        "                           get_dex3_preset('open', 'left'), get_dex3_preset('open', 'right'))\n"
        "        rgb, depth, _ = env.render_head_rgbd(width=160, height=120)\n"
        "        tp = env.render_third_person_rgb(width=160, height=120)\n"
        "        out = {\n"
        "            'task_id': task_id, 'ok': True, 'env': env.task_spec['env'],\n"
        "            'max_steps': env.max_steps, 'prompt': env.prompt,\n"
        "            'target_joint': st.get('target_joint'),\n"
        "            'n_fixture_joints': len(st.get('target_fixture_joints') or {}),\n"
        "            'n_task_objects': len(st.get('task_objects') or {}),\n"
        "            'n_target_bodies': len(st.get('target_body_names') or []),\n"
        "            'stepped': bool(step.get('stepped', False)),\n"
        "            'head_rgb_std': round(float(rgb.std()), 2),\n"
        "            'third_person_rgb_std': round(float(tp.std()), 2),\n"
        "        }\n"
        "        print(json.dumps(out))\n"
        "    finally:\n"
        "        env.close()\n"
    )
    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe_code, task_id, str(policy_yaml)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode == 0:
            for line in reversed(proc.stdout.strip().splitlines()):
                if line.strip().startswith("{"):
                    return json.loads(line.strip())
        err = (proc.stderr or proc.stdout or "").strip()[-400:]
        return {"task_id": task_id, "ok": False, "error": f"rc={proc.returncode}: {err}"}
    except Exception as exc:
        return {"task_id": task_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _cmd_probe_tasks(args: argparse.Namespace) -> int:
    tasks = get_suite_tasks(args.suite)
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    workers = max(1, int(args.workers))

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_probe_single_task_subprocess, tid, str(args.policy_yaml)): tid
            for tid in tasks
        }
        by_tid: dict[str, dict[str, Any]] = {}
        for fut in concurrent.futures.as_completed(futs):
            tid = futs[fut]
            by_tid[tid] = fut.result()
        results = [by_tid[tid] for tid in tasks]

    n_ok = sum(1 for r in results if r.get("ok"))
    manifest = {
        "suite": args.suite,
        "total": len(results),
        "ok_count": n_ok,
        "failed_count": len(results) - n_ok,
        "tasks": results,
    }
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0 if n_ok == len(results) else 1


def _cmd_run_batch(args: argparse.Namespace) -> int:
    out_root = Path(args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    tasks = get_suite_tasks(args.suite)
    workers = max(1, int(args.workers))
    require_judge = bool(args.run_vlm_judge)

    jobs: list[dict[str, Any]] = []
    for tid in tasks:
        atomic = is_atomic_task(tid)
        max_calls = int(args.atomic_max_calls if atomic else args.composite_max_calls)
        for ep_idx in range(int(args.episodes)):
            ep_dir = out_root / f"{tid}_ep{ep_idx:03d}"
            jobs.append(
                {
                    "task_id": tid,
                    "episode": ep_idx,
                    "seed": int(args.seed) + ep_idx,
                    "ep_dir": ep_dir,
                    "is_atomic": atomic,
                    "is_anchor": is_anchor_task(tid),
                    "max_calls": max_calls,
                }
            )

    def _run_one(job: dict[str, Any]) -> dict[str, Any]:
        ep_dir: Path = job["ep_dir"]
        skipped_resume = False
        rc = 0
        err_msg: str | None = None

        verdict: dict[str, Any] | None = None
        if args.resume and should_skip_resume_episode(ep_dir, require_vlm_judge=require_judge):
            skipped_resume = True
            vp = ep_dir / "verdict.json"
            if vp.is_file():
                try:
                    verdict = json.loads(vp.read_text(encoding="utf-8"))
                except Exception:
                    verdict = None
        else:
            attempt_tag = f"{os.getpid()}_{uuid.uuid4().hex[:6]}"
            staging_dir = ep_dir.parent / f".staging_{ep_dir.name}_{attempt_tag}"
            staging_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                "-m",
                "harness.cli",
                "run-episode",
                "--task",
                job["task_id"],
                "--record-dir",
                str(staging_dir),
                "--seed",
                str(job["seed"]),
                "--episode",
                str(job["episode"]),
                "--model",
                str(args.model),
                "--reasoning-effort",
                str(args.reasoning_effort),
                "--max-calls",
                str(job["max_calls"]),
                "--wall-clock-budget-s",
                str(args.wall_clock_budget_s),
                "--step-budget-mult",
                str(args.step_budget_mult),
                "--policy-yaml",
                str(args.policy_yaml),
            ]
            if args.unpaused:
                cmd.append("--unpaused")
            if args.record_video:
                cmd.append("--record-video")
            if args.run_v5:
                cmd.append("--run-v5")
            if args.run_vlm_judge:
                cmd.extend(
                    [
                        "--run-vlm-judge",
                        "--judge-model",
                        str(args.judge_model),
                        "--judge-reasoning-effort",
                        str(args.judge_reasoning_effort),
                    ]
                )
            env = os.environ.copy()
            env.setdefault("MUJOCO_GL", "egl")
            staged_verdict: dict[str, Any] | None = None
            attempt_complete = False
            try:
                proc = subprocess.run(
                    cmd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=max(120.0, float(args.wall_clock_budget_s) + 180.0),
                    check=False,
                )
                rc = int(proc.returncode)
                st_ep = staging_dir / "episode.json"
                st_vp = staging_dir / "verdict.json"
                if (
                    rc in (0, 1)
                    and st_ep.is_file()
                    and st_vp.is_file()
                    and should_skip_resume_episode(
                        staging_dir, require_vlm_judge=bool(args.run_vlm_judge)
                    )
                ):
                    try:
                        vp_obj = json.loads(st_vp.read_text(encoding="utf-8"))
                        if isinstance(vp_obj, dict):
                            staged_verdict = vp_obj
                            attempt_complete = True
                    except Exception:
                        attempt_complete = False
                if not attempt_complete:
                    err_msg = (proc.stderr or proc.stdout or f"Incomplete/failed attempt (rc={rc})").strip()[-400:]
            except Exception as exc:
                rc = -1
                err_msg = f"{type(exc).__name__}: {exc}"
                attempt_complete = False

            if attempt_complete and staged_verdict is not None:
                if ep_dir.exists():
                    old_dir = ep_dir.parent / f".old_{ep_dir.name}_{attempt_tag}"
                    try:
                        os.replace(ep_dir, old_dir)
                    except OSError:
                        shutil.rmtree(ep_dir, ignore_errors=True)
                    else:
                        shutil.rmtree(old_dir, ignore_errors=True)
                os.replace(staging_dir, ep_dir)
                verdict = staged_verdict
            else:
                # Failed or timed-out retry: move staging aside and clear any stale previous ep_dir
                if staging_dir.exists():
                    failed_dir = ep_dir.parent / f".failed_{ep_dir.name}_{attempt_tag}"
                    try:
                        os.replace(staging_dir, failed_dir)
                    except OSError:
                        shutil.rmtree(staging_dir, ignore_errors=True)
                if ep_dir.exists():
                    stale_dir = ep_dir.parent / f".failed_stale_{ep_dir.name}_{attempt_tag}"
                    try:
                        os.replace(ep_dir, stale_dir)
                    except OSError:
                        shutil.rmtree(ep_dir, ignore_errors=True)
                verdict = None

        v3 = (verdict or {}).get("V3") or {}
        vq = (verdict or {}).get("V_quality") or {}
        hs = (verdict or {}).get("hindsight_subtask") or {}
        return {
            "task_id": job["task_id"],
            "episode": job["episode"],
            "is_atomic": job["is_atomic"],
            "is_anchor": job["is_anchor"],
            "record_dir": str(ep_dir),
            "resumed": skipped_resume,
            "returncode": rc,
            "error": err_msg,
            "passed_eval": bool((verdict or {}).get("passed_eval", False)),
            "passed_rua_sft": bool((verdict or {}).get("passed_rua_sft", False)),
            "passed_semantic_eval": bool((verdict or {}).get("passed_semantic_eval", False)),
            "passed_semantic_sft": bool((verdict or {}).get("passed_semantic_sft", False)),
            "hindsight_admitted": bool(hs.get("admitted", False)),
            "quality_tier": str(vq.get("tier") or "reject"),
            "fell": bool(v3.get("fell", False)),
            "failure_mode": _classify_failure_mode(verdict),
        }

    rows_by_idx: dict[int, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_one, job): i for i, job in enumerate(jobs)}
        for fut in concurrent.futures.as_completed(futs):
            rows_by_idx[futs[fut]] = fut.result()
    rows = [rows_by_idx[i] for i in range(len(jobs))]

    summary = {
        "suite": args.suite,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "step_budget_multiplier": float(args.step_budget_mult),
        "run_vlm_judge": require_judge,
        "judge_model": args.judge_model,
        "judge_reasoning_effort": args.judge_reasoning_effort,
        "total_episodes": len(rows),
        "breakdown": {
            "overall": _aggregate_subset(rows),
            "anchor": _aggregate_subset([r for r in rows if r["is_anchor"]]),
            "held_out": _aggregate_subset([r for r in rows if not r["is_anchor"]]),
            "atomic": _aggregate_subset([r for r in rows if r["is_atomic"]]),
            "composite": _aggregate_subset([r for r in rows if not r["is_atomic"]]),
        },
        "results": rows,
    }
    (out_root / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_root / "eval_report.md").write_text(_render_batch_markdown(summary), encoding="utf-8")
    print(json.dumps(summary["breakdown"], indent=2))
    return 0


def _discover_episode_dirs(roots: Sequence[str | Path]) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in roots:
        p = Path(raw).resolve()
        if not p.exists():
            continue
        if (p / "episode.json").is_file():
            if p not in seen:
                seen.add(p)
                found.append(p)
        elif p.is_dir():
            for ep_json in sorted(p.rglob("episode.json")):
                ep_dir = ep_json.parent.resolve()
                if any(
                    part.startswith((".staging_", ".failed_", ".old_"))
                    for part in ep_dir.relative_to(p).parts
                ):
                    continue
                if ep_dir not in seen:
                    seen.add(ep_dir)
                    found.append(ep_dir)
    return found


def _cmd_backtest_dev(args: argparse.Namespace) -> int:
    from harness.verifier import verify_episode

    ep_dirs = _discover_episode_dirs(args.dirs)
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    cm_native_vs_phys = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    cm_native_vs_sem = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}

    for ep_dir in ep_dirs:
        v = verify_episode(
            ep_dir,
            run_v5=False,
            write_verdict=False,
            run_vlm_judge=bool(args.run_vlm_judge),
            judge_model=str(args.judge_model),
            judge_reasoning_effort=str(args.judge_reasoning_effort),
            use_cached_judge=not bool(args.no_cache),
        )
        nat_v1 = bool((v.get("V1") or {}).get("passed", False))
        v1s = v.get("V1_semantic") or {}
        phys_ok = bool(v1s.get("physics_functional_ok", False) and v1s.get("final_stable_ok", False))
        sem_v1 = bool(v1s.get("passed", False))

        def _bump(cm: dict[str, int], nat: bool, sem: bool) -> None:
            if nat and sem:
                cm["TP"] += 1
            elif (not nat) and sem:
                cm["FP"] += 1  # recovered by semantic verifier
            elif nat and (not sem):
                cm["FN"] += 1  # native passed, semantic rejected
            else:
                cm["TN"] += 1

        _bump(cm_native_vs_phys, nat_v1, phys_ok)
        _bump(cm_native_vs_sem, nat_v1, sem_v1)

        tid = str(v.get("task_id") or "")
        v3 = v.get("V3") or {}
        rows.append(
            {
                "episode_dir": str(ep_dir),
                "task_id": v.get("task_id"),
                "task_family": v1s.get("task_family"),
                "is_atomic": is_atomic_task(tid),
                "is_anchor": is_anchor_task(tid),
                "native_V1": nat_v1,
                "native_eval": bool(v.get("passed_eval", False)),
                "passed_eval": bool(v.get("passed_eval", False)),
                "passed_rua_sft": bool(v.get("passed_rua_sft", False)),
                "semantic_physics_ok": bool(v1s.get("physics_functional_ok", False)),
                "semantic_stable_ok": bool(v1s.get("final_stable_ok", False)),
                "vlm_status": v1s.get("vlm_status"),
                "vlm_verdict": v1s.get("vlm_verdict"),
                "semantic_V1": sem_v1,
                "semantic_eval": bool(v.get("passed_semantic_eval", False)),
                "passed_semantic_eval": bool(v.get("passed_semantic_eval", False)),
                "passed_semantic_sft": bool(v.get("passed_semantic_sft", False)),
                "quality_tier": (v.get("V_quality") or {}).get("tier"),
                "hindsight_admitted": bool((v.get("hindsight_subtask") or {}).get("admitted", False)),
                "fell": bool(v3.get("fell", False)),
                "failure_mode": _classify_failure_mode(v),
            }
        )

    report = {
        "total_episodes": len(rows),
        "run_vlm_judge": bool(args.run_vlm_judge),
        "confusion_native_V1_vs_semantic_physics": cm_native_vs_phys,
        "confusion_native_V1_vs_semantic_V1": cm_native_vs_sem,
        "breakdown": {
            "overall": _aggregate_subset(rows),
            "anchor": _aggregate_subset([r for r in rows if r["is_anchor"]]),
            "held_out": _aggregate_subset([r for r in rows if not r["is_anchor"]]),
            "atomic": _aggregate_subset([r for r in rows if r["is_atomic"]]),
            "composite": _aggregate_subset([r for r in rows if not r["is_atomic"]]),
        },
        "episodes": rows,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="harness.cli", description="S0 LocoManiLab Evaluation Harness")
    sub = p.add_subparsers(dest="subcommand", required=True)

    # b1-empty
    p_b1 = sub.add_parser("b1-empty", help="Run 4 deterministic EmptyEnv B1 validation trajectories")
    p_b1.add_argument("--out", required=True, help="Output JSON report path")
    p_b1.add_argument("--policy-yaml", default=str(DEFAULT_POLICY_YAML))
    p_b1.add_argument("--hold-seconds", type=float, default=60.0)
    p_b1.add_argument("--record-video", action="store_true")
    p_b1.add_argument("--work-dir", default=None)
    p_b1.set_defaults(func=_cmd_b1_empty)

    # run-episode
    p_ep = sub.add_parser("run-episode", help="Run a single zero-leakage Codex MCP episode")
    p_ep.add_argument("--task", required=True, help="Task ID (e.g., EmptyEnv or tasks.yaml key)")
    p_ep.add_argument("--record-dir", required=True, help="Private episode record directory")
    p_ep.add_argument("--seed", type=int, default=0)
    p_ep.add_argument("--episode", type=int, default=0)
    p_ep.add_argument("--unpaused", action="store_true", help="Run continuous 50 Hz real-time clock")
    p_ep.add_argument("--model", default="gpt-6.2-sol")
    p_ep.add_argument("--reasoning-effort", default="medium")
    p_ep.add_argument("--max-calls", type=int, default=20)
    p_ep.add_argument("--wall-clock-budget-s", type=float, default=600.0)
    p_ep.add_argument("--record-video", action="store_true")
    p_ep.add_argument("--policy-yaml", default=str(DEFAULT_POLICY_YAML))
    p_ep.add_argument("--ignore-step-budget", action="store_true")
    p_ep.add_argument("--step-budget-mult", type=float, default=1.0)
    p_ep.add_argument("--run-v5", action="store_true")
    p_ep.add_argument("--run-vlm-judge", action="store_true")
    p_ep.add_argument("--judge-model", default="gpt-6.1-sol")
    p_ep.add_argument("--judge-reasoning-effort", default="high")
    p_ep.set_defaults(func=_cmd_run_episode)

    # run-eval
    p_ev = sub.add_parser("run-eval", help="Run multi-task Codex MCP evaluation sweep")
    p_ev.add_argument("--tasks", required=True, help="Comma-separated list of task IDs")
    p_ev.add_argument("--out-dir", required=True, help="Output directory for episode records & summary")
    p_ev.add_argument("--episodes", type=int, default=1)
    p_ev.add_argument("--seed", type=int, default=0)
    p_ev.add_argument("--unpaused", action="store_true")
    p_ev.add_argument("--model", default="gpt-6.2-sol")
    p_ev.add_argument("--reasoning-effort", default="medium")
    p_ev.add_argument("--max-calls", type=int, default=20)
    p_ev.add_argument("--wall-clock-budget-s", type=float, default=600.0)
    p_ev.add_argument("--record-video", action="store_true")
    p_ev.add_argument("--policy-yaml", default=str(DEFAULT_POLICY_YAML))
    p_ev.add_argument("--run-v5", action="store_true")
    p_ev.set_defaults(func=_cmd_run_eval)

    # export-rua
    p_ex = sub.add_parser("export-rua", help="Fail-closed Fast-RUA SFT JSONL exporter & auditor")
    p_ex.add_argument("--out", required=True, help="Output JSONL path")
    p_ex.add_argument(
        "--mode",
        choices=("native", "semantic", "hindsight"),
        default="native",
        help="Admission track: native (default), semantic, or hindsight",
    )
    p_ex.add_argument("--forbid", action="append", default=[], help="Extra forbidden canary token")
    p_ex.add_argument("episode_dirs", nargs="+", help="Episode dirs or parent directories")
    p_ex.set_defaults(func=_cmd_export_rua)

    # probe-tasks
    p_pr = sub.add_parser("probe-tasks", help="Subprocess-isolated task reset/render probe")
    p_pr.add_argument("--suite", choices=tuple(sorted(SUITE_REGISTRY.keys())), required=True)
    p_pr.add_argument("--out", required=True, help="Output task_manifest.json path")
    p_pr.add_argument("--workers", type=int, default=4)
    p_pr.add_argument("--policy-yaml", default=str(DEFAULT_POLICY_YAML))
    p_pr.set_defaults(func=_cmd_probe_tasks)

    # run-batch
    p_ba = sub.add_parser("run-batch", help="Parallel subprocess multi-task evaluation & data batch")
    p_ba.add_argument("--suite", choices=tuple(sorted(SUITE_REGISTRY.keys())), required=True)
    p_ba.add_argument("--out-dir", required=True, help="Output directory for episodes & reports")
    p_ba.add_argument("--episodes", type=int, default=3)
    p_ba.add_argument("--seed", type=int, default=0)
    p_ba.add_argument("--workers", type=int, default=4)
    p_ba.add_argument("--step-budget-mult", type=float, default=2.0)
    p_ba.add_argument("--atomic-max-calls", type=int, default=20)
    p_ba.add_argument("--composite-max-calls", type=int, default=30)
    p_ba.add_argument("--model", default="gpt-6.2-sol")
    p_ba.add_argument("--reasoning-effort", default="medium")
    p_ba.add_argument("--wall-clock-budget-s", type=float, default=600.0)
    p_ba.add_argument("--unpaused", action="store_true")
    p_ba.add_argument("--record-video", action="store_true")
    p_ba.add_argument("--policy-yaml", default=str(DEFAULT_POLICY_YAML))
    p_ba.add_argument("--run-v5", action="store_true")
    p_ba.add_argument("--run-vlm-judge", action="store_true")
    p_ba.add_argument("--judge-model", default="gpt-6.1-sol")
    p_ba.add_argument("--judge-reasoning-effort", default="high")
    p_ba.add_argument("--resume", action="store_true")
    p_ba.set_defaults(func=_cmd_run_batch)

    # backtest-dev
    p_bt = sub.add_parser("backtest-dev", help="Offline semantic verification backtest over legacy episodes")
    p_bt.add_argument("--dirs", nargs="+", required=True, help="Episode directories or parent roots")
    p_bt.add_argument("--out", required=True, help="Output JSON confusion matrix report path")
    p_bt.add_argument("--run-vlm-judge", action="store_true")
    p_bt.add_argument("--judge-model", default="gpt-6.1-sol")
    p_bt.add_argument("--judge-reasoning-effort", default="high")
    p_bt.add_argument("--no-cache", action="store_true")
    p_bt.set_defaults(func=_cmd_backtest_dev)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
