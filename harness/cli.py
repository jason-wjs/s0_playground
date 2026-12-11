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
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from harness.env_adapter import DEFAULT_POLICY_YAML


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
    )
    verdict = verify_episode(args.record_dir, run_v5=args.run_v5)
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
        forbidden_tokens=args.forbid or (),
        raise_on_leak=True,
    )
    print(json.dumps(res, indent=2))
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
    p_ep.add_argument("--run-v5", action="store_true")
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
    p_ex.add_argument("--forbid", action="append", default=[], help="Extra forbidden canary token")
    p_ex.add_argument("episode_dirs", nargs="+", help="Episode dirs or parent directories")
    p_ex.set_defaults(func=_cmd_export_rua)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
