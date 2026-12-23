#!/usr/bin/env python3
"""Route A HRD HumanoidDojo evaluator (zero edits to src/hrd/).

Runs frozen or recalibrated H15 Dojo teachers under any Route A `B2S0AdapterConfig`
(`A0`, `A0+`, `A1`, `A2`, `A3`, `A4`, `A4_stress`, `A4_dropout`, `A4_jump`) at paused (0 ms)
or unpaused (e.g. 1000 ms) inference delay, with full B2 audit + cold replay + idle pelvis drift.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
HRD_REPO = Path("/home/bai/projects/hrd_h15_workspace/hrd_h15_t9")
HRD_SRC = HRD_REPO / "src"
HRD_H15 = HRD_REPO / "experiments" / "h15"
V7_HOOK = Path("/home/bai/projects/hrd_h15_workspace/v7_hook")

for p in (V7_HOOK, ROOT, HRD_SRC, HRD_REPO, HRD_H15):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)


def _make_adapter(arm: str, policy_yaml: Path, adapter_json: str | None = None):
    from s0_bridge.agent_api.global_feedback import route_a_arm_config
    from s0_bridge.runtime.b2_s0_adapter import B2S0AdapterConfig

    if adapter_json:
        cfg = B2S0AdapterConfig.from_json(adapter_json)
        if cfg.policy_yaml is None:
            cfg = B2S0AdapterConfig(
                release_mode_variant=cfg.release_mode_variant,
                reference_mode=cfg.reference_mode,
                g1_plus_flow=cfg.g1_plus_flow,
                policy_yaml=str(policy_yaml),
                global_feedback=cfg.global_feedback,
            )
        return cfg
    ref = "flow_palm_v4" if arm.strip().lower() in ("a0+", "a0_plus") else "baseline"
    gf_cfg = route_a_arm_config(arm)
    return B2S0AdapterConfig(
        release_mode_variant="v6.2",
        reference_mode=ref,
        policy_yaml=str(policy_yaml),
        global_feedback=None if gf_cfg is None else gf_cfg.to_dict(),
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--b2-adapter-json", default=None)
    ap.add_argument("--task", required=True)
    ap.add_argument("--split", choices=["dev", "heldout", "collect"], default="heldout")
    ap.add_argument("--episodes", type=int, nargs="+", required=True)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--pack-dir", type=Path, default=HRD_REPO / "runs/h15/frozen_packs/T9")
    ap.add_argument("--policy-yaml", type=Path, default=Path("/home/bai/projects/hrd_h15_workspace/t9_policy/policy_s2.yaml"))
    ap.add_argument("--sam3-url", default=os.environ.get("HRD_SAM3_URL", "http://127.0.0.1:18310"))
    ap.add_argument("--unpaused", action="store_true")
    ap.add_argument("--infer-delay-ms", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(V7_HOOK), str(ROOT), str(HRD_SRC), str(HRD_REPO), str(HRD_H15)]
        + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
    )

    from s0_bridge.hrd_env_hook import ENV_ADAPTER_SPEC, install_hrd_b2_s0_adapter_from_env_lazy
    import eval_h15_t9 as h15

    policy_yaml = args.policy_yaml.expanduser().resolve(strict=True)
    ad_cfg = _make_adapter(args.arm, policy_yaml, args.b2_adapter_json)
    ad_meta = ad_cfg.manifest_metadata()
    os.environ[ENV_ADAPTER_SPEC] = ad_cfg.to_json()
    install_hrd_b2_s0_adapter_from_env_lazy()

    import hrd.g1plus.session as _gs

    if _gs._G1PlusRuntime._init_policy.__name__ != "patched_init_policy":
        raise RuntimeError("Adapter hook failed to activate on hrd.g1plus.session")

    from hrd.dev import iter6_bench as base
    from hrd.dojo import runner as dojo_runner
    from hrd.verify.obs_audit import audit_b2_turns

    teacher = args.teacher.expanduser().resolve(strict=True)
    teacher_sha = h15._sha256_file(teacher)
    _, pack_sha = h15.load_pack_dict(args.pack_dir)

    out_dir = args.out.expanduser().resolve()
    if args.force and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def run_t(binding, call, calls_limit):
        return h15.run_h15_teacher(
            binding,
            call,
            calls_limit,
            pack_dir=args.pack_dir,
            expected_pack_sha256=pack_sha,
            obs_audit_mode="B2",
            allow_container_frozen=False,
        )

    argv_dojo = [
        "eval-teacher",
        "--condition", "dojo_g1_plus",
        "--tool-profile", "h3",
        "--obs-audit-mode", "B2",
        "--blind",
        *(["--unpaused"] if args.unpaused else []),
        *(["--infer-delay-ms", str(args.infer_delay_ms)] if args.infer_delay_ms > 0 else []),
        "--task", args.task,
        "--split", args.split,
        "--episodes", *[str(e) for e in args.episodes],
        "--teacher", str(teacher),
        "--out", str(out_dir),
        "--policy-yaml", str(policy_yaml),
        "--sam3-url", args.sam3_url,
        "--workers", "1",
        "--calls", "40",
        "--no-skip-failed-dev-replay",
    ]
    t0 = time.monotonic()
    infra_err = None
    try:
        with patch.object(dojo_runner, "run_teacher", run_t):
            dojo_runner.main(argv_dojo)
    except Exception as exc:
        infra_err = f"{type(exc).__name__}: {exc}"
        (out_dir / "job_error.log").write_text(traceback.format_exc(), encoding="utf-8")

    raw_rows = []
    for ep in args.episodes:
        tdir = out_dir / f"trial-{ep:02d}"
        if (tdir / "row.json").is_file():
            raw_rows.append(json.loads((tdir / "row.json").read_text(encoding="utf-8")))
    if raw_rows:
        dojo_runner._compare_resets(out_dir, raw_rows)

    rows = []
    for ep in args.episodes:
        tdir = out_dir / f"trial-{ep:02d}"
        if not (tdir / "row.json").is_file():
            rows.append({
                "task": args.task, "episode": ep, "arm": args.arm, "strict": False, "native": False,
                "reproduced": False, "fell": False, "infra_error": True, "error": infra_err or "missing row.json",
            })
            continue
        r = json.loads((tdir / "row.json").read_text(encoding="utf-8"))
        sidecar = h15._verify_sidecars(
            tdir, tdir / "replay",
            ad_meta["s0_fingerprint"], ad_meta["policy_onnx_sha256"], ad_meta["policy_yaml_sha256"],
        )
        raw_turns = dojo_runner._turns(tdir)
        rmeta = json.loads((tdir / "runtime_audit.json").read_text(encoding="utf-8")) if (tdir / "runtime_audit.json").is_file() else None
        b2_aud = audit_b2_turns(raw_turns, runtime_meta=rmeta, require_runtime_meta=True)
        reproduced_ok = bool(r.get("reproduced") and sidecar["adapter_digest_exact"])
        strict = bool(
            r.get("strict")
            and r.get("execution_valid") is True
            and r.get("terminal_preserved") is True
            and r.get("official_status") != "record_review"
            and b2_aud["passed"]
            and reproduced_ok
            and (bool(r.get("vg_cohort_checked")) or args.split == "dev")
            and not r.get("policy_error")
        )
        rows.append({
            "task": args.task,
            "episode": ep,
            "arm": args.arm,
            "strict": strict,
            "native": bool(r.get("official_success")),
            "official_score": r.get("official_score"),
            "terminal_preserved": bool(r.get("terminal_preserved")),
            "fell": bool(r.get("fell")),
            "reproduced": reproduced_ok,
            "b2_audit_passed": bool(b2_aud["passed"]),
            "calls": int(r.get("calls", 0)),
            "num_rejections": len(base.rejections(raw_turns)),
            "idle_ticks": int(r.get("idle_ticks", 0)),
            "idle_max_pelvis_drift_m": round(float(r.get("idle_max_pelvis_drift_m", 0.0)), 4),
            "initial_sha256": r.get("initial_sha256"),
            "sidecar_errors": sidecar["sidecar_errors"],
            "infra_error": not sidecar["adapter_manifest_verified"],
        })

    summary = {
        "arm": args.arm,
        "task": args.task,
        "split": args.split,
        "infer_delay_ms": int(args.infer_delay_ms),
        "unpaused": bool(args.unpaused),
        "episodes": len(rows),
        "strict_count": sum(1 for r in rows if r.get("strict")),
        "native_count": sum(1 for r in rows if r.get("native")),
        "terminal_preserved_count": sum(1 for r in rows if r.get("terminal_preserved")),
        "reproduced_count": sum(1 for r in rows if r.get("reproduced")),
        "fell_count": sum(1 for r in rows if r.get("fell")),
        "max_idle_pelvis_drift_mm": round(max((r.get("idle_max_pelvis_drift_m", 0.0) for r in rows), default=0.0) * 1000.0, 2),
        "adapter_manifest": ad_meta,
        "teacher_sha256": teacher_sha,
        "wall_s": round(time.monotonic() - t0, 2),
        "rows": rows,
    }
    (out_dir / "route_a_dojo_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("rows", "adapter_manifest")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
