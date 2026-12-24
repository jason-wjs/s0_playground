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
HRD_WORKSPACE = Path(os.environ.get("HRD_WORKSPACE", "/home/bai/projects/hrd_h15_workspace"))
HRD_REPO = HRD_WORKSPACE / "hrd_h15_t9"
HRD_SRC = HRD_REPO / "src"
HRD_H15 = HRD_REPO / "experiments" / "h15"
V7_HOOK = HRD_WORKSPACE / "v7_hook"

for p in (V7_HOOK, ROOT, HRD_SRC, HRD_REPO, HRD_H15):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)


def _make_adapter(arm: str, policy_yaml: Path, adapter_json: str | None = None, policy_loc_mode=None):
    from s0_bridge.runtime.sparse5_policy import Sparse5PolicyConfig

    if Sparse5PolicyConfig.from_yaml(policy_yaml).global_err == "anchor" and policy_loc_mode is None:
        raise ValueError("Global HRD policies require --policy-loc-mode (use relocate for the ablation)")
    if policy_loc_mode is not None:
        from s0_bridge.runtime.route_b_adapter import resolve_eval_adapter

        return resolve_eval_adapter(route_a_arm=arm, policy_yaml=policy_yaml, policy_loc_mode=policy_loc_mode,
                                    b2_adapter_json=adapter_json)
    from s0_bridge.runtime.route_a_adapter import make_adapter_config

    return make_adapter_config(arm=arm, policy_yaml=policy_yaml, b2_adapter_json=adapter_json)


def _verify_route_a_sidecars(live_dir: Path, replay_dir: Path, expected_meta: dict) -> dict:
    """Adapter-aware sidecar verifier supporting A0, A0+ (flow_palm_v4), and Route A arms."""
    from s0_bridge.runtime.b2_s0_adapter import _load_trajectory_digest, _verify_trajectory_digest_equal
    from s0_bridge.runtime.route_b_adapter import verify_route_b_manifest

    errors: list[str] = []
    if "policy_loc_mode" in expected_meta:
        from s0_bridge.runtime import route_b_hrd
        from s0_bridge.runtime.b2_s0_adapter import sha256_file

        try:
            loc = json.loads((live_dir / "policy_loc.json").read_text())
            replay = json.loads((replay_dir / "policy_loc.json").read_text())
            if (loc != replay or loc["mode"] != expected_meta["policy_loc_mode"]
                    or loc["hook_sha256"] != sha256_file(Path(route_b_hrd.__file__))
                    or loc["ticks"] <= 0 or (loc["mode"] not in ("none", "relocate") and loc["loc_fresh_ticks"] <= 0)):
                errors.append("Route B feed inactive or inconsistent across replay")
        except (KeyError, OSError, ValueError) as exc:
            errors.append(f"Invalid Route B feed evidence: {exc}")
    manifest_ok = False
    replay_manifest_ok = False
    digest_exact = False
    lm_path = live_dir / "adapter_manifest.json"
    rm_path = replay_dir / "adapter_manifest.json"
    if not lm_path.is_file():
        errors.append("missing live adapter_manifest.json")
    else:
        lm = json.loads(lm_path.read_text(encoding="utf-8"))
        try:
            verify_route_b_manifest(lm, expected_meta)
            manifest_ok = True
        except Exception as exc:
            errors.append(f"live manifest mismatch: {exc}")
    if rm_path.is_file():
        rm = json.loads(rm_path.read_text(encoding="utf-8"))
        try:
            verify_route_b_manifest(rm, expected_meta)
            replay_manifest_ok = True
        except Exception as exc:
            errors.append(f"replay manifest mismatch: {exc}")
    else:
        errors.append("missing replay adapter_manifest.json")
    try:
        ld = _load_trajectory_digest(live_dir)
        rd = _load_trajectory_digest(replay_dir)
        if ld["s0_fingerprint"] != expected_meta["s0_fingerprint"] or ld["adapter_id"] != expected_meta["adapter_id"]:
            raise ValueError(
                f"live trajectory digest mismatch: fp={ld['s0_fingerprint']} id={ld['adapter_id']} "
                f"vs expected fp={expected_meta['s0_fingerprint']} id={expected_meta['adapter_id']}"
            )
        _verify_trajectory_digest_equal(ld, rd)
        digest_exact = True
    except Exception as exc:
        errors.append(f"trajectory digest error: {exc}")
    return {
        "adapter_manifest_verified": manifest_ok and replay_manifest_ok and not errors,
        "adapter_digest_exact": digest_exact,
        "sidecar_errors": errors,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--policy-loc-mode")
    ap.add_argument("--b2-adapter-json", default=None)
    ap.add_argument("--task", required=True)
    ap.add_argument("--split", choices=["dev", "heldout", "collect"], default="heldout")
    ap.add_argument("--episodes", type=int, nargs="+", required=True)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--frozen-manifest", type=Path,
                    help="Original frozen H15 teacher manifest for a paired tracker comparison")
    ap.add_argument("--t9-policy-yaml", type=Path, help="Original H15 policy for manifest verification")
    ap.add_argument("--pack-dir", type=Path, default=HRD_REPO / "runs/h15/frozen_packs/T9")
    ap.add_argument("--policy-yaml", type=Path, default=HRD_WORKSPACE / "t9_policy/policy_s2.yaml")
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
    ad_cfg = _make_adapter(args.arm, policy_yaml, args.b2_adapter_json, args.policy_loc_mode)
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

    frozen = None
    if args.frozen_manifest is not None:
        if args.t9_policy_yaml is None:
            ap.error("Frozen comparisons require --t9-policy-yaml")
        source = _make_adapter("A0", args.t9_policy_yaml.resolve(strict=True)).manifest_metadata()
        frozen = h15._load_and_verify_frozen_manifest(
            args.frozen_manifest, task=args.task, teacher_sha=teacher_sha, pack_sha=pack_sha,
            s0_fingerprint=source["s0_fingerprint"],
        )
        if frozen.get("blind") is not True or frozen.get("call_contract") != "40_plus_1":
            raise ValueError("Incompatible H15 teacher protocol")

    out_dir = args.out.expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.force:
            raise SystemExit(f"Refusing to run into non-empty output directory without --force: {out_dir}")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if frozen is not None:
        # Keep the source T9 lock intact. Record the tested policy separately.
        (out_dir / "comparison.json").write_text(json.dumps({
            "frozen_teacher": frozen, "evaluated_adapter": ad_meta, "episodes": args.episodes,
            "split": args.split, "infer_delay_ms": args.infer_delay_ms, "unpaused": args.unpaused,
        }, indent=2) + "\n")

    def run_t(binding, call, calls_limit):
        if binding["teacher_sha256"] != teacher_sha:
            raise ValueError("Teacher binding changed after verification")
        return h15.run_h15_teacher(
            binding,
            call,
            calls_limit,
            pack_dir=args.pack_dir,
            expected_pack_sha256=pack_sha,
            obs_audit_mode="B2",
            allow_container_frozen=frozen is not None,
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
        sidecar = _verify_route_a_sidecars(tdir, tdir / "replay", ad_meta)
        raw_turns = dojo_runner._turns(tdir)
        rmeta = json.loads((tdir / "runtime_audit.json").read_text(encoding="utf-8")) if (tdir / "runtime_audit.json").is_file() else None
        b2_aud = audit_b2_turns(raw_turns, runtime_meta=rmeta, require_runtime_meta=True)
        reproduced_ok = bool(
            r.get("reproduced")
            and sidecar["adapter_manifest_verified"]
            and sidecar["adapter_digest_exact"]
        )
        strict = bool(
            r.get("strict")
            and r.get("execution_valid") is True
            and r.get("terminal_preserved") is True
            and r.get("official_status") != "record_review"
            and ad_meta.get("deployable_b2_loc", True)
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
    summary["infra_error"] = bool(infra_err is not None or any(r.get("infra_error") for r in rows))
    if infra_err is not None:
        summary["runner_exception"] = infra_err
    (out_dir / "route_a_dojo_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("rows", "adapter_manifest")}, indent=2), flush=True)
    return 1 if summary["infra_error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
