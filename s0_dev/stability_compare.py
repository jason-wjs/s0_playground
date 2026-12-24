"""Audit two stability runs, then compare paired successes across independent geometries."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from s0_dev.stability_cases import build_manifest, digest
from s0_dev.stability_metrics import ACCEPTANCE_SPLITS, check_limits, failures

EVALUATOR_FAULTS = {"error", "missing_reference"}
TASK_FAILURES = {"base", "reach", "torso", "timeout", "wrist_peak_mm"}
OP_REACH_KINDS = frozenset({"desk", "high", "low"})


def _finite_num(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and bool(np.isfinite(val))


def _op_stage_ok(stage, *, mm=15.0, deg=8.0, sustained=False):
    if not stage.get("has_palm_target"):
        return True
    if not (_finite_num(stage.get("palm_mm")) and _finite_num(stage.get("palm_deg"))):
        return False
    if stage["palm_mm"] > mm or stage["palm_deg"] > deg:
        return False
    if sustained:
        wmm, wdeg = stage.get("palm_wait_max_mm"), stage.get("palm_wait_max_deg")
        if not (_finite_num(wmm) and _finite_num(wdeg)):
            return False
        if wmm > mm or wdeg > deg:
            return False
    return True


def op_passed(row, *, kinds=OP_REACH_KINDS, mm=15.0, deg=8.0, sustained=True):
    if row["status"] != "completed" or row["failed"]:
        return False
    return all(
        _op_stage_ok(s, mm=mm, deg=deg, sustained=sustained)
        for s in row.get("stages", ())
        if kinds is None or s["kind"] in kinds
    )


def low_stage_failed(stage):
    return (
        stage["progress"] < .90
        or stage["base_mm"] > 50
        or stage["yaw_deg"] > 15
        or stage["torso_deg"] > 15
        or stage.get("duration_ratio", 0.0) > 1.10
        or not _op_stage_ok(stage, mm=15.0, deg=8.0, sustained=True)
    )


def _check_localization(result, rows):
    manifest = result.get("adapter_manifest") or {}
    if manifest and any(manifest.get(f"policy_{key}_sha256") != result[key] for key in ("onnx", "yaml")):
        raise ValueError("Adapter and runtime policy hashes differ")
    mode = manifest.get("policy_loc_mode")
    if mode:
        from s0_bridge.runtime.route_b_adapter import verify_route_b_manifest

        verify_route_b_manifest(manifest, manifest)
        if mode == "oracle_sim" or manifest.get("deployable_b2_loc") is not True:
            raise ValueError("Non-deployable policy localization")
    for row in rows:
        if row.get("policy_loc_mode") != mode:
            raise ValueError("Localization evidence disagrees with manifest")
        if not mode or row["status"] != "completed":
            continue
        stats = row.get("loc_stats") or {}
        n, fresh = stats.get("ticks", 0), stats.get("loc_fresh_ticks", -1)
        if (not 0 <= fresh <= n or n <= 0 or fresh + stats.get("loc_dropout_ticks", -1) != n
                or (fresh == 0) != (mode in ("none", "relocate"))):
            raise ValueError("Invalid localization tick coverage")


def _check_release(header):
    if header.get("strict_b2_contract"):
        from s0_bridge.runtime.b2_s0_adapter import resolve_release_variant

        adapter = header.get("adapter_manifest") or {}
        release, variant = resolve_release_variant(
            header.get("release_mode"), header.get("release_mode_variant"), strict_b2_contract=True
        )
        if (header.get("release_mode") != release or adapter.get("release_mode_variant") != variant
                or header["reference"] != adapter.get("reference_mode")):
            raise ValueError("Inconsistent strict adapter metadata")


def read_run(path):
    header = json.loads((path / "manifest.json").read_text())
    if header.get("schema") != "s0.stability.v5" or header.get("reference") not in {"baseline", "flow", "flow_odom", "flow_palm", "flow_palm_v4"}:
        raise ValueError(f"Unsupported run schema or reference mode: {path}")
    _check_release(header)
    cases = header.pop("cases")
    result = json.loads((path / "result.json").read_text())
    if any(result.get(k) != v for k, v in header.items()) or header["manifest_sha256"] != digest(cases):
        raise ValueError(f"Invalid provenance: {path}")
    if header["split"] in ACCEPTANCE_SPLITS:
        if header.get("mode") != "end_to_end":
            raise ValueError("Acceptance requires end-to-end runs")
        if cases != build_manifest(header["split"]):
            raise ValueError("Changed acceptance cases")
    limits = header["limits"]
    check_limits(limits, header["split"])
    rows = [json.loads(line) for line in (path / "episodes.jsonl").read_text().splitlines()]
    if len(rows) != len(cases) or len(rows) != result["n"]:
        raise ValueError("Incomplete evaluation")
    if result["episodes_sha256"] != digest(rows):
        raise ValueError("Episode log changed after evaluation")
    for row, case in zip(rows, cases, strict=True):
        if (row["case_sha256"] != digest(case) or any(row[k] != v for k, v in case.items() if k != "stages")
                or any(row[k] != result[k] for k in ("onnx", "yaml"))):
            raise ValueError("Invalid row identity")
        if row["status"] == "completed":
            if not row.get("initial_sha256") or not row.get("reference_sha256"):
                raise ValueError("Missing reset or reference identity")
            if [s["kind"] for s in row["stages"]] != [s["kind"] for s in case["stages"]]:
                raise ValueError("Incomplete stages")
            if any(not np.isfinite(row[k]) for k in limits):
                raise ValueError("Missing dynamics")
        if row["failed"] != failures(row, limits):
            raise ValueError("Inconsistent verdict")
    if (result["passed"] != sum(not r["failed"] for r in rows)
            or result["completed"] != sum(r["status"] == "completed" for r in rows)):
        raise ValueError("Inconsistent pass or completion count")
    if header["split"] in ACCEPTANCE_SPLITS:
        _check_localization(result, rows)
    return result, rows


def summarize(rows):
    def counts(part):
        passed = sum(not r["failed"] for r in part)
        # Only full rollouts can demonstrate either property. Keep the same denominator
        # so a rejection, fall or early stop cannot count as a well-behaved motion.
        done = [set(r["failed"]) for r in part if r["status"] == "completed"]
        return dict(n=len(part), passed=passed, rate=passed / len(part), completed=len(done),
                    dynamics_passed=sum(not (f - TASK_FAILURES) for f in done),
                    motion_passed=sum(not (f & TASK_FAILURES) for f in done))

    parts = {}
    for field in ("family", "load"):
        parts[field] = {str(k): counts([r for r in rows if r[field] == k]) for k in sorted({r[field] for r in rows})}
    # Round once so exact 70% and 90% family means use the intended gain tier.
    families = parts["family"].values()
    smcr = sum(Fraction(x["passed"], x["n"]) for x in families) / len(families)
    return dict(**counts(rows), **parts, smcr=float(smcr),
                status=Counter(r["status"] for r in rows), failed=Counter(k for r in rows for k in r["failed"]))


def paired(rows_a, rows_b, *, seed=71123, draws=10000, predicate=None):
    """Stratify by family; resample each geometry with all four loads kept together."""
    ok = (lambda r: not r["failed"]) if predicate is None else predicate
    strata = defaultdict(lambda: defaultdict(list))
    for a, b in zip(rows_a, rows_b, strict=True):
        if a["case_id"] != b["case_id"] or a["case_sha256"] != b["case_sha256"]:
            raise ValueError("Unpaired requests")
        if "initial_sha256" in a and "initial_sha256" in b and a["initial_sha256"] != b["initial_sha256"]:
            raise ValueError("Different initial states")
        strata[a["family"]][a["seed"]].append(int(bool(ok(b))) - int(bool(ok(a))))
    rng = np.random.default_rng(seed)
    bootstrap = np.zeros(draws)
    deltas = []
    n = 0
    for starts in strata.values():
        values = np.array([np.mean(v) for v in starts.values()])
        n += len(values)
        bootstrap += rng.choice(values, size=(draws, len(values))).mean(axis=1)
        deltas.append(float(values.mean()))
    low, high = np.quantile(bootstrap / len(strata), [.025, .975])
    return dict(delta=float(np.mean(deltas)), ci95=[float(low), float(high)], geometries=n, seed=seed, draws=draws)


def meaningful(rate, delta, lower):
    if rate < .70:
        target = .15
    elif rate < .90:
        target = min(.10, .40*(1-rate))
    else:
        target = .30*(1-rate)
    return dict(required_gain=target, supported=bool(delta + 1e-12 >= target and lower > 0))


def summarize_op(rows, cases=None):
    def family_rate(pred):
        by_fam = defaultdict(list)
        for r in rows:
            by_fam[r["family"]].append(int(bool(pred(r))))
        frac = sum(Fraction(sum(v), len(v)) for v in by_fam.values()) / len(by_fam)
        return float(frac), sum(sum(v) for v in by_fam.values())

    sustained_stages = [
        s for r in rows if r["status"] == "completed"
        for s in r.get("stages", ())
        if s["kind"] in OP_REACH_KINDS and s.get("has_palm_target")
    ]
    sustained_available = bool(sustained_stages) and all(
        _finite_num(s.get("palm_wait_max_mm")) and _finite_num(s.get("palm_wait_max_deg"))
        for s in sustained_stages
    )
    op15_rate, op15_n = family_rate(lambda r: op_passed(r, kinds=OP_REACH_KINDS, sustained=True))
    op15_dl_rate, op15_dl_n = family_rate(lambda r: op_passed(r, kinds=OP_REACH_KINDS, sustained=False))
    all15_rate, all15_n = family_rate(lambda r: op_passed(r, kinds=None, sustained=False))
    def _row_matches_case(r, c):
        has_id = "case_id" in r and "case_id" in c
        has_sha = "case_sha256" in r
        if not (has_id or has_sha):
            return False
        if has_id and r["case_id"] != c["case_id"]:
            return False
        if has_sha and r["case_sha256"] != digest(c):
            return False
        return True

    low_total, low_fails = 0, 0
    has_incomplete = any(r["status"] != "completed" for r in rows)
    cases_match = (
        cases is not None and len(cases) == len(rows)
        and all(_row_matches_case(r, c) for r, c in zip(rows, cases))
    )
    low_complete = not has_incomplete or cases_match
    if low_complete:
        for idx, r in enumerate(rows):
            if r["status"] == "completed":
                lows = [s for s in r.get("stages", ()) if s["kind"] == "low"]
                low_total += len(lows)
                low_fails += sum(low_stage_failed(s) for s in lows)
            else:
                n_low = sum(1 for s in cases[idx]["stages"] if s["kind"] == "low")
                low_total += n_low
                low_fails += n_low
    else:
        low_total, low_fails = None, None
    peaks = [p for r in rows for p in r.get("boundary_peaks", ())]
    if not peaks:
        arm_jump_max = 0.0
    elif all("arm_jump_rad" in p for p in peaks):
        arm_jump_max = max(p["arm_jump_rad"] for p in peaks)
    else:
        arm_jump_max = None
    return dict(
        sustained_available=sustained_available,
        op_smcr15=op15_rate, op_smcr15_passed=op15_n,
        op_smcr15_deadline=op15_dl_rate, op_smcr15_deadline_passed=op15_dl_n,
        all_strict15=all15_rate, all_strict15_passed=all15_n,
        low_stages=low_total, low_failed=low_fails,
        low_fail_rate=(low_fails / low_total) if (low_total is not None and low_total > 0) else None,
        boundary_arm_jump_max=arm_jump_max,
    )


def _contract(run):
    adapter = run.get("adapter_manifest") or {}
    info = {k: adapter.get(k) for k in ("policy_loc_mode", "policy_loc_sensor", "global_feedback",
                                       "g1_plus_flow", "reference_mode", "release_mode_variant")}
    return dict(reference=run["reference"], route_a_arm=run.get("route_a_arm"),
                strict_b2_contract=run.get("strict_b2_contract", False),
                release_mode=run.get("release_mode", "legacy"),
                release_mode_variant=run.get("release_mode_variant"),
                adapter=info)


def compare(parent, candidate, *, policy_only=False):
    left, a = read_run(parent)
    right, b = read_run(candidate)
    for key in ("schema", "manifest_sha256", "split", "mode", "neck", "feedback", "versions", "limits", "sources"):
        if left[key] != right[key]:
            raise ValueError(f"Different evaluation conditions: {key}")
    for key, default in (("strict_b2_contract", False), ("release_mode", "legacy")):
        if left.get(key, default) != right.get(key, default):
            raise ValueError(f"Different evaluation conditions: {key}")
    contracts = [_contract(left), _contract(right)]
    if (left.get("strict_b2_contract")
            and contracts[0]["adapter"]["release_mode_variant"] != contracts[1]["adapter"]["release_mode_variant"]):
        raise ValueError("Different evaluation conditions: release_mode_variant")
    if policy_only and contracts[0] != contracts[1]:
        raise ValueError("Different reference or adapter settings in policy-only comparison")
    if left["mode"] == "fixed":
        for x, y in zip(a, b, strict=True):
            if {x["status"], y["status"]} & EVALUATOR_FAULTS:
                continue
            if not x.get("reference_sha256") or x["reference_sha256"] != y.get("reference_sha256"):
                raise ValueError("Different fixed inputs")
    base, test = summarize(a), summarize(b)
    change = paired(a, b)
    # A controller rejection or fall counts against the score. An evaluator fault also blocks a claim.
    valid = not any(r["status"] in EVALUATOR_FAULTS for r in a + b)
    gain = meaningful(base["smcr"], change["delta"], change["ci95"][0])
    gain["supported"] &= valid
    cases = build_manifest(left["split"]) if left["split"] in {"smoke", "dev", "final", "transfer", "onset", "handoff", "return", "final_v2", "transfer_v2"} else None
    op_a, op_b = summarize_op(a, cases), summarize_op(b, cases)
    op_paired = paired(a, b, predicate=lambda r: op_passed(r, kinds=OP_REACH_KINDS, sustained=True))
    all15_paired = paired(a, b, predicate=lambda r: op_passed(r, kinds=None, sustained=False))
    op_precision = dict(
        parent=op_a, candidate=op_b,
        op_smcr15_paired=op_paired,
        all_strict15_paired=all15_paired,
        op_smcr15_gain=dict(
            required_gain=0.30 * (1.0 - op_a["op_smcr15"]),
            supported=bool(
                valid and op_a["sustained_available"] and op_b["sustained_available"]
                and op_paired["ci95"][0] > 0
                and op_paired["delta"] + 1e-12 >= 0.30 * (1.0 - op_a["op_smcr15"])
            ),
        ),
    )
    return dict(parent=base, candidate=test, paired=change, valid=valid, split=left["split"], mode=left["mode"],
                scope="policy_only" if policy_only else "system", contracts=contracts,
                gain=gain, op_precision=op_precision, references=[left["reference"], right["reference"]],
                manifest_sha256=left["manifest_sha256"], policies=[left["onnx"], right["onnx"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy-only", action="store_true", help="Require identical reference and adapter settings")
    args = parser.parse_args()
    result = compare(args.parent, args.candidate, policy_only=args.policy_only)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["paired"], result["gain"], "valid", result["valid"])
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
