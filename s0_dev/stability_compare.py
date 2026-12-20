"""Audit two stability runs, then compare paired successes across independent geometries."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from s0_dev.stability_cases import build_manifest, digest
from s0_dev.stability_metrics import check_limits, failures

EVALUATOR_FAULTS = {"error", "missing_reference"}
TASK_FAILURES = {"base", "reach", "torso", "timeout", "wrist_peak_mm"}


def read_run(path):
    header = json.loads((path / "manifest.json").read_text())
    if header.get("schema") != "s0.stability.v5" or header.get("reference") not in {"baseline", "flow", "flow_odom"}:
        raise ValueError(f"Unsupported run schema or reference mode: {path}")
    cases = header.pop("cases")
    result = json.loads((path / "result.json").read_text())
    if any(result.get(k) != v for k, v in header.items()) or header["manifest_sha256"] != digest(cases):
        raise ValueError(f"Invalid provenance: {path}")
    if header["split"] in {"transfer", "final"}:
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


def paired(rows_a, rows_b, *, seed=71123, draws=10000):
    """Stratify by family; resample each geometry with all four loads kept together."""
    strata = defaultdict(lambda: defaultdict(list))
    for a, b in zip(rows_a, rows_b, strict=True):
        if a["case_id"] != b["case_id"] or a["case_sha256"] != b["case_sha256"]:
            raise ValueError("Unpaired requests")
        if "initial_sha256" in a and "initial_sha256" in b and a["initial_sha256"] != b["initial_sha256"]:
            raise ValueError("Different initial states")
        strata[a["family"]][a["seed"]].append(int(not b["failed"]) - int(not a["failed"]))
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


def compare(parent, candidate):
    left, a = read_run(parent)
    right, b = read_run(candidate)
    for key in ("schema", "manifest_sha256", "split", "mode", "neck", "feedback", "versions", "limits", "sources"):
        if left[key] != right[key]:
            raise ValueError(f"Different evaluation conditions: {key}")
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
    return dict(parent=base, candidate=test, paired=change, valid=valid, split=left["split"], mode=left["mode"],
                gain=gain, references=[left["reference"], right["reference"]],
                manifest_sha256=left["manifest_sha256"], policies=[left["onnx"], right["onnx"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.parent, args.candidate)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["paired"], result["gain"], "valid", result["valid"])
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
