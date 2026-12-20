#!/usr/bin/env python3
"""Fixed transport-delay (e.g. 10 ms = 5x 2 ms physics substeps) evaluation wrapper for s0_dev.stability.

Reuses the exact 500 Hz target-hold transport semantics from delay544/fixed644:
- 50 Hz policy targets (29 body joints) arrive after ``delay_ms`` (must be a multiple of 2 ms).
- Last warmup target is held until the first delayed target arrives.
- Commands, clocks, scoring deadlines, and frozen limits stay unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from s0_dev import stability as st
from s0_dev.stability_cases import SPLITS, build_manifest, digest
from s0_dev.stability_compare import EVALUATOR_FAULTS, OP_REACH_KINDS, op_passed, paired, summarize, summarize_op
from s0_dev.stability_metrics import ACCEPTANCE_SPLITS, check_limits, failures, load_limits

_DELAY_SUBSTEPS = 5


class FixedDelayRecorder(st._Recorder):
    """Hold each 29-DoF target for ``_DELAY_SUBSTEPS`` x 2 ms before applying to 500 Hz PD."""

    def __init__(self, session, replay, replay_shifts=None):
        super().__init__(session, replay, replay_shifts=replay_shifts)
        self._direct = self._control
        self._control = self._deliver
        self._last = None
        self._chosen = -1
        self._transit = []
        self._applied = []
        self._issued_count = 0

    @contextmanager
    def record(self, seed):
        def capture(data, target, grip):
            self._last = target.copy()
            return self._direct(data, target, grip)

        with patch.object(self.s.body, "step", capture):
            with super().record(seed):
                if self._last is None or self._last.shape != (29,) or self.warmup != 25:
                    raise RuntimeError(f"Unexpected warmup state: last={None if self._last is None else self._last.shape}, warmup={self.warmup}")
                yield
        if not (len(self._applied) == 10 * len(self.actions) == len(self.vel)):
            raise RuntimeError(
                f"Substep accounting mismatch: applied={len(self._applied)} actions={len(self.actions)} vel={len(self.vel)}"
            )

    def _deliver(self, data, target, grip, *, on_substep):
        j = self._issued_count
        self._issued_count += 1
        self._transit.append((j, 10 * j + _DELAY_SUBSTEPS, target.copy()))
        buf = target.copy()

        def set_target(k):
            pending = []
            for seq, due, x in self._transit:
                if seq <= self._chosen:
                    continue
                if due <= k:
                    self._chosen = seq
                    self._last = x
                else:
                    pending.append((seq, due, x))
            self._transit = pending
            buf[:] = self._last
            self._applied.append(self._chosen)

        set_target(10 * j)

        def after(d):
            on_substep(d)
            t = len(self._applied)
            if t % 10:
                set_target(t)

        return self._direct(data, buf, grip, on_substep=after)


def _start_delayed(options, delay_substeps):
    global _DELAY_SUBSTEPS
    _DELAY_SUBSTEPS = int(delay_substeps)
    st._Recorder = FixedDelayRecorder
    st._start(options)


def read_delay_run(path: Path):
    """Validate provenance, manifest, stages, identities, and verdicts of a delayed run."""
    header = json.loads((path / "manifest.json").read_text())
    if header.get("schema") != "s0.stability.delay.v1" or header.get("mode") != "end_to_end_delayed":
        raise ValueError(f"Unsupported delayed run schema: {path}")
    cases = header.pop("cases")
    result = json.loads((path / "result.json").read_text())
    if any(result.get(k) != v for k, v in header.items()) or header["manifest_sha256"] != digest(cases):
        raise ValueError(f"Invalid delayed run provenance: {path}")
    if header["split"] in ACCEPTANCE_SPLITS and cases != build_manifest(header["split"]):
        raise ValueError("Changed delayed acceptance cases")
    limits = header["limits"]
    check_limits(limits, header["split"])
    rows = [json.loads(line) for line in (path / "episodes.jsonl").read_text().splitlines()]
    if len(rows) != len(cases) or len(rows) != result["n"]:
        raise ValueError("Incomplete delayed evaluation")
    if result["episodes_sha256"] != digest(rows):
        raise ValueError("Delayed episode log changed after evaluation")
    if len({(r["yaml"], r["onnx"]) for r in rows}) != 1:
        raise ValueError("Mixed policy identities in delayed run")
    for row, case in zip(rows, cases, strict=True):
        if (row["case_sha256"] != digest(case) or any(row[k] != v for k, v in case.items() if k != "stages")
                or any(row[k] != result[k] for k in ("onnx", "yaml"))):
            raise ValueError("Invalid delayed row identity")
        if row["status"] == "completed":
            if not row.get("initial_sha256") or not row.get("reference_sha256"):
                raise ValueError("Missing delayed reset or reference identity")
            if [s["kind"] for s in row["stages"]] != [s["kind"] for s in case["stages"]]:
                raise ValueError("Incomplete delayed stages")
            if any(not np.isfinite(row[k]) for k in limits):
                raise ValueError("Missing delayed dynamics")
        if row["failed"] != failures(row, limits):
            raise ValueError("Inconsistent delayed verdict")
    if (result["passed"] != sum(not r["failed"] for r in rows)
            or result["completed"] != sum(r["status"] == "completed" for r in rows)):
        raise ValueError("Inconsistent delayed pass or completion count")
    return result, rows, cases


def compare_delay_runs(parent: Path, candidate: Path) -> dict:
    left, a, cases = read_delay_run(parent)
    right, b, _ = read_delay_run(candidate)
    for key in ("schema", "delay_ms", "manifest_sha256", "split", "mode", "neck", "feedback", "versions", "limits", "sources"):
        if left[key] != right[key]:
            raise ValueError(f"Different delayed evaluation conditions: {key}")
    valid = not any(r["status"] in EVALUATOR_FAULTS for r in a + b)
    op_a, op_b = summarize_op(a, cases), summarize_op(b, cases)
    return dict(
        delay_ms=left["delay_ms"], split=left["split"], valid=valid,
        references=[left["reference"], right["reference"]],
        policies=[left["onnx"], right["onnx"]],
        parent=summarize(a), candidate=summarize(b),
        parent_op=op_a, candidate_op=op_b,
        smcr_paired=paired(a, b),
        op_smcr15_paired=paired(a, b, predicate=lambda r: op_passed(r, kinds=OP_REACH_KINDS, sustained=True)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--reference", choices=("baseline", "flow", "flow_odom", "flow_palm"), default="flow_palm")
    parser.add_argument("--neck", choices=("neutral_pd", "sweep"), default="neutral_pd")
    parser.add_argument("--delay-ms", type=int, choices=(0, 8, 10), default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    delay_substeps = args.delay_ms // 2
    limits = load_limits(args.limits, split=args.split)
    cases = build_manifest(args.split)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)

    options = dict(
        policy_yaml=args.policy.resolve(strict=True),
        robot="unitree_g1_plus",
        neck_mode=args.neck,
        reference_mode=args.reference,
    )
    sources = st.source_hashes(ROOT, extra_patterns=("scripts/eval_delay10.py",))
    header = dict(
        schema="s0.stability.delay.v1",
        delay_ms=args.delay_ms,
        split=args.split,
        manifest_sha256=digest(cases),
        mode="end_to_end_delayed",
        neck=args.neck,
        feedback="b2",
        reference=args.reference,
        policy=str(args.policy),
        versions=[platform.python_version(), mj.__version__, ort.__version__, np.__version__],
        sources=sources,
        limits=limits,
    )
    (out / "manifest.json").write_text(json.dumps({**header, "cases": cases}, indent=2) + "\n")

    start = time.monotonic()
    evaluate = partial(st._evaluate, traces=None, fixed=None)
    rows = []
    init_fn = partial(_start_delayed, delay_substeps=delay_substeps) if delay_substeps > 0 else st._start
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_fn,
        initargs=(options,),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        with (out / "episodes.jsonl").open("x") as store:
            for row in pool.map(evaluate, cases):
                row["failed"] = failures(row, limits)
                print(json.dumps(row, allow_nan=False), file=store, flush=True)
                rows.append(row)
                if len(rows) % 16 == 0:
                    print(f"{len(rows)}/{len(cases)} in {time.monotonic()-start:.1f}s", flush=True)
    if len({(r["yaml"], r["onnx"]) for r in rows}) != 1:
        raise ValueError("Mixed policy identities")
    s = summarize(rows)
    op = summarize_op(rows, cases)
    summary = dict(
        **header,
        onnx=rows[0]["onnx"],
        yaml=rows[0]["yaml"],
        wall_s=time.monotonic() - start,
        episodes_sha256=digest(rows),
        n=len(rows),
        completed=s["completed"],
        passed=s["passed"],
        smcr=s["smcr"],
        dynamics_passed=s["dynamics_passed"],
        motion_passed=s["motion_passed"],
        failed=dict(s["failed"]),
        op_precision=op,
    )
    (out / "result.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(
        f"delay={args.delay_ms}ms {out}: SMCR={s['passed']}/{s['n']} ({s['smcr']*100:.2f}%) "
        f"dyn={s['dynamics_passed']} Op15_sust={op['op_smcr15_passed']}/{s['n']} ({op['op_smcr15']*100:.2f}%) "
        f"low_fail={op['low_failed']}/{op['low_stages']} wall={summary['wall_s']:.1f}s"
    )


if __name__ == "__main__":
    main()
