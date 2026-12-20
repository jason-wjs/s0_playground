#!/usr/bin/env python3
"""Evaluate Precision-Mini or compare B0/B2 with the focused M1 attribution suite."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from s0_bridge.sim2sim.control import add_control_args, control_options
from s0_dev.precision_v2 import PRECISION_FAMILIES, run_precision


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_control_args(parser)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--robot", choices=("unitree_g1_plus",), default="unitree_g1_plus")
    parser.add_argument("--split", choices=("dev", "sealed"), default="dev")
    parser.add_argument("--feedback", choices=("b0", "b2"), default="b0")
    parser.add_argument("--reference", choices=("baseline", "flow", "flow_odom", "flow_palm"), default="baseline")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--families", nargs="+", help="Subset of " + ", ".join(PRECISION_FAMILIES))
    parser.add_argument("--diagnose-m1", action="store_true", help="Run both feedback modes")
    parser.add_argument("--c1-residual", action="store_true", help="Enable local arm FK/DLS refinement")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    families = [f.strip() for group in args.families for f in group.split(",")] if args.families else None
    report = run_precision(
        args.policy,
        robot=args.robot,
        split=args.split,
        feedback=args.feedback,
        reference_mode=args.reference,
        workers=args.workers,
        families=families,
        diagnose_m1=args.diagnose_m1,
        c1_residual=args.c1_residual,
        **control_options(args),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{len(report['cases'])} cases in {report['wall_s']:.2f}s  {args.out}")
    print(json.dumps(report["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
