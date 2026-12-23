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
    parser.add_argument(
        "--reference",
        choices=("baseline", "flow", "flow_odom", "flow_palm", "flow_palm_v2", "flow_palm_v3", "flow_palm_v4"),
        default="baseline",
    )
    parser.add_argument("--route-a-arm", default=None, help="Route A preset (A0, A0+, A1, A2, A3, A4, A4_stress, A4_dropout, A4_jump)")
    parser.add_argument("--b2-adapter-json", default=None, help="Explicit B2S0AdapterConfig JSON string or @file")
    parser.add_argument("--strict-b2", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--families", nargs="+", help="Subset of " + ", ".join(PRECISION_FAMILIES))
    parser.add_argument("--diagnose-m1", action="store_true", help="Run both feedback modes")
    parser.add_argument("--c1-residual", action="store_true", help="Enable local arm FK/DLS refinement")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    families = [f.strip() for group in args.families for f in group.split(",")] if args.families else None
    extra: dict = {}
    if args.b2_adapter_json or args.route_a_arm or args.strict_b2:
        from s0_bridge.agent_api.global_feedback import route_a_arm_config
        from s0_bridge.runtime.b2_s0_adapter import B2S0AdapterConfig

        if args.b2_adapter_json:
            adapter = B2S0AdapterConfig.from_json(args.b2_adapter_json)
            if adapter.policy_yaml is None:
                adapter = B2S0AdapterConfig(
                    release_mode_variant=adapter.release_mode_variant,
                    reference_mode=adapter.reference_mode,
                    g1_plus_flow=adapter.g1_plus_flow,
                    policy_yaml=str(args.policy.expanduser().resolve()),
                    global_feedback=adapter.global_feedback,
                )
        else:
            ref_mode = args.reference
            gf = None
            if args.route_a_arm:
                if args.route_a_arm.strip().lower() in ("a0+", "a0_plus"):
                    ref_mode = "flow_palm_v4"
                else:
                    gf_cfg = route_a_arm_config(args.route_a_arm)
                    gf = None if gf_cfg is None else gf_cfg.to_dict()
            adapter = B2S0AdapterConfig(
                release_mode_variant="v6.2",
                reference_mode=ref_mode,
                policy_yaml=str(args.policy.expanduser().resolve()),
                global_feedback=gf,
            )
        extra["b2_s0_adapter"] = adapter
        extra["strict_b2_contract"] = True
        extra["governor_drift_feedback"] = False
        extra["neck_rotation_only"] = True
    else:
        extra["reference_mode"] = args.reference
    report = run_precision(
        args.policy,
        robot=args.robot,
        split=args.split,
        feedback=args.feedback,
        workers=args.workers,
        families=families,
        diagnose_m1=args.diagnose_m1,
        c1_residual=args.c1_residual,
        **extra,
        **control_options(args),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{len(report['cases'])} cases in {report['wall_s']:.2f}s  {args.out}")
    print(json.dumps(report["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
