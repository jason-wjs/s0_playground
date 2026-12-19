"""Launch the web playground or run headless B-Web benchmarks."""

import argparse
import time
from pathlib import Path

from harness.mcp_server import GAZE_CAPABILITIES

from .registry import ROBOTS, available_hands, discover_trackers, get_scenes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--deploy-root", type=Path)
    parser.add_argument("--policy-yaml", type=Path)
    parser.add_argument("--robot", choices=ROBOTS, default=ROBOTS[0])
    parser.add_argument("--hand", default="none", help="Hand ID supported by the selected robot")
    parser.add_argument("--gaze-capability", choices=GAZE_CAPABILITIES, default="full")
    parser.add_argument("--feedback-mode", choices=("b0", "b1", "b2"), default="b0",
                        help="G1+ legacy (b0), public observations (b1), or encoder and IMU control (b2)")
    parser.add_argument("--allow-cross-robot", action="store_true")
    parser.add_argument("--motion-receipt", action="store_true",
                        help="Include B2 sensor estimates in interactive execute replies")
    parser.add_argument("--scene", choices=get_scenes(), default="empty_sandbox")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--headless-parity", action="store_true", help="B-Web-0 tracking parity")
    modes.add_argument("--headless-hands", action="store_true", help="B-Web-1 robot/hand matrix")
    modes.add_argument("--headless-scenes", action="store_true", help="B-Web-2 scene solvability")
    parser.add_argument(
        "--unpaused-idle-ticks", type=int, default=0, help="B-Web-2 idle ticks after each command"
    )
    parser.add_argument(
        "--legacy-dex3", action="store_true",
        help="Reproduce B-Web-2 with the original palm site, contact solver and step grips",
    )
    parser.add_argument("--scenes", help="Comma-separated B-Web-2 scene IDs (default: all)")
    parser.add_argument("--hold-s", type=float, default=5.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.motion_receipt and (args.feedback_mode != "b2" or args.headless_parity):
        parser.error("--motion-receipt requires an interactive B2 session")
    if args.feedback_mode != "b0" and (args.headless_hands or args.headless_scenes):
        parser.error("Historical hands/scene matrices only support b0")
    if args.legacy_dex3 and not args.headless_scenes:
        parser.error("--legacy-dex3 is only for --headless-scenes")
    baselines = Path("runs/web/baselines")
    if args.headless_hands:
        from .session import run_b1_hands_benchmark

        output = args.output or baselines / "b_web1_hands.json"
        report = run_b1_hands_benchmark(args.deploy_root, policy_yaml=args.policy_yaml, output_json=output)
        pairs = report["pairs"]
        for row in pairs:
            print(
                row["robot"],
                row["hand"],
                "PASS" if row["passed"] else "FAIL",
                row.get("mode") or row.get("error", ""),
            )
        print(
            f"B-Web-1 {'PASS' if report['all_passed'] else 'FAIL'}  "
            f"{sum(r['passed'] for r in pairs)}/{len(pairs)} pairs  "
            f"{sum(r.get('fell', False) for r in pairs)} falls  {output}"
        )
        return 0 if report["all_passed"] else 1
    if args.headless_scenes:
        try:
            from .scenes.oracles import (
                DEFAULT_POLICY,
                run_b2_scene_solvability_benchmark,
            )
        except ModuleNotFoundError as exc:
            if exc.name != f"{__package__}.scenes.oracles":
                raise
            parser.error("B-Web-2 requires web/scenes/oracles.py in this checkout.")
        output = args.output or baselines / "b_web2_scenes.json"
        if args.unpaused_idle_ticks < 0:
            parser.error("--unpaused-idle-ticks must be nonnegative")
        selected = None if args.scenes is None else [s.strip() for s in args.scenes.split(",")]
        if selected and (len(set(selected)) != len(selected) or set(selected) - set(get_scenes())):
            parser.error("--scenes must contain unique, valid scene IDs")
        report = run_b2_scene_solvability_benchmark(
            policy_yaml=args.policy_yaml or DEFAULT_POLICY,
            output_json=output,
            unpaused_idle_ticks=args.unpaused_idle_ticks,
            scenes=selected,
            legacy_dex3=args.legacy_dex3,
        )
        print("B-Web-2", "PASS" if report["all_passed"] else "FAIL", output)
        return 0 if report["all_passed"] else 1
    if not available_hands(args.robot).get(args.hand):
        parser.error(f"Hand {args.hand!r} unavailable for {args.robot}.")
    trackers = discover_trackers(args.deploy_root, robot=args.robot)
    policy = args.policy_yaml or (trackers[-1].yaml_path if trackers else None)
    if args.headless_parity:
        from .session import run_b1_parity_benchmark

        if not policy:
            parser.error("Parity requires a tracker. Pass --policy-yaml or --deploy-root.")
        if not 0 < args.hold_s < float("inf"):
            parser.error("--hold-s must be finite and positive")
        output = args.output or baselines / "b_web0_parity.json"
        report = run_b1_parity_benchmark(policy, args.robot, args.hold_s, output, hand_id=args.hand,
                                         feedback_mode=args.feedback_mode)
        rows = report["scenarios"]
        for name, row in rows.items():
            print(name, "PASS" if row["passed"] else "FAIL")
            for key, delta in row.get("delta_from_baseline", {}).items():
                value = row.get(key, row["cmd_vs_measured"].get(key))
                print(f"  {key} {value:.9f}  baseline {value - delta:.9f}  delta {delta:+.9f}")
        print(
            f"B-Web-0 {'PASS' if report['all_passed'] else 'FAIL'}  "
            f"{sum(r['passed'] for r in rows.values())}/{len(rows)} scenarios  "
            f"{sum(r['fell'] for r in rows.values())} falls  {output}"
        )
        return 0 if report["all_passed"] else 1
    from .viser_app import ViserWebApp

    app = ViserWebApp(
        host=args.host,
        port=args.port,
        robot=args.robot,
        scene=args.scene,
        hand_id=args.hand,
        deploy_root=args.deploy_root,
        policy_yaml=policy,
        gaze_capability=args.gaze_capability,
        feedback_mode=args.feedback_mode,
        motion_receipt=args.motion_receipt,
        allow_cross_robot=args.allow_cross_robot,
    )
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        return 0
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
