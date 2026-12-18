"""Command line for a local development run."""

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import yaml

from .compare import _b_hold, compare, write_report
from .job import frozen_job, preflight, safe_id, sha256
from .ledger import append_event, handoff, locked
from .runner import COMMANDS, run_trial


def _evidence(job, directory, mode, role):
    trial = json.loads((directory / "trial.json").read_text())
    is_hold = trial["command"] == "eval_b_hold"
    allowed_codes = (0, 1) if is_hold else (0,)
    if type(trial.get("exit_code")) is not int or trial["exit_code"] not in allowed_codes or trial["mode"] != mode:
        raise ValueError(f"Unsuccessful trial or wrong mode: {directory.name}")
    if not trial["command"].startswith("eval_"):
        raise ValueError("Expected an evaluation trial")
    if mode == "dev" and role == "parent" and job.parent_policy["yaml_path"] not in trial["input_hashes"]:
        raise ValueError("Wrong parent bundle")
    for path, digest in trial["input_hashes"].items():
        if sha256(Path(path)) != digest:
            raise ValueError(f"Changed deployment input: {path}")
    prefix = role + "/" if mode == "final" else ""
    evidence = {"candidate_bundle": set(trial["input_hashes"])} if role == "candidate" else {}
    if is_hold:
        name = prefix + "b_hold.json"
        path = directory / name
        if not path.is_file() or sha256(path) != trial.get("artifact_hashes", {}).get(name):
            raise ValueError(f"Missing or changed report: {path}")
        inputs = None if mode == "final" and role == "parent" else trial["input_hashes"]
        exit_codes = trial.get("exit_codes")
        if mode == "final":
            if not isinstance(exit_codes, list) or len(exit_codes) != 2:
                raise ValueError("Missing per-subprocess B-Hold exit codes")
            sub_code = exit_codes[0 if role == "parent" else 1]
        else:
            sub_code = exit_codes[0] if isinstance(exit_codes, list) and exit_codes else trial.get("exit_code")
        try:
            _, _, all_passed = _b_hold(job, json.loads(path.read_text()), mode, role == "parent", inputs)
        except (KeyError, TypeError, OSError, yaml.YAMLError) as exc:
            raise ValueError(f"Invalid B-Hold report: {exc}") from exc
        expected_code = 0 if all_passed else 1
        if type(sub_code) is not int or sub_code != expected_code:
            raise ValueError(f"B-Hold exit code {sub_code!r} disagrees with all_passed={all_passed}")
        return {**evidence, f"{role}_b_hold": path}
    for kind, name in (("5d", "benchmark.json"), ("dex", "dex.json")):
        path = directory / (prefix + name)
        digest = trial["artifact_hashes"].get(prefix + name)
        flag = "--eval-5d" if kind == "5d" else "--clips-dir"
        if any(flag in argv for argv in trial["argv"]) or digest or path.exists():
            if sha256(path) != digest:
                raise ValueError(f"Changed report: {path}")
            evidence[f"{role}_{kind}"] = path
    return evidence


def compare_trials(run_dir, trial_id, parent_trial, final):
    job = frozen_job(run_dir)
    mode = "final" if final else "dev"
    directory = run_dir / "trials" / safe_id(trial_id)
    if final == bool(parent_trial):
        raise ValueError("Use --parent-trial for development or --final for a paired final trial")
    parent = directory if final else run_dir / "trials" / safe_id(parent_trial)
    try:
        evidence = _evidence(job, parent, mode, "parent") | _evidence(job, directory, mode, "candidate")
        report = compare(job, **evidence, final=final)
    except (ValueError, KeyError, OSError) as exc:
        report = {
            "mode": mode,
            "verdict": "INSUFFICIENT_EVIDENCE",
            "reasons": [str(exc)],
            "baseline": {},
            "candidate": {},
        }
    if final:
        action = "Archive the paired results and stop. No tuning on held-out failures."
    elif report["verdict"] == "PASS":
        action = "Lock the candidate bundle for independent final evaluation."
    else:
        action = "Keep the parent. Review evidence and budget before the next hypothesis."
    report.update(trial_id=trial_id, parent_trial=parent_trial, next_action=action)
    with locked(run_dir):
        write_report(run_dir, report)
        append_event(run_dir, "decision", **report)
    handoff(run_dir, job)
    return report


def main():
    parser = argparse.ArgumentParser(prog="s0-dev", description="Freeze, run and compare local development trials.")
    sub = parser.add_subparsers(dest="action", required=True)
    probe = sub.add_parser("probe", help="diagnose a G1 dev motion in the empty sandbox")
    probe.add_argument("case_path", type=Path)
    probe.add_argument("--policy", type=Path, required=True)
    probe.add_argument("--legacy-dex3", action="store_true", help="use the original Web hand profile")
    probe.add_argument("--candidate", action="store_true", help="allow a different policy than the source")
    probe.add_argument("--condition", choices=("dex3_1", "none", "dex3_1_load05kg"), default="dex3_1")
    probe.add_argument("--no-drift-feedback", action="store_true")
    probe.add_argument("--fixed-ref-npz", type=Path, help="replay recorded sparse5 references instead of DSL")
    probe.add_argument("--out", type=Path, help="also save the JSON report")
    exp = sub.add_parser("explore", help="run local capability neighborhood scan (dev or heldout)")
    exp.add_argument("--policy", type=Path, required=True)
    exp.add_argument("--split", choices=("dev", "heldout"), required=True)
    exp.add_argument("--out", type=Path, required=True)
    exp.add_argument("--workers", type=int, default=8)
    exp.add_argument("--slices", help="comma-separated subset of capability slices")
    exp.add_argument("--legacy-dex3", action="store_true")
    from s0_bridge.sim2sim.control import add_control_args

    for command in (probe, exp):
        add_control_args(command)
        command.add_argument("--feedback-mode", choices=("b0", "b1", "b2"), default="b0")
        command.add_argument("--robot", choices=("unitree_g1", "unitree_g1_plus"),
                             default=None if command is probe else "unitree_g1")
    check = sub.add_parser("preflight", help="validate inputs and freeze job.yaml")
    check.add_argument("job", type=Path)
    check.add_argument("--run-dir", type=Path)
    status = sub.add_parser("status", help="recover interruptions and regenerate decision.md")
    run = sub.add_parser("run", help="execute one registered trial")
    comp = sub.add_parser("compare", help="compare two development trials or one paired final trial")
    for cmd in (status, run, comp):
        cmd.add_argument("run_dir", type=Path)
    for cmd in (run, comp):
        cmd.add_argument("trial_id")
        cmd.add_argument("--parent-trial")
    run.add_argument("command", choices=COMMANDS)
    add_control_args(run)
    run.add_argument("--mode", choices=("dev", "final"), default="dev")
    run.add_argument("--hypothesis", required=True)
    run.add_argument("--primary-change", required=True)
    run.add_argument("--policy", type=Path, help="candidate YAML, defaults to frozen parent in dev")
    run.add_argument("--checkpoint", type=Path, help="training init or export input")
    run.add_argument("--motion-cache", type=Path, help="optional binary MotionLib cache dir for training")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--set", dest="settings", action="append", default=[], metavar="NAME=VALUE")
    run.add_argument("--gpus", type=int, default=1)
    run.add_argument("--fast-proxy", action="store_true")
    run.add_argument("--with-dex", action="store_true", help="also run Dex in this eval_5d trial")
    run.add_argument("--b-hold-mode", choices=("fast", "full"), help="default fast in dev, full in final")
    run.add_argument("--online-com-guard", action="store_true")
    comp.add_argument("--final", action="store_true")
    args = vars(parser.parse_args())
    action = args.pop("action")
    try:
        if action == "probe":
            from .probe import probe as run_probe

            out = args.pop("out")
            report = run_probe(**args)
            data = json.dumps(report, indent=2, allow_nan=False)
            if out:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(data + "\n")
            print(data)
            return 0 if report["status"] == "completed" else 1
        if action == "explore":
            from .explore import run_explore

            slices = None if args["slices"] is None else [s.strip() for s in args["slices"].split(",")]
            report = run_explore(
                args["policy"],
                split=args["split"],
                workers=args["workers"],
                slices=slices,
                legacy_dex3=args["legacy_dex3"],
                feedback_mode=args["feedback_mode"],
                robot=args["robot"], pd_source=args["pd_source"], effort_source=args["effort_source"],
                neck_mode=args["neck_mode"], allow_cross_robot=args["allow_cross_robot"],
            )
            args["out"].parent.mkdir(parents=True, exist_ok=True)
            args["out"].write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(f"{args['split']} {len(report['cases'])} cases in {report['wall_s']:.2f}s  {args['out']}")
            return 0
        if action == "preflight":
            directory = preflight(args["job"], args["run_dir"])
            handoff(directory, frozen_job(directory, verify_inputs=False))
            print(directory)
        elif action == "status":
            directory = args["run_dir"]
            print(json.dumps(asdict(handoff(directory, frozen_job(directory, verify_inputs=False))), indent=2))
        elif action == "run":
            settings = dict(item.split("=", 1) for item in args.pop("settings"))
            parsed = {}
            for k, v in settings.items():
                try:
                    parsed[k] = json.loads(v)
                except json.JSONDecodeError:
                    parsed[k] = v
            return run_trial(**args, changes=parsed)
        else:
            report = compare_trials(**args)
            print(report["verdict"])
            return 0 if report["verdict"] == "PASS" else 1
    except (ValueError, OSError, subprocess.SubprocessError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
