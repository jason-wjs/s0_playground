"""Build registered commands only, reserve a trial, then run it serially."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from .compare import baseline_metrics
from .job import (
    BOOL_TRAIN_OPTIONS,
    ENUM_TRAIN_OPTIONS,
    INT_TRAIN_OPTIONS,
    DevJob,
    frozen_job,
    manifest_records,
    number,
    policy_model,
    safe_id,
    sha256,
)
from .ledger import State, append_event, handoff, locked, reconstruct

COMMANDS = ("train", "export_onnx", "eval_5d", "eval_dex", "eval_b_hold")
HANDS = {"agibot_a3": "omnihand_std", "unitree_h2": "inspire_rh56", "unitree_g1": "dex3_1", "unitree_g1_plus": "dex3_1"}


def guard(job: DevJob, state: State, command: str, mode: str, argv: list[str]) -> None:
    if command not in COMMANDS or mode not in ("dev", "final"):
        raise ValueError("Unknown command or mode")
    if state.running_or_orphaned_trials:
        raise ValueError("Another trial is running or unresolved")
    if command == "train":
        if job.task_type != "optimize":
            raise ValueError("Training requires an optimization job")
        if (
            state.spent_gpu_hours >= job.budget.gpu_hours
            or state.training_trials_used >= job.budget.max_training_trials
        ):
            raise ValueError("Training budget exhausted")
    if mode == "final":
        if not command.startswith("eval_") or "--fast-proxy" in argv:
            raise ValueError("Final requires full evaluation without --fast-proxy")
        if state.final_evals_used >= job.budget.max_final_evaluations:
            raise ValueError("Final evaluation budget exhausted")
    if command == "eval_b_hold":
        if job.robot not in ("unitree_g1", "unitree_g1_plus") or job.closed_chain:
            raise ValueError("B-Hold requires open-chain G1 or G1+")
        if mode == "final" and "full" not in argv:
            raise ValueError("Final B-Hold requires full mode")
    if command in ("eval_5d", "eval_dex"):
        if ("--closed-chain" in argv) != job.closed_chain or (
            job.robot == "agibot_a3" and "--closed-chain" not in argv
        ):
            raise ValueError("Wrong --closed-chain setting")
        if command == "eval_5d":
            manifests = [argv[i + 1] for i, arg in enumerate(argv[:-1]) if arg == "--manifest"]
            if (
                manifests != [str(job.manifest(mode))]
                or "--split" not in argv
                or argv[argv.index("--split") + 1] != "eval"
            ):
                raise ValueError(f"Wrong manifest or split for {mode}")
        if command == "eval_dex" and ("--clips-dir" not in argv or not job.manifest(mode, synth=True)):
            raise ValueError("Dex requires a split-specific synthetic manifest")
        forbidden = "dev" if mode == "final" else "heldout"
        if any(path in argv for name, path in job.splits.items() if name.startswith((forbidden, "train"))):
            raise ValueError(f"Forbidden manifest for {mode}")


def _train(job, directory, checkpoint, resume, changes, *, gpus=1, motion_cache=None):
    manifest = Path(job.splits["train_manifest"])
    root, _ = manifest_records(manifest, train=True)
    argv = [
        sys.executable,
        "-m",
        "s0_train.cli",
        "--robot",
        job.robot,
        "--motion-dir",
        str(root),
        "--motion-manifest",
        str(manifest),
        "--log-dir",
        str(directory),
    ]
    if motion_cache:
        argv += ["--motion-cache", str(Path(motion_cache).expanduser().resolve())]
    if gpus >= 2:
        argv += ["--pipeline"]
    if "iterations" in job.allowed_changes and "iterations" not in changes:
        raise ValueError("Declare --set iterations explicitly within the approved range")
    if resume and not checkpoint:
        raise ValueError("Resume requires a checkpoint")
    if checkpoint:
        argv += ["--stage", "2", "--resume" if resume else "--init", str(checkpoint)]
    else:
        argv += ["--stage", "1"]
    for name, value in changes.items():
        if name not in job.allowed_changes:
            raise ValueError(f"Unapproved change: {name}")
        bounds = job.allowed_changes[name]
        if name in BOOL_TRAIN_OPTIONS:
            if type(value) is not bool or value not in bounds:
                raise ValueError(f"{name} requires an approved boolean")
            if value:
                argv.append(f"--{name}")
            elif name == "v_clip_raw":
                argv.append("--no-v_clip_raw")
            continue
        if name in ENUM_TRAIN_OPTIONS:
            if not isinstance(value, str) or value not in bounds:
                raise ValueError(f"{name} {value!r} not in approved choices {bounds}")
            argv += [f"--{name}", value]
            continue
        low, high = bounds
        if name == "act_lag":
            if not isinstance(value, str) or "," not in value:
                raise ValueError("act_lag must be 'lo,hi'")
            parts = value.split(",")
            if len(parts) != 2:
                raise ValueError("act_lag must be 'lo,hi'")
            a, b = int(parts[0]), int(parts[1])
            if not (low <= a <= b <= high):
                raise ValueError(f"act_lag {value!r} outside [{low}, {high}]")
            argv += ["--act_lag", f"{a},{b}"]
            continue
        number(value, name)
        if not low <= value <= high or (name in INT_TRAIN_OPTIONS and type(value) is not int):
            raise ValueError(f"Invalid or out-of-range {name}")
        argv += [f"--{name}", str(value)]
    return argv


def build_commands(
    job: DevJob,
    directory: Path,
    command: str,
    *,
    mode="dev",
    policy=None,
    checkpoint=None,
    resume=False,
    changes=None,
    fast_proxy=False,
    with_dex=False,
    b_hold_mode=None,
    online_com_guard=False,
    gpus=1,
    motion_cache=None,
    pd_source="policy",
    effort_source="policy",
    neck_mode="neutral_pd",
    allow_cross_robot=False,
):
    if not command.startswith("eval_") and (
        pd_source != "policy" or effort_source != "policy" or neck_mode != "neutral_pd" or allow_cross_robot
    ):
        raise ValueError("Controller options require an evaluation command")
    if command not in COMMANDS or ((fast_proxy or with_dex) and command != "eval_5d"):
        raise ValueError("Invalid command or evaluation flags")
    if command != "eval_b_hold" and (b_hold_mode is not None or online_com_guard):
        raise ValueError("--b-hold-mode and --online-com-guard require eval_b_hold")
    if (changes or resume or motion_cache) and command != "train":
        raise ValueError("--set, --resume and --motion-cache are training options")
    if (policy and command in ("train", "export_onnx")) or (checkpoint and command.startswith("eval_")):
        raise ValueError("Use --policy for evaluation and --checkpoint for training or export")
    if checkpoint:
        checkpoint = Path(checkpoint).resolve(strict=True)
        if not checkpoint.is_file() or checkpoint.suffix != ".pt":
            raise ValueError("Expected a .pt checkpoint")
    if command == "train":
        return [_train(job, directory, checkpoint, resume, changes or {}, gpus=gpus, motion_cache=motion_cache)]
    if command == "export_onnx":
        if not checkpoint:
            raise ValueError("Export requires --checkpoint")
        return [
            [
                sys.executable,
                "-m",
                "s0_bridge.export_onnx",
                "--robot",
                job.robot,
                "--ckpt",
                str(checkpoint),
                "--out",
                str(directory / "policy.onnx"),
            ]
        ]

    parent = Path(job.parent_policy["yaml_path"])
    if mode == "final" and not policy:
        raise ValueError("Final requires a candidate --policy")
    candidate = Path(policy).resolve() if policy else parent
    synth = job.manifest(mode, synth=True)
    if (command == "eval_dex" or with_dex) and not synth:
        raise ValueError(f"Missing {mode} synthetic manifest")
    common = ["--robot", job.robot] + (["--closed-chain"] if job.closed_chain else [])
    common += ["--pd-source", pd_source, "--effort-source", effort_source, "--neck-mode", neck_mode]
    if allow_cross_robot or job.allow_cross_robot:
        common.append("--allow-cross-robot")
    bundles = [(candidate, directory)]
    if mode == "final":
        bundles = [(parent, directory / "parent"), (candidate, directory / "candidate")]
    commands = []
    for bundle, output in bundles:
        if command == "eval_b_hold":
            suite_mode = b_hold_mode or ("full" if mode == "final" else "fast")
            if job.robot not in ("unitree_g1", "unitree_g1_plus") or job.closed_chain or suite_mode not in ("fast", "full"):
                raise ValueError("B-Hold requires open-chain G1 or G1+ and fast or full mode")
            if mode == "final" and suite_mode != "full":
                raise ValueError("Final B-Hold requires full mode")
            args = [
                sys.executable,
                "scripts/eval_b_hold.py",
                *common,
                "--policy-yaml",
                str(bundle),
                "--mode",
                suite_mode,
                "--output",
                str(output / "b_hold.json"),
            ]
            if online_com_guard:
                args.append("--online-com-guard")
            commands.append(args)
        if command == "eval_5d":
            args = [
                sys.executable,
                "scripts/eval_benchmark.py",
                *common,
                "--eval-5d",
                "--checkpoints",
                str(bundle),
                "--manifest",
                str(job.manifest(mode)),
                "--split",
                "eval",
                "--out-dir",
                str(output),
            ]
            if fast_proxy:
                args += ["--fast-proxy"]
            if synth:
                args += ["--synth-dir", str(directory / "synth")]
            commands.append(args)
        if command == "eval_dex" or with_dex:
            commands.append(
                [
                    sys.executable,
                    "s0_bridge/sim2sim/suite_dex_baseline.py",
                    *common,
                    "--policy",
                    str(bundle),
                    "--hand",
                    HANDS[job.robot],
                    "--clips-dir",
                    str(directory / "synth"),
                    "--out-json",
                    str(output / "dex.json"),
                ]
            )
    return commands


def _execute(argv, log, timeout, *, on_spawn=None):
    if timeout <= 0:
        raise TimeoutError("Wall clock budget exhausted")
    env = os.environ.copy()
    if "MUJOCO_GL" not in env and not env.get("DISPLAY"):
        env["MUJOCO_GL"] = "disabled"
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PM_COMPACT_MOTION", "1")
    env.setdefault("PM_LAZY_FK", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if any(Path(a).name in ("eval_benchmark.py", "suite_dex_baseline.py", "eval_b_hold.py") for a in argv):
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
    with subprocess.Popen(
        argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env
    ) as process:
        if on_spawn is not None:
            on_spawn(process.pid)
        try:
            return process.wait(timeout=timeout)
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            raise


def _git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def run_trial(
    run_dir: Path,
    trial_id: str,
    command: str,
    *,
    hypothesis: str,
    primary_change: str,
    parent_trial=None,
    mode="dev",
    gpus=1,
    **options,
) -> int:
    job = frozen_job(run_dir)
    directory = run_dir.resolve() / "trials" / safe_id(trial_id)
    if type(gpus) is not int or gpus < 1 or not hypothesis.strip() or not primary_change.strip():
        raise ValueError("Require positive GPU count, hypothesis and primary change")
    if command != "train":
        gpus = 0
    if command == "train":
        commands = build_commands(job, directory, command, mode=mode, gpus=gpus, **options)
    else:
        commands = build_commands(job, directory, command, mode=mode, **options)
    inputs = {}
    if options.get("checkpoint"):
        ckpt = Path(options["checkpoint"]).resolve()
        inputs[str(ckpt)] = sha256(ckpt)
    if command.startswith("eval_"):
        bundle = Path(options.get("policy") or job.parent_policy["yaml_path"]).resolve()
        model = policy_model(bundle, job.robot, allow_cross_robot=job.allow_cross_robot or options.get("allow_cross_robot", False))
        inputs = {str(bundle): sha256(bundle), str(model): sha256(model)}
    with locked(run_dir):
        state = reconstruct(run_dir, recover=True)
        if trial_id in state.completed_trials + state.interrupted_trials or directory.exists():
            raise ValueError(f"Trial already exists: {trial_id}")
        if parent_trial and parent_trial not in state.completed_trials + state.interrupted_trials:
            raise ValueError("Unknown parent trial")
        for argv in commands:
            guard(job, state, "eval_dex" if "--clips-dir" in argv else command, mode, argv)
        created = json.loads((run_dir / "preflight.json").read_text())["created"]
        limit = created + job.budget.wall_clock_hours * 3600 - time.time()
        if gpus:
            limit = min(limit, (job.budget.gpu_hours - state.spent_gpu_hours) * 3600 / gpus)
        if limit <= 0:
            raise ValueError("Wall clock budget exhausted")
        metadata = {
            "trial_id": trial_id,
            "command": command,
            "mode": mode,
            "hypothesis": hypothesis,
            "parent_trial": parent_trial,
            "primary_change": primary_change,
            "gpus": gpus,
            "argv": commands,
            "input_hashes": inputs,
            "git_head": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")),
        }
        manifest = job.manifest(mode, synth=True) if command in ("eval_5d", "eval_dex") else None
        if manifest:
            _, rows = manifest_records(manifest, role="dev" if mode == "dev" else "heldout")
            if not all(Path(row["path"]).is_file() for row in rows):
                raise ValueError("Missing synthetic clips")
        directory.mkdir(parents=True)
        if manifest:
            (directory / "synth").mkdir()
            (directory / "synth" / "heldout_synth_manifest.json").write_text(json.dumps({"clips": rows}))
            metadata["synth_manifest"] = str(manifest)
        trial_file = directory / "trial.json"
        trial_file.write_text(json.dumps(metadata, indent=2))
        append_event(
            run_dir,
            "start",
            **metadata,
            pid=os.getpid(),
            hostname=socket.gethostname(),
            estimated_gpu_hours=limit * gpus / 3600,
        )
    started = time.monotonic()
    code = None
    exit_codes = []
    try:
        with (directory / "output.log").open("wb") as log:
            gate_failure = False
            for argv in commands:
                code = None
                code = _execute(
                    argv,
                    log,
                    limit - (time.monotonic() - started),
                    on_spawn=lambda pgid: append_event(
                        run_dir,
                        "worker",
                        trial_id=trial_id,
                        worker_pgid=pgid,
                        hostname=socket.gethostname(),
                    ),
                )
                exit_codes.append(code)
                if command == "eval_b_hold" and code == 1:
                    out_path = Path(argv[argv.index("--output") + 1])
                    try:
                        valid_gate_fail = out_path.is_file() and json.loads(out_path.read_text()).get("all_passed") is False
                    except (OSError, ValueError):
                        valid_gate_fail = False
                    if valid_gate_fail:
                        # A legitimate failed parent gate must not skip the candidate in a paired final trial.
                        gate_failure = True
                        continue
                    break
                if code:
                    break
            if code == 0 and gate_failure:
                code = 1
        return code
    finally:
        elapsed = time.monotonic() - started
        usage = {"wall_s": elapsed, "gpu_hours": elapsed * gpus / 3600}
        baseline = {}
        completed = code == 0 or (command == "eval_b_hold" and code == 1)
        if completed and mode == "dev" and job.parent_policy["yaml_path"] in inputs:
            try:
                baseline = baseline_metrics(job, directory)
            except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, OverflowError) as exc:
                metadata["evidence_error"] = str(exc)
        with locked(run_dir):
            append_event(
                run_dir,
                "interrupted" if code is None else "finish",
                trial_id=trial_id,
                exit_code=code,
                exit_codes=exit_codes,
                baseline=baseline,
                **usage,
            )
        artifacts = {
            str(p.relative_to(directory)): sha256(p)
            for p in sorted(directory.rglob("*"))
            if p.is_file() and p != trial_file and p.suffix in (".json", ".pt", ".yaml", ".onnx")
        }
        trial_file.write_text(
            json.dumps(
                {**metadata, **usage, "exit_code": code, "exit_codes": exit_codes, "artifact_hashes": artifacts},
                indent=2,
            )
        )
        handoff(run_dir, job)
