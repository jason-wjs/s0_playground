"""Development harness contracts with tiny manifests and no simulator imports."""

import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from s0_dev import runner
from s0_dev.cli import compare_trials
from s0_dev.compare import compare
from s0_dev.job import frozen_job, load_job, preflight
from s0_dev.ledger import State, append_event, handoff, reconstruct

ROOT = Path(__file__).resolve().parents[1]
DELTA = "paired_delta_obj_vs_bare_arrival_25mm_pp"


def dump(path, obj):
    path.write_text(json.dumps(obj))
    return path


def setup_job(tmp_path, robot="unitree_h2"):
    name = "a3" if robot == "agibot_a3" else "h2"
    example = ROOT / f"docs/development/examples/{name}_s2_v4_job.yaml"
    raw = yaml.safe_load(example.read_text())
    for key, path in raw["parent_policy"].items():
        dest = tmp_path / Path(path).name
        dest.write_text(yaml.safe_dump({"robot": robot, "model_path": "policy_s2.onnx"}))
        raw["parent_policy"][key] = str(dest)
    for key in raw["splits"]:
        clip = tmp_path / f"{key}.npz"
        clip.touch()
        rows = [{"motion": clip.name, "source_group": key, "sha256": key, "subset": "lafan1"}]
        if key == "train_manifest":
            data = {"train": rows, "eval": []}
        elif key == "dev_manifest":
            data = {"train": [], "eval": {"clips": rows}}
        elif key == "heldout_manifest":
            data = rows
        else:
            data = {"clips": rows}
        raw["splits"][key] = str(dump(tmp_path / f"{key}.json", data))
    return dump(tmp_path / "input.yaml", raw)


@pytest.fixture
def run(tmp_path):
    directory = preflight(setup_job(tmp_path), tmp_path / "run")
    return directory, frozen_job(directory)


def _full_5d_gates(passed=True):
    return {
        "completion_pct": passed,
        "lafan1_completion_pct": passed,
        "mean_body_pos_err_mm": passed,
        "stillness_slip_mm_s": passed,
        "latency_20ms_completion_pct": passed,
        "torque_sat_pct": passed,
        "self_collision_pct": passed,
        "all_passed": passed,
    }


def _full_dex_gates(passed=True):
    return {
        "hand_empty_completed": True,
        "hand_obj_completed": True,
        "hand_empty_z_droop_le_5mm": passed,
        "hand_obj_z_droop_le_8mm": True,
        "hand_empty_ori_le_1_5deg": True,
        "hand_empty_jitter_le_3mm": True,
        "paired_runs_valid_and_completed": True,
        "paired_arrival_hand_vs_bare_ok": True,
        "paired_arrival_obj_vs_bare_ok": passed,
        "wrench_hand_empty_100pct": True,
        "wrench_hand_empty_recovery_le_10mm": True,
        "wrench_hand_empty_slip_le_5mm": True,
        "wrench_hand_obj_100pct": True,
        "wrench_hand_obj_recovery_le_12mm": True,
        "wrench_hand_obj_slip_le_5mm": True,
        "hand_envelope_self_coll_0pct": passed,
        "all_passed": passed,
    }


def benchmark(job, rate=3.38, *, mode="dev", checkpoint=None):
    ckpt = checkpoint or job.parent_policy["yaml_path"]
    row = {
        "robot": job.robot,
        "checkpoint": str(ckpt),
        "backend": "mujoco_sim2sim" + ("_closed_chain" if job.closed_chain else ""),
        "mean_completion_pct": 96.2,
        "mean_body_pos_err_mm": 25.0,
        "action_rate_rms": rate,
        "hf_action_energy_pct": 1.0,
        "per_subset": {"lafan1": {"num_clips": 1, "completion_pct": 88.8, "body_pos_err_mm": 24}},
        "tier1_stillness_slip_mm_s": 0.82,
        "torque_sat_pct": 0.49,
        "self_collision_pct": 0.1,
        "latency_sweep": {"20ms": {"completion_pct": 87.5, "effective_ms": 20}},
        "agent_synth": {"n_clips": 1, "completion_pct": 100, "kp_pos_err_mm": 6.8},
        "hard_gates": _full_5d_gates(True),
    }
    return {
        "robot": job.robot,
        "closed_chain": job.closed_chain,
        "eval_5d": True,
        "fast_proxy": False,
        "manifest": str(job.manifest(mode)),
        "split": "eval",
        "checkpoints": [row],
    }


def dex(bare, obj, passed=True, policy="candidate_a3.yaml", *, robot="agibot_a3", closed_chain=True, clip="dev_synth_manifest"):
    mounted = ("hand_empty", "hand_plus_obj")
    reach = {
        "completed": True,
        "palm_z_droop_max_abs_mm": 4.0,
        "wrist_ori_err_deg": 1.2,
        "palm_jitter_p2p_mm": 2,
        "hand_envelope_coll_pct": 0,
    }
    wrench = {
        "completion_pct": 100,
        "mean_recovery_palm_err_mm": 6,
        "max_stance_foot_slip_mm": 1,
        "mean_hand_envelope_coll_pct": 0,
    }
    hand_name = "omnihand_std" if robot == "agibot_a3" else "inspire_rh56"
    conditions = {
        key: {
            "num_clips": 1,
            "per_clip": [{"name": clip}],
            "completion_pct": 100,
            "on_time_arrival_25mm_pct": obj if key == "hand_plus_obj" else bare,
            "mean_world_palm_err_mm": 15.0,
            "mean_hand_envelope_coll_pct": 0,
        }
        for key in ("bare_wrist", *mounted)
    }
    return {
        "robot": robot,
        "closed_chain": closed_chain,
        "policy": str(policy) if policy is not None else None,
        "hand": {"name": hand_name, "spec_sha256": "abc"},
        "object_payload_kg": 0.5,
        "scenario_a_reach_hold": dict.fromkeys(mounted, reach),
        "scenario_c_wrench": dict.fromkeys(mounted, wrench),
        "dex_gates": _full_dex_gates(passed),
        "scenario_b_paired_arrival": {
            "conditions": conditions,
            DELTA: round(obj - bare, 2),
            "paired_delta_hand_vs_bare_arrival_25mm_pp": 0,
        },
    }


@pytest.mark.parametrize("field", ["path", "capture_id", "sha256", "source_group"])
def test_overlap_blocked(tmp_path, field):
    source = setup_job(tmp_path)
    job = load_job(source)
    path = Path(job.splits["heldout_manifest"])
    record = json.loads(path.read_text())[0]
    record[field] = "sub/../train_manifest.npz" if field == "path" else "TRAIN_MANIFEST"
    if field == "capture_id":
        train = Path(job.splits["train_manifest"])
        data = json.loads(train.read_text())
        data["train"][0]["source_capture"] = "train_manifest"
        dump(train, data)
    dump(path, [record])
    with pytest.raises(ValueError, match="overlap"):
        preflight(source, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_frozen_inputs_and_missing_clips(tmp_path):
    source = setup_job(tmp_path)
    clip = tmp_path / "dev_manifest.npz"
    clip.unlink()
    with pytest.raises(FileNotFoundError):
        preflight(source, tmp_path / "run")
    clip.touch()
    directory = preflight(source, tmp_path / "run")
    with pytest.raises(FileExistsError):
        preflight(source, directory)
    Path(load_job(source).splits["dev_manifest"]).write_text("[]")
    with pytest.raises(ValueError, match="input changed"):
        frozen_job(directory)
    (directory / "job.yaml").write_text("")
    with pytest.raises(ValueError, match="snapshot"):
        frozen_job(directory)


@pytest.mark.parametrize(
    "key,value",
    [("gpu_hours", 0), ("wall_clock_hours", -1), ("max_training_trials", 1.5), ("max_final_evaluations", False)],
)
def test_budget_schema(tmp_path, key, value):
    path = setup_job(tmp_path)
    raw = json.loads(path.read_text())
    raw["budget"][key] = value
    with pytest.raises(ValueError):
        load_job(dump(path, raw))


def test_a3_closed_chain_and_anti_example(tmp_path):
    path = setup_job(tmp_path, "agibot_a3")
    job = load_job(path)
    for command in ("eval_5d", "eval_dex"):
        argv = runner.build_commands(job, tmp_path, command)[0]
        argv.remove("--closed-chain")
        with pytest.raises(ValueError, match="closed-chain"):
            runner.guard(job, State(), command, "dev", argv)
    a = dump(tmp_path / "parent.json", benchmark(job, 1.96))
    b = dump(tmp_path / "candidate.json", benchmark(job, 1.95, checkpoint=tmp_path / "cand_s2.yaml"))
    left = dump(tmp_path / "parent_dex.json", dex(76, 60.81, False, policy=job.parent_policy["yaml_path"]))
    right = dump(tmp_path / "candidate_dex.json", dex(62, 58, policy=tmp_path / "cand_s2.yaml"))
    result = compare(job, a, b, parent_dex=left, candidate_dex=right)
    assert result["verdict"] == "REJECT"
    assert result["improvements"][DELTA] == 11.19
    assert any("bare_wrist" in r for r in result["reasons"])
    assert any("hand_plus_obj" in r for r in result["reasons"])
    dump(right, dex(76, 72, policy=tmp_path / "cand_s2.yaml"))
    assert compare(job, a, b, parent_dex=left, candidate_dex=right)["verdict"] == "PASS"
    dump(right, dex(76, 72, policy=None))
    assert compare(job, a, b, parent_dex=left, candidate_dex=right)["verdict"] == "INSUFFICIENT_EVIDENCE"
    dump(right, dex(76, 72, policy=job.parent_policy["yaml_path"]))
    assert compare(job, a, b, parent_dex=left, candidate_dex=right)["verdict"] == "INSUFFICIENT_EVIDENCE"
    dump(right, dex(76, 72, False, policy=tmp_path / "cand_s2.yaml"))
    assert compare(job, a, b, parent_dex=left, candidate_dex=right)["verdict"] == "REJECT"
    dump(right, {**dex(76, 72, policy=tmp_path / "cand_s2.yaml"), "closed_chain": False})
    assert compare(job, a, b, parent_dex=left, candidate_dex=right)["verdict"] == "INSUFFICIENT_EVIDENCE"
    with pytest.raises(ValueError, match="closed_chain"):
        load_job(dump(path, {**json.loads(path.read_text()), "closed_chain": False}))


def test_h2_anti_example_and_verdict_order(run):
    directory, job = run
    parent = dump(directory / "p", benchmark(job))
    cand_yaml = directory / "cand_s2.yaml"
    candidate = benchmark(job, 1.50, checkpoint=cand_yaml)
    p_dex = dump(directory / "p_dex", dex(45, 44, policy=job.parent_policy["yaml_path"], robot="unitree_h2", closed_chain=False))
    c_dex = dump(directory / "c_dex", dex(70, 68, policy=cand_yaml, robot="unitree_h2", closed_chain=False))
    row = candidate["checkpoints"][0]
    row["per_subset"]["lafan1"]["completion_pct"] -= 3.0

    def verdict():
        return compare(job, parent, dump(directory / "c", candidate), parent_dex=p_dex, candidate_dex=c_dex)["verdict"]

    assert verdict() == "REJECT"
    row["per_subset"]["lafan1"]["completion_pct"] = 87.3
    assert verdict() == "PASS"
    row["agent_synth"]["completion_pct"] = 99.9
    assert verdict() == "REJECT"
    row["agent_synth"]["completion_pct"] = 100
    row["mean_body_pos_err_mm"] += 1.01
    assert verdict() == "REJECT"
    row["mean_body_pos_err_mm"] = 25
    row["mean_completion_pct"] -= 0.51
    assert verdict() == "REJECT"
    row["mean_completion_pct"] = 96.2
    row["action_rate_rms"] = 2.41
    assert verdict() == "REJECT"
    row["action_rate_rms"] = 2.4
    job = replace(job, gates={"targets": {"action_rate_rms": 1.0}})
    assert verdict() == "KEEP_PARENT"
    row["hard_gates"] = _full_5d_gates(False)
    assert verdict() == "REJECT"
    row["action_rate_rms"] = float("nan")
    assert verdict() == "INSUFFICIENT_EVIDENCE"
    del row["action_rate_rms"]
    assert verdict() == "INSUFFICIENT_EVIDENCE"


@pytest.mark.parametrize("bad", ["manifest", "split", "closed_chain", "fast_proxy", "robot", "counts", "parent", "same_ckpt", "summary_gate"])
def test_final_integrity(run, bad):
    directory, job = run
    a = benchmark(job, mode="final")
    b = benchmark(job, 1.5, mode="final", checkpoint=directory / "cand_s2.yaml")
    if bad == "counts":
        b["checkpoints"][0]["per_subset"]["lafan1"]["num_clips"] = 0
    elif bad == "parent":
        a["checkpoints"][0]["checkpoint"] = "pdcal.yaml"
    elif bad == "same_ckpt":
        b["checkpoints"][0]["checkpoint"] = job.parent_policy["yaml_path"]
    elif bad == "summary_gate":
        b["checkpoints"][0]["hard_gates"] = {"all_passed": True}
    else:
        b[bad] = {
            "manifest": str(job.manifest("dev")),
            "split": "train",
            "closed_chain": True,
            "fast_proxy": True,
            "robot": "agibot_a3",
        }[bad]
    result = compare(job, dump(directory / "a", a), dump(directory / "b", b), final=True)
    assert result["verdict"] == "INSUFFICIENT_EVIDENCE"


def test_launch_guards(run):
    directory, job = run
    args = runner.build_commands(job, directory, "eval_5d")[0]
    args[args.index("--manifest") + 1] = str(job.manifest("final"))
    with pytest.raises(ValueError, match="manifest"):
        runner.guard(job, State(), "eval_5d", "dev", args)
    with pytest.raises(ValueError, match="fast-proxy"):
        runner.guard(job, State(), "eval_5d", "final", args + ["--fast-proxy"])
    with pytest.raises(ValueError, match="budget"):
        runner.guard(job, State(final_evals_used=1), "eval_5d", "final", args)
    for state in [State(spent_gpu_hours=6), State(training_trials_used=3)]:
        with pytest.raises(ValueError, match="budget"):
            runner.guard(job, state, "train", "dev", [])
    for change in ({"robot": 2}, {"iterations": 20000}, {"rate_ref": "shell"}, {"w_action_rate": 0.1}, {"wrist_payload_offset": -0.05}):
        with pytest.raises(ValueError):
            runner.build_commands(job, directory, "train", changes={"iterations": 3000, **change})
    argv = runner.build_commands(
        job, directory, "train", changes={"iterations": 3000, "w_action_rate": -0.25, "wrist_payload_offset": 0.1}, gpus=2
    )[0]
    assert argv[:3] == [sys.executable, "-m", "s0_train.cli"] and job.splits["train_manifest"] in argv
    assert "--pipeline" in argv
    assert "--w_action_rate" in argv and "-0.25" in argv
    assert "--wrist_payload_offset" in argv and "0.1" in argv


def test_recovery_charges_elapsed_not_full_budget_and_blocks_foreign_host(run):
    directory, job = run
    append_event(
        directory,
        "start",
        trial_id="dead_local",
        hostname=socket.gethostname(),
        pid=99999999,
        gpus=2,
        estimated_gpu_hours=4.0,
        time=time.time() - 180,
        command="train",
        mode="dev",
        hypothesis="dead",
    )
    state = handoff(directory, job)
    assert state == reconstruct(directory) == handoff(directory, job)
    assert state.training_trials_used == 1
    assert 0.08 <= state.spent_gpu_hours <= 0.20  # ~3 min * 2 GPUs ≈ 0.10 GPU-h (NOT entire 4.0 GPU-h!)
    assert state.interrupted_trials == ["dead_local"] and not state.running_or_orphaned_trials
    with pytest.raises(ValueError, match="already exists"):
        runner.run_trial(
            directory, "dead_local", "train", hypothesis="retry", primary_change="rate", changes={"iterations": 3000}
        )
    # Foreign host pending trial MUST stay orphaned/unresolved and block new launches!
    append_event(
        directory,
        "start",
        trial_id="remote_unknown",
        hostname="other-host",
        pid=12345,
        gpus=2,
        estimated_gpu_hours=1.0,
        time=time.time() - 60,
        command="train",
        mode="dev",
        hypothesis="remote",
    )
    remote_state = handoff(directory, job)
    assert remote_state.running_or_orphaned_trials == ["remote_unknown"]
    with pytest.raises(ValueError, match="running or unresolved"):
        runner.guard(job, remote_state, "train", "dev", [])


def test_orphan_worker_pgid_blocks_recovery_until_exited(run):
    directory, job = run
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"], start_new_session=True)
    try:
        append_event(
            directory,
            "start",
            trial_id="orphan_gpu",
            hostname=socket.gethostname(),
            pid=99999999,  # dead supervisor
            gpus=1,
            estimated_gpu_hours=1.0,
            time=time.time() - 5,
            command="train",
            mode="dev",
            hypothesis="orphan worker",
        )
        append_event(
            directory,
            "worker",
            trial_id="orphan_gpu",
            worker_pgid=proc.pid,
            hostname=socket.gethostname(),
        )
        state = handoff(directory, job)
        assert state.running_or_orphaned_trials == ["orphan_gpu"]
        assert "orphan_gpu" not in state.interrupted_trials
        with pytest.raises(ValueError, match="running or unresolved"):
            runner.guard(job, state, "train", "dev", [])
    finally:
        proc.kill()
        proc.wait()
    recovered = handoff(directory, job)
    assert recovered.running_or_orphaned_trials == []
    assert recovered.interrupted_trials == ["orphan_gpu"]


def test_split_role_and_mirror_capture_isolation(tmp_path):
    # 1. Dev manifest declaring split='heldout' must fail preflight.
    c1 = tmp_path / "case1"
    c1.mkdir()
    source = setup_job(c1)
    job = load_job(source)
    dev_path = Path(job.splits["dev_manifest"])
    clip = c1 / "dev_manifest.npz"
    dump(dev_path, {"split": "heldout", "clips": [{"motion": clip.name, "source_group": "dev_unique"}]})
    with pytest.raises(ValueError, match="Wrong declared split"):
        preflight(source, c1 / "run")

    # 2. Mirror ancestry: walk.bvh in train vs walk_M.bvh in heldout must fail preflight.
    c2 = tmp_path / "case2"
    c2.mkdir()
    source2 = setup_job(c2)
    job2 = load_job(source2)
    t_path = Path(job2.splits["train_manifest"])
    h_path = Path(job2.splits["heldout_manifest"])
    t_data = json.loads(t_path.read_text())
    t_data["train"][0]["source_motion"] = "lafan1/walk.bvh"
    dump(t_path, t_data)
    h_data = json.loads(h_path.read_text())
    h_data[0]["source_motion"] = "lafan1/walk_M.bvh"
    dump(h_path, h_data)
    with pytest.raises(ValueError, match="overlap"):
        preflight(source2, c2 / "run")

    # 3. Ambiguous multi-split manifest carrying both val and heldout must fail preflight.
    c3 = tmp_path / "case3"
    c3.mkdir()
    source3 = setup_job(c3)
    job3 = load_job(source3)
    dev3 = Path(job3.splits["dev_manifest"])
    clip3 = c3 / "dev_manifest.npz"
    dump(dev3, {"val": [{"motion": clip3.name}], "heldout": [{"motion": clip3.name}]})
    with pytest.raises(ValueError, match="Ambiguous multi-split"):
        preflight(source3, c3 / "run")

    # 4. Path-only manifest (no metadata fields) with walk.npz vs walk_M.npz must fail preflight.
    c4 = tmp_path / "case4"
    c4.mkdir()
    source4 = setup_job(c4)
    job4 = load_job(source4)
    (c4 / "walk.npz").touch()
    (c4 / "walk_M.npz").touch()
    dump(Path(job4.splits["train_manifest"]), {"train": ["walk.npz"]})
    dump(Path(job4.splits["heldout_manifest"]), ["walk_M.npz"])
    with pytest.raises(ValueError, match="overlap"):
        preflight(source4, c4 / "run")

    # 5. Direct subset dict in conflicting split, top-level dev+clips, and nested clips+subsets must all fail preflight.
    for idx, payload in enumerate(
        (
            {"val": ["dev_manifest.npz"], "heldout": {"lafan1": ["dev_manifest.npz"]}},
            {"dev": ["dev_manifest.npz"], "clips": ["dev_manifest.npz"]},
            {"eval": {"clips": ["dev_manifest.npz"], "subsets": {"lafan1": ["dev_manifest.npz"]}}},
        ),
        start=5,
    ):
        ci = tmp_path / f"case{idx}"
        ci.mkdir()
        src = setup_job(ci)
        jb = load_job(src)
        dump(Path(jb.splits["dev_manifest"]), payload)
        with pytest.raises(ValueError, match="Ambiguous"):
            preflight(src, ci / "run")


def test_launch_accounting_and_final_handoff(run, monkeypatch):
    directory, job = run
    cand_yaml = directory.parent / "cand_s2.yaml"
    cand_yaml.write_text(Path(job.parent_policy["yaml_path"]).read_text())
    calls = []

    def execute(argv, log, timeout, *, on_spawn=None):
        if on_spawn:
            on_spawn(os.getpid())
        assert reconstruct(directory).running_or_orphaned_trials == ["pair"]
        assert timeout > 0
        calls.append(argv)
        if "--policy" in argv:
            out_json = Path(argv[argv.index("--out-json") + 1])
            out_json.parent.mkdir(exist_ok=True)
            is_parent = out_json.parent.name == "parent"
            ckpt = job.parent_policy["yaml_path"] if is_parent else cand_yaml
            dump(
                out_json,
                dex(
                    45 if is_parent else 70,
                    44 if is_parent else 68,
                    policy=ckpt,
                    robot="unitree_h2",
                    closed_chain=False,
                    clip="heldout_synth_manifest",
                ),
            )
            return 0
        assert str(job.manifest("final")) in argv
        output = Path(argv[argv.index("--out-dir") + 1])
        output.mkdir(exist_ok=True)
        ckpt = job.parent_policy["yaml_path"] if output.name == "parent" else cand_yaml
        dump(output / "benchmark.json", benchmark(job, 3.38 if output.name == "parent" else 1.5, mode="final", checkpoint=ckpt))
        return 0

    monkeypatch.setattr(runner, "_execute", execute)
    kwargs = {
        "mode": "final",
        "with_dex": True,
        "hypothesis": "less jitter",
        "primary_change": "rate_ref",
        "policy": cand_yaml,
    }
    assert runner.run_trial(directory, "pair", "eval_5d", **kwargs) == 0
    assert len(calls) == 4
    with pytest.raises(ValueError, match="already exists"):
        runner.run_trial(directory, "pair", "eval_5d", **kwargs)
    with pytest.raises(ValueError, match="budget"):
        runner.run_trial(directory, "again", "eval_5d", **kwargs)
    report = compare_trials(directory, "pair", None, True)
    assert report["verdict"] == "PASS"
    assert (directory / "compare_report.md").is_file()
    assert json.loads((directory / "compare_report.json").read_text()) == report
    state = reconstruct(directory)
    assert state.completed_trials == ["pair"] and state.final_evals_used == 1
    assert state.best_candidate == "pair" and state.baseline["action_rate_rms"] == 3.38
    (directory / "decision.md").unlink()
    assert handoff(directory, job) == state
    assert "less jitter" in (directory / "decision.md").read_text()
    (directory / "trials/pair/candidate/benchmark.json").write_text("{}")
    assert compare_trials(directory, "pair", None, True)["verdict"] == "INSUFFICIENT_EVIDENCE"


def test_imports_without_training_or_simulators():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import s0_dev.cli
for package in ('torch', 'mujoco', 'onnxruntime', 's0_train', 's0_bridge', 'harness'):
    assert package not in sys.modules
""",
        ],
        check=True,
    )


def test_failed_training_and_live_lock(run, monkeypatch):
    directory, job = run
    ckpt = job.parent_policy["ckpt_path"]
    kwargs = {
        "hypothesis": "reduce jitter",
        "primary_change": "rate_ref",
        "changes": {"iterations": 3000, "rate_ref": 0.1},
        "checkpoint": ckpt,
    }

    def fail(argv, log, timeout, *, on_spawn=None):
        assert "--init" in argv and ckpt in argv
        with pytest.raises(ValueError, match="running"):
            runner.run_trial(directory, "second", "train", **kwargs)
        log.write(b"failure")
        return 2

    monkeypatch.setattr(runner, "_execute", fail)
    assert runner.run_trial(directory, "first", "train", **kwargs) == 2
    state = reconstruct(directory)
    assert state.spent_gpu_hours > 0 and state.training_trials_used == 1
    trial = directory / "trials/first"
    record = json.loads((trial / "trial.json").read_text())
    assert record["exit_code"] == 2 and record["gpu_hours"] == state.spent_gpu_hours
    assert (trial / "output.log").read_bytes() == b"failure"
    assert not (directory / "trials/second").exists()
    argv = runner.build_commands(job, directory, "export_onnx", checkpoint=ckpt)[0]
    assert argv[:3] == [sys.executable, "-m", "s0_bridge.export_onnx"] and str(directory / "policy.onnx") in argv


def test_managed_dex_pair_and_input_integrity(tmp_path, monkeypatch):
    directory = preflight(setup_job(tmp_path, "agibot_a3"), tmp_path / "run")
    job = frozen_job(directory)
    candidate = tmp_path / "candidate.yaml"
    candidate.write_text(Path(job.parent_policy["yaml_path"]).read_text())
    calls = []

    def evaluate(argv, log, timeout, *, on_spawn=None):
        calls.append(argv)
        assert "--closed-chain" in argv
        synth = Path(argv[argv.index("--clips-dir" if "--policy" in argv else "--synth-dir") + 1])
        row = json.loads((synth / "heldout_synth_manifest.json").read_text())["clips"][0]
        assert Path(row["path"]).stem == "dev_synth_manifest"
        if "--policy" in argv:
            pol = argv[argv.index("--policy") + 1]
            dump(Path(argv[argv.index("--out-json") + 1]), dex(76, 72 if str(candidate) in argv else 60.81, policy=pol))
        else:
            report = benchmark(job, 1.95, checkpoint=argv[argv.index("--checkpoints") + 1])
            dump(Path(argv[argv.index("--out-dir") + 1]) / "benchmark.json", report)
        return 0

    monkeypatch.setattr(runner, "_execute", evaluate)
    for trial, policy in (("baseline", None), ("new", candidate)):
        runner.run_trial(
            directory,
            trial,
            "eval_5d",
            policy=policy,
            with_dex=True,
            hypothesis="improve paired arrival",
            primary_change="synth_ratio",
        )
        if trial == "baseline":
            assert reconstruct(directory).baseline[DELTA] == -15.19
    assert len(calls) == 4
    assert compare_trials(directory, "new", "baseline", False)["verdict"] == "PASS"
    candidate.write_text("changed")
    assert compare_trials(directory, "new", "baseline", False)["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert reconstruct(directory).best_candidate is None


def test_cli_preflight_status_and_refused_final(tmp_path):
    source = setup_job(tmp_path)
    directory = tmp_path / "run"
    cmd = [sys.executable, "-m", "s0_dev.cli"]
    subprocess.run([*cmd, "preflight", source, "--run-dir", directory], check=True)
    result = subprocess.run(
        [
            *cmd,
            "run",
            directory,
            "proxy",
            "eval_5d",
            "--mode",
            "final",
            "--fast-proxy",
            "--policy",
            tmp_path / "policy_s2.yaml",
            "--hypothesis",
            "screen",
            "--primary-change",
            "policy",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0 and "--fast-proxy" in result.stderr
    assert not (directory / "trials").exists()
    state = json.loads(subprocess.check_output([*cmd, "status", directory]))
    assert state["final_evals_used"] == 0


def test_missing_final_or_synthetic_evidence(run):
    directory, job = run
    args = runner.build_commands(job, directory, "eval_5d")[0]
    with pytest.raises(ValueError, match="manifest"):
        runner.guard(job, State(), "eval_5d", "final", args)
    candidate = benchmark(job, 1.50)
    del candidate["checkpoints"][0]["agent_synth"]
    result = compare(job, dump(directory / "p", benchmark(job)), dump(directory / "c", candidate))
    assert result["verdict"] == "INSUFFICIENT_EVIDENCE"


def test_truncated_stem_disambiguated_by_source_motion_and_extra_train_controls(tmp_path):
    source = setup_job(tmp_path)
    raw = yaml.safe_load(source.read_text())
    raw["allowed_changes"].update(
        {
            "lr": [0.00003, 0.0002],
            "lr_decay_iters": [3000, 15000],
            "ckpt_every": [2000, 15000],
            "wrist_frame": ["pelvis", "world"],
            "act_lag": [0, 4],
        }
    )
    source.write_text(yaml.safe_dump(raw))
    # Two retargeted clips sharing a 48-char truncated filename stem but distinct source_motion must NOT collide.
    tr_clip = tmp_path / "small_light_two_hands_right_side_low_to_right_si_016ea19d583c4c62.npz"
    ho_clip = tmp_path / "small_light_two_hands_right_side_low_to_right_si_22655400b917d343.npz"
    tr_clip.write_bytes(b"tr")
    ho_clip.write_bytes(b"ho")
    job = load_job(source)
    dump(
        Path(job.splits["train_manifest"]),
        {"split": "train", "clips": [{"path": str(tr_clip), "source_motion": "sonic/actor_A517_M.motion.npz"}]},
    )
    dump(
        Path(job.splits["heldout_manifest"]),
        {"split": "eval", "clips": [{"path": str(ho_clip), "source_motion": "sonic/actor_A516.motion.npz"}]},
    )
    run_dir = preflight(source, tmp_path / "run_ok")
    frozen = frozen_job(run_dir)
    cmd = runner.build_commands(
        frozen,
        run_dir / "t1",
        "train",
        checkpoint=Path(frozen.parent_policy["ckpt_path"]),
        changes={
            "iterations": 12000,
            "lr": 0.00008,
            "lr_decay_iters": 12000,
            "ckpt_every": 4000,
            "wrist_frame": "world",
            "act_lag": "1,4",
        },
        gpus=2,
    )[0]
    assert "--wrist_frame" in cmd and cmd[cmd.index("--wrist_frame") + 1] == "world"
    assert "--lr" in cmd and cmd[cmd.index("--lr") + 1] == "8e-05"
    assert "--pipeline" in cmd and "--act_lag" in cmd
    # Same source_motion (mirrored) MUST still fail preflight.
    dump(
        Path(job.splits["train_manifest"]),
        {"split": "train", "clips": [{"path": str(tr_clip), "source_motion": "sonic/actor_A516_M.motion.npz"}]},
    )
    with pytest.raises(ValueError, match="overlap"):
        preflight(source, tmp_path / "run_leak")


def test_large_manifest_symlink_isolation_parent_fallback_and_int_bounds(tmp_path):
    # 1. Fractional integer bounds must be rejected at job load.
    bad_dir = tmp_path / "bad_int"
    bad_dir.mkdir()
    bad_src = setup_job(bad_dir)
    bad_raw = json.loads(bad_src.read_text())
    bad_raw["allowed_changes"]["iterations"] = [3000.5, 6000]
    dump(bad_src, bad_raw)
    with pytest.raises(ValueError, match="integers"):
        load_job(bad_src)

    # 2. >2048-entry manifest MUST still resolve symlinks AND manifest-parent relative fallback.
    case_dir = tmp_path / "large"
    case_dir.mkdir()
    src = setup_job(case_dir)
    job = load_job(src)
    # Verify scientific-notation float roundtrip (3e-05 -> float, not str) through preflight -> frozen_job.
    assert job.allowed_changes["lr"][0] == pytest.approx(3e-5)

    real_file = case_dir / "shared_physical.npz"
    real_file.write_bytes(b"phys")
    sym_train = case_dir / "alias_train_0.npz"
    sym_heldout = case_dir / "alias_heldout_0.npz"
    sym_train.symlink_to(real_file)
    sym_heldout.symlink_to(real_file)

    other_root = case_dir / "empty_root"
    other_root.mkdir()
    rel_in_parent = case_dir / "relative_in_manifest_parent.npz"
    rel_in_parent.write_bytes(b"rel")

    # Build 2,049 train entries using a single real clip + 1 relative parent-fallback clip + 1 symlink clip.
    train_base = Path(job.splits["train_manifest"]).parent / "train_manifest.npz"
    rows = [
        {"path": str(train_base), "source_motion": f"cap/clip_{i}.motion.npz"} for i in range(2047)
    ] + [
        {"path": rel_in_parent.name, "source_motion": "cap/rel_parent.motion.npz"},
        {"path": str(sym_train), "source_motion": "cap/sym_tr_distinct.motion.npz"},
    ]
    dump(
        Path(job.splits["train_manifest"]),
        {"split": "train", "data_root": str(other_root), "clips": rows},
    )
    # 2a. With distinct heldout file, 2,049-entry manifest with parent-dir relative fallback MUST pass preflight!
    ok_run = preflight(src, case_dir / "run_ok")
    assert frozen_job(ok_run).allowed_changes["lr"][0] == pytest.approx(3e-5)

    # 2b. With heldout pointing to a different symlink name targeting the SAME physical file, preflight MUST fail!
    dump(
        Path(job.splits["heldout_manifest"]),
        {"split": "eval", "clips": [{"path": str(sym_heldout), "source_motion": "cap/sym_ho_distinct.motion.npz"}]},
    )
    with pytest.raises(ValueError, match="overlap"):
        preflight(src, case_dir / "run_symlink_leak")

    # 3. Dangling symlink under data_root must fall back to manifest.parent; flow-style YAML '{...}' must parse.
    dangling = other_root / "dangling_fallback.npz"
    dangling.symlink_to(other_root / "nonexistent_target.npz")
    parent_target = case_dir / "dangling_fallback.npz"
    parent_target.write_bytes(b"parent_real")
    rows_dangling = [
        {"path": str(train_base), "source_motion": f"cap/clip_{i}.motion.npz"} for i in range(2048)
    ] + [{"path": "dangling_fallback.npz", "source_motion": "cap/dangling_unique.motion.npz"}]
    dump(
        Path(job.splits["train_manifest"]),
        {"split": "train", "data_root": str(other_root), "clips": rows_dangling},
    )
    dump(
        Path(job.splits["heldout_manifest"]),
        {"split": "eval", "clips": [{"path": str(case_dir / "heldout_manifest.npz"), "source_motion": "cap/ho_ok.motion.npz"}]},
    )
    ok_dangling = preflight(src, case_dir / "run_dangling_ok")
    assert ok_dangling.is_dir()
    flow_yaml = case_dir / "flow_job.yaml"
    flow_yaml.write_text("{job_id: bad_flow, robot: unitree_h2}")
    with pytest.raises(ValueError, match="Invalid job schema"):
        load_job(flow_yaml)


def test_parse_manifest_dev_heldout_isolation_and_reserved_meta_keys(tmp_path):
    from s0_dev.job import manifest_records
    from s0_train.engines.partymimic.motion import parse_manifest

    dev_clip = tmp_path / "dev_clip.npz"
    ho_clip = tmp_path / "ho_clip.npz"
    dev_clip.write_bytes(b"dev")
    ho_clip.write_bytes(b"ho")

    # 1. Explicit heldout request must reject a declared 'dev' manifest and vice versa,
    #    while generic split='eval' accepts both.
    dev_m = tmp_path / "dev_manifest.json"
    ho_m = tmp_path / "ho_manifest.json"
    dump(dev_m, {"split": "dev", "clips": [str(dev_clip)]})
    dump(ho_m, {"split": "heldout", "clips": [str(ho_clip)]})

    assert len(parse_manifest(dev_m, split="eval")) == 1
    assert len(parse_manifest(dev_m, split="dev")) == 1
    assert len(parse_manifest(ho_m, split="eval")) == 1
    assert len(parse_manifest(ho_m, split="heldout")) == 1
    with pytest.raises(ValueError, match="declares split='dev'"):
        parse_manifest(dev_m, split="heldout")
    with pytest.raises(ValueError, match="declares split='heldout'"):
        parse_manifest(ho_m, split="dev")

    # Multi-key manifest without top-level 'split': explicit dev vs heldout never cross-load.
    both_m = tmp_path / "both_manifest.json"
    dump(both_m, {"dev": [str(dev_clip)], "heldout": [str(ho_clip)]})
    assert [e["path"] for e in parse_manifest(both_m, split="dev")] == [str(dev_clip.resolve())]
    assert [e["path"] for e in parse_manifest(both_m, split="heldout")] == [str(ho_clip.resolve())]

    # 2. Reserved metadata key holding a clip list inside direct OR explicit subsets dicts must fail closed
    #    in BOTH s0_dev.job.manifest_records and motion.parse_manifest (preventing preflight bypass).
    for payload in (
        {"dev": {"lafan1": [str(dev_clip)], "counts": [str(ho_clip)]}},
        {"dev": {"subsets": {"lafan1": [str(dev_clip)], "counts": [str(ho_clip)]}}},
    ):
        smuggle_m = tmp_path / "smuggle.json"
        dump(smuggle_m, payload)
        with pytest.raises(ValueError, match="Reserved metadata key"):
            manifest_records(smuggle_m, role="dev")
        with pytest.raises(ValueError, match="Reserved metadata key"):
            parse_manifest(smuggle_m, split="eval")
        with pytest.raises(ValueError, match="Reserved metadata key"):
            parse_manifest(smuggle_m, split="dev")

    # 3. Explicit split='dev' must NOT load heldout_extra_dirs (zero heldout leakage).
    ho_extra_dir = tmp_path / "ho_extra"
    ho_extra_dir.mkdir()
    (ho_extra_dir / "secret_heldout.npz").write_bytes(b"secret")
    ed_m = tmp_path / "extra_dirs_dev.json"
    dump(ed_m, {"dev": [str(dev_clip)], "heldout_extra_dirs": [str(ho_extra_dir)]})
    dev_entries = parse_manifest(ed_m, split="dev")
    assert [e["path"] for e in dev_entries] == [str(dev_clip.resolve())]


@pytest.fixture
def g1_job(tmp_path):
    source = setup_job(tmp_path, "unitree_g1")
    raw = json.loads(source.read_text())
    raw.update(robot="unitree_g1", gates={"targets": {"b_hold_passed_count": 1}})
    return dump(source, raw)


def test_g1_train_flags_and_bounds(g1_job, tmp_path):
    raw = json.loads(g1_job.read_text())
    weights = (
        "w_root_pos",
        "w_torso_ori",
        "w_ankle",
        "w_ankle_ori",
        "w_foot_slip",
        "w_stillness",
        "stillness_world_w",
        "v_clip",
    )
    scales = ("torso_ori_std", "ankle_std", "ankle_ori_std", "stillness_gate_m", "wrist_std_mult")
    bounds = {
        **{k: [0, 2] for k in weights},
        **{k: [0.01, 1] for k in scales},
        "stillness_floor": [0, 1],
        "stillness_mode": ["v2"],
        "dual_ref": [False, True],
        "v_clip_raw": [False],
    }
    raw["allowed_changes"] = bounds
    job = load_job(dump(g1_job, raw))
    changes = dict.fromkeys((*weights, *scales, "stillness_floor"), 0.2)
    argv = runner.build_commands(
        job, tmp_path, "train", changes=dict(changes, dual_ref=True, v_clip_raw=False, stillness_mode="v2")
    )[0]
    assert "--dual_ref" in argv and "--no-v_clip_raw" in argv
    assert argv[argv.index("--stillness_mode") + 1] == "v2"
    for key in changes:
        assert argv[argv.index("--" + key) + 1] == "0.2"
    assert "--dual_ref" not in runner.build_commands(job, tmp_path, "train", changes={"dual_ref": False})[0]
    for change in ({"dual_ref": 1}, {"v_clip_raw": True}, {"stillness_mode": "legacy"}, {"w_ankle": 3}):
        with pytest.raises(ValueError):
            runner.build_commands(job, tmp_path, "train", changes=change)
    for invalid in (
        {"dual_ref": [0, 1]},
        {"v_clip_raw": []},
        {"stillness_mode": ["v3"]},
        {"stillness_floor": [0, 1.1]},
        {"stillness_gate_m": [0, 1]},
        {"w_stillness": [-1, 0]},
    ):
        with pytest.raises(ValueError):
            load_job(dump(g1_job, raw | {"allowed_changes": invalid}))


@pytest.fixture
def hold_run(g1_job, tmp_path, monkeypatch):
    from s0_dev.job import sha256

    directory = preflight(g1_job, tmp_path / "run")
    job = frozen_job(directory)
    candidate = tmp_path / "candidate.yaml"
    candidate.write_text(yaml.safe_dump({"robot": job.robot, "model_path": "candidate.onnx"}))
    candidate.with_suffix(".onnx").write_bytes(b"candidate")

    def execute(argv, log, timeout, *, on_spawn):
        from itertools import product

        from s0_dev.compare import (
            B_HOLD_FAST_SCENARIOS,
            B_HOLD_FULL_CONDITIONS,
            B_HOLD_FULL_SCENARIOS,
            B_HOLD_PATHS,
        )

        assert "scripts/eval_b_hold.py" in argv
        policy = Path(argv[argv.index("--policy-yaml") + 1])
        output = Path(argv[argv.index("--output") + 1])
        suite_mode = argv[argv.index("--mode") + 1]
        output.parent.mkdir(exist_ok=True)
        passed = policy == candidate
        scenarios = B_HOLD_FULL_SCENARIOS if suite_mode == "full" else B_HOLD_FAST_SCENARIOS
        conditions = B_HOLD_FULL_CONDITIONS if suite_mode == "full" else ("dex3_1",)
        seeds = (0, 1, 2) if suite_mode == "full" else (0,)
        cases = []
        for scenario, condition, hold_path, seed in product(scenarios, conditions, B_HOLD_PATHS, seeds):
            is_fail = (not passed) and scenario == "t4_full_t10_crouch_15s"
            ok = not is_fail
            cases.append(
                {
                    "scenario": scenario,
                    "condition": condition,
                    "hold_path": hold_path,
                    "seed": seed,
                    "passed": ok,
                    "gates": {"resume_1s_ok": ok, "all_passed": ok},
                    "tail5s_palm_p2p_mm": 2 if ok else 5,
                    "final_palm_ori_err_deg": 1.5,
                    "drift_palm_mm": 6 if hold_path == "hw_timeout_hold" else 4,
                    "resume_1s_palm_err_mm": None if scenario == "init_26s" else (10 if ok else 55),
                    "resume_1s_pelvis_err_mm": None if scenario == "init_26s" else 18,
                }
            )
        passed_count = sum(c["passed"] for c in cases)
        dump(
            output,
            {
                "suite": "B-Hold",
                "robot": job.robot,
                "mode": suite_mode,
                "online_com_guard": "--online-com-guard" in argv,
                "policy_yaml": str(policy),
                "policy_yaml_sha256": sha256(policy),
                "policy_sha256": sha256(policy.with_suffix(".onnx")),
                "cases": cases,
                "passed_count": passed_count,
                "cases_all_passed": passed_count == len(cases),
                "latency_skipped": False,
                "latency": {
                    "n": 1000,
                    "mean_ms": 2.0,
                    "p50_ms": 1.8,
                    "p95_ms": 3.5,
                    "p99_ms": 4.2,
                    "passed_p95_lt_10ms": True,
                    "passed_p99_lt_20ms": True,
                },
                "all_passed": passed_count == len(cases),
            },
        )
        return 0 if passed_count == len(cases) else 1

    monkeypatch.setattr(runner, "_execute", execute)
    return directory, job, candidate


def test_b_hold_gate_failure_is_evidence_and_final_runs_both(hold_run):
    directory, job, candidate = hold_run
    kwargs = {"hypothesis": "reduce resume lag", "primary_change": "policy", "online_com_guard": True}
    assert runner.run_trial(directory, "parent", "eval_b_hold", **kwargs) == 1
    assert reconstruct(directory).baseline == {
        "b_hold_passed_count": 6,
        "b_hold_pass_rate_pct": 75.0,
        "b_hold_max_palm_p2p_mm": 5,
        "b_hold_max_palm_ori_err_deg": 1.5,
        "b_hold_max_drift_palm_mm": 6,
        "b_hold_t4_resume_palm_err_mm": 55,
        "b_hold_t4_resume_pelvis_err_mm": 18,
    }
    assert runner.run_trial(directory, "cand", "eval_b_hold", policy=candidate, **kwargs) == 0
    report = compare_trials(directory, "cand", "parent", False)
    assert report["verdict"] == "PASS"
    assert report["improvements"]["b_hold_pass_rate_pct"] == 25.0
    assert report["improvements"]["b_hold_max_palm_p2p_mm"] == 3
    assert report["improvements"]["b_hold_t4_resume_palm_err_mm"] == 45
    assert runner.run_trial(directory, "final", "eval_b_hold", mode="final", policy=candidate, **kwargs) == 1
    assert compare_trials(directory, "final", None, True)["verdict"] == "PASS"
    for name, mode in (("parent", "fast"), ("final/parent", "full"), ("final/candidate", "full")):
        data = json.loads((directory / "trials" / name / "b_hold.json").read_text())
        assert data["mode"] == mode and data["online_com_guard"]
    with pytest.raises(ValueError):
        runner.build_commands(job, directory, "eval_b_hold", mode="final", policy=candidate, b_hold_mode="fast")
    with pytest.raises(ValueError):
        runner.build_commands(job, directory, "eval_5d", online_com_guard=True)


def test_b_hold_invalid_exit_or_artifact_is_insufficient(hold_run):
    from s0_dev.cli import _evidence
    from s0_dev.job import sha256

    directory, job, candidate = hold_run
    runner.run_trial(directory, "base", "eval_b_hold", hypothesis="check", primary_change="baseline")
    base = directory / "trials/base"
    trial_path, path = base / "trial.json", base / "b_hold.json"
    trial, report = json.loads(trial_path.read_text()), json.loads(path.read_text())

    def rejected():
        with pytest.raises(ValueError):
            _evidence(job, base, "dev", "parent")

    for command in ("eval_5d", "eval_dex", "train", "export_onnx"):
        dump(trial_path, trial | {"command": command})
        rejected()
    for code in (0, 2, -9, None):
        dump(trial_path, trial | {"exit_code": code, "exit_codes": [code]})
        rejected()
    dump(trial_path, trial)
    path.write_text("{}")
    rejected()
    for change in (
        {"suite": "other"},
        {"feedback_mode": "unknown"},
        {"feedback_mode": "b2"},  # this legacy G1 fixture has no neck encoders
        {"online_com_guard": "false"},
        {"cases": []},
        {"cases": report["cases"][:-1], "passed_count": report["passed_count"] - 1},
        {"latency_skipped": True},
        {"latency": None},
        {"policy_sha256": "bad"},
        {"policy_yaml_sha256": "bad"},
    ):
        dump(path, report | change)
        dump(trial_path, trial | {"artifact_hashes": {path.name: sha256(path)}})
        rejected()
    # A process crashing with exit code 1 after writing an all_passed=True report must be rejected.
    runner.run_trial(directory, "cand", "eval_b_hold", policy=candidate, hypothesis="ok", primary_change="policy")
    cand_dir = directory / "trials/cand"
    cand_trial = json.loads((cand_dir / "trial.json").read_text())
    dump(cand_dir / "trial.json", cand_trial | {"exit_code": 1, "exit_codes": [1]})
    with pytest.raises(ValueError):
        _evidence(job, cand_dir, "dev", "candidate")
    dump(trial_path, trial)
    path.write_text("{")
    dump(trial_path, trial | {"artifact_hashes": {path.name: sha256(path)}})
    rejected()
    path.unlink()
    rejected()
