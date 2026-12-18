"""Offline comparison of unmodified evaluator reports. All declared targets are required."""

import json
from collections import Counter
from itertools import product
from pathlib import Path

from .job import HIGHER, DevJob, manifest_records, number, policy_model, sha256


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _count(value):
    _require(type(value) is int and value > 0, "Missing or empty clip count")
    return value


REQUIRED_5D_GATES = {
    "completion_pct",
    "mean_body_pos_err_mm",
    "stillness_slip_mm_s",
    "latency_20ms_completion_pct",
    "torque_sat_pct",
    "self_collision_pct",
    "all_passed",
}
REQUIRED_DEX_GATES = {
    "hand_empty_completed",
    "hand_obj_completed",
    "hand_empty_z_droop_le_5mm",
    "hand_obj_z_droop_le_8mm",
    "hand_empty_ori_le_1_5deg",
    "hand_empty_jitter_le_3mm",
    "paired_runs_valid_and_completed",
    "paired_arrival_hand_vs_bare_ok",
    "paired_arrival_obj_vs_bare_ok",
    "wrench_hand_empty_100pct",
    "wrench_hand_empty_recovery_le_10mm",
    "wrench_hand_empty_slip_le_5mm",
    "wrench_hand_obj_100pct",
    "wrench_hand_obj_recovery_le_12mm",
    "wrench_hand_obj_slip_le_5mm",
    "hand_envelope_self_coll_0pct",
    "all_passed",
}


def _gates(gates, required: set[str]):
    _require(isinstance(gates, dict), "Missing gate dictionary")
    missing = required - gates.keys()
    _require(not missing, f"Incomplete hard gate evidence: missing {sorted(missing)}")
    for key, value in gates.items():
        _require(type(value) is bool, f"Non-boolean gate value for {key}")
    expected_all = all(value for key, value in gates.items() if key != "all_passed")
    _require(gates["all_passed"] is expected_all, "Inconsistent all_passed gate summary")
    return gates["all_passed"]


def _control_identity(job: DevJob, container: dict):
    keys = ("pd_source", "effort_source", "neck_mode")
    has_any = any(k in container for k in keys)
    if job.robot == "unitree_g1_plus" or has_any:
        for k in keys:
            _require(k in container and isinstance(container[k], str), f"Missing control metadata {k!r}")
        pd_source = container["pd_source"]
        effort_source = container["effort_source"]
        neck_mode = container["neck_mode"]
    else:
        pd_source, effort_source, neck_mode = "policy", "policy", "neutral_pd"
    _require(pd_source in ("policy", "robot"), f"Invalid pd_source {pd_source!r}")
    _require(effort_source in ("policy", "robot"), f"Invalid effort_source {effort_source!r}")
    _require(neck_mode in ("locked", "neutral_pd", "sweep", "step"), f"Invalid neck_mode {neck_mode!r}")
    if job.robot == "unitree_g1_plus":
        expected_aux = [] if neck_mode == "locked" else ["neck_pitch_joint", "neck_yaw_joint"]
        _require("auxiliary_joint_names" in container, "Missing auxiliary_joint_names on unitree_g1_plus report")
        _require(list(container["auxiliary_joint_names"]) == expected_aux, "Inconsistent auxiliary_joint_names for neck_mode")
        if pd_source == "robot":
            _require("kp" in container and "kd" in container, "Missing kp/kd on unitree_g1_plus robot-PD report")
        if effort_source == "robot":
            _require("effort_limit" in container, "Missing effort_limit on unitree_g1_plus robot-effort report")
    if pd_source == "robot" and ("kp" in container or "kd" in container):
        from s0_assets.registry import get_robot_spec
        spec = get_robot_spec(job.robot)
        _require("kp" in container and "kd" in container, "Partial PD metadata: both kp and kd are required")
        _require(
            len(container["kp"]) == spec.num_joints
            and len(container["kd"]) == spec.num_joints
            and all(abs(float(a) - float(b)) <= 1e-4 for a, b in zip(container["kp"], spec.kp_list(), strict=True))
            and all(abs(float(a) - float(b)) <= 1e-4 for a, b in zip(container["kd"], spec.kd_list(), strict=True)),
            "Resolved PD gains do not match robot spec for pd_source='robot'",
        )
    if effort_source == "robot" and "effort_limit" in container:
        from s0_assets.registry import get_robot_spec
        spec = get_robot_spec(job.robot)
        _require(
            len(container["effort_limit"]) == spec.num_joints
            and all(abs(float(a) - float(b)) <= 1e-4 for a, b in zip(container["effort_limit"], spec.effort_limit_list(), strict=True)),
            "Resolved effort limits do not match robot spec for effort_source='robot'",
        )
    return (pd_source, effort_source, neck_mode)


def _identity(job, report):
    _require(report["robot"] == job.robot, "Robot mismatch")
    _require(
        report["closed_chain"] is job.closed_chain and (job.robot != "agibot_a3" or job.closed_chain),
        "Wrong closed_chain",
    )


def _benchmark(job, report, mode, parent, expected_checkpoints=None):
    _identity(job, report)
    role = "dev" if mode == "dev" else "heldout"
    manifest = job.manifest(mode)
    _require(
        Path(report["manifest"]).resolve() == manifest and report["split"] == "eval", f"Wrong {mode} manifest or split"
    )
    proxy = report["fast_proxy"]
    _require(type(proxy) is bool and not (mode == "final" and proxy), "Invalid fast_proxy")
    _require(report["eval_5d"] is True, "Full 5D metrics required")
    row = report["checkpoints"][0]
    backend = "mujoco_sim2sim_closed_chain" if job.closed_chain else "mujoco_sim2sim"
    _require(row["robot"] == job.robot and row["backend"] == backend, "Wrong checkpoint backend or robot")
    checkpoint = Path(row["checkpoint"]).resolve()
    _require(checkpoint.suffix in (".yaml", ".yml", ".onnx"), "Expected a deployment bundle")
    parent_paths = {job.parent_policy["yaml_path"], job.parent_policy["onnx_path"]}
    if parent:
        _require(str(checkpoint) in parent_paths, "Wrong parent policy")
    else:
        _require(str(checkpoint) not in parent_paths, "Candidate 5D report names the parent checkpoint")
        if expected_checkpoints is not None:
            _require(str(checkpoint) in expected_checkpoints, "Candidate 5D checkpoint does not match recorded bundle")
    subsets = row["per_subset"]
    counts = {key: _count(values["num_clips"]) for key, values in subsets.items()}
    _require(counts, "Empty benchmark")
    if not proxy:
        _, rows = manifest_records(manifest, role=role)
        expected = Counter(r.get("subset") or r.get("clip_source") or Path(r["path"]).parent.name for r in rows)
        _require(counts == expected, "Incomplete benchmark coverage")
    for name, sub in subsets.items():
        number(sub["completion_pct"], name)
        number(sub["body_pos_err_mm"], name)
    metrics = {
        key: number(row[key], key)
        for key in (
            "mean_completion_pct",
            "mean_body_pos_err_mm",
            "action_rate_rms",
            "tier1_stillness_slip_mm_s",
            "torque_sat_pct",
            "self_collision_pct",
        )
    }
    if "hf_action_energy_pct" in row and row["hf_action_energy_pct"] is not None:
        metrics["hf_action_energy_pct"] = number(row["hf_action_energy_pct"], "hf_action_energy_pct")
    if "lafan1" in subsets:
        metrics["lafan1_completion_pct"] = subsets["lafan1"]["completion_pct"]
    latency = row["latency_sweep"]["20ms"]
    metrics["latency_20ms_completion_pct"] = number(latency["completion_pct"], "20ms")
    synth = job.manifest(mode, synth=True)
    synth_count = None
    if synth or "agent_synth" in row:
        data = row["agent_synth"]
        synth_count = _count(data["n_clips"])
        if synth:
            _require(synth_count == len(manifest_records(synth, role=role)[1]), "Incomplete synthetic coverage")
        for key in ("completion_pct", "kp_pos_err_mm"):
            metrics["agent_synth_" + key] = number(data[key], key)
    required_gates = set(REQUIRED_5D_GATES)
    if "lafan1" in subsets:
        required_gates.add("lafan1_completion_pct")
    control_id = _control_identity(job, row)
    identity = (proxy, counts, synth_count, row.get("hand"), number(latency["effective_ms"], "effective_ms"), control_id)
    return identity, metrics, _gates(row["hard_gates"], required_gates)


def _dex(job, report, mode, parent, expected_checkpoints=None):
    _identity(job, report)
    role = "dev" if mode == "dev" else "heldout"
    _require(report.get("fast_proxy", False) is False, "Dex proxy report")
    raw_policy = report.get("policy")
    _require(isinstance(raw_policy, str) and bool(raw_policy.strip()), "Missing Dex policy identity")
    checkpoint = Path(raw_policy).resolve()
    parent_paths = {job.parent_policy["yaml_path"], job.parent_policy["onnx_path"]}
    if parent:
        _require(str(checkpoint) in parent_paths, "Wrong parent Dex policy")
    else:
        _require(str(checkpoint) not in parent_paths, "Candidate Dex report names the parent policy")
        if expected_checkpoints is not None:
            _require(str(checkpoint) in expected_checkpoints, "Candidate Dex policy does not match recorded bundle")
    hand = report["hand"]
    payload = number(report["object_payload_kg"], "object_payload_kg")
    paired = report["scenario_b_paired_arrival"]
    ids = None
    metrics = {}
    for condition in ("bare_wrist", "hand_empty", "hand_plus_obj"):
        row = paired["conditions"][condition]
        clips = sorted(c["name"] for c in row["per_clip"])
        _require(len(clips) == len(set(clips)) == _count(row["num_clips"]), "Incomplete Dex clips")
        _require(ids is None or ids == clips, "Unpaired Dex conditions")
        ids = clips
        number(row["completion_pct"], condition)
        metrics[condition + "_25mm_pct"] = number(row["on_time_arrival_25mm_pct"], condition)
        if condition == "hand_empty" and "mean_world_palm_err_mm" in row and row["mean_world_palm_err_mm"] is not None:
            metrics["hand_empty_world_palm_err_mm"] = number(row["mean_world_palm_err_mm"], "hand_empty_world_palm_err_mm")
        if condition == "bare_wrist":
            continue
        reach = report["scenario_a_reach_hold"][condition]
        wrench = report["scenario_c_wrench"][condition]
        _require(type(reach["completed"]) is bool, "Invalid reach result")
        droop_val = number(reach.get("palm_z_droop_max_abs_mm", reach.get("palm_z_droop_mm")), "droop")
        if condition == "hand_empty":
            metrics["hand_empty_z_droop_max_abs_mm"] = droop_val
        for section, keys in (
            (reach, ("wrist_ori_err_deg", "palm_jitter_p2p_mm", "hand_envelope_coll_pct")),
            (row, ("mean_hand_envelope_coll_pct",)),
            (
                wrench,
                (
                    "completion_pct",
                    "mean_recovery_palm_err_mm",
                    "max_stance_foot_slip_mm",
                    "mean_hand_envelope_coll_pct",
                ),
            ),
        ):
            for key in keys:
                number(section[key], key)
    if synth := job.manifest(mode, synth=True):
        expected = sorted(Path(r["path"]).stem for r in manifest_records(synth, role=role)[1])
        _require(ids == expected, "Wrong Dex split or clip IDs")
    elif mode == "final":
        raise ValueError("Final Dex requires heldout_synth_manifest")
    number(paired["paired_delta_hand_vs_bare_arrival_25mm_pp"], "hand delta")
    delta = "paired_delta_obj_vs_bare_arrival_25mm_pp"
    metrics[delta] = number(paired[delta], delta)
    control_id = _control_identity(job, report)
    return (hand["name"], hand["spec_sha256"], payload, ids, control_id), metrics, _gates(report["dex_gates"], REQUIRED_DEX_GATES)


B_HOLD_FAST_SCENARIOS = (
    "init_26s",
    "t2_single_reach_15s",
    "t3_lean25_biman_15s",
    "t4_full_t10_crouch_15s",
)
B_HOLD_FULL_SCENARIOS = B_HOLD_FAST_SCENARIOS + ("long_60s_hold",)
B_HOLD_PATHS = ("web_idle", "hw_timeout_hold")
B_HOLD_FULL_CONDITIONS = ("none", "dex3_1", "dex3_1_load05kg")


def _b_hold(job, report, mode, parent, expected_checkpoints=None):
    _require(isinstance(report, dict) and report.get("suite") == "B-Hold", "Invalid B-Hold report")
    _require(report["robot"] == job.robot and job.robot in ("unitree_g1", "unitree_g1_plus") and not job.closed_chain, "Wrong B-Hold robot")
    suite_mode = report["mode"]
    _require(suite_mode in ("fast", "full") and (mode != "final" or suite_mode == "full"), "Wrong B-Hold mode")
    # Reports predating sensor-only control always used simulator feedback.
    feedback = report.get("feedback_mode", "b0")
    _require(feedback in ("b0", "b1", "b2"), "Unknown B-Hold feedback mode")
    _require(type(report.get("online_com_guard")) is bool, "Invalid B-Hold CoM guard")
    policy = Path(report["policy_yaml"]).resolve()
    _require((str(policy) == job.parent_policy["yaml_path"]) == parent, "Wrong B-Hold policy")
    if expected_checkpoints is not None:
        _require(str(policy) in expected_checkpoints, "Unrecorded B-Hold policy")
    model = policy_model(policy, job.robot, allow_cross_robot=job.allow_cross_robot or report.get("cross_robot_eval") is True)
    if expected_checkpoints is not None:
        _require(str(model) in expected_checkpoints, "Unrecorded B-Hold model")
    _require(
        report.get("policy_yaml_sha256") == sha256(policy) and report.get("policy_sha256") == sha256(model),
        "B-Hold policy hash mismatch",
    )
    cases = report.get("cases")
    _require(isinstance(cases, list) and cases, "Missing B-Hold cases")
    ids = [(r["scenario"], r["condition"], r["hold_path"], r["seed"]) for r in cases]
    expected_ids = set(
        product(
            B_HOLD_FULL_SCENARIOS if suite_mode == "full" else B_HOLD_FAST_SCENARIOS,
            B_HOLD_FULL_CONDITIONS if suite_mode == "full" else ("dex3_1",),
            B_HOLD_PATHS,
            (0, 1, 2) if suite_mode == "full" else (0,),
        )
    )
    _require(len(set(ids)) == len(ids) == len(expected_ids) and set(ids) == expected_ids, "Incomplete B-Hold case matrix")
    for r in cases:
        _require(type(r.get("passed")) is bool, "Invalid B-Hold case verdict")
        gates = r.get("gates")
        _require(isinstance(gates, dict) and "all_passed" in gates, "Missing B-Hold case gates")
        _require(all(type(v) is bool for v in gates.values()), "Non-boolean B-Hold case gate")
        expected_case = all(v for k, v in gates.items() if k != "all_passed")
        _require(gates["all_passed"] is expected_case and r["passed"] is expected_case, "Inconsistent B-Hold case gates")
    passed = sum(r["passed"] for r in cases)
    cases_all_passed = passed == len(cases)
    _require(passed == report.get("passed_count"), "Invalid B-Hold passed_count")
    if "cases_all_passed" in report:
        _require(report["cases_all_passed"] is cases_all_passed, "Inconsistent B-Hold cases_all_passed")
    _require(report.get("latency_skipped") is False, "B-Hold latency cannot be skipped")
    latency = report.get("latency")
    _require(isinstance(latency, dict), "Missing B-Hold latency report")
    p95 = number(latency["p95_ms"], "p95_ms")
    p99 = number(latency["p99_ms"], "p99_ms")
    lat_p95_ok = latency.get("passed_p95_lt_10ms")
    lat_p99_ok = latency.get("passed_p99_lt_20ms")
    _require(lat_p95_ok is (p95 < 10) and lat_p99_ok is (p99 < 20), "Inconsistent B-Hold latency gates")
    expected_all = cases_all_passed and lat_p95_ok and lat_p99_ok
    _require(report.get("all_passed") is expected_all, "Inconsistent B-Hold all_passed summary")
    metrics = {"b_hold_passed_count": passed, "b_hold_pass_rate_pct": 100 * passed / len(cases)}
    t4 = [r for r in cases if r["scenario"] == "t4_full_t10_crouch_15s"]
    for key, field, rows in (
        ("max_palm_p2p_mm", "tail5s_palm_p2p_mm", cases),
        ("max_palm_ori_err_deg", "final_palm_ori_err_deg", cases),
        ("max_drift_palm_mm", "drift_palm_mm", cases),
        ("t4_resume_palm_err_mm", "resume_1s_palm_err_mm", t4),
        ("t4_resume_pelvis_err_mm", "resume_1s_pelvis_err_mm", t4),
    ):
        # Failed approaches may have no hold/resume measurements. Never turn null into zero.
        values = [number(r[field], field) for r in rows if r[field] is not None]
        if values:
            metrics["b_hold_" + key] = max(values)
    control_id = _control_identity(job, report)
    if feedback != "b0":
        _require(job.robot == "unitree_g1_plus" and control_id[2] != "locked"
                 and not report.get("cross_robot_eval"), "B1/B2 require native G1+ and neck encoders")
    return (suite_mode, feedback, report["online_com_guard"], sorted(ids), control_id), metrics, expected_all


def baseline_metrics(job: DevJob, directory: Path) -> dict:
    """Capture available parent evidence even if no candidate has run yet."""
    metrics = {}
    for filename, extract in (("benchmark.json", _benchmark), ("dex.json", _dex), ("b_hold.json", _b_hold)):
        path = directory / filename
        if path.is_file():
            _, values, _ = extract(job, json.loads(path.read_text()), "dev", True)
            metrics.update(values)
    return metrics


def compare(
    job: DevJob,
    parent_5d=None,
    candidate_5d=None,
    *,
    parent_dex=None,
    candidate_dex=None,
    parent_b_hold=None,
    candidate_b_hold=None,
    final=False,
    candidate_bundle=None,
) -> dict:
    mode = "final" if final else "dev"
    baseline, candidate, failures = {}, {}, []
    report = {"mode": mode, "robot": job.robot, "baseline": baseline, "candidate": candidate}
    expected_cand = {str(Path(p).resolve()) for p in candidate_bundle} if candidate_bundle else None
    try:
        for label, extract, left, right in (
            ("5D", _benchmark, parent_5d, candidate_5d),
            ("Dex", _dex, parent_dex, candidate_dex),
            ("B-Hold", _b_hold, parent_b_hold, candidate_b_hold),
        ):
            if left is None and right is None:
                continue
            _require(left is not None and right is not None, f"Missing {label} pair")
            a, b, _ = extract(job, json.loads(Path(left).read_text()), mode, True)
            c, d, passed = extract(job, json.loads(Path(right).read_text()), mode, False, expected_cand)
            _require(a == c and b.keys() == d.keys(), f"Incomparable {label} conditions or coverage")
            baseline.update(b)
            candidate.update(d)
            if not passed:
                failures.append(f"{label} hard gates failed")
        _require(candidate, "No evaluation reports")
        for values in job.gates.values():
            missing = values.keys() - candidate.keys()
            _require(not missing, f"Missing required metrics {sorted(missing)}")
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, OverflowError) as exc:
        return {**report, "verdict": "INSUFFICIENT_EVIDENCE", "reasons": [str(exc)]}

    delta = {k: round((v - baseline[k]) * (1 if k in HIGHER else -1), 10) for k, v in candidate.items()}
    report["improvements"] = delta
    tolerances = {
        "mean_completion_pct": 0.5,
        "lafan1_completion_pct": 1.5,
        "mean_body_pos_err_mm": 1.0,
        "bare_wrist_25mm_pct": 2.0,
    }
    tolerances.update(job.gates.get("tolerances", {}))
    for name, tolerance in tolerances.items():
        if name in delta and delta[name] < -tolerance:
            failures.append(f"{name} regression exceeds {tolerance}")
    floors = {"hand_plus_obj_25mm_pct": 60.0} if job.robot == "agibot_a3" else {}
    floors.update(job.gates.get("floors", {}))
    for name, floor in floors.items():
        if name in candidate and candidate[name] < floor:
            failures.append(f"{name} below {floor}")
    for name, ceiling in job.gates.get("ceilings", {}).items():
        if candidate[name] > ceiling:
            failures.append(f"{name} above {ceiling}")
    if candidate.get("agent_synth_completion_pct", 100) != 100:
        failures.append("agent_synth_completion_pct must equal 100")
    misses = [f"{k} improvement below {v}" for k, v in job.gates.get("targets", {}).items() if delta[k] < v]
    if job.task_type == "diagnose":
        misses.append("Diagnosis cannot promote a candidate")
    verdict = "REJECT" if failures else "KEEP_PARENT" if misses else "PASS"
    return {**report, "verdict": verdict, "reasons": failures or misses}


def write_report(directory: Path, report: dict) -> None:
    (directory / "compare_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = [
        f"# {report['mode']} comparison — {report['verdict']}",
        "",
        *(f"- {reason}" for reason in report["reasons"]),
        "",
        "| Metric | Parent | Candidate |",
        "|---|---:|---:|",
    ]
    for name, value in report["candidate"].items():
        lines.append(f"| {name} | {report['baseline'][name]} | {value} |")
    (directory / "compare_report.md").write_text("\n".join(lines) + "\n")
