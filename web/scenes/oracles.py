"""B-Web-2. Replay calibrated Sparse5 commands against the real ONNX tracker."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from s0_bridge.runtime.sparse5_policy import Sparse5PolicyConfig

from ..recording import digest
from ..registry import ROOT
from ..session import WebSimSession
from .catalog import ALL_SCENES
from .home_floor_crouch_pick import robot_contacts
from .negatives import evaluate_negative_cases

DEFAULT_POLICY = ROOT / "outputs/deploy/unitree_g1_s2_pdcal/policy_s2.yaml"


def _motion(
    seconds,
    *,
    right=None,
    left=None,
    closed=False,
    wait=0,
    pitch=0,
    left_pitch=None,
    pelvis=None,
    lean=None,
    step=None,
    frame="O",
):
    """Palm paths are expressed in the observation frame of each command."""
    hands = {}
    for side, path, angle in (
        ("right", right, pitch),
        ("left", left, pitch if left_pitch is None else left_pitch),
    ):
        if path is None:
            continue
        points = path if isinstance(path[0], list) else [path]
        orientation = "inward"
        if angle:
            orientation = (
                Rotation.from_euler("xyz", [0, angle, 0], degrees=True).as_quat(scalar_first=True).tolist()
            )
        hands[side] = {
            "frame": frame,
            "grip": "closed" if closed else "open",
            "grip_at": "start",
            "waypoints": [{"pos": p, "orientation": orientation} for p in points],
        }
    command = {"duration_s": seconds, "wait_s": wait, "hands": hands}
    if pelvis is not None:
        command["pelvis_z"] = pelvis
    if lean is not None:
        command["torso_rpy_deg"] = [0, lean, 0]
    if step is not None:
        command["base_move"] = {"target_xy": [0, step], "turn_deg": 0}
    return command


def _pick(x, y, z):
    return [
        _motion(1.4, right=[[0.16, -0.24, 0.94], [x, y, 0.97]]),
        _motion(0.65, right=[x, y, z]),
        _motion(0.4, right=[x, y, z], closed=True),
    ]


def _crate(x, y, z, seconds, **options):
    return _motion(seconds, right=[x, -y, z], left=[x, y, z], closed=True, **options)


def _commands(scene_id):
    match scene_id:
        case "empty_sandbox":
            return [_motion(1.2, right=[0.30, -0.18, 0.96], wait=1.4)]
        case "desk_can_to_basket":
            return [
                *_pick(0.43, -0.205, 0.79),
                _motion(1.0, right=[[0.43, -0.205 + 0.04, 0.985], [0.48, 0.115, 0.93]], closed=True),
                _motion(0.55, right=[0.48, 0.115, 1.04], wait=1.25),
            ]
        case "kitchen_drawer_open_pick":
            return [
                _motion(
                    1.4,
                    right=[0.19, -0.24, 0.93],
                    left=[[0.18, 0.2, 0.92], [0.43, 0.16, 0.93]],
                    left_pitch=60,
                    closed=True,
                ),
                _motion(0.7, left=[0.43, 0.16, 0.71], pitch=60, closed=True),
                _motion(0.75, left=[0.17, 0.16, 0.71], pitch=60, closed=True),
                _motion(0.6, left=[0.17, 0.21, 0.96], pitch=60, closed=True, wait=0.3),
                _motion(0.95, right=[[0.4, -0.18, 0.86], [0.4, -0.18, 0.76]]),
                _motion(0.4, right=[0.4, -0.18, 0.76], closed=True),
                _motion(0.9, right=[[0.4 + 0.04, -0.18, 0.98], [0.61, -0.18, 0.96]], closed=True, lean=23),
                _motion(0.6, right=[0.42, -0.24, 1.03], wait=4.0),
            ]
        case "kitchen_fridge_door":
            return [
                _motion(1.5, left=[[0.31, 0.43, 0.9], [0.4, 0.45, 0.9]], pitch=20, closed=True),
                _motion(0.6, left=[0.4, 0.29, 0.9], pitch=20, closed=True),
                _motion(0.56, left=[[0.26, 0.24, 0.9], [-0.08, 0.18, 0.9]], pitch=20, closed=True),
                _motion(0.8, left=[0.16, 0.40, 0.9], wait=2.5),
            ]
        case "retail_shelf_carry_place":
            return [
                *_pick(0.43, -0.205, 0.8),
                _motion(0.6, right=[0.43, -0.205, 0.98], closed=True),
                _motion(1.5, step=0.55),
                _motion(1.5, step=0.55),
                _motion(0.75, right=[0.41, 0.13, 1.02], closed=True),
                _motion(0.6, right=[0.41, 0.1, 1.1], wait=1.5),
            ]
        case "home_floor_crouch_pick":
            return [
                _motion(
                    1.6, right=[[0.32, -0.29, 0.59], [0.34, -0.21, 0.36]], pelvis=0.55, lean=29, pitch=30
                ),
                _motion(0.4, right=[0.34, -0.21, 0.36], closed=True, pelvis=0.55, lean=29, pitch=30),
                _motion(1.5, right=[0.41, -0.25, 1.0], closed=True, pelvis=0.76),
                _motion(1.0, right=[0.45, 0.2, 0.99], closed=True),
                _motion(0.6, right=[0.45, 0.2 - 0.07, 1.1], wait=1.5),
            ]
        case "factory_bimanual_box":
            # Brace below the lid and maintain the squeeze relative to the moving pelvis.
            return [
                _crate(0.36, 0.31, 0.78, 1.0),
                _crate(0.43, 0.14, 0.77, 0.7),
                _crate(0.43, 0.14, 0.95, 0.55),
                _crate(0.43, 0.14, 0.17, 2.4, step=0.82, frame="pelvis"),
                _crate(0.43, 0.35, 0.94, 0.6, wait=1.0),
            ]
        case "office_tidy_composite":
            return [
                *_pick(0.44, -0.22, 0.80),
                _motion(1.0, right=[[0.44, -0.22 + 0.04, 0.94], [0.46, 0.0, 0.80]], closed=True),
                _motion(0.55, right=[0.46, -0.05, 1.03], wait=0.4),
                _motion(1.4, left=[[0.18, 0.32, 1.03], [0.47, 0.33, 1.03]], closed=True),
                _motion(1.0, left=[[0.45, 0.32, 0.91], [0.34, 0.32, 0.77]], closed=True),
                _motion(0.7, left=[0.2, 0.32, 0.99]),
            ]
        case _:
            raise KeyError(scene_id)


def run_scene_oracle(
    scene_id,
    *,
    robot="unitree_g1",
    hand_id="dex3_1",
    policy_yaml=DEFAULT_POLICY,
    seed=0,
    unpaused_idle_ticks: int = 0,
    legacy_dex3: bool = False,
):
    """Run an entire episode using the same public command path as web agents."""
    if not policy_yaml:
        raise ValueError("B-Web-2 requires a tracker")
    if unpaused_idle_ticks < 0:
        raise ValueError("unpaused_idle_ticks must be nonnegative")
    commands = _commands(scene_id)
    policy_yaml = Path(policy_yaml).expanduser().resolve(strict=True)
    expected_sha = digest(Sparse5PolicyConfig.from_yaml(policy_yaml).model_path)
    with WebSimSession(
        robot=robot, hand_id=hand_id, scene=scene_id, seed=seed, policy_yaml=policy_yaml,
        paused=True, legacy_dex3=legacy_dex3,
    ) as session:
        if session.policy_yaml != policy_yaml or session.tracker_sha256 != expected_sha:
            raise RuntimeError(f"Tracker does not match requested policy {policy_yaml}")

        def idle():
            # Advance virtual time on the sole simulation writer, independent of wall time.
            worst = 0.0
            for _ in range(unpaused_idle_ticks):
                session._idle()
                qv = session.data.qvel[session.body.v]
                worst = max(worst, float(np.sqrt(np.mean(qv**2))))
                if session.fell:
                    break
            return worst

        cases = {"untouched": session.finish()["verifier"]["passed"]}
        # Stop points before delivery, including each composite's first subgoal.
        checkpoint = {
            "kitchen_drawer_open_pick": (4, "drawer_only"),
            "office_tidy_composite": (5, "mug_only"),
            "kitchen_fridge_door": (2, "partial_pull"),
            "home_floor_crouch_pick": (2, "before_lift"),
        }.get(scene_id, (3, "outside_target"))
        executed = 0
        touched = False
        worst_idle_qv_rms = 0.0
        first_failed_step = None
        for step, command in enumerate(commands, 1):
            receipt = session.execute(command, source="agent", observe=False)
            if receipt["status"] != "ok":
                first_failed_step = step
                break
            executed += 1
            if scene_id == "desk_can_to_basket":
                touched |= bool(robot_contacts(session.model, session.data, session.model.body("can").id))
            if executed == checkpoint[0]:
                cases[checkpoint[1]] = session.finish()["verifier"]["passed"]
            if unpaused_idle_ticks:
                worst_idle_qv_rms = max(worst_idle_qv_rms, session._call(idle))
                if session.fell:
                    first_failed_step = step
                    break
        result = session.finish()
        verifier = result["verifier"]
        if scene_id == "desk_can_to_basket":
            # The original B-Web-0 desk scene checks the final placement only.
            verifier["had_robot_contact"] = touched
        passed = (
            executed == len(commands)
            and not result["fell"]
            and verifier["passed"]
            and verifier.get("had_robot_contact", True)
        )
        return {
            "scene_id": scene_id,
            "robot": robot,
            "hand_id": hand_id,
            "legacy_dex3": legacy_dex3,
            "seed": seed,
            "policy_yaml": str(policy_yaml),
            "tracker_sha256": session.tracker_sha256,
            "unpaused_idle_ticks": unpaused_idle_ticks,
            "idle_ticks": session.idle_ticks,
            "max_idle_pelvis_drift_m": session.idle_pelvis_drift_m,
            "worst_idle_qv_rms": worst_idle_qv_rms,
            # One-based. A final verifier failure is observable only at the last step.
            "first_failed_step": None if passed else first_failed_step or len(commands),
            "sim_time_s": result["sim_time_s"],
            "commands_executed": executed,
            "fell": result["fell"],
            "verifier": verifier,
            "passed": passed,
            "error": receipt.get("message"),
            "negative": evaluate_negative_cases(session, cases),
        }


def run_verifier_negative_suite(scene_id):
    return run_scene_oracle(scene_id)["negative"]


def run_b2_scene_solvability_benchmark(
    policy_yaml=DEFAULT_POLICY,
    *,
    output_json=None,
    unpaused_idle_ticks: int = 0,
    legacy_dex3: bool = False,
    scenes: Sequence[str] | None = None,
):
    available = [s.scene_id for s in ALL_SCENES]
    selected = available if scenes is None else list(scenes)
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(available):
        raise ValueError(f"Expected a nonempty, unique subset of {available}")
    results = {
        name: run_scene_oracle(
            name, policy_yaml=policy_yaml, unpaused_idle_ticks=unpaused_idle_ticks,
            legacy_dex3=legacy_dex3,
        )
        for name in selected
    }
    rows = results.values()
    count = sum(row["passed"] for row in rows)
    negatives = sum(len(row["negative"]["cases"]) for row in rows)
    false_positives = sum(row["negative"]["false_positives"] for row in rows)
    is_full_suite = set(selected) == set(available)
    tracker_shas = sorted({row["tracker_sha256"] for row in rows})
    report = {
        "suite": "B-Web-2" if is_full_suite else "B-Web-2 (subset)",
        "subset_only": not is_full_suite,
        "selected_scenes": list(selected),
        "legacy_dex3": legacy_dex3,
        "expected_scene_count": len(available),
        "policy_yaml": str(Path(policy_yaml).expanduser().resolve()),
        "tracker_sha256": tracker_shas[0] if len(tracker_shas) == 1 else tracker_shas,
        "unpaused_idle_ticks": unpaused_idle_ticks,
        "scenes": results,
        "passed_count": count,
        "falls": sum(row["fell"] for row in rows),
        "negative_cases": negatives,
        "false_positives": false_positives,
        "fpr": false_positives / negatives,
        "all_passed": count == len(results) and false_positives == 0,
        "release_ready": bool(
            is_full_suite and count == len(available) and negatives >= 92 and false_positives == 0
        ),
    }
    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
