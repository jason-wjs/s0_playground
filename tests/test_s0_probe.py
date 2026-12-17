"""The dev probe preserves explicit waits and reports incomplete cases."""

import json
from pathlib import Path

import numpy as np
import pytest

from s0_dev.probe import _play, tail_metrics, validate


@pytest.fixture
def case():
    path = Path(__file__).resolve().parents[1] / "docs/development/examples/g1_crouch.json"
    return json.loads(path.read_text())


def test_dev_only_and_wait_bounds(case):
    validate(case)
    for change in ({"split": "heldout"}, {"control_hz": 25}, {"clock": "paused"}, {"stack_lock": {}}):
        with pytest.raises(ValueError):
            validate(case | change)
    step = case["steps"][0]
    for change in ({"observe_at": 840}, {"idle_ticks": -1}, {"idle_ticks": 1.5}):
        with pytest.raises(ValueError):
            validate(case | {"steps": [step | change]})


def test_tail_excludes_arrival_transient():
    xyz = np.zeros((200, 4, 3))
    xyz[0, 2] = 1
    xyz[-150:, 3, 1] = 0.003 * np.cos(2 * np.pi * 5 * np.arange(150) / 50)
    assert tail_metrics(xyz) == pytest.approx({"palm_peak_hz": 5, "palm_p2p_mm": 6, "pelvis_p2p_mm": 0})


def test_command_wait_and_external_wait_are_distinct(case):
    from web.session import WebSimSession

    case.update(
        initial_idle_ticks=5,
        steps=[
            {"command": {"duration_s": 0.5, "wait_s": 0.2}, "observe_at": 2, "idle_ticks": 150},
            {"command": {"torso_rpy_deg": [0, 80, 0]}, "idle_ticks": 200},
        ],
    )
    with WebSimSession(hand_id="dex3_1", paused=True) as session:
        status, rows = session._call(lambda: _play(session, case))
        assert session.idle_ticks == 155
        assert len(session.frames) == 155 + rows[0]["execute_ticks"]
        assert rows[0]["execute_ticks"] >= 35 and "tail_3s" in rows[0]
        assert status == "rejected" and rows[1]["reason"] == "OUT_OF_RANGE"
        assert rows[1]["idle_ticks"] == 0 and "tail_3s" not in rows[1]


def test_g1_examples_and_split(case):
    validate(case | {"split": "heldout"}, allow_heldout=True)
    with pytest.raises(ValueError):
        validate(case | {"split": "train"}, allow_heldout=True)
    with pytest.raises(ValueError):
        validate(case | {"hand": "dex3_1_load05kg"})
    examples = Path(__file__).resolve().parents[1] / "docs/development/examples"
    for name, count in (("crouch_pocket", 3), ("cross_midline", 6), ("crouch_resume", 2), ("sidestep_carry", 5)):
        example = json.loads((examples / f"g1_{name}.json").read_text())
        validate(example)
        assert len(example["steps"]) == count
        for key in ("policy_onnx_sha256", "policy_yaml_sha256"):
            assert example["stack_lock"][key] == case["stack_lock"][key]
        if name == "crouch_pocket":
            case["steps"][1]["command"]["hands"]["right"]["waypoints"][0]["pos"][0] = 0.28
            assert example == case


def test_probe_layers_and_wrench_cleanup(case, monkeypatch):
    from s0_dev.probe import _summary, _support_margin
    from web.session import WebSimSession

    feet = np.array([[0.0, -0.1], [0.0, 0.1]])
    assert _support_margin(np.zeros(2), feet) == pytest.approx(0.08)
    assert _support_margin(np.array([0.11, 0.18]), feet) == pytest.approx(-0.05)
    case.update(initial_idle_ticks=0, steps=[{"command": {"duration_s": 0.5}, "idle_ticks": 151}])
    with WebSimSession(hand_id="dex3_1", paused=True) as session:
        force = session.data.xfrc_applied[session.model.body("right_wrist_yaw_link").id]
        tick = session._tick
        governor = session.governor

        def loaded(window):
            assert force[2] == pytest.approx(-4.905)
            tick(window)

        monkeypatch.setattr(session, "_tick", loaded)
        status, rows = session._call(lambda: _play(session, case, condition="dex3_1_load05kg"))
        assert status == "completed" and force[2] == 0
        assert session.governor is governor and session._tick is loaded
        row = rows[0]
        for part, xyz in row["arrival_xyz_mm"].items():
            assert np.linalg.norm(xyz) == pytest.approx(row["arrival_mm"][part])
        assert row["hold_metrics"].keys() == {
            "tail_palm_p2p_mm",
            "tail_pelvis_p2p_mm",
            "tail_torso_p2p_deg",
            "tail_qv_rms",
            "tail_peak_freq_hz",
            "growing_oscillation",
            "drift_pelvis_mm",
            "drift_palm_mm",
            "drift_foot_mm",
            "final_palm_pos_err_mm",
            "final_palm_ori_err_deg",
            "z_droop_mm",
        }
        for name in (
            "torque_sat_pct",
            "self_coll_pct",
            "governor_reach_clip_mm",
            "governor_slew_mm",
            "com_support_margin_m",
        ):
            assert np.isfinite(row[name]) and _summary(rows)[name] == pytest.approx(row[name])


@pytest.mark.parametrize("override", [True, False])
def test_fixed_reference_cli(case, tmp_path, monkeypatch, capsys, override):
    import sys

    from s0_dev.cli import main
    from web import session as web_session

    real = web_session.WebSimSession
    windows = []

    def make_session(**kwargs):
        assert kwargs.pop("hand_id") == "none"
        kwargs.pop("policy_yaml")
        session = real(hand_id="none", **kwargs)
        tick = session._tick

        def record(window):
            assert not session.governor.governor.cfg.enable_drift_feedback
            windows.append((window[:, 0, 0].copy(), session.grip["right"]))
            tick(window)

        session._tick = record
        return session

    monkeypatch.setattr(web_session, "WebSimSession", make_session)
    ref = tmp_path / "trace.npz"
    pos = np.zeros((6, 6, 3))
    pos[:, 0, 0] = np.arange(6) * 0.001
    quat = np.zeros((6, 6, 4))
    quat[..., 0] = 1
    np.savez(ref, sparse5_ref_pos=pos, sparse5_ref_quat=quat, idle_ticks=[1, 1, 1, 2, 2, 2])
    case.update(initial_idle_ticks=1, grip_events=[{"tick": 2, "side": "right", "grip": "power"}])
    path, out = tmp_path / "case.json", tmp_path / "out" / "report.json"
    argv = [
        "s0-dev",
        "probe",
        str(path),
        "--policy",
        "mock.yaml",
        "--candidate",
        "--condition",
        "none",
        "--no-drift-feedback",
        "--out",
        str(out),
    ]
    if override:
        argv.extend(["--fixed-ref-npz", str(ref)])
    else:
        case.pop("steps")
        case.update(
            mode="fixed_ref", ref_npz=ref.name, eval_slices=[{"start_tick": 1, "end_tick": 3, "idle_ticks": 1}]
        )
    path.write_text(json.dumps(case))
    monkeypatch.setattr(sys, "argv", argv)
    assert main() == 0
    report = json.loads(out.read_text())
    assert report == json.loads(capsys.readouterr().out)
    assert report["mode"] == "fixed_ref" and report["condition"] == "none" and report["no_drift_feedback"]
    assert report["steps"][0]["execute_ticks"] == 2 and report["steps"][0]["idle_ticks"] == 1
    assert len(windows) == (6 if override else 4)
    assert windows[1][0] == pytest.approx([0.001] + [0.002] * 10)
    assert windows[2][1] == "power" and windows[1][1] == "open"
    assert windows[3][0] == pytest.approx([0.003] * 11)


def test_fixed_slice_preserves_internal_recorded_idle_boundary(case, tmp_path):
    from types import SimpleNamespace

    from s0_dev.probe import _fixed_plan

    ref = tmp_path / "two_cmds.npz"
    pos = np.zeros((6, 6, 3))
    pos[:, 0, 0] = np.arange(6) * 0.001
    quat = np.zeros((6, 6, 4))
    quat[..., 0] = 1
    # Cmd1: ticks 0..2, idle tick 2 (idle_ticks increments at tick 2), Cmd2: ticks 3..5
    np.savez(ref, sparse5_ref_pos=pos, sparse5_ref_quat=quat, idle_ticks=[0, 0, 1, 1, 1, 1])
    case.pop("steps")
    case.update(mode="fixed_ref", eval_slices=[{"start_tick": 0, "end_tick": 5, "idle_ticks": 0}])
    _, advance = _fixed_plan(case, ref)
    seen = []
    sess = SimpleNamespace(window=2, grip={}, _tick=lambda w: seen.append(w[:, 0, 0].copy()))
    for t in range(5):
        advance(sess, t)
    # Tick 2 is recorded idle, so its window must stay at [2, 2, 2], never previewing tick 3/4.
    assert seen[2] == pytest.approx([0.002, 0.002, 0.002])
    # Tick 0 belongs to Cmd1 [0, 2), so its window caps at tick 1.
    assert seen[0] == pytest.approx([0.0, 0.001, 0.001])


def test_support_margin_excludes_airborne_ankle():
    from s0_dev.probe import _support_margin

    # Left foot grounded at (0, 0.1, 0.037), right foot lifted at (0, -0.3, 0.15)
    feet = np.array([[0.0, 0.1, 0.037], [0.0, -0.3, 0.15]])
    # COM at (0, -0.1) is between ankles in XY, but outside grounded left-foot box [0.06, 0.14].
    assert _support_margin(np.array([0.0, -0.1]), feet) < 0.0
    # COM right over grounded left ankle has positive margin.
    assert _support_margin(np.array([0.0, 0.1]), feet) > 0.0
