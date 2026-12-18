import hashlib
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from s0_dev import explore

POLICY = Path(__file__).resolve().parents[1] / "outputs/deploy/unitree_g1_s2_v5/policy_s2.yaml"


def test_frozen_disjoint_grids():
    grids = {split: explore.build_cases(split) for split in ("dev", "heldout")}
    expected = {
        "dev": ((20, 20, 8, 8), "817ac47179b5bc3fcb1ea944295bd21cad2ef1b6be73ec48de9b22b9ba97bd1d"),
        "heldout": ((12, 12, 6, 6), "bd79bb2eebcc3fca288ad496b93b56893f67499e3e4b6c49b8f9d745722eb686"),
    }
    for split, cases in grids.items():
        counts, digest = expected[split]
        assert all(c.split == split for c in cases)
        assert Counter(c.slice for c in cases) == dict(zip(explore.SLICES, counts, strict=True))
        # Lock order, DSL, loads and seeds, including variations within each slice.
        payload = json.dumps([asdict(c) for c in cases], sort_keys=True)
        assert hashlib.sha256(payload.encode()).hexdigest() == digest

    all_cases = grids["dev"] + grids["heldout"]
    assert len({c.id for c in all_cases}) == len({c.seed for c in all_cases}) == 92
    # Ignore split, seed, condition and ID so even an unloaded copy would count as leakage.
    assert len({json.dumps((c.setup, c.command), sort_keys=True) for c in all_cases}) == 92
    assert {c.seed for c in grids["heldout"]} == {
        base + i for base, n in ((100, 12), (200, 12), (300, 6), (400, 6)) for i in range(1, n + 1)
    }
    assert all(c.condition == "dex3_1" for c in grids["dev"])
    assert Counter(c.slice for c in grids["heldout"] if c.condition == explore.LOADED) == {
        "cross_midline": 4,
        "low_crouch": 3,
    }


@pytest.mark.parametrize("split", ["dev", "heldout"])
def test_posture_and_timing(split):
    for c in explore.build_cases(split):
        cmd = c.command
        if c.slice in ("cross_midline", "low_crouch"):
            assert c.idle_ticks == 250 and cmd["wait_s"] == 0.25
            (side,) = c.active_sides
            sign = 1 if side == "right" else -1
            hand = cmd["hands"][side]
            waypoint = hand["waypoints"][0]
            roll, _, yaw = cmd["torso_rpy_deg"]
            if c.slice == "cross_midline":
                assert cmd["duration_s"] == 1.45 and hand["grip"] == "power"
                assert sign * waypoint["pos"][1] > 0 and sign * yaw > 0
            else:
                assert sign * roll >= 0 and sign * waypoint["pos"][1] < 0
                assert waypoint["orientation"]["normal"] == [0, sign, 0]
                assert waypoint["orientation"]["fingers"][2] < 0
        else:
            assert c.idle_ticks == 150 and c.active_sides == ("left", "right")
            if c.slice == "crouch_resume":
                assert c.setup_ticks == 250 and cmd["torso_rpy_deg"] == [0, 5, 0]
                assert (cmd["duration_s"], cmd["wait_s"], cmd["pelvis_z"]) == (0.8, 0.2, 0.76)
            else:
                assert all(h["frame"] == "pelvis" for h in cmd["hands"].values())


def test_summary_keeps_failures_and_uses_strict_thresholds():
    rows = [
        {"status": status, "arrival_palm_mm": p, "arrival_pelvis_mm": p, "tail_palm_p2p_mm": t}
        for status, p, t in (
            ("completed", 25, 5),
            ("completed", 35, 10),
            ("completed", 15, 11),
            ("rejected", None, None),
            ("fell", None, None),
            ("non_finite", None, None),
        )
    ]
    assert explore._aggregate(rows) == {
        "total": 6,
        "completed": 3,
        "rejected": 1,
        "fell": 1,
        "non_finite": 1,
        "median_arrival_palm_mm": 25,
        "p90_arrival_palm_mm": 33,
        "median_arrival_pelvis_mm": 25,
        "median_tail_palm_p2p_mm": 10,
        "max_tail_palm_p2p_mm": 11,
        "osc_gt_10mm_count": 1,
        "osc_gt_5mm_count": 2,
        "err_gt_25mm_count": 1,
    }
    assert explore._aggregate(rows[3:])["p90_arrival_palm_mm"] is None
    # Non-finite measurements must normalize to None so strict JSON serialization never fails.
    bad = [
        {"status": "non_finite", "arrival_palm_mm": float("nan"), "arrival_pelvis_mm": float("inf"), "tail_palm_p2p_mm": float("-inf")},
        {"status": "completed", "arrival_palm_mm": 12.0, "arrival_pelvis_mm": 8.0, "tail_palm_p2p_mm": 2.0},
    ]
    agg = explore._aggregate(bad)
    json.dumps(agg, allow_nan=False)
    assert agg["median_arrival_palm_mm"] == 12.0 and agg["max_tail_palm_p2p_mm"] == 2.0


@pytest.mark.parametrize("kind", ["rejected", "fell", "non_finite", "exception", "reset_non_finite"])
def test_interrupted_case_restores_wrenches_and_governor(monkeypatch, kind):
    from s0_dev import hold_metrics

    case = next(c for c in explore.build_cases("dev") if c.slice == "long_sidestep")
    case = replace(case, setup=None, condition=explore.LOADED)
    forces = np.zeros((3, 6))
    governor = SimpleNamespace(_clamp_arm_reach=lambda win: win)
    session = SimpleNamespace(
        data=SimpleNamespace(xfrc_applied=forces),
        model=SimpleNamespace(body=lambda name: SimpleNamespace(id=1 if name.startswith("left") else 2)),
        _reset=lambda seed: None,
        governor=governor,
        frames=[],
        fell=False,
        sparse5_ref=np.zeros((6, 7)),
        judge_reference=lambda pose: pose,
        sparse5_meas=np.zeros((6, 7)),
        _palms=lambda poses: poses,
        body=SimpleNamespace(v=[0]),
    )
    if kind == "reset_non_finite":
        def bad_reset(seed):
            session.fell = True
            raise ValueError("non-finite quaternion during reset")

        session._reset = bad_reset
    receipt = {
        "status": "rejected",
        "reason": "UNREACHABLE_WRIST",
        "message": "too far",
        "details": {"t_s": 1},
    }
    session._execute = lambda *args: (
        receipt if kind == "rejected" else {"status": "ok", "cmd_vs_measured": {}}
    )
    monkeypatch.setattr(explore, "_arrival", lambda *args: None)
    monkeypatch.setattr(
        hold_metrics, "_finite", lambda s: not (s.fell and kind in ("non_finite", "reset_non_finite"))
    )

    def interrupt():
        assert forces[:, 2].tolist() == pytest.approx([0, -4.905, -4.905])
        if kind == "exception":
            raise RuntimeError("idle interrupted")
        session.fell = True

    session._idle = interrupt
    if kind == "exception":
        with pytest.raises(RuntimeError, match="idle interrupted"):
            explore._run_case(session, case)
    else:
        row = explore._run_case(session, case)
        expected_status = "non_finite" if kind == "reset_non_finite" else kind
        assert row["status"] == expected_status and row["reason"]
        if kind == "reset_non_finite":
            assert row["governor_reach_clip_mm"] is None and "non-finite" in row["message"]
        if kind == "rejected":
            assert receipt.items() <= row.items()
    assert not forces.any() and session.governor is governor


@pytest.mark.skipif(not POLICY.is_file(), reason="G1 v5 deploy bundle unavailable")
def test_real_web_smoke(monkeypatch, tmp_path):
    # Exercise both loaded wrists on the same real worker and inspect cleanup before each reset.
    cases = [replace(c, condition=explore.LOADED) for c in explore.build_cases("dev")[:2]]
    monkeypatch.setattr(explore, "build_cases", lambda split: cases)
    make_session = explore._session
    sessions = []
    samples = []

    def instrument(*args):
        session = make_session(*args)
        sessions.append(session)
        reset, idle, execute = session._reset, session._idle, session._execute
        forces = session.data.xfrc_applied
        wrists = [session.model.body(f"{side}_wrist_yaw_link").id for side in explore.SIDES]

        def clean_reset(seed):
            assert not forces.any()
            reset(seed)

        def unloaded_motion(*args):
            assert not forces.any()
            return execute(*args)

        def loaded_idle():
            samples.append(forces[wrists, 2].copy())
            idle()

        session._reset, session._execute, session._idle = clean_reset, unloaded_motion, loaded_idle
        return session

    monkeypatch.setattr(explore, "_session", instrument)
    out = tmp_path / "report.json"
    explore.main(
        [
            "--policy",
            str(POLICY),
            "--split",
            "dev",
            "--workers",
            "1",
            "--slices",
            "cross_midline",
            "--out",
            str(out),
        ]
    )
    report = json.loads(out.read_text())
    (session,) = sessions
    assert not session.data.xfrc_applied.any()
    np.testing.assert_allclose(samples, [[0, -4.905]] * 250 + [[-4.905, 0]] * 250)
    assert report["schema"] == "s0.capability_explore.v1" and report["split"] == "dev"
    assert report["policy_onnx_sha256"] == session.tracker_sha256
    assert report["policy_yaml_sha256"] == session.yaml_sha256
    rows = report["cases"]
    assert [r["seed"] for r in rows] == [c.seed for c in cases]
    summary = report["summary"]["overall"]
    assert report["summary"]["per_slice"] == {"cross_midline": summary}
    assert summary["total"] == summary["completed"] == 2
    assert summary["median_arrival_palm_mm"] == pytest.approx(np.mean([r["arrival_palm_mm"] for r in rows]))
    for row in rows:
        for part in ("palm", "pelvis"):
            assert np.linalg.norm(row[f"arrival_{part}_xyz_mm"]) == pytest.approx(row[f"arrival_{part}_mm"])
        for key in (
            *explore._HOLD_FIELDS,
            "torque_sat_pct",
            "self_coll_pct",
            "governor_reach_clip_mm",
            "governor_slew_mm",
        ):
            assert np.isfinite(row[key])
