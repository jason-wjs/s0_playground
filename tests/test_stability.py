"""Counterexamples for G1+ motion stability scoring and the MuJoCo recording path."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from s0_dev.precision_v2 import _session
from s0_dev.stability import _episode, _payload
from s0_dev.stability_cases import FAMILIES, TRANSFER, build_manifest
from s0_dev.stability_metrics import (
    dynamics, failures, load_limits, phase_metrics, slip_mm, tail_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
LIMITS = load_limits(ROOT / "docs/development/stability_limits.json")


def test_geometry_pairing_and_no_shared_mutation():
    seeds = set()
    for name, count in (("smoke", 32), ("dev", 256), ("final", 960), ("transfer", 240)):
        cases = build_manifest(name)
        assert len(cases) == len({r["case_id"] for r in cases}) == count
        current = {r["seed"] for r in cases}
        assert seeds.isdisjoint(current)
        seeds.update(current)
        for family in TRANSFER if name == "transfer" else FAMILIES:
            group = [r for r in cases if r["family"] == family]
            assert {r["load"] for r in group} == set(range(4))
            assert group[0]["stages"] == group[1]["stages"]
            assert group[0]["stages"][0] is not group[1]["stages"][0]


def test_duration_progress_and_invalid_thresholds(tmp_path):
    stage = dict(duration_ratio=1., progress=.92, base_mm=42., yaw_deg=2., torso_deg=2.,
                 has_palm_target=True, palm_mm=25., palm_deg=8.)
    row = dict.fromkeys(LIMITS, 0.)
    row.update(status="completed", stages=[stage], growing=False, collision_ms=0., collision_pct=0.,
               slip_mm=0., settle_s=.12, sat_ms=0.)
    assert not failures(row, LIMITS)
    assert failures({**row, "status":"rejected"}, LIMITS) == ["rejected"]
    assert failures({**row, "status":"missing_reference"}, LIMITS) == ["missing_reference"]
    for key, value, label in (("progress", .89, "base"), ("duration_ratio", 1.4, "timeout"),
                              ("torso_deg", 16, "torso"), ("base_mm", 51, "base"), ("palm_mm", 51, "reach")):
        assert failures({**row, "stages":[{**stage, key:value}]}, LIMITS) == [label]
    for key, value in (("collision_pct", 2.), ("sat_ms", 100.), ("slip_mm", 31.), ("settle_s", None)):
        assert failures({**row, key:value}, LIMITS)
    for limits in ({}, {**LIMITS, "jump_arm":float("inf")}, {**LIMITS, "jump_arm":0}):
        path = tmp_path / "limits.json"
        path.write_text(json.dumps({"thresholds":limits}))
        with pytest.raises(ValueError):
            load_limits(path)


def test_local_spike_sustained_oscillation_and_hold():
    t = np.arange(2500)/500
    qvel = np.zeros((len(t), 31))
    target = np.zeros((250, 29))
    sat = np.zeros_like(qvel, dtype=bool)

    def measure():
        return dynamics(target, qvel, sat, [str(i) for i in range(31)])

    qvel[:, 1] = 2*np.sin(2*np.pi*1.2*t)
    assert all(v <= LIMITS[k] for k, v in measure().items() if k in LIMITS)
    target[121, 16] = .65
    qvel[1200:1300, 16] = 2*np.sin(2*np.pi*13*t[1200:1300])
    qvel[:, 3] = 2.5*np.sin(2*np.pi*5*t)
    qvel[:, 30] = .25*np.sin(2*np.pi*14*t)
    sat[200:250, 5] = True
    sat[250:300, 6] = True
    row = measure()
    assert row["sat_ms"] == 100.
    assert row["jump_arm"] > LIMITS["jump_arm"]
    assert row["hf200_arm"] > LIMITS["hf200_arm"]
    assert row["hf1s_neck"] > LIMITS["hf1s_neck"]
    assert row["mid1s_leg"] > LIMITS["mid1s_leg"]
    assert row["hf200_joint"] == "16" and abs(row["hf200_s"]-2.4) < .03
    qvel.fill(0.)
    qvel[:, 22] = .35*np.sin(2*np.pi*6*t)
    palms = np.zeros((50, 2, 7))
    palms[:, :, 3] = 1
    hold = tail_metrics(qvel[:, :29], palms)
    assert hold["tail_joint_rad_s"] > LIMITS["tail_joint_rad_s"]
    stages = [dict(kind="walk", end=240, interrupt_tick=65, resume_tick=115)]
    xyz = np.zeros((250, 6, 3))
    xyz[70:, 0, 0] = .25
    assert phase_metrics(stages, qvel, xyz)["pause_drift_mm"] == 250.


def test_short_liftoff_cannot_erase_slip():
    v = np.full((15, 2, 2), np.nan)
    v[:5, 0] = [.2, 0]
    v[7:12, 0] = [.2, 0]
    assert slip_mm(v) == pytest.approx(40.)


@pytest.fixture(scope="module")
def session():
    yaml = ROOT / "outputs/deploy/unitree_g1_plus_s2_v1/policy_s2.yaml"
    if not yaml.is_file():
        pytest.skip("Needs the G1+ deployment bundle")
    with _session(dict(policy_yaml=yaml, robot="unitree_g1_plus", neck_mode="neutral_pd")) as s:
        yield s


def test_grasp_pocket_inertia_and_rollback(session):
    def probe():
        m, d = session.model, session.data
        bids = session.bids[2:4]
        qpos = d.qpos.copy()
        mass, first = m.body_mass.copy(), m.body_ipos.copy()
        inertia = m.body_inertia.copy()
        with pytest.raises(RuntimeError):
            with _payload(session, (.5, .5)):
                assert m.body_mass.sum() == pytest.approx(mass.sum()+1)
                for sign, bid in zip((-1, 1), bids, strict=True):
                    added = m.body_mass[bid]*m.body_ipos[bid] - mass[bid]*first[bid]
                    np.testing.assert_allclose(added, .5*np.array([.115, sign*.047, 0.]), atol=1e-9)
                    assert m.body_inertia[bid].sum() > inertia[bid].sum()
                assert np.isfinite(d.qacc).all()
                raise RuntimeError
        mj.mj_forward(m, d)
        for actual, expected in ((d.qpos, qpos), (m.body_mass, mass), (m.body_ipos, first), (m.body_inertia, inertia)):
            np.testing.assert_array_equal(actual, expected)
    session._call(probe)


def test_full_replay_and_no_ground_truth_xy(session, tmp_path, monkeypatch):
    seen = []
    step = session.governor.step

    def check(xy, *, now_s):
        seen.append(xy)
        return step(xy, now_s=now_s)

    monkeypatch.setattr(session.governor, "step", check)
    case = next(c for c in build_manifest("smoke") if c["family"] == "interrupt" and c["load"] == 1)
    original = session._call(lambda: _episode(session, case, tmp_path, None))
    assert original["status"] == "completed" and len(seen) > original["ticks"]
    assert all(x is None for x in seen)
    assert original["stages"][0]["duration_ratio"] == 1
    assert session._call(lambda: _episode(session, case, None, tmp_path)) == original
    assert session.governor.step is check
    heavy = {**case, "kg": [0., 1.]}
    assert session._call(lambda: _episode(session, heavy, None, tmp_path))["status"] == "missing_reference"
    case["stages"][0]["idle_ticks"] += 1
    missing = session._call(lambda: _episode(session, case, None, tmp_path))
    assert missing["status"] == "missing_reference"


def test_paired_interval_resamples_whole_geometry_and_checks_identity():
    from s0_dev.stability_compare import meaningful, paired

    a = [{"case_id": i, "case_sha256": str(i), "family": "reach", "seed": i//4, "failed": ["base"]}
         for i in range(8)]
    b = [{**r, "failed": []} for r in a[:4]] + a[4:]
    diff = paired(a, b)
    assert diff["geometries"] == 2 and diff["delta"] == .5 and diff["ci95"] == [0., 1.]
    assert not meaningful(.5, .5, 0)["supported"]
    assert meaningful(.68, .15, .04)["supported"]
    assert meaningful(.86, .06, .01)["supported"]
    assert not meaningful(.9, .029, .01)["supported"]
    with pytest.raises(ValueError, match="Unpaired"):
        paired(a, b[::-1])


def test_invalid_gain_and_fixed_tapes_after_early_exit(monkeypatch):
    from s0_dev import stability_compare as sc

    header = dict(schema="test", manifest_sha256="same", split="dev", mode="fixed", neck="neutral_pd",
                  feedback="b2", versions=[], limits=LIMITS, sources={}, onnx="policy")
    a = dict(case_id="a", case_sha256="x", family="walk_stop", seed=1, load=0, status="error", failed=["error"])
    b = dict(a, status="completed", failed=[], reference_sha256="whole")
    monkeypatch.setattr(sc, "read_run", lambda path: (header, [a if path == "parent" else b]))
    result = sc.compare("parent", "candidate")
    assert result["paired"]["ci95"][0] == 1.
    assert not result["valid"] and not result["gain"]["supported"]
    a.update(status="fell", failed=["fell"], reference_sha256="truncated")
    with pytest.raises(ValueError, match="fixed inputs"):
        sc.compare("parent", "candidate")
    a.update(reference_sha256="whole")
    assert sc.compare("parent", "candidate")["valid"]
