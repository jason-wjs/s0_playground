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
