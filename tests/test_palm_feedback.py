"""Cross-session contract for derived, same-exposure point measurements."""

from copy import deepcopy

import pytest

from s0_dev.palm_feedback import palm_deltas_mm


def example():
    obs = {
        "obs_audit_mode": "B2",
        "observation_id": "obs_1",
        "hands": {
            "left": {"palm_pos_O": [0.31, 0.2, 0.7]},
            "right": {"palm_pos_O": [0.29, -0.1, 0.6]},
        },
    }
    data = {
        "observation_id": "obs_1",
        "status": "ok",
        "points": [
            {"valid": True, "pos_O": [0.3, 0.1, 0.8]},
            {"valid": False, "pos_O": None},
        ],
    }
    return obs, data


def test_deltas_are_public_read_only_and_translation_invariant():
    obs, data = example()
    raw = deepcopy((obs, data))
    expected = {"left": [[-10, -100, 100], None], "right": [[10, 200, 200], None]}
    assert palm_deltas_mm(obs, data) == expected
    assert (obs, data) == raw
    for vector in (data["points"][0]["pos_O"], *(hand["palm_pos_O"] for hand in obs["hands"].values())):
        vector[0] += 1.23
    assert palm_deltas_mm(obs, data) == expected


def test_no_feedback_for_other_exposure_or_unreliable_depth():
    obs, data = example()
    for bad in ({"observation_id": "obs_2"}, {"status": "rejected"}, {"points": []}):
        with pytest.raises(ValueError):
            palm_deltas_mm(obs, {**data, **bad})
    with pytest.raises(ValueError):
        palm_deltas_mm({**obs, "obs_audit_mode": "B0"}, data)
    for bad in ([True, 1, 2], [0, 1], [0, 1, 2, 3], [0, 0, float("nan")]):
        data["points"][0]["pos_O"] = bad
        with pytest.raises(ValueError):
            palm_deltas_mm(obs, data)


def test_incomplete_measurements_cannot_produce_a_delta():
    obs, data = example()
    for source, reply in [
        (None, data),
        (obs, None),
        ({**obs, "hands": {}}, data),
        (obs, {**data, "points": [None]}),
        (obs, {**data, "points": [{"valid": True}]}),
    ]:
        with pytest.raises(ValueError):
            palm_deltas_mm(source, reply)
