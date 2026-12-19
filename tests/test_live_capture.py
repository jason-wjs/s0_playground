"""The render worker may lag the clock, but an image and its sensors must never disagree."""

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from s0_dev.live_capture import LiveCaptureSession
from web.registry import ROOT
from web.session import WebSimSession

POLICY = ROOT / "outputs/deploy/unitree_g1_plus_s2_v1/policy_s2.yaml"
pytestmark = pytest.mark.skipif(
    not (POLICY.is_file() and POLICY.with_suffix(".onnx").is_file()), reason="Native G1+ bundle unavailable"
)
OPTIONS = dict(
    robot="unitree_g1_plus", hand_id="dex3_1", policy_yaml=POLICY, seed=414, scene="g1p_close_floor_pick",
    feedback_mode="b2", gaze_capability="stabilize", pd_source="robot", effort_source="robot",
)


def test_slow_render_keeps_the_original_exposure(monkeypatch):
    pending, release = threading.Event(), threading.Event()
    with WebSimSession(**OPTIONS) as stock:
        expected = stock.observe()
        oid = expected["observation_id"]
        depth = stock._obs[oid].depth.copy()
    with LiveCaptureSession(**OPTIONS) as live, ThreadPoolExecutor(max_workers=1) as client:
        draw = live._draw

        def blocked(snapshot):
            pending.set()
            assert release.wait(timeout=10)
            return draw(snapshot)

        monkeypatch.setattr(live, "_draw", blocked)
        reply = client.submit(live.observe)
        try:
            assert pending.wait(timeout=10)
            live._call(lambda: [live._idle() for _ in range(12)])
            assert not reply.done() and live._seq == expected["exposure_sim_step"] + 12
        finally:
            release.set()
        actual = reply.result()
        np.testing.assert_array_equal(actual.pop("rgb"), expected.pop("rgb"))
        assert actual == expected
        np.testing.assert_array_equal(live._obs[oid].depth, depth)
        assert live._obs[oid].tick == actual["exposure_sim_step"]
        assert "measurement_id" not in live.perceive([[500, 500]], oid)["points"][0]
        assert not live.agent_prompt_options["measurement_refs"]
        turn = {"duration_s": 0.6, "gaze": {"yaw_deg": 10}}
        assert live.execute({**turn, "observe_at": [0.5]}, oid)["status"] == "rejected"
        result = live.execute(turn, oid)
        assert result["status"] == "ok" and "rgb" in result["observation"]
        assert result["observation"]["exposure_sim_step"] == live._seq
        assert live.execute(turn, oid)["reason"] == "OBSERVATION_STALE"
    live.close()


def test_render_error_cannot_reuse_previous_view(monkeypatch):
    def fail(data):
        raise RuntimeError("camera failure")

    with LiveCaptureSession(**OPTIONS) as live:
        oid = live.observe()["observation_id"]
        with monkeypatch.context() as replace:
            replace.setattr(live, "_draw", fail)
            with pytest.raises(RuntimeError, match="camera failure"):
                live.observe()
        assert live.execute({"gaze": {"yaw_deg": 10}}, oid)["reason"] == "OBSERVATION_STALE"
        assert live.observe()["observation_id"] != oid
