import time

from harness.mcp_server import MCPServerHandler, UnixHTTPBrokerClient
from harness.streaming import StreamingSession


def test_schema_isolation():
    def command(socket):
        h = MCPServerHandler(UnixHTTPBrokerClient(socket))
        assert len(h.tools) == 5
        execute = next(t for t in h.tools if t["name"] == "robot_execute")
        return execute["inputSchema"]["properties"]["command"]["properties"]

    assert "mode" in command("streaming.sock")
    assert "mode" not in command("broker.sock")


def test_check_chain_and_recovery(tmp_path):
    session = StreamingSession(
        "EmptyEnv", tmp_path, paused=True, ignore_step_budget=True
    )
    try:
        oid = session.observe()["observation_id"]
        before = session._env.step_count
        cmd = {"wait_s": 0.5}
        preview = session.execute(dict(cmd, mode="check"), oid)
        assert preview["status"] == "ok" and session._env.step_count == before
        assert session.execute(dict(cmd, mode="dispatch"), oid)["reason"] == "LIVE_ONLY"
        assert (
            session.execute({"mode": "chain", "stages": [cmd] * 5}, oid)["reason"]
            == "INVALID_STAGES"
        )
        bad = {
            "hands": {
                "left": {
                    "frame": "O",
                    "waypoints": [{"pos": [1.6, 0.2, 1.0], "orientation": "inward"}],
                }
            }
        }
        result = session.execute({"mode": "chain", "stages": [cmd, bad, cmd]}, oid)
        assert result["status"] == "rejected" and result["stages_attempted"] == 2
        assert result["steps_executed"] == round(preview["duration_s"] * 50)
        new = result["observation"]["observation_id"]
        assert (
            session.execute({"mode": "chain", "stages": [cmd, cmd]}, new)["status"]
            == "ok"
        )
    finally:
        session.close()


def test_interrupt_live(tmp_path):
    session = StreamingSession(
        "EmptyEnv", tmp_path, paused=False, ignore_step_budget=True
    )
    try:
        oid = session.observe()["observation_id"]
        issue = lambda **kw: session.execute(kw, oid)
        first = issue(mode="dispatch", duration_s=2.0, pelvis_z=0.70)
        run_id = first["motion"]["run_id"]
        time.sleep(0.24)
        mid = issue(mode="status")["motion"]
        assert 0 < mid["remaining_s"] < first["motion"]["remaining_s"]
        assert (
            issue(mode="replace", run_id=run_id, wait_s=1.5)["motion"]["run_id"]
            == run_id + 1
        )
        assert issue(mode="stop", run_id=run_id)["reason"] == "STALE_RUN"
        assert issue(mode="stop", run_id=run_id + 1)["motion"]["state"] == "cancelled"
        assert issue(mode="status")["motion"]["remaining_s"] == 0
    finally:
        session.close()


def test_streaming_relaxed_hand_check_dispatch_replace(tmp_path):
    import numpy as np
    from harness.env_adapter import get_dex3_preset

    session = StreamingSession(
        "EmptyEnv", tmp_path, paused=False, ignore_step_budget=True
    )
    try:
        oid = session.observe()["observation_id"]
        assert session._hand_posture == {"left": "relaxed", "right": "relaxed"}
        reach_r = {
            "duration_s": 1.2,
            "hands": {
                "right": {
                    "frame": "O",
                    "waypoints": [{"pos": [0.30, -0.20, 0.92], "orientation": "inward"}],
                }
            },
        }
        # Dry-run check must not mutate relaxed posture
        chk = session.execute(dict(reach_r, mode="check"), oid)
        assert chk["status"] == "ok"
        assert session._hand_posture == {"left": "relaxed", "right": "relaxed"}
        assert np.allclose(session._hand_right_7, get_dex3_preset("relaxed", "right"))

        # Dispatch transitions right hand relaxed -> open while left stays relaxed
        disp = session.execute(dict(reach_r, mode="dispatch"), oid)
        assert disp["status"] == "ok"
        rid = disp["motion"]["run_id"]
        time.sleep(0.35)
        assert session._hand_posture == {"left": "relaxed", "right": "open"}
        assert np.allclose(session._hand_left_7, get_dex3_preset("relaxed", "left"))
        assert np.allclose(session._hand_right_7, get_dex3_preset("open", "right"))

        # Replace with home=True smoothly returns right hand to relaxed
        rep = session.execute(
            {"mode": "replace", "run_id": rid, "duration_s": 0.8, "hands": {"right": {"home": True}}},
            session.observe()["observation_id"],
        )
        assert rep["status"] == "ok"
        deadline = time.monotonic() + 4.0
        while session._active_motion and time.monotonic() < deadline:
            time.sleep(0.02)
        assert session._hand_posture == {"left": "relaxed", "right": "relaxed"}
        assert np.allclose(session._hand_right_7, get_dex3_preset("relaxed", "right"))
    finally:
        session.close()


def test_streaming_relaxed_ramp_stop_replace_and_tracking_loss(tmp_path):
    import numpy as np
    from harness.env_adapter import get_dex3_preset

    session = StreamingSession(
        "EmptyEnv", tmp_path, paused=False, ignore_step_budget=True
    )
    try:
        oid = session.observe()["observation_id"]
        reach_r = {
            "duration_s": 1.6,
            "hands": {
                "right": {
                    "frame": "O",
                    "waypoints": [{"pos": [0.30, -0.20, 0.92], "orientation": "inward"}],
                }
            },
        }
        # 1. Stop within first ~3 ticks: active ramp is cancelled and fingers freeze during idle
        disp = session.execute(dict(reach_r, mode="dispatch"), oid)
        assert disp["status"] == "ok"
        rid = disp["motion"]["run_id"]
        time.sleep(0.06)
        stopped = session.execute({"mode": "stop", "run_id": rid}, oid)
        assert stopped["status"] == "ok"
        assert session._hand_ramps["right"] is None
        frozen_target = session._hand_right_7.copy()
        time.sleep(0.25)
        assert np.allclose(session._hand_right_7, frozen_target)

        # 2. Replace within first ~3 ticks with shorter deferred grasp: retimes opening before end grip
        oid2 = session.observe()["observation_id"]
        disp2 = session.execute(dict(reach_r, mode="dispatch"), oid2)
        rid2 = disp2["motion"]["run_id"]
        time.sleep(0.05)
        short_cmd = {
            "mode": "replace",
            "run_id": rid2,
            "duration_s": 0.4,
            "hands": {
                "right": {
                    "frame": "O",
                    "waypoints": [{"pos": [0.24, -0.20, 0.86], "orientation": "inward"}],
                    "grip": "closed",
                    "grip_at": "end",
                }
            },
        }
        rep = session.execute(short_cmd, oid2)
        assert rep["status"] == "ok"
        deadline = time.monotonic() + 4.0
        while session._active_motion and time.monotonic() < deadline:
            time.sleep(0.02)
        assert session._grip_mode["right"] == "closed"
        assert session._hand_posture["right"] == "closed"

        # 3. Tracking-error cancellation also cancels any active automatic ramp
        session._apply_grip("right", "open")
        session._start_hand_ramp("right", "relaxed", ticks=12)
        oid3 = session.observe()["observation_id"]
        disp3 = session.execute({"mode": "dispatch", "wait_s": 1.0}, oid3)
        assert disp3["status"] == "ok"
        session._call_owner(lambda: session._cancel("tracking_error"))
        assert session._hand_ramps["right"] is None
        assert session._hand_posture["right"] == "transitioning"
    finally:
        session.close()
