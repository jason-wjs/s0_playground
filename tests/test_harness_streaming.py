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
