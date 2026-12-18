"""Exercise the GUI, HTTP driver, broker and simulation together without provider accounts."""

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import pytest

from web.drivers import DriverRunConfig, OpenAICompatDriver
from web.recording import replay_episode_headless
from web.registry import ROOT
from web.session import DT, WebSimSession, run_b1_hands_benchmark
from web.viser_app import ViserWebApp

POLICY = ROOT / "outputs/deploy/unitree_g1_s2_pdcal/policy_s2.yaml"
KEY = "loopback-private-test-key"


@pytest.fixture
def tracker():
    if not POLICY.is_file() or not POLICY.with_suffix(".onnx").is_file():
        pytest.skip("G1 ONNX deployment bundle unavailable")
    return POLICY


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr("web.viser_app.ROOT", tmp_path)
    monkeypatch.setattr("web.recording.ROOT", tmp_path)
    for name in ("S0_LLM_KEY", "S0_LLM_MODEL", "S0_LLM_URL"):
        monkeypatch.delenv(name, raising=False)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            server = self.server
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            server.requests.append(body)
            server.authorizations.append(self.headers.get("Authorization"))
            replies = [json.loads(m["content"]) for m in body["messages"] if m["role"] == "tool"]
            if not replies:
                op, args = "observe", {}
            elif len(replies) == 1:
                op, args = (
                    "execute",
                    {
                        "observation_id": replies[0]["observation_id"],
                        "command": server.command,
                    },
                )
            else:
                server.at_finish.set()
                server.release.wait(10)
                op, args = "finish", {"status": "success", "summary": "Standing"}
            call = {
                "id": f"call_{op}",
                "type": "function",
                "function": {"name": f"robot_{op}", "arguments": json.dumps(args)},
            }
            message = {
                "role": "assistant",
                "content": f"Next {op}",
                "tool_calls": [call],
            }
            data = json.dumps({"choices": [{"message": message}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.url = f"http://127.0.0.1:{server.server_port}/v1"
        server.requests = []
        server.authorizations = []
        server.command = {"duration_s": 0.8}
        server.at_finish = threading.Event()
        server.release = threading.Event()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.release.set()
            server.shutdown()
            thread.join()


def test_real_driver_cancels_mid_walk(tracker, tmp_path, api):
    api.command = {
        "duration_s": 5.0,
        "base_move": {"target_xy": [0.5, 0]},
        "wait_s": 0.6,
    }
    stop = threading.Event()
    events, results = [], []
    cfg = DriverRunConfig("Walk forward", tmp_path / "walk", "mock", api_base_url=api.url)
    with WebSimSession(policy_yaml=tracker, paused=False) as session:

        def run():
            results.append(OpenAICompatDriver().run(session, cfg, events.append, stop))

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and worker.is_alive():
                if session.commands and len(session.frames) >= session.commands[-1]["start_tick"] + 5:
                    break
                time.sleep(0.01)
            assert session.commands and "status" not in session.commands[-1]
            start = time.monotonic()
            stop.set()
            worker.join(2)
            assert not worker.is_alive() and time.monotonic() - start < 2
            assert results[0].status == "cancelled"
            receipt = next(
                e.payload["response"] for e in events if e.kind == "tool_result" and e.message == "execute"
            )
            assert receipt["status"] == "cancelled"
            assert 5 <= receipt["steps_executed"] < 250
            assert receipt["duration_s"] == pytest.approx(receipt["steps_executed"] * DT)
            assert receipt["cmd_vs_measured"] and "observation" not in receipt
            assert not session.finish()["fell"]
            session.clear_cancel()
            assert session.execute({"duration_s": 0.5}, observe=False)["status"] == "ok"
            session.cancel()
            session.reset()
            assert session.execute({"duration_s": 0.5}, observe=False)["status"] == "ok"
        finally:
            stop.set()
            worker.join(2)


def test_viser_live_agent_and_recording(tracker, api):
    app = ViserWebApp(port=0, policy_yaml=tracker)
    try:
        app.driver.value = "openai_compat"
        app.api_base_url.value = api.url
        app.api_key.value = KEY
        app.model_name.value = "student-vlm"
        app.goal.value = "Stay upright for a moment."
        worker = app.start_agent_run()
        assert api.at_finish.wait(10), app.turn_log.value
        assert worker.is_alive() and app._display.is_alive()
        assert "[assistant] Next observe" in app.turn_log.value
        assert "[tool_call] execute" in app.turn_log.value
        assert "[tool_result] execute" in app.turn_log.value
        assert app.save_button.disabled and app.run_button.disabled and not app.stop_button.disabled
        with pytest.raises(RuntimeError):
            app.preview_command()
        with pytest.raises(RuntimeError):
            app.start_agent_run()
        api.release.set()
        worker.join(5)
        assert not worker.is_alive()
        result = app.agent_result
        assert result.status == "completed" and result.calls_used == 2
        assert result.leakage_violations == 0
        assert result.turns_path.parent.name.startswith("agent_")
        assert api.requests[0]["model"] == "student-vlm"
        prompt = api.requests[0]["messages"][0]["content"]
        assert app.goal.value in prompt and "unitree_g1" in prompt
        assert "hand=none" in prompt and "Dex3" not in prompt and '"power"' not in prompt
        assert "web_head_cam" in prompt and "35 deg" in prompt and "sim_time_budget_s" not in prompt
        assert "cannot grasp" in app.agent_hand_note.content
        observe = json.loads(result.turns_path.read_text().splitlines()[0])
        assert observe["response"]["task_prompt"] == app.goal.value
        assert app.session.task_prompt == app.session.world.scene.default_prompt
        assert api.authorizations == [f"Bearer {KEY}"] * 3
        assert app.api_key.value == ""
        assert "[done] completed" in app.turn_log.value
        assert "calls_used=2" in app.banner.content and "leakage_violations=0" in app.verdict.content
        assert "PASS" in app.verdict.content
        for value in (KEY, api.url):
            assert value not in app.turn_log.value
            assert value not in result.turns_path.read_text() + result.events_path.read_text()
        assert not app.save_button.disabled
        app._save()
        folder = Path(app.episode.value)
        assert {p.name for p in folder.iterdir()} == {
            "commands.jsonl",
            "trajectory.npz",
            "manifest.json",
            "metrics.json",
        }
        assert json.loads((folder / "commands.jsonl").read_text())["source"] == "agent"
        assert replay_episode_headless(folder)["max_qpos_diff"] < 1e-4
        assert app.session.execute({"duration_s": 0.5}, observe=False)["status"] == "ok"
    finally:
        app.close()
    assert not app._display.is_alive() and not app.session._thread.is_alive()


@pytest.mark.parametrize("close", [False, True], ids=["stop", "close"])
def test_viser_interrupts_blocked_http(api, close):
    app = ViserWebApp(port=0)
    try:
        worker = app.start_agent_run("openai_compat", model="mock", api_base_url=api.url)
        assert api.at_finish.wait(10), app.turn_log.value
        start = time.monotonic()
        if close:
            app.close()
        else:
            app.stop_agent_run()
        worker.join(2)
        assert not worker.is_alive() and time.monotonic() - start < 2
        assert app.agent_result.status == "cancelled"
    finally:
        if not app._stop.is_set():
            app.close()


def test_viser_no_cli_portability(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    for name in ("S0_DEPLOY_ROOT", "S0_CODEX_BIN", "S0_AGY_BIN"):
        monkeypatch.delenv(name, raising=False)
    app = ViserWebApp(port=0)
    try:
        for driver, model in (("codex", "gpt-6.3-astra"), ("agy", "gemini-4-neon")):
            app.driver.value = driver
            assert not app.drivers[driver].available and app.run_button.disabled
            assert "Install" in app.driver_note.content
            assert app.model_name.value == model and app.effort.visible
            assert not app.api_key.visible and not app.api_base_url.visible
        app.driver.value = "openai_compat"
        assert app.drivers["openai_compat"].available and not app.run_button.disabled
        assert app.api_key.visible and app.api_base_url.visible and not app.effort.visible
        app.goal.value = "Edited"
        app._load()
        assert app.goal.value == app.session.world.scene.default_prompt
        app.raw.value = '{"duration_s": 0.6}'
        assert app.preview_command()["status"] == "ok"
        app._execute()
        assert app.session.commands[-1]["status"] == "ok"
        folder = app.session.save_episode(tmp_path / "manual")
        app.load_replay(folder)
        np.testing.assert_array_equal(app._frame()["qpos"], app.session.frames[0]["qpos"])
        app._live()
        assert app._display.is_alive()
    finally:
        app.close()


def test_b_web1_hand_matrix(tracker, tmp_path, monkeypatch):
    monkeypatch.delenv("S0_DEPLOY_ROOT", raising=False)
    output = tmp_path / "hands.json"
    # Keep the reference matrix independent of unrelated local tracker exports.
    report = run_b1_hands_benchmark(policy_yaml=tracker, output_json=output)
    assert json.loads(output.read_text()) == report
    assert report["all_passed"] and len(report["pairs"]) == 6
    pairs = {(r["robot"], r["hand"]): r for r in report["pairs"]}
    assert set(pairs) == {
        ("unitree_g1", "dex3_1"),
        ("unitree_g1_plus", "dex3_1"),
        ("unitree_g1", "brainco_revo2"),
        ("unitree_g1", "inspire_rh56"),
        ("agibot_a3", "omnihand_std"),
        ("unitree_h2", "inspire_rh56"),
    }
    for (robot, _), row in pairs.items():
        assert row["functional_passed"] and row["physical_passed"] and row["passed"] and not row["fell"]
        assert row["mass_err_pct"] <= 5 and row["active_collision_geoms"] > 0
        assert row["palm_pos_err_mm"] <= 2 and row["palm_ori_err_deg"] <= 1
        assert 0 <= row["self_coll_pct"] <= 1.0 and 0 <= row["torque_sat_pct"] <= 5.0
        if robot == "agibot_a3":
            assert row["closed_chain"] and row["neq"] >= 6
        if robot == "unitree_g1":
            assert row["mode"] == "onnx_tracker" and row["b1_all_passed"]
            assert len(row["scenarios"]) == 4
        elif row["mode"] == "pd_standing_no_local_onnx":
            assert row["standing_verified"] and row["presets_verified"] and "b1_all_passed" not in row


def test_cancelled_episode_replays_deterministically(tracker, tmp_path):
    with WebSimSession(robot="unitree_g1", hand_id="dex3_1", policy_yaml=tracker, paused=True) as s:
        res_holder = {}

        def run_cmd():
            res_holder["r"] = s.execute(
                {"base_move": {"target_xy": [0.4, 0.0]}, "duration_s": 3.0},
                observe=False,
                realtime=True,
            )

        t = threading.Thread(target=run_cmd)
        t.start()
        deadline = time.monotonic() + 3.0
        while len(s.frames) < 12 and time.monotonic() < deadline:
            time.sleep(0.01)
        s.cancel()
        t.join(timeout=3.0)
        assert not t.is_alive()
        assert res_holder["r"]["status"] == "cancelled"
        assert 0 < res_holder["r"]["steps_executed"] < 150
        ep = s.save_episode(tmp_path / "cancelled_ep")
    replay = replay_episode_headless(ep)
    assert replay["max_qpos_diff"] < 1e-4


def test_unpaused_clock_wakes_and_never_starves(tmp_path):
    with WebSimSession(robot="unitree_g1", paused=True) as s:
        s.set_paused(False)
        t_end = time.monotonic() + 0.35
        while time.monotonic() < t_end:
            # Continuous RPC traffic must not starve 50 Hz idle ticks.
            s._call(s._metrics)
            time.sleep(0.005)
        assert s.idle_ticks >= 10
        s.set_paused(True)
        live_ticks = s.idle_ticks
        assert s.execute({"duration_s": 0.4}, observe=False)["status"] == "ok"
        ep = s.save_episode(tmp_path / "mixed")
    assert json.loads((ep / "manifest.json").read_text())["paused"]
    metrics = json.loads((ep / "metrics.json").read_text())
    assert metrics["unpaused_ticks"] == metrics["unpaused_idle_ticks"] == live_ticks
    with np.load(ep / "trajectory.npz") as z:
        assert not z["clock_paused"][:live_ticks].any()
        assert z["clock_paused"][live_ticks:].all()
        assert len(z["clock_paused"]) > live_ticks
    assert replay_episode_headless(ep)["max_qpos_diff"] == 0


def test_concurrent_reset_does_not_revoke_cancellation(tracker):
    with WebSimSession(robot="unitree_g1", policy_yaml=tracker, paused=True) as s:
        res_holder = {}

        def run_cmd():
            res_holder["r"] = s.execute(
                {"base_move": {"target_xy": [0.4, 0.0]}, "duration_s": 4.0},
                observe=False,
                realtime=True,
            )

        t_exec = threading.Thread(target=run_cmd)
        t_exec.start()
        deadline = time.monotonic() + 3.0
        while len(s.frames) < 8 and time.monotonic() < deadline:
            time.sleep(0.01)
        s.cancel()
        t_reset = threading.Thread(target=s.reset)
        t_reset.start()
        t_exec.join(timeout=3.0)
        t_reset.join(timeout=3.0)
        assert not t_exec.is_alive() and not t_reset.is_alive()
        assert res_holder["r"]["status"] == "cancelled"
        assert res_holder["r"]["steps_executed"] < 120


def test_viser_scrubs_secret_in_ui_outputs(tmp_path):
    app = ViserWebApp(port=0)
    try:
        secret = "sk-viser-ui-leak-guard-777"
        app._active_secret = secret
        app._message(f"Error with {secret}", error=True)
        assert secret not in app.banner.content
        from web.drivers import DriverEvent

        app._agent_event(DriverEvent("assistant", time.time(), f"Echo {secret}", {"x": secret}))
        assert secret not in app.turn_log.value
    finally:
        app.close()


def test_final_tick_cancel_records_ok_and_replays(tracker, tmp_path):
    with WebSimSession(robot="unitree_g1", hand_id="dex3_1", policy_yaml=tracker, paused=True) as s:
        cmd = {"duration_s": 0.4}
        total = len(s.preview_command(cmd)["positions"])
        orig_tick = s._tick
        tick_count = 0

        def cancel_on_last(window, settle=False):
            nonlocal tick_count
            orig_tick(window, settle=settle)
            if not settle:
                tick_count += 1
                if tick_count >= total:
                    s.cancel()

        s._tick = cancel_on_last
        res = s.execute(cmd, observe=False)
        assert res["status"] == "ok" and res["steps_executed"] == total
        ep = s.save_episode(tmp_path / "final_tick_cancel")
    replay = replay_episode_headless(ep)
    assert replay["max_qpos_diff"] < 1e-4


def test_slow_idle_ticks_do_not_starve_rpcs():
    with WebSimSession(robot="unitree_g1", paused=False) as s:
        orig_idle = s._idle

        def slow_idle():
            orig_idle()
            time.sleep(0.03)

        s._idle = slow_idle
        time.sleep(0.08)
        t0 = time.monotonic()
        s.set_paused(True)
        assert time.monotonic() - t0 < 0.5
        assert s.paused is True


def test_default_hand_matrix_tracker_selection(tmp_path, monkeypatch):
    from web.registry import discover_trackers

    monkeypatch.setenv("S0_DEPLOY_ROOT", str(tmp_path))
    # Create exports out of order, with a later incomplete bundle.
    names = ["unitree_g1_s2_v6", "unitree_g1_s2_pdcal", "unitree_g1_plus_s2_v1", "unitree_g1_s2_v7"]
    for name in names:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "policy_s2.yaml").write_text("{}")
        if name != names[-1]:
            (folder / "policy_s2.onnx").touch()
    assert [t.yaml_path.parent.name for t in discover_trackers()] == sorted(names[:-1])

    def selection(robot, hand_id, policy):
        return {"robot": robot, "tracker": policy.parent.name if policy else None, "passed": True}

    monkeypatch.setattr("web.session._hand_benchmark_row", selection)
    pairs = run_b1_hands_benchmark()["pairs"]
    assert {p["tracker"] for p in pairs if p["robot"] == "unitree_g1"} == {"unitree_g1_s2_v6"}
    assert {p["tracker"] for p in pairs if p["robot"] == "unitree_g1_plus"} == {"unitree_g1_plus_s2_v1"}
