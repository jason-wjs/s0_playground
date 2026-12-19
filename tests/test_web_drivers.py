"""Offline, end-to-end driver tests with the real broker and stdio MCP server."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from harness.broker import PROVENANCE_PUBLIC_MCP, build_codex_system_prompt
from harness.mcp_server import MCP_TOOLS, tools_for_gaze
from web.drivers import (
    AgyDriver,
    CodexDriver,
    DriverRunConfig,
    OpenAICompatDriver,
    audit_turns_zero_leakage,
    get_driver,
    list_available_drivers,
)


class Session:
    agent_prompt_options = {"robot": "unitree_h2", "hand_id": "none", "grip_modes": (), "timing": "Paused."}
    task_prompt = "Look at the box."

    def observe(self):
        return {
            "observation_id": "frame1",
            "rgb": np.zeros((10, 10, 3), dtype=np.uint8),
            "task_prompt": "/private/scene.xml benchmark_result",
            "debug": "private diagnostic",
        }

    def perceive(self, points, observation_id):
        assert points == [{"x": 3, "y": 4}] and observation_id == "frame1"
        return {"status": "ok", "rgb": self.observe()["rgb"]}

    def perceive_region(self, boxes, observation_id):
        return {"status": "ok", "boxes": boxes}

    def execute(self, command, observation_id):
        assert command == {"wait_s": 0.5} and observation_id == "frame1"
        return {"status": "ok", "observation": {**self.observe(), "observation_id": "frame2"}}

    def finish(self, *args, **kwargs):
        raise AssertionError("Only the broker should handle finish")


@pytest.fixture(autouse=True)
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    for name in (
        "S0_CODEX_BIN",
        "S0_AGY_BIN",
        "S0_AGY_ISOLATE_HOME",
        "S0_LLM_URL",
        "S0_LLM_KEY",
        "S0_LLM_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    return home


def _snapshot(home):
    return {
        p.relative_to(home): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).digest())
        for p in home.rglob("*")
        if p.is_file()
    }


def _records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def _assert_turns(result, operations):
    assert result.status == "completed", result.error
    assert result.leakage_violations == 0
    assert result.finish_report["status"] == "success"
    assert result.calls_used == len(operations) - 1
    turns = _records(result.turns_path)
    assert [turn["op"] for turn in turns] == operations
    for turn in turns:
        assert turn["response"]["status"] == "ok"
        assert PROVENANCE_PUBLIC_MCP.items() <= turn.items()
        if turn["op"] != "finish":
            assert (result.turns_path.parent / turn["image_rel_path"]).is_file()
    assert "[REDACTED" in result.turns_path.read_text()
    assert "private diagnostic" not in result.turns_path.read_text()


def test_missing_drivers(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    codex, agy, api = list_available_drivers()
    assert not codex.available and not agy.available
    assert "PATH" in codex.reason and "PATH" in agy.reason
    assert api.available and api.requires_api_config
    assert isinstance(get_driver(api.driver_id), OpenAICompatDriver)
    with pytest.raises(ValueError):
        get_driver("unknown")
    for driver in (CodexDriver(), AgyDriver(), OpenAICompatDriver()):
        result = driver.run(Session(), DriverRunConfig("", tmp_path / driver.driver_id, None))
        assert result.status == "error" and result.error and not result.calls_used


# Both launchers parse the actual CLI arguments, then spawn the injected MCP
# command. JSON-RPC traverses stdio -> harness.mcp_server -> UNIX HTTP -> broker.
_CLI = r"""
import json, os, stat, subprocess, sys, time
from pathlib import Path

args = sys.argv[1:]
cwd, home = Path.cwd(), Path.home()
mode = lambda p: stat.S_IMODE(p.stat().st_mode)
assert mode(cwd) == 0o700
assert "S0_LLM_KEY" not in os.environ
assert "PYTHONPATH" not in os.environ
assert "custom-model" in args
if args[0] == "exec":
    assert "--json" in args and "--ignore-user-config" in args
    assert "--ignore-rules" in args and "--ephemeral" in args
    assert args[args.index("-C") + 1] == str(cwd)
    codex_home = Path(os.environ["CODEX_HOME"])
    assert mode(codex_home) == 0o700
    assert [p.name for p in codex_home.iterdir()] == ["auth.json"]
    auth = codex_home / "auth.json"
    assert auth.read_text() == "fake-auth" and mode(auth) == 0o600
    auth.write_text("refreshed")
    settings = dict(args[i+1].split("=", 1) for i, arg in enumerate(args) if arg == "-c")
    for feature in ["multi_agent", "shell_tool", "apps"]:
        assert settings["features."+feature] == "false"
    assert settings["web_search"] == '"disabled"'
    assert settings["model_reasoning_effort"] == '"high"'
    mcp = {k.removeprefix("mcp_servers.s0_robot."): json.loads(v)
           for k, v in settings.items() if k.startswith("mcp_servers.")}
    assert mcp["required"]
    server_env = {"PYTHONPATH": mcp["env.PYTHONPATH"]}
    prompt = args[-1]
    event = {"type": "item.completed", "item": {"type": "agent_message", "text": "Hello"}}
else:
    assert args[0] == "-p" and args[2:] == ["--model", "custom-model",
           "--output-format", "stream-json", "--dangerously-skip-permissions"]
    prompt = args[1]
    rel = ".gemini/config/mcp_config.json"
    if os.environ.get("S0_AGY_ISOLATE_HOME") != "0":
        assert mode(home) == 0o700 and (home/rel).read_bytes() == (cwd/rel).read_bytes()
        assert not (home/".gemini/settings.json").exists()
        auth = home / ".gemini/oauth_creds.json"
        assert auth.read_text() == "fake-auth" and mode(auth) == 0o400
    servers = json.loads((cwd/rel).read_text())["mcpServers"]
    assert list(servers) == ["s0_robot"]
    mcp = servers["s0_robot"]
    server_env = mcp["env"]
    event = {"type": "message", "role": "assistant", "content": "Hello"}
assert "Look at the box." in prompt and "robot_perceive_region" in prompt
assert mcp["command"] == sys.executable
assert set(server_env) == {"PYTHONPATH"}
assert (Path(server_env["PYTHONPATH"])/"harness"/"mcp_server.py").is_file()
assert mcp["args"][:3] == ["-m", "harness.mcp_server", "--socket"]
sock = Path(mcp["args"][-1])
assert mode(sock) == 0o600
Path(os.environ["TRACE"]).write_text(json.dumps([str(cwd), str(home), str(sock), os.getpid()]))
print(json.dumps(event), flush=True)
if os.environ.get("HANG"):
    print('{"partial":', end="", flush=True)
    time.sleep(60)
if os.environ.get("SPAWN_SURVIVOR"):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    Path(os.environ["SURVIVOR_PID"]).write_text(str(child.pid))
    sys.exit(0)
if os.environ.get("SEND_IMAGE_ARG"):
    with subprocess.Popen([mcp["command"], *mcp["args"]], stdin=subprocess.PIPE, env={**os.environ, **server_env},
                          stdout=subprocess.PIPE, text=True) as server:
        msg = {"jsonrpc": "2.0", "id": 0, "method": "tools/call",
               "params": {"name": "robot_observe", "arguments": {"nested": {"image_jpeg_b64": "sk-cli-secret"}}}}
        print(json.dumps(msg), file=server.stdin, flush=True)
        resp = json.loads(server.stdout.readline())["result"]
        Path(os.environ["IMAGE_ARG_RESP"]).write_text(json.dumps(resp))
        server.stdin.close()
        server.wait(timeout=5)
    sys.exit(0)
with subprocess.Popen([mcp["command"], *mcp["args"]], stdin=subprocess.PIPE, env={**os.environ, **server_env},
                      stdout=subprocess.PIPE, text=True) as server:
    for number, (name, params) in enumerate([
        ("robot_observe", {}),
        ("robot_execute", {"command": {"wait_s": 0.5}, "observation_id": "frame1"}),
        ("robot_finish", {"status": "success", "summary": "Done"}),
    ]):
        msg = {"jsonrpc": "2.0", "id": number, "method": "tools/call",
               "params": {"name": name, "arguments": params}}
        print(json.dumps(msg), file=server.stdin, flush=True)
        result = json.loads(server.stdout.readline())["result"]
        assert not result["isError"], result
        if number < 2:
            assert result["content"][1]["type"] == "image"
    server.stdin.close()
    assert server.wait(timeout=5) == 0
print(json.dumps({"type": "result", "status": "ok"}), flush=True)
"""


@pytest.fixture
def cli(tmp_path, fake_home, monkeypatch):
    for name in ("codex", "agy"):
        script = tmp_path / name
        script.write_text(f"#!{sys.executable}\n" + _CLI)
        script.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    for name in (".codex", ".gemini"):
        folder = fake_home / name
        folder.mkdir()
        (folder / "settings.json").write_text("do not copy")
    (fake_home / ".gemini/oauth_creds.json").write_text("fake-auth")
    (fake_home / ".gemini/config").mkdir()
    (fake_home / ".gemini/config/mcp_config.json").write_text("do not overwrite")
    (fake_home / ".codex/auth.json").write_text("fake-auth")
    monkeypatch.setenv("S0_LLM_KEY", "not-for-the-cli")
    trace = tmp_path / "trace"
    config = DriverRunConfig(
        "",
        tmp_path / "records",
        "custom-model",
        reasoning_effort="high",
        wall_clock_budget_s=10,
        extra_env={"TRACE": str(trace)},
    )
    return config, trace


def test_discovery_precedence_and_codex_login(cli, fake_home, tmp_path, monkeypatch):
    for driver in (CodexDriver(), AgyDriver()):
        assert driver.probe().available
        assert driver.probe().binary_path == str(tmp_path / driver.driver_id)
        monkeypatch.setenv(f"S0_{driver.driver_id.upper()}_BIN", "no-such-command")
        assert not driver.probe().available
        assert driver.probe(tmp_path / driver.driver_id).available
    (fake_home / ".codex/auth.json").unlink()
    result = CodexDriver().probe(tmp_path / "codex")
    assert not result.available and "login" in result.reason


@pytest.mark.parametrize("driver", [CodexDriver(), AgyDriver()], ids=["codex", "agy"])
def test_real_mcp_and_isolation(driver, cli, fake_home):
    config, trace = cli
    original = _snapshot(fake_home)
    events = []
    result = driver.run(Session(), config, events.append)
    _assert_turns(result, ["observe", "execute", "finish"])
    assert json.loads((config.record_dir / "tools.json").read_text()) == MCP_TOOLS
    assert result.returncode == 0 and result.model == "custom-model"
    assert result.events_path.name == f"{driver.driver_id}_events.jsonl"
    assert _records(result.events_path)[-1] == {"type": "result", "status": "ok"}
    assert [e.message for e in events if e.kind == "assistant"] == ["Hello"]
    for kind in ("tool_call", "tool_result"):
        assert [e.payload["op"] for e in events if e.kind == kind] == [
            "observe",
            "execute",
            "finish",
        ]
    assert events[-1].kind == "done"
    assert original == _snapshot(fake_home)
    workspace, home, socket, _ = json.loads(trace.read_text())
    assert not any(Path(path).exists() for path in (workspace, home, socket))


def test_agy_always_isolated_even_if_env_set(cli, fake_home, monkeypatch):
    monkeypatch.setenv("S0_AGY_ISOLATE_HOME", "0")
    config, trace = cli
    original = _snapshot(fake_home)
    result = AgyDriver().run(Session(), config)
    _assert_turns(result, ["observe", "execute", "finish"])
    assert Path(json.loads(trace.read_text())[1]) != fake_home
    assert original == _snapshot(fake_home)


def _is_process_dead(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        parts = stat_path.read_text(encoding="utf-8", errors="ignore").rsplit(")", 1)
        if len(parts) == 2 and parts[1].strip().startswith("Z"):
            return True
    return False


def test_exited_cli_parent_reaps_surviving_child(cli, tmp_path):
    config, _ = cli
    survivor = tmp_path / "survivor.pid"
    config.extra_env["SPAWN_SURVIVOR"] = "1"
    config.extra_env["SURVIVOR_PID"] = str(survivor)
    result = AgyDriver().run(Session(), config)
    assert result.status == "error"
    pid = int(survivor.read_text())
    assert _is_process_dead(pid)


def test_cli_mcp_rejects_nested_image_argument(cli, tmp_path):
    config, _ = cli
    resp_file = tmp_path / "resp.json"
    config.extra_env["SEND_IMAGE_ARG"] = "1"
    config.extra_env["IMAGE_ARG_RESP"] = str(resp_file)
    events = []
    result = CodexDriver().run(Session(), config, events.append)
    assert result.calls_used == 0
    assert "FORBIDDEN_IMAGE_ARGUMENT" in resp_file.read_text()
    assert "sk-cli-secret" not in result.turns_path.read_text() + repr(events)


@pytest.mark.parametrize("driver", [CodexDriver(), AgyDriver()], ids=["codex", "agy"])
def test_stop_hung_cli(driver, cli):
    config, trace = cli
    config.extra_env["HANG"] = "1"
    stop = threading.Event()

    def cancel_on_output(event):
        if event.kind == "assistant":
            stop.set()

    result = driver.run(Session(), config, cancel_on_output, stop)
    assert result.status == "cancelled" and result.wall_time_s < 4
    assert result.returncode < 0 and result.calls_used == 0
    workspace, home, socket, pid = json.loads(trace.read_text())
    assert not any(Path(path).exists() for path in (workspace, home, socket))
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_turn_audit(tmp_path):
    log = tmp_path / "turns"
    log.write_text('{"data":"scene.xml"}\n{"path":"/host/private/file"}\nnot JSON\n')
    assert len(audit_turns_zero_leakage(log, tmp_path)) == 3


@pytest.fixture
def api():
    requests = []
    responses = []
    received = threading.Event()
    unblock = threading.Event()
    unblock.set()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), data))
            received.set()
            unblock.wait(timeout=5)
            if not responses:
                self.send_error(401, self.headers.get("Authorization", ""))
                return
            raw = json.dumps({"choices": [{"message": responses.pop(0)}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests, responses, received, unblock
        finally:
            unblock.set()
            server.shutdown()
            worker.join()


def _tool(op, **params):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "type": "function",
                "id": f"call-{op}",
                "function": {"name": f"robot_{op}", "arguments": json.dumps(params)},
            }
        ],
    }


def test_recorded_gaze_tools_match_http_request(api, tmp_path):
    class Sensors(Session):
        gaze_capability = "full"
        feedback_mode = "b2"
        agent_prompt_options = dict(
            robot="unitree_g1_plus", hand_id="none", grip_modes=(), gaze_capability="full", measurement_refs=True
        )

    url, requests, responses, _, _ = api
    responses.extend([_tool("observe"), _tool("finish", status="success", summary="Visible")])
    config = DriverRunConfig("Check", tmp_path / "records", "student", api_base_url=url)
    _assert_turns(OpenAICompatDriver().run(Sensors(), config), ["observe", "finish"])
    tools = json.loads((config.record_dir / "tools.json").read_text())
    assert tools == tools_for_gaze("full", measurement_refs=True, grip_modes=())
    for _, _, body in requests:
        assert [t["function"]["parameters"] for t in body["tools"]] == [t["inputSchema"] for t in tools]


@pytest.mark.parametrize("from_env", [False, True], ids=["config", "env"])
def test_openai_multimodal(api, tmp_path, monkeypatch, from_env):
    url, requests, responses, _, _ = api
    secret = "sk-test-secret-7d912"
    config = DriverRunConfig("My task", tmp_path / "records", None)
    if from_env:
        monkeypatch.setenv("S0_LLM_URL", url)
        monkeypatch.setenv("S0_LLM_MODEL", "student-vlm")
        monkeypatch.setenv("S0_LLM_KEY", secret)
    else:
        config.api_base_url = url + "/v1/"
        config.model = "student-vlm"
        config.api_key = secret
        monkeypatch.setenv("S0_LLM_URL", "invalid")
        monkeypatch.setenv("S0_LLM_MODEL", "ignored")
        monkeypatch.setenv("S0_LLM_KEY", "ignored")
    responses.extend(
        [
            _tool("observe"),
            _tool("perceive", observation_id="frame1", points=[{"x": 3, "y": 4}]),
            _tool("execute", observation_id="frame1", command={"wait_s": 0.5}),
            _tool("finish", status="success", summary=f"Done {secret}"),
        ]
    )
    responses[0]["content"] = f"Looking {secret}"
    events = []
    result = OpenAICompatDriver().run(Session(), config, events.append)
    ops = ["observe", "perceive", "execute", "finish"]
    _assert_turns(result, ops)
    assert len(requests) == 4 and not responses
    assert result.model == "student-vlm"
    assert [e.message for e in events if e.kind == "tool_result"] == ops
    assert secret not in repr(events) + repr(result) + repr(config)
    for index, (path, auth, body) in enumerate(requests):
        assert (path, auth) == ("/v1/chat/completions", f"Bearer {secret}")
        assert body["model"] == "student-vlm"
        assert body["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["inputSchema"],
                },
            }
            for t in MCP_TOOLS
        ]
        messages = body["messages"]
        assert messages[0]["content"] == build_codex_system_prompt("My task", 20, **Session.agent_prompt_options)
        assert "benchmark_result" not in json.dumps(messages)
        assert secret not in json.dumps(messages)
        if index:
            assert messages[-2]["role"] == "tool"
            assert messages[-2]["tool_call_id"] == f"call-{ops[index - 1]}"
            assert json.loads(messages[-2]["content"])["calls_remaining"] == 20 - index
            assert messages[-1]["role"] == "user"
            image = messages[-1]["content"][-1]["image_url"]["url"]
            assert image.startswith("data:image/jpeg;base64,")
            jpg = config.record_dir / f"turn_images/turn_{index:03d}.jpg"
            assert base64.b64decode(image.split(",")[1]) == jpg.read_bytes()
    for file in config.record_dir.rglob("*"):
        if file.is_file():
            raw = file.read_bytes()
            assert secret.encode() not in raw
            assert b"image_jpeg_b64" not in raw and b"data:image" not in raw
            assert image.split(",")[1].encode() not in raw


def test_openai_budget_and_stale_observation(api, tmp_path):
    url, requests, responses, _, _ = api
    responses.extend(
        [
            _tool("observe"),
            _tool("execute", observation_id="old", command={}),
            _tool("observe"),  # refused on final finish-only turn -> budget_exhausted
        ]
    )
    config = DriverRunConfig(
        "", tmp_path, "vlm", api_base_url=url + "/v1/chat/completions", max_calls=2
    )
    result = OpenAICompatDriver().run(Session(), config)
    assert result.status == "budget_exhausted" and result.calls_used == 2
    assert len(requests) == 3 and requests[0][1] is None
    assert [t["function"]["name"] for t in requests[-1][2]["tools"]] == ["robot_finish"]
    assert _records(result.turns_path)[-1]["response"]["reason"] == "STALE_OBSERVATION_ID"


def test_openai_allows_final_finish_after_budget(api, tmp_path):
    url, requests, responses, _, _ = api
    responses.extend(
        [
            _tool("observe"),
            _tool("finish", status="success", summary="Completed at budget"),
        ]
    )
    config = DriverRunConfig("", tmp_path, "vlm", api_base_url=url, max_calls=1)
    result = OpenAICompatDriver().run(Session(), config)
    assert result.status == "completed" and result.calls_used == 1
    assert result.finish_report["status"] == "success"
    assert [t["function"]["name"] for t in requests[-1][2]["tools"]] == ["robot_finish"]


def test_env_api_key_not_forwarded_to_overridden_origin(api, tmp_path, monkeypatch):
    url, requests, responses, _, _ = api
    secret = "sk-server-env-secret-999"
    monkeypatch.setenv("S0_LLM_URL", "https://trusted-api.example.com/v1")
    monkeypatch.setenv("S0_LLM_KEY", secret)
    responses.append(_tool("finish", status="success", summary="ok"))
    config = DriverRunConfig("", tmp_path / "override", "vlm", api_base_url=url)
    result = OpenAICompatDriver().run(Session(), config)
    assert result.status == "completed"
    assert requests[0][1] is None


def test_openai_malformed_tool_batch_no_side_effects(api, tmp_path):
    url, _, responses, _, _ = api
    bad_batch = _tool("observe")
    bad_batch["tool_calls"].append(
        {"type": "function", "function": {"name": "robot_observe", "arguments": "{}"}}
    )
    responses.append(bad_batch)
    config = DriverRunConfig("", tmp_path, "vlm", api_base_url=url)
    result = OpenAICompatDriver().run(Session(), config)
    assert result.status == "error" and result.calls_used == 0
    assert not _records(result.turns_path)


def test_cancel_during_blocked_session_execute(api, tmp_path):
    url, _, responses, _, _ = api
    entered = threading.Event()
    released = threading.Event()

    class BlockingSession(Session):
        def cancel(self):
            released.set()

        def execute(self, command, observation_id):
            entered.set()
            released.wait(timeout=5)
            return super().execute(command, observation_id)

    responses.extend([_tool("observe"), _tool("execute", observation_id="frame1", command={"wait_s": 0.5})])
    stop = threading.Event()

    def stopper():
        if entered.wait(timeout=3):
            stop.set()

    threading.Thread(target=stopper, daemon=True).start()
    start = time.monotonic()
    config = DriverRunConfig("", tmp_path, "vlm", api_base_url=url)
    result = OpenAICompatDriver().run(BlockingSession(), config, cancel_event=stop)
    assert entered.is_set() and released.is_set()
    assert time.monotonic() - start < 3.0
    assert result.status == "cancelled"


def test_rejected_observation_keeps_stop_reason(tmp_path):
    class EndedSession(Session):
        def observe(self):
            return {"status": "rejected", "reason": "EPISODE_FINISHED"}

    class TimedDriver(CodexDriver):
        def _run(self, run):
            self.reply = run.broker.handle_request("observe")

    driver = TimedDriver()
    result = driver.run(EndedSession(), DriverRunConfig("", tmp_path, "test"))
    assert driver.reply["status"] == "rejected" and driver.reply["reason"] == "EPISODE_FINISHED"
    assert result.calls_used == 1 and not result.leakage_violations


def test_incomplete_tool_log_cannot_pass_shutdown_audit(tmp_path):
    entered, release = threading.Event(), threading.Event()

    class SlowSession(Session):
        def execute(self, command, observation_id):
            entered.set()
            release.wait(timeout=8)
            return super().execute(command, observation_id)

    class InterruptedDriver(CodexDriver):
        def _run(self, run):
            run.broker.handle_request("observe")
            args = {"observation_id": "frame1", "command": {"wait_s": 0.5}}
            self.worker = threading.Thread(target=run.broker.handle_request, args=("execute", args))
            self.worker.start()
            assert entered.wait(timeout=2)

    driver = InterruptedDriver()
    try:
        result = driver.run(SlowSession(), DriverRunConfig("", tmp_path, "test"))
        assert result.status == "error" and "audit incomplete" in result.error
        assert result.leakage_violations == 1
    finally:
        release.set()
        driver.worker.join(timeout=2)
    assert not driver.worker.is_alive() and len(_records(result.turns_path)) == 2


def test_openai_rejects_unsafe_call_id(api, tmp_path):
    url, _, responses, _, _ = api
    secret = "sk-callid-secret"
    bad = _tool("observe")
    bad["tool_calls"][0]["id"] = f"call-{secret}"
    responses.append(bad)
    config = DriverRunConfig("", tmp_path, "vlm", api_base_url=url, api_key=secret)
    result = OpenAICompatDriver().run(Session(), config)
    assert result.status == "error" and result.calls_used == 0
    assert secret not in result.events_path.read_text() + result.turns_path.read_text()


def test_setup_failure_hides_private_paths(tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    result = OpenAICompatDriver().run(Session(), DriverRunConfig("", blocker / "sub", "vlm"))
    assert result.status == "error"
    assert str(tmp_path) not in (result.error or "")


def test_openai_grouped_calls(api, tmp_path):
    url, requests, responses, _, _ = api
    first = _tool("observe")
    region = _tool(
        "perceive_region",
        observation_id="frame1",
        boxes=[
            {
                "x1": 0,
                "y1": 0,
                "x2": 10,
                "y2": 10,
            }
        ],
    )
    first["tool_calls"].extend(region["tool_calls"])
    responses.extend([first, _tool("finish", status="failed", summary="Unclear")])
    config = DriverRunConfig("", tmp_path, "vlm", api_base_url=url)
    result = OpenAICompatDriver().run(Session(), config)
    assert result.finish_report["status"] == "failed"
    followup = requests[-1][2]["messages"]
    assert [m["role"] for m in followup[-3:]] == ["tool", "tool", "user"]
    assert [m["tool_call_id"] for m in followup[-3:-1]] == ["call-observe", "call-perceive_region"]


@pytest.mark.parametrize("cancel", [True, False], ids=["stop", "timeout"])
def test_openai_interrupt_inflight(api, tmp_path, cancel):
    url, _, responses, received, unblock = api
    responses.append(_tool("observe"))
    unblock.clear()
    stop = threading.Event()
    config = DriverRunConfig(
        "", tmp_path, "vlm", api_base_url=url, wall_clock_budget_s=5 if cancel else 0.25
    )
    if cancel:

        def stop_when_pending():
            if received.wait(timeout=2):
                stop.set()

        threading.Thread(target=stop_when_pending, daemon=True).start()
    start = time.monotonic()
    result = OpenAICompatDriver().run(Session(), config, cancel_event=stop)
    assert received.is_set() and time.monotonic() - start < 2
    assert result.status == ("cancelled" if cancel else "timeout")
    assert result.calls_used == 0 and not _records(result.turns_path)


def test_openai_error_does_not_echo_credentials(api, tmp_path):
    url, _, _, _, _ = api
    config = DriverRunConfig("", tmp_path, "vlm", api_base_url=url, api_key="sk-private-secret")
    events = []
    result = OpenAICompatDriver().run(Session(), config, events.append)
    assert result.status == "error" and "HTTP 401" in result.error
    assert config.api_key not in repr(events) + repr(result) + result.events_path.read_text()


def test_stop_before_dispatch(api, tmp_path):
    url, _, responses, _, _ = api
    responses.append(_tool("observe"))
    stop = threading.Event()

    def stop_on_call(event):
        if event.kind == "tool_call":
            stop.set()

    config = DriverRunConfig("", tmp_path, "vlm", api_base_url=url)
    result = OpenAICompatDriver().run(Session(), config, stop_on_call, stop)
    assert result.status == "cancelled" and result.calls_used == 0
    assert not _records(result.turns_path)


def test_audit_fails_closed_after_finish(api, tmp_path):
    url, _, responses, _, _ = api
    responses.append(_tool("finish", status="failed", summary="No view"))
    config = DriverRunConfig("", tmp_path, "vlm", api_base_url=url)

    def corrupt_turn_log(event):
        if event.kind == "tool_result":
            with (tmp_path / "agent_turns.jsonl").open("a") as log:
                log.write('{"data":"scene.xml"}\n')

    result = OpenAICompatDriver().run(Session(), config, corrupt_turn_log)
    assert result.status == "error" and result.leakage_violations == 1
    assert "scene.xml" not in result.error


def test_reject_image_in_tool_arguments(api, tmp_path):
    url, _, responses, _, _ = api
    secret = "sk-hidden-secret"
    responses.append(_tool("observe", hidden={"image_jpeg_b64": secret}))
    config = DriverRunConfig("", tmp_path, "vlm", api_base_url=url, api_key=secret)
    result = OpenAICompatDriver().run(Session(), config)
    assert result.status == "error" and result.calls_used == 0
    assert secret not in result.turns_path.read_text() + result.events_path.read_text()


def test_live_broker_start_failure_cleans_sock_dir(tmp_path, monkeypatch):
    from web.drivers import base as drivers_base

    created = []
    real_mkdtemp = drivers_base.tempfile.mkdtemp

    def track_mkdtemp(*args, **kwargs):
        d = real_mkdtemp(*args, **kwargs)
        created.append(Path(d))
        return d

    def fail_server(*args, **kwargs):
        raise OSError("bind failed")

    monkeypatch.setattr(drivers_base.tempfile, "mkdtemp", track_mkdtemp)
    monkeypatch.setattr(drivers_base, "_UnixHTTPServer", fail_server)
    broker = drivers_base._LiveBroker(
        Session(), DriverRunConfig("", tmp_path, "vlm"), lambda *_: None, "", threading.Event()
    )
    with pytest.raises(OSError, match="bind failed"):
        broker.start()
    assert len(created) == 1 and not created[0].exists()
