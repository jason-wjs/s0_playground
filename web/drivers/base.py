"""Common lifecycle for visual-only robot agents. The caller owns the session."""

from __future__ import annotations

import http.server
import json
import os
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, TextIO
from urllib.parse import urlsplit

from harness.broker import RobotBroker, _UnixHTTPServer, build_codex_system_prompt
from harness.mcp_server import tools_for_gaze
from harness.public_schema import public_turn
from harness.verifier import FORBIDDEN_PATH_RE, FORBIDDEN_PRIVATE_TOKENS

EventKind = Literal["status", "assistant", "tool_call", "tool_result", "error", "done"]


@dataclass
class DriverAvailability:
    driver_id: str
    display_name: str
    available: bool
    reason: str
    binary_path: str | None
    default_model: str
    suggested_models: list[str]
    requires_api_config: bool


@dataclass
class DriverEvent:
    kind: EventKind
    timestamp_s: float
    message: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class DriverRunConfig:
    task_prompt: str
    record_dir: str | Path
    model: str | None
    reasoning_effort: str = "medium"
    max_calls: int = 20
    wall_clock_budget_s: float = 600.0
    binary_path: str | Path | None = None
    api_base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    extra_env: dict[str, str] | None = field(default=None, repr=False)


@dataclass
class DriverRunResult:
    driver_id: str
    model: str
    status: str
    returncode: int | None
    calls_used: int
    wall_time_s: float
    finish_report: dict[str, Any] | None
    error: str | None
    events_path: Path
    turns_path: Path
    leakage_violations: int


EventCallback = Callable[[DriverEvent], None]


def _origin(url: str) -> tuple[str, str, int | None] | None:
    if not url:
        return None
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    port = parts.port
    if port is None:
        port = 443 if parts.scheme == "https" else 80
    return (parts.scheme.lower(), parts.hostname.lower(), port)


def _resolve_api_key(config: DriverRunConfig) -> str:
    if config.api_key:
        return config.api_key
    env_key = os.getenv("S0_LLM_KEY", "")
    if not env_key:
        return ""
    if not config.api_base_url:
        return env_key
    env_origin = _origin(os.getenv("S0_LLM_URL", ""))
    cfg_origin = _origin(config.api_base_url)
    if env_origin is not None and env_origin == cfg_origin:
        return env_key
    return ""


def _contains_image_field(value: Any) -> bool:
    if isinstance(value, dict):
        if "image_jpeg_b64" in value:
            return True
        return any(_contains_image_field(v) for v in value.values())
    if isinstance(value, list):
        return any(_contains_image_field(item) for item in value)
    return False


def audit_turns_zero_leakage(
    turns_path: str | Path,
    record_dir: str | Path,
    extra_tokens: Sequence[str] = (),
    *,
    feedback_mode: str = "b0",
) -> list[str]:
    """Apply the verifier's V0 checks without echoing private values in diagnostics."""
    violations = []
    tokens = tuple(
        t
        for t in (*FORBIDDEN_PRIVATE_TOKENS, str(Path(record_dir).resolve()), *extra_tokens)
        if t
    )
    try:
        with Path(turns_path).open(encoding="utf-8") as turns:
            for number, line in enumerate(turns, 1):
                if not line.strip():
                    continue
                try:
                    # Decode escapes before checking for private paths and tokens.
                    turn = json.loads(line)
                    text = json.dumps(turn, ensure_ascii=False)
                except ValueError:
                    violations.append(f"Line {number}: invalid JSON")
                    continue
                if any(token in text for token in tokens):
                    violations.append(f"Line {number}: private token")
                elif FORBIDDEN_PATH_RE.search(text):
                    violations.append(f"Line {number}: absolute path")
                elif not public_turn(turn, feedback_mode=feedback_mode) or _contains_image_field(turn):
                    violations.append(f"Line {number}: field outside the public tool schema")
    except (OSError, UnicodeError):
        violations.append("Unreadable turn log")
    return violations


class _Stopped(Exception):
    """Cooperative stop with a public run status."""


class _LiveBroker(RobotBroker):
    """Use the same callbacks for in-process calls and UNIX socket requests."""

    def __init__(
        self,
        session: Any,
        config: DriverRunConfig,
        emit: Callable,
        key: str,
        cancel: threading.Event,
    ):
        super().__init__(
            session,
            config.record_dir,
            max_calls=config.max_calls,
            wall_clock_budget_s=config.wall_clock_budget_s,
            extra_forbidden_tokens=(key,),
        )
        self.emit = emit
        self.cancel = cancel
        self._dispatch_lock = threading.Lock()
        self.dispatch_drained = False
        self._closed = False

    def start(self) -> Path:
        if self._server is not None and self._socket_path is not None:
            return self._socket_path
        sock_dir = Path(tempfile.mkdtemp(prefix="s0_broker_"))
        server = None
        try:
            os.chmod(sock_dir, 0o700)
            sock_path = sock_dir / "broker.sock"
            broker_ref = self

            class _Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                    return

                def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def do_GET(self) -> None:  # noqa: N802
                    if self.path == "/health":
                        self._send_json(200, {"ok": True})
                    else:
                        self._send_json(404, {"status": "error", "reason": "NOT_FOUND"})

                def do_POST(self) -> None:  # noqa: N802
                    if self.path != "/rpc":
                        self._send_json(404, {"status": "error", "reason": "NOT_FOUND"})
                        return
                    try:
                        length = int(self.headers.get("Content-Length", "0"))
                        raw_body = self.rfile.read(length) if length > 0 else b"{}"
                        req = json.loads(raw_body.decode("utf-8"))
                        op = str(req.get("op", ""))
                        params = req.get("params") or {}
                        resp = broker_ref.handle_request(op, params)
                        self._send_json(200, resp)
                    except Exception as exc:  # noqa: BLE001
                        self._send_json(
                            400,
                            broker_ref._sanitize_payload(
                                {"status": "error", "reason": "BAD_REQUEST", "message": str(exc)}
                            ),
                        )
                    finally:
                        close_fn = getattr(broker_ref.session, "close_current_thread_renderers", None)
                        if callable(close_fn):
                            try:
                                close_fn()
                            except Exception:  # noqa: BLE001
                                pass

            server = _UnixHTTPServer(str(sock_path), _Handler)
            os.chmod(sock_path, 0o600)

            def _serve_and_cleanup() -> None:
                try:
                    server.serve_forever()
                finally:
                    close_fn = getattr(broker_ref.session, "close_current_thread_renderers", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:  # noqa: BLE001
                            pass

            thread = threading.Thread(
                target=_serve_and_cleanup, name="s0-robot-broker", daemon=True
            )
            thread.start()
            self._sock_dir = sock_dir
            self._socket_path = sock_path
            self._server = server
            self._server_thread = thread
            return sock_path
        except Exception:
            if server is not None:
                try:
                    server.server_close()
                except Exception:  # noqa: BLE001
                    pass
            shutil.rmtree(sock_dir, ignore_errors=True)
            self._sock_dir = None
            raise

    def handle_request(self, op: str, params: dict | None = None) -> dict:
        if _contains_image_field(params):
            return {
                "status": "rejected",
                "reason": "FORBIDDEN_IMAGE_ARGUMENT",
                "message": "Unexpected image_jpeg_b64 field in tool arguments.",
            }
        with self._dispatch_lock:
            if self._closed:
                return {"status": "rejected", "reason": "EPISODE_FINISHED"}
            self.emit("tool_call", op, {"op": op, "request": params or {}})
            if self.cancel.is_set():
                return {"status": "rejected", "reason": "CANCELLED"}
            response = super().handle_request(op, params)
            if self._closed:
                return response  # The event sink may have closed while the tool was in flight.
            summary = {k: v for k, v in response.items() if k != "image_jpeg_b64"}
            if "intermediate_observations" in summary:
                summary["intermediate_observations"] = [
                    {k: v for k, v in obs.items() if k != "image_jpeg_b64"}
                    for obs in summary["intermediate_observations"]
                ]
            self.emit(
                "tool_result",
                op,
                {
                    "op": op,
                    "response": summary,
                    "calls_used": self.calls_used,
                },
            )
            return response

    def stop(self) -> None:
        self._closed = True
        cancel_fn = getattr(self.session, "cancel", None)
        if callable(cancel_fn):
            try:
                cancel_fn()
            except Exception:  # noqa: BLE001 - best-effort cooperative cancel
                pass
        # Bounded drain of any in-flight execute so Stop never hangs indefinitely.
        self.dispatch_drained = self._dispatch_lock.acquire(timeout=2.0)
        try:
            super().stop()
        finally:
            if self.dispatch_drained:
                self._dispatch_lock.release()


class _Run:
    def __init__(
        self,
        session: Any,
        config: DriverRunConfig,
        model: str,
        events: TextIO,
        on_event: EventCallback | None,
        cancel_event: threading.Event | None,
        record_events: bool,
    ):
        self.config = config
        self.gaze_capability = getattr(session, "gaze_capability", "locked")
        options = session.agent_prompt_options
        self.measurement_refs = options.get("measurement_refs", False)
        self.strict_b2_contract = options.get("strict_b2_contract", False)
        self.waypoint_release = options.get("waypoint_release")
        self.yaw_limits_deg = options.get("yaw_limits_deg")
        self.grip_modes = (
            options.get("grip_modes") if (self.measurement_refs or self.strict_b2_contract) else None
        )
        self.gaze_only_duration = True if self.strict_b2_contract else None
        self.tools = tools_for_gaze(
            self.gaze_capability,
            measurement_refs=self.measurement_refs,
            grip_modes=self.grip_modes,
            waypoint_release=self.waypoint_release,
            yaw_limits_deg=self.yaw_limits_deg,
            gaze_only_duration=self.gaze_only_duration,
        )
        self.model = model
        self.events = events
        self.on_event = on_event
        self.cancel_event = cancel_event or threading.Event()
        self.record_events = record_events
        self.deadline = time.monotonic() + config.wall_clock_budget_s
        self.returncode: int | None = None
        self.key = _resolve_api_key(config)
        self.broker = _LiveBroker(session, config, self.emit, self.key, self.cancel_event)
        safe_task = self.broker._sanitize_str(str(config.task_prompt or session.task_prompt))
        self.prompt = build_codex_system_prompt(safe_task, config.max_calls, **options)

    def check_stop(self) -> None:
        if self.cancel_event.is_set():
            raise _Stopped("cancelled")
        if time.monotonic() >= self.deadline:
            raise _Stopped("timeout")

    def emit(self, kind: EventKind, message: str, payload: dict | None = None) -> None:
        event = DriverEvent(
            kind,
            time.time(),
            self.broker._sanitize_str(message),
            self.broker._redact_payload(payload or {}),
        )
        # CLI files retain the provider's native NDJSON. HTTP has no native stream.
        if self.record_events:
            self.events.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")
        if self.on_event:
            self.on_event(event)


class AgentDriver(ABC):
    driver_id: str
    display_name: str
    default_model = ""
    record_events = True

    @abstractmethod
    def probe(self, binary_path: str | Path | None = None) -> DriverAvailability: ...

    @abstractmethod
    def _run(self, run: _Run) -> None: ...

    def run(
        self,
        session: Any,
        config: DriverRunConfig,
        on_event: EventCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> DriverRunResult:
        start = time.monotonic()
        model = config.model or self.default_model
        directory = Path(config.record_dir).resolve()
        events_path = directory / f"{self.driver_id}_events.jsonl"
        turns_path = directory / "agent_turns.jsonl"
        status, error = "completed", None
        try:
            directory.mkdir(parents=True, exist_ok=True)
            events_file = events_path.open("w", encoding="utf-8", buffering=1)
        except OSError as exc:
            return DriverRunResult(
                self.driver_id,
                model,
                "error",
                None,
                0,
                round(time.monotonic() - start, 3),
                None,
                f"Setup failed ({type(exc).__name__})",
                events_path,
                turns_path,
                0,
            )
        with events_file as events:
            try:
                run = _Run(
                    session, config, model, events, on_event, cancel_event, self.record_events
                )
                turns_path.touch()
                # Audit a trajectory against the tools offered in that run. The
                # public-field check alone cannot establish argument validity.
                (directory / "tools.json").write_text(json.dumps(run.tools, sort_keys=True, indent=2) + "\n")
            except Exception as exc:  # noqa: BLE001 - path-free setup diagnostics
                return DriverRunResult(
                    self.driver_id,
                    model,
                    "error",
                    None,
                    0,
                    round(time.monotonic() - start, 3),
                    None,
                    f"Setup failed ({type(exc).__name__})",
                    events_path,
                    turns_path,
                    0,
                )
            done_watching = threading.Event()

            def _watch_cancel() -> None:
                while not done_watching.wait(timeout=0.05):
                    if run.cancel_event.is_set():
                        cancel_fn = getattr(session, "cancel", None)
                        if callable(cancel_fn):
                            try:
                                cancel_fn()
                            except Exception:  # noqa: BLE001 - best-effort cancel
                                pass
                        return

            watcher = threading.Thread(
                target=_watch_cancel, name="s0-driver-cancel-watch", daemon=True
            )
            watcher.start()
            try:
                run.emit("status", f"Starting {self.display_name}")
                run.check_stop()
                self._run(run)
            except _Stopped as stop:
                status = str(stop)
            except Exception as exc:  # noqa: BLE001 - report driver failures to the UI
                status = "error"
                error = run.broker._sanitize_str(f"{type(exc).__name__}: {exc}")
            finally:
                done_watching.set()
                watcher.join(timeout=1.0)
                run.broker.stop()
            if not run.broker.dispatch_drained:
                # A late turn may still be written. Never certify a prefix as a complete trace.
                violations = ["Incomplete turn audit"]
                status, error = "error", "Turn audit incomplete. A robot tool was still running at shutdown."
            else:
                violations = audit_turns_zero_leakage(
                    turns_path, directory, extra_tokens=(run.key,) if run.key else (),
                    feedback_mode=getattr(session, "feedback_mode", "b0"),
                )
                if violations:
                    status, error = "error", f"Turn audit failed ({len(violations)} violations)"
            if error:
                run.emit("error", error)
            run.emit("done", status, {"status": status, "calls_used": run.broker.calls_used})
        return DriverRunResult(
            self.driver_id,
            model,
            status,
            run.returncode,
            run.broker.calls_used,
            round(time.monotonic() - start, 3),
            run.broker.finish_report,
            error,
            events_path,
            turns_path,
            len(violations),
        )


REPO_ROOT = Path(__file__).resolve().parents[2]


class _CliDriver(AgentDriver):
    record_events = False
    suggested_models: tuple[str, ...]

    def probe(self, binary_path: str | Path | None = None) -> DriverAvailability:
        override = os.getenv(f"S0_{self.driver_id.upper()}_BIN")
        binary = shutil.which(os.path.expanduser(str(binary_path or override or self.driver_id)))
        reason = "" if binary else f"Install {self.driver_id} or add its executable to PATH."
        return DriverAvailability(
            self.driver_id,
            self.display_name,
            bool(binary),
            reason,
            os.path.abspath(binary) if binary else None,
            self.default_model,
            list(self.suggested_models),
            False,
        )

    @abstractmethod
    def _command(
        self,
        binary: str,
        run: _Run,
        workspace: Path,
        home: Path,
        env: dict[str, str],
        mcp: dict,
    ) -> list[str]: ...

    def _run(self, run: _Run) -> None:
        probe = self.probe(run.config.binary_path)
        if not probe.available or not probe.binary_path:
            raise RuntimeError(probe.reason)
        socket = run.broker.start()
        mcp = {
            "command": sys.executable,
            "args": ["-m", "harness.mcp_server", "--socket", str(socket)],
            "env": {"PYTHONPATH": str(REPO_ROOT)},
        }
        if run.gaze_capability != "locked":
            mcp["args"].extend(["--gaze-capability", run.gaze_capability])
        if run.measurement_refs:
            mcp["args"].append("--measurement-refs")
        if run.waypoint_release is True:
            mcp["args"].append("--waypoint-release")
        elif run.waypoint_release is False:
            mcp["args"].append("--no-waypoint-release")
        if run.yaw_limits_deg is not None:
            mcp["args"].extend(["--yaw-limits", str(run.yaw_limits_deg[0]), str(run.yaw_limits_deg[1])])
        if run.gaze_only_duration:
            mcp["args"].append("--gaze-only-duration")
        if run.grip_modes is not None:
            mcp["args"].extend(["--grip-modes", *run.grip_modes])
        with tempfile.TemporaryDirectory(prefix=f"s0_{self.driver_id}_") as tmp:
            workspace, home = Path(tmp) / "workspace", Path(tmp) / "home"
            workspace.mkdir(mode=0o700)
            home.mkdir(mode=0o700)
            env = {**os.environ, **(run.config.extra_env or {})}
            # Only the MCP subprocess needs to import the simulation checkout.
            env.pop("PYTHONPATH", None)
            env.pop("S0_LLM_KEY", None)
            env["HOME"] = str(home)
            command = self._command(probe.binary_path, run, workspace, home, env, mcp)
            run.check_stop()
            with subprocess.Popen(
                command,
                cwd=workspace,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            ) as proc:
                try:
                    self._stream(proc, run)
                finally:
                    # Always reap the private process group even if the leader already exited.
                    _terminate_group(proc)
                    run.returncode = proc.wait()
                run.check_stop()
                if run.returncode:
                    raise RuntimeError(f"{self.display_name} exited with code {run.returncode}")
                if run.broker.finish_report is None:
                    if run.broker.calls_used >= run.config.max_calls:
                        raise _Stopped("budget_exhausted")
                    raise RuntimeError(f"{self.display_name} exited without calling robot_finish")

    def _stream(self, proc: subprocess.Popen, run: _Run) -> None:
        # Selecting the raw fd keeps Stop responsive even halfway through a line.
        assert proc.stdout is not None
        buffer = bytearray()
        with selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ)
            while True:
                run.check_stop()
                if not selector.select(timeout=0.05):
                    if proc.poll() is not None:
                        break
                    continue
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                buffer.extend(chunk)
                while (end := buffer.find(b"\n")) >= 0:
                    self._line(run, buffer[:end])
                    del buffer[: end + 1]
        if buffer:
            self._line(run, buffer)
        while proc.poll() is None:
            run.check_stop()
            time.sleep(0.05)

    @staticmethod
    def _line(run: _Run, line: bytearray) -> None:
        if not line.strip():
            return
        try:
            data = json.loads(line)
        except ValueError:
            data = {"type": "output", "text": line.decode(errors="replace")}
        if not isinstance(data, dict):
            data = {"type": "output", "text": str(data)}
        data = run.broker._redact_payload(_without_images(data))
        run.events.write(json.dumps(data, ensure_ascii=False) + "\n")
        item = data.get("item") or data
        if not isinstance(item, dict):
            item = data
        name = str(item.get("type", "output"))
        message = item.get("text") or item.get("content") or item.get("message") or name
        kind: EventKind = "status"
        if name in ("agent_message", "assistant") or item.get("role") == "assistant":
            kind = "assistant"
        elif name in ("error", "turn.failed"):
            kind = "error"
        run.emit(kind, str(message), data)


def _without_images(value: Any) -> Any:
    """Drop inline MCP image blocks already recorded as private JPEG files."""
    if isinstance(value, dict):
        if value.get("type") in ("image", "image_url"):
            return {"type": value["type"]}
        return {k: _without_images(v) for k, v in value.items() if k != "image_jpeg_b64"}
    if isinstance(value, list):
        return [_without_images(item) for item in value]
    return value


def _terminate_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        # Stop any remaining children even if the leader exited before SIGTERM.
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _drivers() -> dict[str, AgentDriver]:
    from .agy_driver import AgyDriver
    from .codex_driver import CodexDriver
    from .openai_compat_driver import OpenAICompatDriver

    return {
        driver.driver_id: driver for driver in (CodexDriver(), AgyDriver(), OpenAICompatDriver())
    }


def get_driver(driver_id: str) -> AgentDriver:
    try:
        return _drivers()[driver_id]
    except KeyError:
        raise ValueError(f"Unknown driver {driver_id!r}") from None


def list_available_drivers(
    codex_bin: str | Path | None = None,
    agy_bin: str | Path | None = None,
) -> list[DriverAvailability]:
    paths = {"codex": codex_bin, "agy": agy_bin}
    return [driver.probe(paths.get(name)) for name, driver in _drivers().items()]
