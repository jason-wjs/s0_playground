"""Zero-leakage UNIX-socket RobotBroker and isolated Codex MCP episode runner."""

from __future__ import annotations

import base64
import http.server
import io
import json
import os
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from harness.mcp_server import MCP_PELVIS_Z_MAX_M
from harness.public_schema import public_response
from harness.verifier import FORBIDDEN_PATH_RE, FORBIDDEN_PRIVATE_TOKENS

ALLOWED_BROKER_OPS: frozenset[str] = frozenset(
    {"observe", "perceive", "perceive_region", "execute", "finish"}
)

DEFAULT_PRIVATE_TOKENS: tuple[str, ...] = FORBIDDEN_PRIVATE_TOKENS

PROVENANCE_PUBLIC_MCP: dict[str, str] = {
    "interface": "mcp",
    "tool_surface": "public_mcp",
    "perception_mode": "visual_only",
    "actor_type": "llm_mcp",
}


def encode_rgb_jpeg_b64(rgb: np.ndarray, quality: int = 85) -> tuple[str, bytes]:
    """Encode an ``(H, W, 3)`` uint8 RGB array to JPEG bytes and base64 ASCII string."""
    arr = np.asarray(rgb, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=int(quality))
    raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii"), raw


class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


class RobotBroker:
    """Strict P2 visual-only zero-leakage broker mediating MCP calls to ``HarnessSession``.

    Enforces:
      - Op whitelist (``observe``, ``perceive``, ``perceive_region``, ``execute``, ``finish``)
      - Fresh ``observation_id`` validation on ``perceive``, ``perceive_region``, and ``execute``
      - Call budget & wall-clock deadline (``finish`` is always allowed)
      - Recursive output sanitization stripping ``record_dir`` and private tokens/canaries
      - L0 provenance logging to ``record_dir / 'agent_turns.jsonl'``
      - Private UNIX domain socket (``0o600``) inside a ``0o700`` temp dir
    """

    def __init__(
        self,
        session: Any,
        record_dir: str | Path,
        *,
        max_calls: int = 20,
        wall_clock_budget_s: float = 600.0,
        public_image_dir: str | Path | None = None,
        extra_forbidden_tokens: Sequence[str] = (),
        jpeg_quality: int = 85,
    ) -> None:
        self.session = session
        self.record_dir = Path(record_dir).resolve()
        self.record_dir.mkdir(parents=True, exist_ok=True)
        self.max_calls = int(max_calls)
        self.wall_clock_budget_s = float(wall_clock_budget_s)
        self.public_image_dir = (
            None if public_image_dir is None else Path(public_image_dir).resolve()
        )
        if self.public_image_dir is not None:
            self.public_image_dir.mkdir(parents=True, exist_ok=True)
        self.jpeg_quality = int(jpeg_quality)
        # The caller owns this label. An isolated probe must not mark itself
        # as a model or change provenance on a concurrent agent connection.
        self.provenance = dict(PROVENANCE_PUBLIC_MCP)

        self._turn_images_dir = self.record_dir / "turn_images"
        self._turn_images_dir.mkdir(parents=True, exist_ok=True)
        self._turns_path = self.record_dir / "agent_turns.jsonl"
        if self._turns_path.exists():
            self._turns_path.unlink()

        # Build redaction list (longest first so full paths are redacted cleanly)
        tokens: list[str] = [
            str(self.record_dir),
            self.record_dir.name,
            *DEFAULT_PRIVATE_TOKENS,
            *[str(t) for t in extra_forbidden_tokens if t],
        ]
        # Deduplicate while preserving longest-first order
        seen: set[str] = set()
        ordered: list[str] = []
        for tok in sorted(tokens, key=len, reverse=True):
            if tok and tok not in seen:
                seen.add(tok)
                ordered.append(tok)
        self._forbidden_tokens: tuple[str, ...] = tuple(ordered)

        self._lock = threading.Lock()
        self._start_wall_s: float = time.monotonic()
        self._calls_used: int = 0
        self._turn_index: int = 0
        self._current_obs_id: str | None = None
        self._checkpoint_ids: set[str] = set()
        self._finished: bool = False
        self._finish_report: dict[str, Any] | None = None

        self._sock_dir: Path | None = None
        self._socket_path: Path | None = None
        self._server: _UnixHTTPServer | None = None
        self._server_thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def calls_used(self) -> int:
        return self._calls_used

    @property
    def current_observation_id(self) -> str | None:
        return self._current_obs_id

    @property
    def finish_report(self) -> dict[str, Any] | None:
        return None if self._finish_report is None else dict(self._finish_report)

    @property
    def socket_path(self) -> Path | None:
        return self._socket_path

    # ------------------------------------------------------------------
    # Sanitization & Logging
    # ------------------------------------------------------------------

    def _sanitize_str(self, text: str) -> str:
        out = text
        for tok in self._forbidden_tokens:
            if tok in out:
                out = out.replace(tok, "[REDACTED]")
        out = FORBIDDEN_PATH_RE.sub("[REDACTED_PATH]", out)
        return out

    def _sanitize_payload(self, obj: dict, op: str | None = None) -> dict:
        """Only public tool output may cross the session boundary."""
        return public_response(
            self._redact_payload(obj), op, feedback_mode=getattr(self.session, "feedback_mode", "b0")
        )

    def _redact_payload(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self._sanitize_str(obj)
        if isinstance(obj, dict):
            return {
                self._sanitize_str(str(k)): (
                    v if (str(k) == "image_jpeg_b64" and isinstance(v, str)) else self._redact_payload(v)
                )
                for k, v in obj.items()
            }
        if isinstance(obj, list):
            return [self._redact_payload(x) for x in obj]
        if isinstance(obj, tuple):
            return [self._redact_payload(x) for x in obj]
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return obj

    def _log_turn(
        self,
        op: str,
        params: dict[str, Any],
        response: dict[str, Any],
        image_rel_path: str | None,
        elapsed_ms: float,
    ) -> None:
        self._turn_index += 1
        resp_summary = {
            k: v
            for k, v in response.items()
            if k not in ("image_jpeg_b64", "rgb")
        }
        if "observation" in resp_summary and isinstance(resp_summary["observation"], dict):
            resp_summary["observation"] = {
                k: v
                for k, v in resp_summary["observation"].items()
                if k not in ("image_jpeg_b64", "rgb")
            }
        if "intermediate_observations" in resp_summary:
            resp_summary["intermediate_observations"] = [
                {k: v for k, v in obs.items() if k != "image_jpeg_b64"}
                for obs in resp_summary["intermediate_observations"]
            ]
        record = {
            "turn_index": self._turn_index,
            "timestamp_s": round(time.time(), 4),
            "elapsed_ms": round(elapsed_ms, 2),
            "op": op,
            "calls_used": self._calls_used,
            "request": self._redact_payload(params),
            "response": self._sanitize_payload(resp_summary, op),
            "image_rel_path": image_rel_path,
            **self.provenance,
        }
        with self._turns_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _extract_and_encode_image(self, payload: dict[str, Any], suffix="") -> tuple[dict[str, Any], str | None]:
        """Pull out ``rgb`` array (top-level or nested under ``observation``), JPEG-encode, save privately."""
        rgb = None
        if isinstance(payload.get("rgb"), np.ndarray):
            rgb = payload.pop("rgb")
        elif isinstance(payload.get("observation"), dict) and isinstance(
            payload["observation"].get("rgb"), np.ndarray
        ):
            rgb = payload["observation"].pop("rgb")

        image_rel_path: str | None = None
        if rgb is not None:
            b64, raw_bytes = encode_rgb_jpeg_b64(rgb, quality=self.jpeg_quality)
            payload["image_jpeg_b64"] = b64
            payload["image_mime"] = "image/jpeg"
            img_name = f"turn_{self._turn_index + 1:03d}{suffix}.jpg"
            (self._turn_images_dir / img_name).write_bytes(raw_bytes)
            image_rel_path = f"turn_images/{img_name}"
            if self.public_image_dir is not None:
                pub_path = self.public_image_dir / img_name
                pub_path.write_bytes(raw_bytes)
        return payload, image_rel_path

    # ------------------------------------------------------------------
    # Synchronous Request Dispatcher
    # ------------------------------------------------------------------

    def handle_request(self, op: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Process one whitelisted broker operation safely and return sanitized JSON dict."""
        t0 = time.monotonic()
        params = dict(params or {})

        with self._lock:
            if op not in ALLOWED_BROKER_OPS:
                resp = self._sanitize_payload(
                    {
                        "status": "error",
                        "reason": "FORBIDDEN_OP",
                        "message": f"Operation {op!r} is not allowed; permitted: {sorted(ALLOWED_BROKER_OPS)}",
                    }
                )
                return resp

            # Enforce call budget & wall-clock deadline (finish is ALWAYS permitted!)
            elapsed_wall = time.monotonic() - self._start_wall_s
            if op != "finish":
                if self._finished:
                    resp = self._sanitize_payload(
                        {
                            "status": "rejected",
                            "reason": "EPISODE_FINISHED",
                            "message": "Episode has already finished.",
                        }
                    )
                    self._log_turn(op, params, resp, None, (time.monotonic() - t0) * 1000.0)
                    return resp
                if self._calls_used >= self.max_calls:
                    resp = self._sanitize_payload(
                        {
                            "status": "rejected",
                            "reason": "BUDGET_EXCEEDED",
                            "message": (
                                f"Call budget exhausted ({self._calls_used}/{self.max_calls}). "
                                "Call robot_finish now."
                            ),
                            "calls_used": self._calls_used,
                            "max_calls": self.max_calls,
                        }
                    )
                    self._log_turn(op, params, resp, None, (time.monotonic() - t0) * 1000.0)
                    return resp
                if elapsed_wall >= self.wall_clock_budget_s:
                    resp = self._sanitize_payload(
                        {
                            "status": "rejected",
                            "reason": "WALL_CLOCK_EXCEEDED",
                            "message": (
                                f"Wall-clock budget exceeded ({elapsed_wall:.1f}s >= {self.wall_clock_budget_s:.1f}s). "
                                "Call robot_finish now."
                            ),
                        }
                    )
                    self._log_turn(op, params, resp, None, (time.monotonic() - t0) * 1000.0)
                    return resp

            # Validate observation_id freshness on perceive, perceive_region, and execute
            if op in ("perceive", "perceive_region", "execute"):
                obs_id = params.get("observation_id")
                checkpoint = op != "execute" and str(obs_id) in self._checkpoint_ids
                if not obs_id or self._current_obs_id is None or (str(obs_id) != self._current_obs_id and not checkpoint):
                    self._calls_used += 1
                    resp = self._sanitize_payload(
                        {
                            "status": "rejected",
                            "reason": "STALE_OBSERVATION_ID",
                            "message": (
                                f"Invalid or stale observation_id={obs_id!r} "
                                f"(current={self._current_obs_id!r}); call robot_observe first."
                            ),
                            "expected_observation_id": self._current_obs_id,
                            "calls_remaining": max(0, self.max_calls - self._calls_used),
                        }
                    )
                    self._log_turn(op, params, resp, None, (time.monotonic() - t0) * 1000.0)
                    return resp

            # Dispatch to session
            image_rel_path: str | None = None
            try:
                if op == "observe":
                    self._calls_used += 1
                    raw = dict(self.session.observe())
                    if raw.get("status") not in ("rejected", "error"):
                        self._current_obs_id = str(raw["observation_id"])
                        self._checkpoint_ids.clear()
                        raw["status"] = "ok"
                        raw, image_rel_path = self._extract_and_encode_image(raw)
                    raw["calls_remaining"] = max(0, self.max_calls - self._calls_used)
                    resp = self._sanitize_payload(raw, op)

                elif op == "perceive":
                    self._calls_used += 1
                    points = params.get("points")
                    if not isinstance(points, list) or len(points) == 0:
                        resp = self._sanitize_payload(
                            {
                                "status": "rejected",
                                "reason": "INVALID_SCHEMA",
                                "message": "perceive requires a non-empty list 'points'.",
                                "calls_remaining": max(0, self.max_calls - self._calls_used),
                            }
                        )
                    else:
                        raw = dict(self.session.perceive(points, str(params["observation_id"])))
                        raw["calls_remaining"] = max(0, self.max_calls - self._calls_used)
                        raw, image_rel_path = self._extract_and_encode_image(raw)
                        resp = self._sanitize_payload(raw, op)

                elif op == "perceive_region":
                    self._calls_used += 1
                    boxes = params.get("boxes")
                    if not isinstance(boxes, list) or len(boxes) == 0:
                        resp = self._sanitize_payload(
                            {
                                "status": "rejected",
                                "reason": "INVALID_SCHEMA",
                                "message": "perceive_region requires a non-empty list 'boxes'.",
                                "calls_remaining": max(0, self.max_calls - self._calls_used),
                            }
                        )
                    else:
                        raw = dict(
                            self.session.perceive_region(boxes, str(params["observation_id"]))
                        )
                        raw["calls_remaining"] = max(0, self.max_calls - self._calls_used)
                        raw, image_rel_path = self._extract_and_encode_image(raw)
                        resp = self._sanitize_payload(raw, op)

                elif op == "execute":
                    self._calls_used += 1
                    cmd = params.get("command")
                    if cmd is None:
                        # Also tolerate flat Sparse5Command fields passed alongside observation_id
                        cmd = {
                            k: v
                            for k, v in params.items()
                            if k != "observation_id" and v is not None
                        }
                    raw = dict(self.session.execute(cmd, str(params["observation_id"])))
                    obs_block = raw.get("observation")
                    if isinstance(obs_block, dict) and obs_block.get("observation_id"):
                        self._current_obs_id = str(obs_block["observation_id"])
                        self._checkpoint_ids.clear()
                    for i, obs in enumerate(raw.get("intermediate_observations", [])):
                        self._checkpoint_ids.add(obs["observation_id"])
                        # A paused checkpoint is also the final image.
                        if obs["observation_id"] != self._current_obs_id:
                            self._extract_and_encode_image(obs, f"_checkpoint_{i + 1}")
                    raw["calls_remaining"] = max(0, self.max_calls - self._calls_used)
                    raw, image_rel_path = self._extract_and_encode_image(raw)
                    resp = self._sanitize_payload(raw, op)

                else:  # finish (always permitted)
                    status_str = str(params.get("status", "failed")).strip().lower()
                    if status_str not in ("success", "failed", "aborted"):
                        status_str = "failed"
                    summary = str(params.get("summary", ""))
                    self._finished = True
                    self._finish_report = {
                        "status": status_str,
                        "summary": self._sanitize_str(summary),
                        "calls_used": self._calls_used,
                        "wall_time_s": round(time.monotonic() - self._start_wall_s, 3),
                    }
                    resp = self._sanitize_payload(
                        {
                            "status": "ok",
                            "finished": True,
                            "reported_status": status_str,
                            "message": "Episode finish recorded.",
                        }
                    )
            except Exception as exc:
                resp = self._sanitize_payload(
                    {
                        "status": "error",
                        "reason": type(exc).__name__,
                        "message": str(exc),
                        "calls_remaining": max(0, self.max_calls - self._calls_used),
                    }
                )

            self._log_turn(op, params, resp, image_rel_path, (time.monotonic() - t0) * 1000.0)
            return resp

    # ------------------------------------------------------------------
    # Private UNIX Domain Socket HTTP Server
    # ------------------------------------------------------------------

    def start(self) -> Path:
        """Start JSON-over-HTTP broker on a private ``0o600`` UNIX domain socket."""
        if self._server is not None and self._socket_path is not None:
            return self._socket_path

        sock_dir = Path(tempfile.mkdtemp(prefix="s0_broker_"))
        os.chmod(sock_dir, 0o700)
        sock_path = sock_dir / ("streaming.sock" if getattr(self.session, "streaming", False) else "broker.sock")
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
                except Exception as exc:
                    self._send_json(
                        400,
                        broker_ref._sanitize_payload(
                            {"status": "error", "reason": "BAD_REQUEST", "message": str(exc)}
                        ),
                    )
                finally:
                    # Each ThreadingMixIn request runs on its own thread; close any EGL renderers
                    # created on this request thread right here on the exact owning thread.
                    close_fn = getattr(broker_ref.session, "close_current_thread_renderers", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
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
                    except Exception:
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

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        if self._server_thread is not None:
            self._server_thread.join(timeout=3.0)
            self._server_thread = None
        if self._sock_dir is not None:
            shutil.rmtree(self._sock_dir, ignore_errors=True)
            self._sock_dir = None
            self._socket_path = None


# ---------------------------------------------------------------------------
# Isolated Codex MCP Episode Runner
# ---------------------------------------------------------------------------


def build_codex_system_prompt(
    task_prompt: str,
    max_calls: int,
    *,
    robot: str = "Unitree G1",
    hand_id: str = "native 7-DoF Dex3",
    grip_modes: tuple[str, ...] = ("open", "closed", "power", "pinch", "lateral"),
    camera: str = "robot0_head_camera",
    camera_tilt_deg: float = 44,
    pitch_bounds_deg: tuple[float, float] = (-15, 29),
    pelvis_bounds_m: tuple[float, float] = (0.55, 0.80),
    timing: str | None = None,
    dex3_pocket: bool = False,
    gaze_capability: str = "locked",
    measurement_refs: bool = False,
    waypoint_release: bool | None = None,
    yaw_limits_deg: tuple[float, float] | None = None,
    strict_b2_contract: bool = False,
) -> str:
    """Describe the active simulator. Defaults are for the native G1 MCP runner."""
    max_z = min(pelvis_bounds_m[1], MCP_PELVIS_Z_MAX_M)
    # Round inward so a model copying the displayed limit will pass validation.
    max_pitch = np.floor(pitch_bounds_deg[1] * 100) / 100
    allow_waypoint_release = bool(measurement_refs) if waypoint_release is None else bool(waypoint_release)
    if grip_modes:
        hardware = f"with {hand_id} hands"
        grip = f'`grip`: {"|".join(json.dumps(mode) for mode in grip_modes)}, `grip_at`: "start"|"end"'
        grip += ' or, for open only, "waypoint_N" (count from 1).' if allow_waypoint_release else "."
        orientation_tips = """- Palm orientation guidance:
  - `orientation="down"` is most natural for horizontal bars/handles and top-down grasps;
  - `orientation="inward"` is best for vertical handles, cans, bottles, and side grasps (note hand geometry: `left` hand `"inward"` palm faces right/`-Y`, `right` hand `"inward"` palm faces left/`+Y` — choose the hand whose fingers enter the open gap behind a vertical handle or approach an object from its clear side);
  - Avoid `forward` or extreme `up` supination at chest height (wrist joint limits and awkward torque)."""
        grasp_tips = """
- After closing fingers on an object (`grip: "power"` or `"pinch"`, `grip_at: "end"`, `wait_s: 0.25`), check the fresh image before lifting or transporting.
- When placing an object, open the gripper, withdraw the hand cleanly away (`home: true` or lift >= 15 cm), and settle briefly (`wait_s >= 0.8`) so the object rests completely untouched."""
        if dex3_pocket:
            grasp_tips = """
- Dex3 waypoints and palm_pos_O locate the grasp pocket, about 3 cm in front of the palm surface along palm_normal_O. Aim at the object's center for a wrap grasp. For surface contact, allow for this offset.
- thumb_dir_O follows the distal thumb. The open thumb projects about 6 cm beyond the pocket along the palm normal. Approach with clearance. To support a broad object under a lip, form fists before moving inward.
- Use closed for a moderate wrap, power for a tight fist, pinch for a small edge. A grip change takes 0.30 s from grip_at. With grip_at="end", set wait_s >= 0.4 and inspect the result before lifting."""
            if not allow_waypoint_release:
                grasp_tips += """
- Set the object down first. Open while stationary, then withdraw in a separate motion. Allow time to settle before reporting success."""
        if allow_waypoint_release:
            grasp_tips += """
- Set down before opening. If support and clearance are known, combine placement and retreat. With grip="open", grip_at="waypoint_2" starts opening at the second planned waypoint even if tracking lags. Repeat the placement pose for 0.4 s inside the motion, then retract opposite palm_normal_O and slightly back from the fingertips. If unsure, stop and inspect first. Confirm the object has settled."""
    else:
        hardware = "with bare wrists (hand=none, no actuated fingers)"
        grip = (
            "Omit `grip` and `grip_at`. You cannot close fingers or grasp. "
            'If the task requires grasping, finish with status="failed" and explain the missing hand.'
        )
        orientation_tips = ""
        grasp_tips = ""
    if timing is None:
        timing = (
            "Every observation and execute receipt reports `sim_time_remaining_s` "
            "(out of `sim_time_budget_s`) and `steps_remaining`. Use brisk `duration_s` "
            "(`0.8-1.5 s` for reaches/pulls, `0.2-0.3 s` `wait_s` for grip close)."
        )
    camera_tip = f"- The head camera (`{camera}`) is FIXED to the torso and pitched ~{camera_tilt_deg:g} deg downward (there is NO neck pan/tilt). To look up/down/sideways, lean/twist the torso via `torso_rpy_deg` (`[roll, pitch, yaw]`, pitch in `[{pitch_bounds_deg[0]:g}, {max_pitch:g}]` deg, yaw in `[-45, 45]` deg) or turn the base via `base_move.turn_deg`."
    if robot == "unitree_g1_plus" and gaze_capability == "locked":
        camera_tip = (
            f"- Head camera {camera} is held at neutral, pitched {camera_tilt_deg:g} deg down. "
            "Use torso_rpy_deg or base_move.turn_deg to change the view."
        )
    if gaze_capability != "locked":
        camera_tip = (
            f"- Head camera {camera} is pitched {camera_tilt_deg:g} deg down at neutral. "
            "In command.gaze, set pitch_deg (positive down) and/or yaw_deg (positive left) "
            "within the tool limits. Gaze alone holds the body for duration_s (default 0.6)."
        )
        if yaw_limits_deg is not None and tuple(yaw_limits_deg) != (-115.0, 115.0):
            camera_tip += f" Valid yaw_deg range is [{yaw_limits_deg[0]:g}, {yaw_limits_deg[1]:g}] deg."
        if gaze_capability in ("target", "stabilize", "full"):
            camera_tip += " Alternatively set gaze.target_O to a measured [x,y,z] in the current O."
        if gaze_capability in ("stabilize", "full"):
            camera_tip += " Add gaze.stabilize=true to track this point throughout body motion."
        if gaze_capability == "full":
            camera_tip += (
                " Set command.observe_at to up to four fractions strictly between 0 and 1. "
                "Use their IDs for perception in each view's own O. Set pause_after_observe=true "
                "to end at the first view and replan. Execute only from the latest view."
            )
    vision_tip = (
        "Always call `robot_observe` first, then `robot_perceive` / `robot_perceive_region` on visible targets "
        "before reaching. Use the coordinates in that view's frame `O`."
    )
    receipt = "a proprioceptive receipt" if (measurement_refs or strict_b2_contract) else "a tracking receipt"
    waypoint_timing = ' "t_frac": 0.5,'
    if measurement_refs:
        receipt = "a proprioceptive receipt"
        waypoint_timing = ""
        vision_tip = (
            "Call `robot_observe` first. Use the fresh observation returned by each execute. "
            'For geometry checks use points=[{"x":x,"y":y}] or boxes=[{"x1":x1,"y1":y1,"x2":x2,"y2":y2}]. '
            'For a quaternion use "orientation":{"quat_wxyz":[w,x,y,z]}. '
            'Omit t_frac for a single waypoint. For timed waypoints increase t_frac towards 1.'
        )
        if gaze_capability in ("target", "stabilize", "full"):
            camera_tip += (
                " gaze.target_O also accepts the same pixel or measurement reference as a hand waypoint. "
                "Use offset_O=[0,0,0] to look at the surface while reaching near it."
            )
        if gaze_capability in ("stabilize", "full"):
            camera_tip += (
                " During a walk or crouch, pair target_O with stabilize=true to keep the point in view. "
                "A single aim defaults to stabilization off. Head motion is limited to 120 deg/s and "
                "400 deg/s². Check neck_state at exposure before planning another turn."
            )
        camera_tip += (
            ' In a hand waypoint with frame O, use "pos":{"norm_xy":[500,500],'
            '"offset_O":[0,0,0.05]} to reach 5 cm above its measured depth in one call. '
            'Replace the example pixel with your [x,y] in 0–1000 or use "measurement_id" from robot_perceive '
            'in place of "norm_xy". Avoid background and edges. '
            'Use the latest observation only. Reobserve and remeasure if the target moves or a reference expires. '
            'Use finger errors and the next image to check a grasp. Actual contact is unknown.'
        )
    return f"""You are controlling a {robot} humanoid robot {hardware} in a physics simulator.

TASK GOAL:
{task_prompt}

AVAILABLE MCP TOOLS (budget: {max_calls} calls; robot_finish is always allowed):
1. `robot_observe()`: Capture a fresh ego RGB image (with 0-1000 X/Y axis ticks) and current proprioception in robot-centric frame `O` (origin on ground under pelvis, +X forward, +Y left, +Z up).
2. `robot_perceive(observation_id, points)`: Unproject `points=[{{"x":500,"y":500}}]` (0-1000) pixel coordinates from the current image into 3D surface measurements `[x, y, z]` in frame `O`.
3. `robot_perceive_region(observation_id, boxes)`: Unproject `boxes=[{{"x1":400,"y1":400,"x2":600,"y2":600}}]` (0-1000) boxes into robust 3D bounding boxes (`median_O`, `center_O`, `bbox_min_O`, `bbox_max_O`, `size_m`) in frame `O`.
4. `robot_execute(observation_id, command)`: Execute a whole-body parallel command and receive {receipt} + fresh observation.
5. `robot_finish(status, summary)`: End the episode. Set `status="success"` ONLY if you have visually confirmed the task goal is genuinely completed; otherwise set `status="failed"`.

HARDWARE & CAMERA FACTS:
{camera_tip}
- {vision_tip}
- Palm orientation presets: `"inward"`, `"down"`, `"up"`, `"forward"`, or custom `{{"normal": [nx,ny,nz], "fingers": [fx,fy,fz]}}`.
{orientation_tips}

COMMAND SCHEMA (`command` dict in `robot_execute`):
- `duration_s` (optional float in [0.4, 8.0] for body commands{", or [0.1, 10.0] for gaze-only commands" if (measurement_refs or strict_b2_contract) else ""}), `wait_s` (optional float in [0.0, 4.0]), `auto_slow` (default true).
- `base_move`: `{{"target_xy": [dx, dy], "turn_deg": deg}}` in frame `O` (can run simultaneously with `hands`, `pelvis_z`, `torso_rpy_deg`!).
- `pelvis_z`: float in [{pelvis_bounds_m[0]:g}, {max_z:g}] m if specified. Omit to retain the current height.
- `torso_rpy_deg`: `[roll, pitch, yaw]` in degrees.
- `hands`: `{{"left": ..., "right": ...}}` where each hand takes:
  - `frame`: `"O"` (world-fixed in current observation frame) or `"pelvis"` (moves with pelvis while walking/carrying),
  - `waypoints`: list of `{{"pos": [x, y, z],{waypoint_timing} "orientation": "inward"|"down"|"up"|"forward"}}`,
  - `home`: true (return arm to neutral stance),
  - {grip}

STRATEGY & TIMING TIPS:
- {timing}
- Combine motions cleanly: e.g., walk closer (`base_move`) before reaching, or pull a door/drawer while stepping back or rotating the torso simultaneously (`base_move` + `torso_rpy_deg` + `hands` in `frame="O"`).{grasp_tips}
- When opening a drawer or hinged door, pull it generously open (at least halfway / clearly wide open along its slide or hinge arc, not just slightly ajar) and hold briefly (`wait_s >= 0.5`) so it does not rebound.
- Be honest with `robot_finish`: never claim `"success"` unless the final image clearly shows the goal satisfied.
"""


def run_codex_episode(
    task_id: str,
    record_dir: str | Path,
    *,
    seed: int = 0,
    episode: int = 0,
    paused: bool = True,
    model: str = "gpt-6.2-sol",
    reasoning_effort: str = "medium",
    max_calls: int = 20,
    wall_clock_budget_s: float = 600.0,
    record_video: bool = False,
    policy_yaml: str | Path | None = None,
    codex_bin: str = "codex",
    mcp_python: str | None = None,
    ignore_step_budget: bool = False,
    step_budget_multiplier: float = 1.0,
) -> dict[str, Any]:
    """Run one zero-leakage Codex MCP episode and persist ``episode.json`` + ``codex_events.jsonl``."""
    from harness.env_adapter import DEFAULT_POLICY_YAML
    from harness.session import HarnessSession

    rec_dir = Path(record_dir).resolve()
    rec_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[1]
    pol_yaml = Path(policy_yaml).resolve() if policy_yaml is not None else DEFAULT_POLICY_YAML
    py_exe = mcp_python or sys.executable
    eff_mult = max(1.0, float(step_budget_multiplier))

    t0_wall = time.monotonic()
    session = HarnessSession(
        task_id=task_id,
        record_dir=rec_dir,
        seed=seed,
        episode=episode,
        paused=paused,
        policy_yaml=pol_yaml,
        record_video=record_video,
        ignore_step_budget=ignore_step_budget,
        step_budget_multiplier=eff_mult,
    )
    broker = RobotBroker(
        session,
        rec_dir,
        max_calls=max_calls,
        wall_clock_budget_s=wall_clock_budget_s,
    )

    tmp_workspace = Path(tempfile.mkdtemp(prefix="s0_codex_ws_"))
    tmp_codex_home = Path(tempfile.mkdtemp(prefix="s0_codex_home_"))
    os.chmod(tmp_workspace, 0o700)
    os.chmod(tmp_codex_home, 0o700)

    # Copy ONLY ~/.codex/auth.json into isolated CODEX_HOME
    user_auth = Path.home() / ".codex" / "auth.json"
    if user_auth.is_file():
        shutil.copy2(user_auth, tmp_codex_home / "auth.json")
        os.chmod(tmp_codex_home / "auth.json", 0o600)

    codex_returncode: int | None = None
    codex_error: str | None = None
    sock_path: Path | None = None
    task_prompt_str: str = ""

    try:
        sock_path = broker.start()
        task_prompt_str = str(session.task_prompt or "")
        prompt_text = build_codex_system_prompt(task_prompt_str, max_calls=max_calls)

        mcp_args_toml = json.dumps(["-m", "harness.mcp_server", "--socket", str(sock_path)])
        cmd = [
            codex_bin,
            "exec",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "--json",
            "--ephemeral",
            "--dangerously-bypass-approvals-and-sandbox",
            "-m",
            str(model),
            "-C",
            str(tmp_workspace),
            "-c",
            f'model_reasoning_effort="{reasoning_effort}"',
            "-c",
            'approval_policy="never"',
            "-c",
            'web_search="disabled"',
            "-c",
            "features.multi_agent=false",
            "-c",
            "features.shell_tool=false",
            "-c",
            "features.apps=false",
            "-c",
            "mcp_servers.s0_robot.required=true",
            "-c",
            f'mcp_servers.s0_robot.command="{py_exe}"',
            "-c",
            f"mcp_servers.s0_robot.args={mcp_args_toml}",
            "-c",
            f'mcp_servers.s0_robot.env.PYTHONPATH="{repo_root}"',
            "--",
            prompt_text,
        ]

        env = os.environ.copy()
        env["CODEX_HOME"] = str(tmp_codex_home)
        env["PYTHONPATH"] = str(repo_root)

        events_path = rec_dir / "codex_events.jsonl"
        stderr_path = rec_dir / "codex_stderr.log"

        with events_path.open("wb") as f_out, stderr_path.open("wb") as f_err:
            proc = subprocess.run(
                cmd,
                cwd=str(tmp_workspace),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=f_out,
                stderr=f_err,
                timeout=max(60.0, wall_clock_budget_s + 30.0),
                check=False,
            )
            codex_returncode = int(proc.returncode)
    except Exception as exc:
        codex_error = f"{type(exc).__name__}: {exc}"
    finally:
        # Stop broker first so its socket worker thread closes its own thread-local EGL renderers cleanly!
        broker.stop()
        idle_stats = {}
        try:
            idle_stats = session.get_idle_stats()
        except Exception:
            pass
        final_score = {}
        try:
            final_score = session.close()
        except Exception:
            pass
        shutil.rmtree(tmp_workspace, ignore_errors=True)
        shutil.rmtree(tmp_codex_home, ignore_errors=True)

    wall_total_s = round(time.monotonic() - t0_wall, 3)
    episode_meta = {
        "task_id": task_id,
        "task_prompt": task_prompt_str,
        "seed": seed,
        "episode": episode,
        "paused": paused,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "max_calls": max_calls,
        "step_budget_multiplier": eff_mult,
        "calls_used": broker.calls_used,
        "wall_time_s": wall_total_s,
        "codex_returncode": codex_returncode,
        "codex_error": codex_error,
        "finish_report": broker.finish_report,
        "idle_stats": idle_stats,
        "final_score": final_score,
        **PROVENANCE_PUBLIC_MCP,
    }
    (rec_dir / "episode.json").write_text(json.dumps(episode_meta, indent=2), encoding="utf-8")
    return episode_meta
