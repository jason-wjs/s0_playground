"""Stdio JSON-RPC 2.0 MCP server forwarding public robot tools to RobotBroker over UNIX socket."""

from __future__ import annotations

import argparse
import http.client
import json
import socket
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, BinaryIO, Protocol

MCP_PELVIS_Z_MAX_M = 0.85
MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "s0_robot", "version": "0.1.0"}


class BrokerClientProtocol(Protocol):
    def call(self, op: str, params: dict[str, Any]) -> dict[str, Any]: ...


class UnixHTTPBrokerClient:
    """Minimal JSON-over-HTTP client speaking to ``RobotBroker`` over a UNIX domain socket."""

    def __init__(self, socket_path: str | Path, timeout_s: float = 120.0) -> None:
        self.socket_path = str(socket_path)
        self.timeout_s = float(timeout_s)

    def call(self, op: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        sock_path = self.socket_path
        timeout_s = self.timeout_s

        class _UnixHTTPConnection(http.client.HTTPConnection):
            def connect(self) -> None:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(timeout_s)
                s.connect(sock_path)
                self.sock = s

        conn = _UnixHTTPConnection("localhost", timeout=timeout_s)
        try:
            body = json.dumps({"op": op, "params": params or {}}, ensure_ascii=False).encode(
                "utf-8"
            )
            conn.request(
                "POST",
                "/rpc",
                body=body,
                headers={"Content-Type": "application/json; charset=utf-8"},
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# MCP Tool Definitions (Matching s0_data/agent_synth/online.py Sparse5Command)
# ---------------------------------------------------------------------------

_PALM_ORIENTATION_SCHEMA: dict[str, Any] = {
    "description": (
        "Target palm orientation: preset ('inward', 'down', 'up', 'forward'), "
        "or {'normal': [nx,ny,nz], 'fingers': [fx,fy,fz]}, or {'quat_wxyz': [w,x,y,z]}."
    ),
    "oneOf": [
        {"type": "string", "enum": ["inward", "down", "up", "forward"]},
        {
            "type": "object",
            "properties": {
                "normal": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "fingers": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "quat_wxyz": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                },
                "palm": {"type": "string", "enum": ["inward", "down", "up", "forward"]},
            },
        },
    ],
}

_HAND_COMMAND_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "frame": {
            "type": "string",
            "enum": ["O", "pelvis"],
            "default": "O",
            "description": "'O' (fixed ground-aligned observation frame) or 'pelvis' (moves with pelvis).",
        },
        "waypoints": {
            "type": "array",
            "minItems": 1,
            "maxItems": 12,
            "items": {
                "type": "object",
                "required": ["pos"],
                "additionalProperties": False,
                "properties": {
                    "pos": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Target palm grasp-pocket [x, y, z] in meters.",
                    },
                    "t_frac": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 1.0,
                    },
                    "duration_s": {"type": "number", "exclusiveMinimum": 0.0},
                    "orientation": _PALM_ORIENTATION_SCHEMA,
                    "palm": {"type": "string", "enum": ["inward", "down", "up", "forward"]},
                    "quat_wxyz": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                },
            },
        },
        "home": {"type": "boolean", "default": False},
        "grip": {
            "type": "string",
            "enum": ["open", "closed", "power", "pinch", "lateral"],
        },
        "grip_at": {
            "type": "string",
            "enum": ["start", "end"],
            "default": "end",
        },
    },
}

_ANKLE_WAYPOINTS_SCHEMA: dict[str, Any] = {
    "type": "array",
    "minItems": 1,
    "maxItems": 12,
    "items": {
        "type": "object",
        "required": ["pos"],
        "additionalProperties": False,
        "properties": {
            "pos": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
            },
            "t_frac": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
            "duration_s": {"type": "number", "exclusiveMinimum": 0.0},
            "rpy_deg": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
            },
            "quat_wxyz": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 4,
                "maxItems": 4,
            },
        },
    },
}

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "robot_observe",
        "description": (
            "Capture a fresh head-camera RGB image (annotated with 0-1000 coordinate ticks) "
            "and current proprioception (pelvis height, torso orientation, left/right palm poses "
            "and grip modes) in observation frame O."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {},
        },
    },
    {
        "name": "robot_perceive",
        "description": (
            "Unproject one or more pixel objects with x and y in [0, 1000] from the current "
            "observation image into 3D surface measurements [x, y, z] in frame O, and return a "
            "marked verification image."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["observation_id", "points"],
            "additionalProperties": False,
            "properties": {
                "observation_id": {"type": "string"},
                "points": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 16,
                    "items": {
                        "type": "object",
                        "required": ["x", "y"],
                        "additionalProperties": False,
                        "properties": {
                            "label": {"type": "string"},
                            "x": {"type": "number", "minimum": 0, "maximum": 1000},
                            "y": {"type": "number", "minimum": 0, "maximum": 1000},
                        },
                    },
                },
            },
        },
    },
    {
        "name": "robot_perceive_region",
        "description": (
            "Unproject box objects with x1, y1, x2 and y2 in [0, 1000] from the "
            "current observation image into robust 3D region bounds (median_O, center_O, "
            "bbox_min_O, bbox_max_O, size_m) in frame O, and return a marked verification image."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["observation_id", "boxes"],
            "additionalProperties": False,
            "properties": {
                "observation_id": {"type": "string"},
                "boxes": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 8,
                    "items": {
                        "type": "object",
                        "required": ["x1", "y1", "x2", "y2"],
                        "additionalProperties": False,
                        "properties": {
                            "label": {"type": "string"},
                            "x1": {"type": "number", "minimum": 0, "maximum": 1000},
                            "y1": {"type": "number", "minimum": 0, "maximum": 1000},
                            "x2": {"type": "number", "minimum": 0, "maximum": 1000},
                            "y2": {"type": "number", "minimum": 0, "maximum": 1000},
                        },
                    },
                },
            },
        },
    },
    {
        "name": "robot_execute",
        "description": (
            "Compile and execute a unified parallel whole-body Sparse5 command (base_move, "
            "pelvis_z, torso_rpy_deg, left/right hands with grip if supported, or direct ankles override) "
            "in frame O, returning a cmd-vs-measured receipt and a fresh head-camera observation."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["observation_id", "command"],
            "additionalProperties": False,
            "properties": {
                "observation_id": {"type": "string"},
                "command": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "duration_s": {"type": "number", "minimum": 0.4, "maximum": 8.0},
                        "wait_s": {"type": "number", "minimum": 0.0, "maximum": 4.0},
                        "auto_slow": {"type": "boolean", "default": True},
                        "base_move": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "target_xy": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 2,
                                    "maxItems": 2,
                                },
                                "turn_deg": {
                                    "type": "number",
                                    "minimum": -360.0,
                                    "maximum": 360.0,
                                },
                                "footsteps": {
                                    "type": "array",
                                    "minItems": 1,
                                    "maxItems": 24,
                                    "items": {
                                        "type": "object",
                                        "required": ["side", "xy"],
                                        "additionalProperties": False,
                                        "properties": {
                                            "side": {"type": "string", "enum": ["left", "right"]},
                                            "xy": {
                                                "type": "array",
                                                "items": {"type": "number"},
                                                "minItems": 2,
                                                "maxItems": 2,
                                            },
                                            "yaw_deg": {"type": "number"},
                                        },
                                    },
                                },
                            },
                        },
                        "pelvis_z": {"type": "number", "minimum": 0.45, "maximum": MCP_PELVIS_Z_MAX_M},
                        "torso_rpy_deg": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 3,
                            "maxItems": 3,
                        },
                        "hands": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "left": _HAND_COMMAND_SCHEMA,
                                "right": _HAND_COMMAND_SCHEMA,
                            },
                        },
                        "ankles": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "left": _ANKLE_WAYPOINTS_SCHEMA,
                                "right": _ANKLE_WAYPOINTS_SCHEMA,
                            },
                        },
                    },
                },
            },
        },
    },
    {
        "name": "robot_finish",
        "description": (
            "Terminate the episode and report your honest visual assessment of task completion "
            "('success', 'failed', or 'aborted') with a concise summary."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["status", "summary"],
            "additionalProperties": False,
            "properties": {
                "status": {"type": "string", "enum": ["success", "failed", "aborted"]},
                "summary": {"type": "string"},
            },
        },
    },
]

_TOOL_NAME_TO_OP: dict[str, str] = {
    "robot_observe": "observe",
    "robot_perceive": "perceive",
    "robot_perceive_region": "perceive_region",
    "robot_execute": "execute",
    "robot_finish": "finish",
}


GAZE_CAPABILITIES = ("locked", "angle", "target", "stabilize", "full")


def tools_for_gaze(
    gaze_capability="locked",
    *,
    measurement_refs=False,
    grip_modes=None,
    waypoint_release=None,
    yaw_limits_deg=None,
    gaze_only_duration=None,
):
    """Build a session-local schema. Native and streaming harnesses default to locked."""
    if gaze_capability not in GAZE_CAPABILITIES:
        raise ValueError("Unknown gaze capability")
    use_waypoint_release = bool(measurement_refs) if waypoint_release is None else bool(waypoint_release)
    use_gaze_only_duration = bool(measurement_refs) if gaze_only_duration is None else bool(gaze_only_duration)
    tools = deepcopy(MCP_TOOLS)
    execute = next(t for t in tools if t["name"] == "robot_execute")
    props = execute["inputSchema"]["properties"]["command"]["properties"]
    if grip_modes is not None:
        for hand in props["hands"]["properties"].values():
            fields = hand["properties"]
            if grip_modes:
                fields["grip"]["enum"] = list(grip_modes)
            else:
                fields.pop("grip", None)
                fields.pop("grip_at", None)
    if use_waypoint_release:
        for hand in props["hands"]["properties"].values():
            fields = hand["properties"]
            if "grip_at" in fields:
                count = fields["waypoints"]["maxItems"]
                fields["grip_at"].update(
                    enum=["start", "end", *(f"waypoint_{i + 1}" for i in range(count))],
                    description="With grip=open only, waypoint_N starts opening at that planned waypoint (1-based).",
                )
    if measurement_refs:
        execute["description"] = (
            "Execute a whole-body command in the latest view's frame O. "
            "Return a proprioceptive receipt and fresh head-camera observation. "
            "For a clear surface, supply norm_xy plus offset_O directly in a hand waypoint."
        )
        reference = {
            "type": "object",
            "description": "A measured point or a visible [x,y] pixel in the latest view, plus an O offset (metres).",
            "additionalProperties": False,
            "required": ["offset_O"],
            "oneOf": [{"required": ["measurement_id"]}, {"required": ["norm_xy"]}],
            "properties": {
                "measurement_id": {"type": "string"},
                "norm_xy": {
                    "type": "array", "minItems": 2, "maxItems": 2,
                    "items": {"type": "number", "minimum": 0, "maximum": 1000},
                },
                "offset_O": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            },
        }
        numeric = _HAND_COMMAND_SCHEMA["properties"]["waypoints"]["items"]["properties"]["pos"]
        for hand in props["hands"]["properties"].values():
            fields = hand["properties"]
            waypoint = fields["waypoints"]["items"]["properties"]
            waypoint["pos"] = {"oneOf": [deepcopy(numeric), reference]}
    elif use_gaze_only_duration:
        execute["description"] = (
            "Execute a whole-body command in the latest view's frame O. "
            "Return a proprioceptive receipt and fresh head-camera observation."
        )
    if gaze_capability == "locked":
        return tools
    yaw_lo, yaw_hi = (-115, 115) if yaw_limits_deg is None else (float(yaw_limits_deg[0]), float(yaw_limits_deg[1]))
    angles = {
        "pitch_deg": {"type": "number", "minimum": -25, "maximum": 36},
        "yaw_deg": {"type": "number", "minimum": yaw_lo, "maximum": yaw_hi},
    }
    gaze = {
        "type": "object", "properties": angles.copy(), "additionalProperties": False,
        "oneOf": [{"anyOf": [{"required": [key]} for key in angles],
                   "properties": {"frame": {"const": "torso"}, "target_O": False}}],
    }
    gaze["properties"]["frame"] = {"type": "string", "enum": ["torso", "O"]}
    gaze["properties"]["max_rate_deg_s"] = {
        "type": "number", "exclusiveMinimum": 0, "maximum": 360,
        "description": "Per-axis speed request. S0 caps it at 120 deg/s and ramps at up to 400 deg/s².",
    }
    if gaze_capability != "angle":
        point = {
            "type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
        }
        gaze["properties"]["target_O"] = {"oneOf": [point, reference]} if measurement_refs else point
        # A spatial target and direct angles are mutually exclusive.
        gaze["oneOf"].append({"required": ["target_O"], "properties": {
            "frame": {"const": "O"}, "pitch_deg": False, "yaw_deg": False,
        }})
    if gaze_capability in ("stabilize", "full"):
        gaze["properties"]["stabilize"] = {"type": "boolean"}
        gaze["not"] = {"required": ["stabilize"], "not": {"required": ["target_O"]}}
    props["gaze"] = gaze
    if use_gaze_only_duration:
        command = execute["inputSchema"]["properties"]["command"]
        body_duration = props["duration_s"]
        props["duration_s"] = {
            "type": "number", "minimum": 0.1, "maximum": 10,
            "description": "0.4–8 s for body commands, 0.1–10 s for gaze alone.",
        }
        gaze_only_keys = ["duration_s", "gaze"]
        if gaze_capability == "full":
            gaze_only_keys.extend(["observe_at", "pause_after_observe"])
        command["anyOf"] = [
            {"properties": {"duration_s": body_duration}},
            {"required": ["gaze"], "propertyNames": {
                "enum": gaze_only_keys,
            }},
        ]
    if gaze_capability == "full":
        props["observe_at"] = {
            "type": "array", "maxItems": 4,
            "items": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
        }
        props["pause_after_observe"] = {"type": "boolean", "default": False}
    return tools


def pop_images(response):
    """Keep JPEGs out of tool text, in checkpoint order followed by the final view."""
    images = []
    for obs in [*response.get("intermediate_observations", []), response]:
        image = obs.pop("image_jpeg_b64", None)
        mime = obs.pop("image_mime", "image/jpeg")
        if image:
            oid = obs.get("observation_id") or obs.get("observation", {}).get("observation_id")
            images.append((oid, mime, image))
    return images


class MCPServerHandler:
    """Protocol-level JSON-RPC 2.0 MCP handler (directly unit-testable in-process)."""

    def __init__(
        self,
        client: BrokerClientProtocol,
        gaze_capability="locked",
        *,
        measurement_refs=False,
        grip_modes=None,
        waypoint_release=None,
        yaw_limits_deg=None,
        gaze_only_duration=None,
    ) -> None:
        self.client = client
        self.tools = tools_for_gaze(
            gaze_capability,
            measurement_refs=measurement_refs,
            grip_modes=grip_modes,
            waypoint_release=waypoint_release,
            yaw_limits_deg=yaw_limits_deg,
            gaze_only_duration=gaze_only_duration,
        )
        if Path(getattr(client, "socket_path", "")).name == "streaming.sock":
            execute = next(t for t in self.tools if t["name"] == "robot_execute")
            command = execute["inputSchema"]["properties"]["command"]
            stage = deepcopy(command)
            command["properties"].update({
                "mode": {"enum": ["check", "dispatch", "replace", "chain", "stop", "status"]},
                "stages": {"type": "array", "items": stage, "minItems": 1, "maxItems": 4},
                "run_id": {"type": "integer", "minimum": 1},
            })

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 request/notification dict and return response dict (or None)."""
        if not isinstance(msg, dict):
            return self._error(None, -32600, "Invalid Request")

        if msg.get("jsonrpc") != "2.0":
            req_id = msg.get("id") if "id" in msg else None
            return self._error(req_id, -32600, "Invalid Request: 'jsonrpc' must be '2.0'")

        # JSON-RPC 2.0: any message without 'id' is a notification -> MUST NOT reply!
        if "id" not in msg:
            return None

        req_id = msg.get("id")
        method = msg.get("method")
        if not isinstance(method, str) or not method:
            return self._error(req_id, -32600, "Invalid Request: 'method' must be a non-empty string")
        params = msg.get("params") or {}

        if method == "notifications/initialized" or method.startswith("notifications/"):
            return None

        if method == "initialize":
            client_ver = params.get("protocolVersion") if isinstance(params, dict) else None
            ver = str(client_ver) if client_ver else MCP_PROTOCOL_VERSION
            return self._result(
                req_id,
                {
                    "protocolVersion": ver,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": SERVER_INFO,
                },
            )

        if method == "ping":
            return self._result(req_id, {})

        if method == "tools/list":
            return self._result(req_id, {"tools": self.tools})

        if method == "tools/call":
            if not isinstance(params, dict):
                return self._error(req_id, -32602, "tools/call params must be an object")
            tool_name = str(params.get("name", ""))
            arguments = params.get("arguments") or {}
            if tool_name not in _TOOL_NAME_TO_OP:
                return self._error(req_id, -32602, f"Unknown tool {tool_name!r}")
            op = _TOOL_NAME_TO_OP[tool_name]
            try:
                broker_resp = self.client.call(op, arguments)
            except Exception as exc:
                return self._result(
                    req_id,
                    {
                        "isError": True,
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {"status": "error", "reason": type(exc).__name__, "message": str(exc)}
                                ),
                            }
                        ],
                    },
                )

            resp_copy = dict(broker_resp)
            images = pop_images(resp_copy)

            content: list[dict[str, Any]] = [
                {"type": "text", "text": json.dumps(resp_copy, ensure_ascii=False)}
            ]
            for oid, img_mime, img_b64 in images:
                if len(images) > 1:
                    content.append({"type": "text", "text": f"Image {oid}"})
                content.append(
                    {
                        "type": "image",
                        "data": img_b64,
                        "mimeType": str(img_mime),
                    }
                )
            is_err = resp_copy.get("status") in ("error", "rejected")
            return self._result(req_id, {"content": content, "isError": is_err})

        return self._error(req_id, -32601, f"Method not found: {method!r}")

    @staticmethod
    def _result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": int(code), "message": str(message)}}


def _read_jsonrpc_message(stream: BinaryIO) -> tuple[dict[str, Any] | None, bool]:
    """Read one JSON-RPC message (newline-delimited OR Content-Length framed). Returns (msg, used_cl)."""
    while True:
        line = stream.readline()
        if not line:
            return None, False
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            # Consume remaining header lines until blank line
            while True:
                hdr = stream.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stream.read(length)
            if not body:
                return None, True
            return json.loads(body.decode("utf-8")), True
        return json.loads(stripped.decode("utf-8")), False


def _write_jsonrpc_message(stream: BinaryIO, payload: dict[str, Any], use_content_length: bool) -> None:
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if use_content_length:
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
        stream.write(header + raw)
    else:
        stream.write(raw + b"\n")
    stream.flush()


def serve_stdio(
    socket_path: str | Path,
    gaze_capability="locked",
    *,
    measurement_refs=False,
    grip_modes=None,
    waypoint_release=None,
    yaw_limits_deg=None,
    gaze_only_duration=None,
) -> int:
    """Run MCP stdio JSON-RPC 2.0 server until stdin EOF."""
    client = UnixHTTPBrokerClient(socket_path)
    handler = MCPServerHandler(
        client,
        gaze_capability,
        measurement_refs=measurement_refs,
        grip_modes=grip_modes,
        waypoint_release=waypoint_release,
        yaw_limits_deg=yaw_limits_deg,
        gaze_only_duration=gaze_only_duration,
    )
    in_stream = sys.stdin.buffer
    out_stream = sys.stdout.buffer

    while True:
        try:
            msg, used_cl = _read_jsonrpc_message(in_stream)
        except Exception as exc:
            err = handler._error(None, -32700, f"Parse error: {exc}")
            _write_jsonrpc_message(out_stream, err, use_content_length=False)
            continue
        if msg is None:
            break
        resp = handler.handle_message(msg)
        if resp is not None:
            _write_jsonrpc_message(out_stream, resp, use_content_length=used_cl)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S0 Robot MCP stdio server")
    parser.add_argument("--socket", required=True, help="Path to RobotBroker UNIX domain socket")
    parser.add_argument("--gaze-capability", choices=GAZE_CAPABILITIES, default="locked")
    parser.add_argument("--measurement-refs", action="store_true")
    parser.add_argument("--waypoint-release", dest="waypoint_release", action="store_true", default=None)
    parser.add_argument("--no-waypoint-release", dest="waypoint_release", action="store_false")
    parser.add_argument("--yaw-limits", nargs=2, type=float, metavar=("MIN", "MAX"), default=None)
    parser.add_argument("--gaze-only-duration", action="store_true", default=None)
    parser.add_argument("--grip-modes", nargs="*", choices=_HAND_COMMAND_SCHEMA["properties"]["grip"]["enum"])
    args = parser.parse_args(argv)
    return serve_stdio(
        args.socket,
        args.gaze_capability,
        measurement_refs=args.measurement_refs,
        grip_modes=args.grip_modes,
        waypoint_release=args.waypoint_release,
        yaw_limits_deg=tuple(args.yaw_limits) if args.yaw_limits is not None else None,
        gaze_only_duration=args.gaze_only_duration,
    )


if __name__ == "__main__":
    raise SystemExit(main())
