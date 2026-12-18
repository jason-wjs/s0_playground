"""OpenAI-compatible Chat Completions client. Images stay in the request history."""

from __future__ import annotations

import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from harness.mcp_server import MCP_TOOLS, pop_images, tools_for_gaze

from .base import AgentDriver, DriverAvailability, _Run, _Stopped


def _tools(capability, *, measurement_refs=False, grip_modes=None):
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["inputSchema"],
            },
        }
        for tool in tools_for_gaze(capability, measurement_refs=measurement_refs, grip_modes=grip_modes)
    ]


_OPS = {tool["name"]: tool["name"].removeprefix("robot_") for tool in MCP_TOOLS}


def _check_params(obj: dict) -> dict:
    if "image_jpeg_b64" in obj:
        raise ValueError("Unexpected image in tool arguments")
    return obj


def _endpoint(base: str) -> str:
    url = urlsplit(base)
    if url.scheme not in ("http", "https") or not url.hostname:
        raise ValueError("Set api_base_url or S0_LLM_URL to an HTTP(S) API base URL.")
    path = url.path.rstrip("/") or "/v1"
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    return urlunsplit(url._replace(path=path))


def _completion(
    run: _Run, url: str, messages: list[dict], *, tools: list[dict]
) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps({"model": run.model, "messages": messages, "tools": tools}).encode(),
        headers={"Content-Type": "application/json"},
    )
    if run.key:
        request.add_unredirected_header("Authorization", f"Bearer {run.key}")

    # A blocked urllib read cannot be interrupted by an Event. Only the network
    # operation runs off-thread, so a late reply can never touch the robot or log.
    replies: queue.Queue = queue.Queue(maxsize=1)
    timeout = max(0.01, run.deadline - time.monotonic())

    def post() -> None:
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                replies.put(json.load(response)["choices"][0]["message"])
        except urllib.error.HTTPError as exc:
            exc.close()
            replies.put(RuntimeError(f"Chat Completions returned HTTP {exc.code}"))
        except Exception as exc:  # noqa: BLE001 - deliver worker failures to the caller
            # Never include a provider response body, URL or request headers.
            replies.put(RuntimeError(f"Chat Completions failed ({type(exc).__name__})"))

    threading.Thread(target=post, name="s0-chat-completion", daemon=True).start()
    while True:
        run.check_stop()
        try:
            result = replies.get(timeout=0.05)
        except queue.Empty:
            continue
        run.check_stop()
        if isinstance(result, Exception):
            raise result
        if not isinstance(result, dict):
            raise TypeError("Expected an assistant message")
        return result


class OpenAICompatDriver(AgentDriver):
    driver_id = "openai_compat"
    display_name = "OpenAI-compatible"

    @property
    def default_model(self) -> str:
        return os.getenv("S0_LLM_MODEL", "")

    def probe(self, binary_path: str | Path | None = None) -> DriverAvailability:
        # Always selectable: the UI can supply a URL/model, and local servers may be keyless.
        model = self.default_model
        return DriverAvailability(
            self.driver_id,
            self.display_name,
            True,
            "",
            None,
            model,
            [model] if model else [],
            True,
        )

    def _run(self, run: _Run) -> None:
        url = _endpoint(run.config.api_base_url or os.getenv("S0_LLM_URL", ""))
        if not run.model:
            raise ValueError("Set model or S0_LLM_MODEL.")
        messages: list[dict[str, Any]] = [{"role": "user", "content": run.prompt}]
        tools = _tools(run.gaze_capability, measurement_refs=run.measurement_refs, grip_modes=run.grip_modes)
        final_finish_turn = False
        while True:
            run.check_stop()
            budget_exhausted = run.broker.calls_used >= run.config.max_calls
            if budget_exhausted:
                if final_finish_turn:
                    raise _Stopped("budget_exhausted")
                final_finish_turn = True
                messages.append(
                    {
                        "role": "user",
                        "content": "Call budget reached. Submit robot_finish now.",
                    }
                )
                active_tools = [t for t in tools if t["function"]["name"] == "robot_finish"]
            else:
                active_tools = tools

            message = _completion(run, url, messages, tools=active_tools)
            raw_content = message.get("content")
            content = (
                run.broker._sanitize_str(raw_content)
                if isinstance(raw_content, str) and raw_content
                else None
            )
            if content:
                run.emit("assistant", content)
            calls = message.get("tool_calls")
            if not isinstance(calls, list) or not calls:
                if final_finish_turn:
                    raise _Stopped("budget_exhausted")
                raise ValueError("Assistant stopped without calling robot_finish")

            # Validate all tool envelopes before dispatching any side effects.
            parsed_batch: list[tuple[str, str, str, dict[str, Any]]] = []
            sanitized_calls: list[dict[str, Any]] = []
            projected_calls = run.broker.calls_used
            for call in calls:
                if not isinstance(call, dict):
                    raise TypeError("Expected tool_call entry to be a JSON object")
                call_id = call.get("id")
                function = call.get("function")
                if not isinstance(call_id, str) or not call_id:
                    raise ValueError("Missing tool_call id")
                if run.broker._sanitize_str(call_id) != call_id:
                    raise ValueError("Unsafe tool_call id")
                if not isinstance(function, dict):
                    raise TypeError("Missing tool_call function object")
                tool_name = function.get("name")
                op = _OPS.get(tool_name) if isinstance(tool_name, str) else None
                if not op:
                    raise ValueError("Unknown robot tool")
                if op != "finish":
                    if final_finish_turn or projected_calls >= run.config.max_calls:
                        raise _Stopped("budget_exhausted")
                    projected_calls += 1
                raw_args = function.get("arguments")
                if not isinstance(raw_args, str):
                    raise TypeError("Expected tool arguments JSON string")
                params = json.loads(raw_args, object_hook=_check_params)
                if not isinstance(params, dict):
                    raise TypeError("Expected tool arguments to be a JSON object")
                safe_params = run.broker._redact_payload(params)
                parsed_batch.append((call_id, tool_name, op, safe_params))
                sanitized_calls.append(
                    {
                        "type": "function",
                        "id": call_id,
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps(safe_params, ensure_ascii=False),
                        },
                    }
                )

            messages.append({"role": "assistant", "content": content, "tool_calls": sanitized_calls})
            images = []
            for call_id, tool_name, op, params in parsed_batch:
                run.check_stop()
                result = run.broker.handle_request(op, params)
                if result.get("finished"):
                    return
                views = pop_images(result)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
                for oid, mime, image in views:
                    images.extend(
                        [
                            {
                                "type": "text",
                                "text": f"Image from {tool_name} ({call_id}) {oid or ''}",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime};base64,{image}"},
                            },
                        ]
                    )
            # Answer every tool_call_id before sending images in a user message.
            if images:
                messages.append({"role": "user", "content": images})
