"""Isolated Codex CLI using the harness's single public MCP server."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .base import DriverAvailability, _CliDriver, _Run


class CodexDriver(_CliDriver):
    driver_id = "codex"
    display_name = "Codex"
    suggested_models = ("gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.1-sol")
    default_model = suggested_models[0]

    def probe(self, binary_path: str | Path | None = None) -> DriverAvailability:
        result = super().probe(binary_path)
        if result.available and not (Path.home() / ".codex" / "auth.json").is_file():
            result.available = False
            result.reason = "Run codex login to create ~/.codex/auth.json."
        return result

    def _command(
        self,
        binary: str,
        run: _Run,
        workspace: Path,
        home: Path,
        env: dict[str, str],
        mcp: dict,
    ) -> list[str]:
        codex_home = home / ".codex"
        codex_home.mkdir(mode=0o700)
        auth = codex_home / "auth.json"
        shutil.copyfile(Path.home() / ".codex" / "auth.json", auth)
        auth.chmod(0o600)
        env["CODEX_HOME"] = str(codex_home)

        settings = {
            "model_reasoning_effort": run.config.reasoning_effort,
            "approval_policy": "never",
            "web_search": "disabled",
            "features.multi_agent": False,
            "features.shell_tool": False,
            "features.apps": False,
            "mcp_servers.s0_robot.required": True,
            "mcp_servers.s0_robot.command": mcp["command"],
            "mcp_servers.s0_robot.args": mcp["args"],
            "mcp_servers.s0_robot.env.PYTHONPATH": mcp["env"]["PYTHONPATH"],
        }
        command = [
            binary,
            "exec",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "--json",
            "--ephemeral",
            "--dangerously-bypass-approvals-and-sandbox",
            "-m",
            run.model,
            "-C",
            str(workspace),
        ]
        for name, value in settings.items():
            command.extend(["-c", f"{name}={json.dumps(value, ensure_ascii=False)}"])
        return [*command, "--", run.prompt]
