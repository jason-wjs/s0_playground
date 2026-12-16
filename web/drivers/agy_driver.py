"""Non-interactive agy with a scoped s0_robot configuration."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .base import _CliDriver, _Run


class AgyDriver(_CliDriver):
    driver_id = "agy"
    display_name = "Antigravity (agy)"
    suggested_models = ("gemini-4-neon", "gemini-4-carbon", "gemini-4-hydrogen")
    default_model = suggested_models[0]

    def _command(
        self,
        binary: str,
        run: _Run,
        workspace: Path,
        home: Path,
        env: dict[str, str],
        mcp: dict,
    ) -> list[str]:
        config = json.dumps({"mcpServers": {"s0_robot": mcp}}, ensure_ascii=False)
        for root in (workspace, home):
            directory = root / ".gemini" / "config"
            directory.mkdir(parents=True, mode=0o700)
            (directory / "mcp_config.json").write_text(config, encoding="utf-8")

        env.pop("GEMINI_CLI_HOME", None)
        env["XDG_CONFIG_HOME"] = str(home / ".config")
        env["XDG_DATA_HOME"] = str(home / ".local" / "share")
        env["XDG_CACHE_HOME"] = str(home / ".cache")
        for name in ("oauth_creds.json", "google_accounts.json", "auth.json", "session.json"):
            source = Path.home() / ".gemini" / name
            if source.is_file() and not source.is_symlink():
                dest = home / ".gemini" / name
                shutil.copyfile(source, dest)
                dest.chmod(0o400)

        return [
            binary,
            "-p",
            run.prompt,
            "--model",
            run.model,
            "--output-format",
            "stream-json",
            "--dangerously-skip-permissions",
        ]
