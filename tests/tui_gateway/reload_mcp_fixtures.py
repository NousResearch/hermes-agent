"""Helpers for the ``reload_session`` fixture (``conftest.py``): a live TUI-gateway session with a real
``AIAgent``, the gateway's real MCP runtime and a real HTTP MCP server that the profile's ``config.yaml``
may or may not name.

Two process boundaries are stood in for, nothing inside the gateway: the slash worker (the subprocess
every other ``/reload`` form runs in) and, where a test opts in, a compute host's supervisor.
"""

from __future__ import annotations

import json

from hermes_constants import get_hermes_home

TOOL = "mcp__fake__read_item"


class RecordingWorker:
    def __init__(self):
        self.commands = []

    def run(self, command):
        self.commands.append(command)
        return "worker output"


def write_config(*, servers: dict, confirm: bool | None = None, language: str | None = None) -> None:
    from agent.i18n import reset_language_cache

    # Tool search off keeps MCP tools in the agent's own tool list instead of behind the bridge.
    cfg: dict = {"mcp_servers": servers, "tools": {"tool_search": {"enabled": "off"}}}
    if confirm is not None:
        cfg["approvals"] = {"mcp_reload_confirm": confirm}
    if language is not None:
        cfg["display"] = {"language": language}
    (get_hermes_home() / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")  # JSON is YAML
    reset_language_cache()


def read_config() -> dict:
    from hermes_cli.config_effective import load_user_config_effective

    return load_user_config_effective()


def has_tool(agent) -> bool:
    return TOOL in agent.valid_tool_names
