"""``/reload mcp`` through the TUI slash worker also rebuilds the gateway's live agent tool snapshot."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from tui_gateway import server


def _session(agent):
    return {"agent": agent, "session_key": "session-key", "history": [], "history_lock": threading.Lock(),
            "running": False, "slash_worker": None}


@pytest.mark.parametrize(("command", "refreshed"), [("/reload mcp", True), ("/reload", False), ("/reload env", False)])
def test_reload_mcp_mirror_refreshes_the_live_agent_tools(monkeypatch, command, refreshed):
    from agent import tool_snapshot

    agent = SimpleNamespace(tools=[])
    calls = []
    monkeypatch.setattr(tool_snapshot, "refresh_agent_mcp_tools",
                        lambda target, **kwargs: calls.append((target, kwargs)) or set())

    assert server._mirror_slash_side_effects("sid", _session(agent), command) == ""
    assert calls == ([(agent, {"quiet_mode": True})] if refreshed else [])
