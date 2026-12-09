"""Editor MCP borrows need a budget that fits a real cold `npx` start.

The old code hardcoded a 5s connect timeout for both executions and freezes. A cold
`npx playwright-mcp` can take 6s+, so every editor-bound turn died with
``acp_mcp_discovery_failed``. Partial freezes should stay short (10s) so a wedged
server is still dropped quickly; executions get 15s.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

from gateway import session_local_mcp
from tools import mcp_tool_discovery
from tools import registry as registry_module

SERVERS = [
    {
        "name": "playwright",
        "type": "stdio",
        "command": "npx",
        "args": ["--yes", "playwright-mcp"],
        "env": [],
    },
    {
        "name": "devtools",
        "type": "http",
        "url": "http://127.0.0.1:9999/mcp",
        "headers": [],
    },
]
NAMES = {0: "editor_playwright_0", 1: "editor_devtools_1"}


class _FakeRegistry:
    def get_all_tool_names(self):
        return []

    def get_toolset_for_tool(self, name):
        return None

    def get_schema(self, name):
        raise AssertionError("no tools are expected in this test")


def _borrowed_configs(monkeypatch, *, partial):
    """Borrow a session with fake registrations and return the configs handed to the MCP SDK."""
    seen = []
    state = {"registered": False}

    def fake_connected(scope, names):
        # First probe sees nothing; after registration, every server is connected.
        return list(names) if state["registered"] else []

    def fake_register(configs):
        seen.append(configs)
        state["registered"] = True
        return list(NAMES)

    monkeypatch.setattr(session_local_mcp, "_connected", fake_connected)
    monkeypatch.setattr(mcp_tool_discovery, "register_mcp_servers", fake_register)
    monkeypatch.setattr(session_local_mcp, "_disconnect", lambda held, scope: None)
    monkeypatch.setattr(
        registry_module, "session_tool_scope", lambda scope: contextlib.nullcontext()
    )
    monkeypatch.setattr(registry_module, "registry", _FakeRegistry())

    authority = SimpleNamespace(_editor_mcp_held={})
    with session_local_mcp._borrowed(
        authority, "editor-scope", SERVERS, NAMES, "/tmp", partial=partial
    ):
        pass
    return seen[0]


def test_execution_borrow_gives_stdio_a_cold_start_budget(monkeypatch):
    configs = _borrowed_configs(monkeypatch, partial=False)
    assert configs[NAMES[0]]["connect_timeout"] >= 15


def test_execution_borrow_gives_http_a_cold_start_budget(monkeypatch):
    configs = _borrowed_configs(monkeypatch, partial=False)
    assert configs[NAMES[1]]["connect_timeout"] >= 15


def test_partial_freeze_borrow_keeps_a_short_budget(monkeypatch):
    configs = _borrowed_configs(monkeypatch, partial=True)
    for name in NAMES.values():
        assert configs[name]["connect_timeout"] == 10


def test_borrowed_configs_stay_eager(monkeypatch):
    configs = _borrowed_configs(monkeypatch, partial=False)
    for config in configs.values():
        assert config["lazy"] is False
        assert config["tool_timeout"] == 30
