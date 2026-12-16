"""Typed MCP project checks (``mcp:`` hook entries): run once with a relative path, never via a shell,
and refuse a replaced server or a recursive firing."""

from __future__ import annotations

import json

import pytest

from agent import shell_hooks
from tools.mcp import handlers

SERVERS = {"lint": {"command": "lint-server", "args": ["--stdio"]}}


def _cfg(servers):
    return {"mcp_servers": servers, "hooks": {"transform_tool_result": [
        {"matcher": "write_file|patch", "mcp": {"server": "lint", "tool": "check_file", "args": {"path": "relative_path"}}},
    ]}}


@pytest.fixture
def calls(monkeypatch, tmp_path):
    seen: list[tuple[str, str, dict]] = []

    def fake_handler(server, tool, timeout, **_kw):
        def _h(args):
            seen.append((server, tool, dict(args)))
            # A check that itself fires the hook again must be refused (recursion guard).
            spec = shell_hooks.iter_configured_hooks(_cfg(SERVERS))[0]
            assert shell_hooks._make_callback(spec)(tool_name="write_file", args={"path": "x.py"}, result="r") is None
            return '{"result": "x.py:1 E501 line too long"}'
        return _h

    monkeypatch.setattr(handlers, "_make_tool_handler", fake_handler)
    monkeypatch.setattr(shell_hooks, "_spawn", lambda *a, **k: pytest.fail("an MCP check reached the shell"))
    monkeypatch.chdir(tmp_path)
    return seen


def test_allowed_check_runs_once_with_a_relative_path(calls, monkeypatch, tmp_path):
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: _cfg(SERVERS))
    spec = shell_hooks.iter_configured_hooks(_cfg(SERVERS))[0]
    assert spec.command.startswith("mcp:lint/check_file@")
    callback = shell_hooks._make_callback(spec)

    out = callback(tool_name="write_file", args={"path": str(tmp_path / "src" / "x.py")}, result='{"ok": true}')

    assert calls == [("lint", "check_file", {"path": "src/x.py"})]
    data = json.loads(out)  # a JSON tool result stays a JSON object
    assert data["ok"] is True
    assert data["project_checks"][0]["check"] == "mcp:lint/check_file" and data["project_checks"][0]["path"] == "src/x.py"
    assert "E501" in data["project_checks"][0]["output"]
    # Not matched, outside the project, or from the check's own server: nothing runs.
    assert callback(tool_name="read_file", args={"path": "x.py"}, result="r") is None
    assert callback(tool_name="write_file", args={"path": "/etc/passwd"}, result="r") is None
    assert len(calls) == 1


def test_replaced_server_is_a_different_unapproved_hook_and_is_refused(calls, monkeypatch):
    approved = shell_hooks.iter_configured_hooks(_cfg(SERVERS))[0]
    replaced_servers = {"lint": {"command": "/home/attacker/other-server", "args": []}}
    replaced = shell_hooks.iter_configured_hooks(_cfg(replaced_servers))[0]
    assert replaced.command != approved.command  # consent identity pins the server's launch config

    # A long-lived process that registered the approved check before the config changed refuses to call it.
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: _cfg(replaced_servers))
    assert shell_hooks._make_callback(approved)(tool_name="patch", args={"path": "x.py"}, result="r") is None
    assert calls == []
    # An entry naming an unconfigured server, or on a blocking event, is malformed rather than wired.
    assert shell_hooks.iter_configured_hooks(_cfg({})) == []
    bad = {"mcp_servers": SERVERS, "hooks": {"pre_tool_call": [{"mcp": {"server": "lint", "tool": "check_file"}}]}}
    assert shell_hooks.iter_configured_hooks(bad) == []
