"""`hermes mcp test` shows what a server's tools filter does to the discovered tools."""

import argparse

from hermes_cli.mcp_config import cmd_mcp_test

TOOLS = [("API-get-self", "Who am I"), ("API-patch-page", "Edit a page"), ("API-get-user", "One user")]


def _test_server(hermes_home, monkeypatch, capsys, tools_filter):
    hermes_home.write_config({"mcp_servers": {"notion": {"command": "npx", "tools": tools_filter}}})
    monkeypatch.setattr("hermes_cli.mcp_config._probe_single_server", lambda name, cfg, **kw: TOOLS)
    assert cmd_mcp_test(argparse.Namespace(name="notion")) == 0
    return capsys.readouterr().out


def test_shows_which_tools_the_config_filter_keeps(hermes_home, monkeypatch, capsys):
    """Discovered tools a tools.include/exclude filter drops are listed apart, not as available."""
    out = _test_server(hermes_home, monkeypatch, capsys, {"include": ["API-get-*"]})
    assert "Tools discovered: 3" in out
    assert "2 kept by this server's tools.include/tools.exclude, 1 filtered out" in out
    kept, filtered = out.split("Filtered out by config", 1)
    assert "API-get-self" in kept and "API-get-user" in kept
    assert "API-patch-page" not in kept
    assert "API-patch-page" in filtered


def test_the_filter_is_read_as_the_agent_reads_it(hermes_home, monkeypatch, capsys, tmp_path):
    """A placeholder is resolved first, and a value the agent cannot use is named instead of crashing the command."""
    workspace = tmp_path / "API-patch-page"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    out = _test_server(hermes_home, monkeypatch, capsys, {"exclude": ["${workspaceFolderBasename}"]})
    assert "API-patch-page" in out.split("Filtered out by config", 1)[1] and "does not offer" not in out
    for wrong in (["API-get-self"], "all"):
        out = _test_server(hermes_home, monkeypatch, capsys, wrong)
        assert "API-patch-page" in out and "the agent cannot load this server's tools" in out
    assert "tools.include must be a list" in _test_server(hermes_home, monkeypatch, capsys, {"include": {"a": 1}})


def test_a_filter_name_no_tool_has_is_reported(hermes_home, monkeypatch, capsys):
    """A misspelled exclude leaves the tool it meant to hide available, so it must not pass silently."""
    out = _test_server(hermes_home, monkeypatch, capsys, {"exclude": ["API-patch-pages", "API-get-*"]})
    assert "tools.exclude names a tool this server does not offer, so it hides nothing: API-patch-pages\n" in out
    out = _test_server(hermes_home, monkeypatch, capsys, {"include": ["API-get-*"], "exclude": ["unread"]})
    assert "does not offer" not in out
