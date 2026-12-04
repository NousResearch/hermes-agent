from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import pytest

from hermes_cli.mcp_config import mcp_command
from hermes_cli.subcommands.mcp import build_mcp_parser
from tools.mcp.auth import HermesTokenStorage


def _parse(argv: list[str]) -> argparse.Namespace:
    root = argparse.ArgumentParser(prog="hermes")
    sub = root.add_subparsers(dest="command")
    build_mcp_parser(sub, cmd_mcp=mcp_command)
    return root.parse_args(["mcp", *argv])


def test_cli_rejects_removed_connect_timeout_and_catalog_verbs():
    with pytest.raises(SystemExit):
        _parse(["add", "linear", "--url", "https://mcp.linear.app/mcp", "--connect-timeout", "300"])
    for removed in ("picker", "catalog", "install"):
        with pytest.raises(SystemExit):
            _parse([removed])


def test_cli_list_get_json_and_logout_preserve_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    from mcp.shared.auth import OAuthToken

    home = tmp_path / "cli_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = home / "config.yaml"
    cfg.write_text(
        "mcp_servers:\n"
        "  linear:\n"
        "    url: https://mcp.linear.app/mcp\n"
        "    auth: oauth\n"
    )

    storage = HermesTokenStorage("linear", hermes_home=home)
    asyncio.run(storage.set_tokens(OAuthToken(access_token="tok-1", token_type="Bearer")))
    assert (home / "mcp-tokens" / "linear.json").exists()

    mcp_command(_parse(["list", "--json"]))
    rows = json.loads(capsys.readouterr().out)
    assert rows == [{"name": "linear", "transport": "http", "target": "https://mcp.linear.app/mcp", "enabled": True}]

    rc = mcp_command(_parse(["get", "linear", "--json"]))
    assert rc == 0
    detail = json.loads(capsys.readouterr().out)
    assert detail["name"] == "linear"
    assert detail["url"] == "https://mcp.linear.app/mcp"

    rc_out = mcp_command(_parse(["logout", "linear"]))
    assert rc_out == 0
    assert not (home / "mcp-tokens" / "linear.json").exists()
    assert "https://mcp.linear.app/mcp" in cfg.read_text()


def test_mcp_login_all_forwards_flow_and_get_probe_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    from hermes_cli import mcp_config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "mcp_servers:\n  linear:\n    url: https://mcp.linear.app/mcp\n    auth: oauth\n"
    )
    seen_flows: list[tuple[str, str | None]] = []
    monkeypatch.setattr(mcp_config, "_reauth_oauth_server", lambda n, _c, flow=None: seen_flows.append((n, flow)) or True)
    monkeypatch.setattr(mcp_config, "_probe_single_server", lambda _n, _c: [("list_issues", "List issues")])

    mcp_command(_parse(["login", "--all", "--flow", "device"]))
    assert seen_flows == [("linear", "device")]
    capsys.readouterr()

    rc = mcp_command(_parse(["get", "linear", "--json", "--probe"]))
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["probe"]["ok"] is True
    assert payload["probe"]["tools"] == [{"name": "list_issues", "description": "List issues"}]


def test_mcp_get_and_list_redact_url_credentials_and_logout_all_clears_plugin_servers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    from hermes_cli import mcp_config
    from mcp.shared.auth import OAuthToken
    from tools.mcp.auth import HermesTokenStorage

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "mcp_servers:\n"
        "  secret_srv:\n"
        "    url: https://mcp.example.com/mcp?token=sk-live-supersecret999\n"
        "  secret_cmd:\n"
        "    command: env MCP_TOKEN=sk-live-cmdsecret888 ./server\n"
        "    args: ['https://api.example.com/mcp?token=argsecret777']\n"
    )
    mcp_command(_parse(["list", "--json"]))
    list_out = capsys.readouterr().out
    assert "sk-live-supersecret999" not in list_out
    assert "sk-live-cmdsecret888" not in list_out

    mcp_command(_parse(["get", "secret_srv", "--json"]))
    get_out = capsys.readouterr().out
    assert "sk-live-supersecret999" not in get_out

    mcp_command(_parse(["get", "secret_cmd", "--json"]))
    cmd_out = capsys.readouterr().out
    assert "sk-live-cmdsecret888" not in cmd_out
    assert "argsecret777" not in cmd_out

    mcp_command(_parse(["list"]))
    plain_list_out = capsys.readouterr().out
    assert "sk-live-supersecret999" not in plain_list_out
    assert "sk-live-cmdsecret888" not in plain_list_out
    assert "argsecret777" not in plain_list_out

    asyncio.run(HermesTokenStorage("plugin_srv", hermes_home=tmp_path).set_tokens(OAuthToken(access_token="t1", token_type="Bearer")))
    assert (tmp_path / "mcp-tokens" / "plugin_srv.json").exists()
    monkeypatch.setattr(
        mcp_config,
        "server_configs_with_sources",
        lambda _cfg: ({"secret_srv": {"url": "https://x"}, "plugin_srv": {"url": "https://p", "auth": "oauth"}}, {"plugin_srv": "my-plugin"}),
    )
    assert mcp_command(_parse(["logout", "--all"])) == 0
    assert not (tmp_path / "mcp-tokens" / "plugin_srv.json").exists()


def test_cli_add_accepts_positional_url_and_dashdash_stdio():
    url_ns = _parse(["add", "linear", "https://mcp.linear.app/mcp"])
    assert url_ns.name == "linear"
    assert url_ns.target == ["https://mcp.linear.app/mcp"]

    stdio_ns = _parse(["add", "myfs", "--", "npx", "-y", "@modelcontextprotocol/server-filesystem", "/tmp"])
    assert stdio_ns.name == "myfs"
    assert stdio_ns.target == ["npx", "-y", "@modelcontextprotocol/server-filesystem", "/tmp"]


def test_mcp_picker_minimal_actions_sanitization_and_glob_preservation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from hermes_cli.mcp_picker import (
        PickerServer,
        PickerTool,
        build_server_radio_rows,
        persist_tool_selection,
        run_mcp_picker,
        sanitize_display_text,
        server_actions,
    )

    auth_srv = PickerServer("cloudflare", "http", "https://mcp.cloudflare.com", "auth_required", plugin="cloudflare", auth_mode="oauth")
    conn_srv = PickerServer("linear", "http", "https://mcp.linear.app/mcp", "connected", auth_mode="oauth", has_tokens=True, tool_count=2)
    cfg_http_srv = PickerServer("figma", "http", "https://mcp.figma.com/mcp", "configured", plugin="figma", auth_mode="oauth", has_tokens=False)
    disabled_srv = PickerServer("meshy", "stdio", "uvx meshy-mcp", "disabled", plugin="meshy", enabled=False)

    assert [k for k, _ in server_actions(auth_srv)] == ["authenticate", "disable", "back"]
    assert [k for k, _ in server_actions(conn_srv)] == ["tools", "reconnect", "disable", "deauthenticate", "back"]
    assert [k for k, _ in server_actions(cfg_http_srv)] == ["tools", "reconnect", "disable", "authenticate", "back"]
    assert [k for k, _ in server_actions(disabled_srv)] == ["enable", "back"]

    # Plain-width column padding stays identical across all rows (no ANSI width collapse).
    rows, _ = build_server_radio_rows((auth_srv, conn_srv, disabled_srv))
    assert len({row[0][0] and len(row[0][0]) for row in rows}) == 1

    # Terminal escape/OSC/bidi sequences from untrusted remote servers are stripped before display.
    malicious = "list_issues\x1b[1F\x1b[2K\x1b]52;c;evil\x07\u202e"
    assert sanitize_display_text(malicious) == "list_issues"

    # Tool checklist preserves existing glob exclude patterns instead of flattening them.
    home = tmp_path / "picker_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(
        "mcp_servers:\n  linear:\n    url: https://mcp.linear.app/mcp\n    tools:\n      exclude:\n        - delete_*\n",
        encoding="utf-8",
    )
    tools = (
        PickerTool("list_issues", "list_issues", "List", True),
        PickerTool("create_issue", "create_issue", "Create", True),
        PickerTool("delete_issue", "delete_issue", "Delete", False, destructive=True),
    )
    persist_tool_selection("linear", tools, {0})
    saved = (home / "config.yaml").read_text(encoding="utf-8")
    assert "delete_*" in saved
    assert "create_issue" in saved

    # Picker catches action PermissionError without crashing and completes cleanly.
    radio_choices = iter([1, 0, 2, -1, -1])
    ran_actions: list[tuple[str, str]] = []
    saved_calls: list[tuple[str, set[int]]] = []

    def _radio(_title, _items, **_kw):
        return next(radio_choices)

    def _check(_title, _items, _sel, **_kw):
        return {0}

    def _run_action(name: str, act: str, **_kw):
        ran_actions.append((name, act))
        raise PermissionError("managed setting")

    assert run_mcp_picker(
        radiolist_fn=_radio,
        checklist_fn=_check,
        load_servers_fn=lambda: (auth_srv, conn_srv),
        load_tools_fn=lambda _name: (tools, None),
        save_tools_fn=lambda name, _tools, chosen, **_kw: (saved_calls.append((name, chosen)), "saved")[1],
        run_action_fn=_run_action,
    ) == 0
    assert saved_calls == [("linear", {0})]
    assert ran_actions == [("linear", "disable")]

    # Plugin sign-in passes persist_config=False so it never creates a shadow config.yaml entry.
    from hermes_cli import mcp_config as _mcp_cfg
    from hermes_cli.mcp_picker import execute_server_action

    seen_persist: list[bool] = []
    monkeypatch.setattr(
        _mcp_cfg,
        "server_configs_with_sources",
        lambda _raw: ({"figma": {"url": "https://mcp.figma.com/mcp"}}, {"figma": "figma"}),
    )
    monkeypatch.setattr(
        _mcp_cfg,
        "_reauth_oauth_server",
        lambda _name, _cfg, *, flow=None, persist_config=True: (seen_persist.append(persist_config), True)[1],
    )
    assert "Authenticated 'figma'" in execute_server_action("figma", "authenticate")
    assert seen_persist == [False]
