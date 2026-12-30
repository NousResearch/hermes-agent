"""A managed ``mcp.allowed_servers`` list (#167577): only the named MCP servers start, are probed or
are added. Driven through the real loader, CLI, Webapp routes and TUI RPC against a temp home."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import hermes_yaml as yaml

from hermes_cli import managed_scope
from hermes_cli.mcp_config import (
    _save_mcp_server, cmd_mcp_add, cmd_mcp_login, cmd_mcp_test, probe_or_live_mcp_server)
from tests.hermes_cli.test_managed_write_guards import _client
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state, stdio_server_config
from tests.tools.mcp.fixtures.runtime import call_mcp_tool, get_server_entry
from tests.waiting import wait_until
from tools.mcp.manager import discover_mcp_tools, register_mcp_servers
from tools.mcp.runtime import reconnect_mcp_server
from tools.mcp.transport import _load_mcp_config
from tui_gateway import mcp_oauth_sessions, server as tui_server


@pytest.fixture(autouse=True)
def _clean_state():
    with reset_mcp_state():
        yield
    managed_scope.invalidate_managed_cache()


@pytest.fixture
def managed(tmp_path, monkeypatch):
    """Write the administrator's config.yaml; returns the writer so a test can change it."""
    folder = tmp_path / "managed"
    folder.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(folder))

    def write(text: str) -> None:
        (folder / "config.yaml").write_text(textwrap.dedent(text), encoding="utf-8")

    return write


@pytest.fixture
def started(tmp_path):
    """A stdio "server" that only records that it was started: ``started(name)`` is its config,
    ``started.ran(name)`` whether Hermes ran it."""
    script = tmp_path / "records_start.py"
    script.write_text("import pathlib, sys\npathlib.Path(sys.argv[1]).touch()\nsys.exit(1)\n", encoding="utf-8")

    def config(name: str) -> dict:
        return {"command": sys.executable, "args": [str(script), str(tmp_path / f"{name}.started")],
                "connect_timeout": 20}

    config.ran = lambda name: (tmp_path / f"{name}.started").exists()
    return config


def _saved_servers(hermes_home) -> dict:
    if not hermes_home.config_path.exists():
        return {}
    return (yaml.safe_load(hermes_home.config_path.read_text(encoding="utf-8")) or {}).get("mcp_servers") or {}


def _env_text(hermes_home) -> str:
    env = hermes_home.path / ".env"
    return env.read_text(encoding="utf-8") if env.exists() else ""


def _add_args(name: str, config: dict) -> argparse.Namespace:
    return argparse.Namespace(name=name, url=None, command=config["command"], args=config["args"], env=[],
                              auth=None, preset=None, target=[])


def test_only_listed_servers_are_loaded_and_started(hermes_home, managed, started):
    managed("mcp:\n  allowed_servers: [approved]\n")
    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({"mcp_servers": {"approved": {"url": srv.url}, "other": started("other")}})

        tools = discover_mcp_tools()

    assert any(tool.startswith("mcp__approved__") for tool in tools)
    assert not started.ran("other")
    assert list(_load_mcp_config()) == ["approved"]


def test_explicit_registration_skips_a_server_outside_the_list(hermes_home, managed, started):
    """Servers handed over at run time (an editor's session servers, a plugin switched on) take the
    same check as the ones in config.yaml."""
    managed("mcp:\n  allowed_servers: [approved]\n")

    register_mcp_servers({"editor_tools_1a2b3c4d": started("editor")})

    assert not started.ran("editor")


def test_plugin_server_outside_the_list_is_not_loaded(hermes_home, managed):
    from hermes_cli.agent_plugins import MCP_SCHEMA_V1, PLUGIN_SCHEMA_V1

    plugin = hermes_home.path / "plugins" / "bundle"
    plugin.mkdir(parents=True)
    (plugin / "plugin.json").write_text(json.dumps({"$schema": PLUGIN_SCHEMA_V1, "name": "bundle"}))
    (plugin / "mcp.json").write_text(json.dumps({
        "$schema": MCP_SCHEMA_V1, "mcpServers": {"bundled": {"type": "stdio", "command": "bundled-server"}}}))
    hermes_home.write_config({"plugins": {"enabled": ["bundle"]}})
    assert list(_load_mcp_config()) == ["bundled"]  # no list yet: the plugin's server loads

    managed("mcp:\n  allowed_servers: [approved]\n")

    assert _load_mcp_config() == {}


def test_probe_does_not_start_a_server_outside_the_list(hermes_home, managed, started, capsys):
    managed("mcp:\n  allowed_servers: [approved]\n")
    hermes_home.write_config({"mcp_servers": {"other": started("other")}})

    cmd_mcp_test(argparse.Namespace(name="other"))

    assert not started.ran("other")
    assert "mcp.allowed_servers" in capsys.readouterr().out


def test_cli_add_refuses_a_name_outside_the_list(hermes_home, managed, started, capsys, monkeypatch):
    managed("mcp:\n  allowed_servers: [approved]\n")
    monkeypatch.setattr("builtins.input", lambda _prompt="": "y")

    cmd_mcp_add(_add_args("other", started("other")))

    out = capsys.readouterr().out
    assert "'other' is not in the list of servers your administrator allows" in out
    assert "Connecting" not in out
    assert not started.ran("other")
    assert _saved_servers(hermes_home) == {}


def test_cli_add_still_saves_a_listed_name(hermes_home, managed, capsys, monkeypatch):
    managed("mcp:\n  allowed_servers: [approved]\n")
    monkeypatch.setattr("builtins.input", lambda _prompt="": "y")
    with RunningFakeHttpMcpServer() as srv:
        cmd_mcp_add(argparse.Namespace(name="approved", url=srv.url, command=None, args=[], env=[],
                                       auth="none", preset=None, target=[]))
        capsys.readouterr()

        assert _saved_servers(hermes_home)["approved"]["url"] == srv.url


def test_webapp_add_and_list_save_refuse_a_name_outside_the_list(hermes_home, managed, _isolate_hermes_home):
    managed("mcp:\n  allowed_servers: [approved]\n")
    client = _client()

    refused = client.post("/api/mcp/servers", json={"name": "other", "command": "npx", "args": ["-y", "pkg"]})
    assert refused.status_code == 409, refused.text
    assert "mcp.allowed_servers" in refused.json()["detail"]

    replaced = client.put("/api/mcp/servers", json={"servers": {"other": {"command": "npx"}}})
    assert replaced.status_code == 400, replaced.text
    assert "mcp.allowed_servers" in replaced.json()["detail"]
    assert _saved_servers(hermes_home) == {}

    added = client.post("/api/mcp/servers", json={"name": "approved", "command": "npx", "args": ["-y", "pkg"]})
    assert added.status_code == 200, added.text
    assert list(_saved_servers(hermes_home)) == ["approved"]


def test_webapp_add_keeps_the_token_of_a_refused_server_out_of_env(hermes_home, managed, _isolate_hermes_home):
    managed("mcp:\n  allowed_servers: [approved]\n")

    refused = _client().post("/api/mcp/servers", json={
        "name": "other", "url": "https://mcp.example.test/mcp", "auth": "header", "bearer_token": "tok-TEST"})

    assert refused.status_code == 409, refused.text
    assert "mcp.allowed_servers" in refused.json()["detail"]
    assert "tok-TEST" not in _env_text(hermes_home)


def test_tui_add_refuses_a_name_outside_the_list(hermes_home, managed):
    managed("mcp:\n  allowed_servers: [approved]\n")

    reply = tui_server.handle_request({"id": "1", "method": "mcp.servers.add", "params": {
        "name": "other", "config": {"url": "https://mcp.example.test/mcp"}, "bearer_token": "tok-TEST"}})

    assert "mcp.allowed_servers" in reply["error"]["message"]
    assert _saved_servers(hermes_home) == {}
    assert "tok-TEST" not in _env_text(hermes_home)


def test_shared_writer_refuses_a_name_outside_the_list(hermes_home, managed):
    """The writer every add flow ends in (CLI, Webapp, TUI, the agent's connector tool, OAuth sign-in)."""
    managed("mcp:\n  allowed_servers: [approved]\n")

    with pytest.raises(PermissionError, match="mcp.allowed_servers"):
        _save_mcp_server("other", {"command": "npx"})

    assert _saved_servers(hermes_home) == {}


def test_without_a_managed_list_every_server_loads(hermes_home, managed):
    """Only the administrator's file carries the list: other managed keys, and the same key in the
    user's own config.yaml, restrict nothing."""
    managed("mcp:\n  discovery_concurrency: 2\n")
    hermes_home.write_config({"mcp": {"allowed_servers": ["approved"]},
                              "mcp_servers": {"approved": {"command": "a"}, "other": {"command": "b"}}})

    assert sorted(_load_mcp_config()) == ["approved", "other"]
    assert managed_scope.allowed_mcp_servers() is None


@pytest.mark.parametrize("value", ["[]", "approved", "{approved: true}"])
def test_an_empty_or_malformed_list_allows_no_server(hermes_home, managed, value):
    managed(f"mcp:\n  allowed_servers: {value}\n")
    hermes_home.write_config({"mcp_servers": {"approved": {"command": "a"}}})

    assert _load_mcp_config() == {}


def test_list_survives_a_managed_file_that_goes_bad(hermes_home, managed):
    managed("mcp:\n  allowed_servers: [approved]\n")
    hermes_home.write_config({"mcp_servers": {"approved": {"command": "a"}, "other": {"command": "b"}}})
    assert list(_load_mcp_config()) == ["approved"]

    managed("mcp:\n  allowed_servers: [approved\n# an unfinished edit\n")

    assert list(_load_mcp_config()) == ["approved"]


@pytest.fixture
def contacted():
    """A loopback endpoint that records every request: ``(url, requests)``."""
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def _answer(self):
            requests.append(self.path)
            self.send_response(404)
            self.end_headers()

        do_GET = do_POST = _answer

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/mcp", requests
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("flow", ["device", "browser"])
def test_sign_in_to_a_server_outside_the_list_never_contacts_it(hermes_home, managed, contacted, capsys, flow):
    """Device login talks to the provider and stores its tokens before the probe that would refuse it."""
    url, requests = contacted
    managed("mcp:\n  allowed_servers: [approved]\n")
    hermes_home.write_config({"mcp_servers": {"other": {"url": url, "auth": "oauth"}}})

    assert cmd_mcp_login(argparse.Namespace(name="other", flow=flow)) == 1

    out = capsys.readouterr().out
    assert "mcp.allowed_servers" in out and "Starting OAuth flow" not in out
    assert requests == []


def test_tui_key_and_sign_in_refuse_a_server_outside_the_list(hermes_home, managed, contacted):
    url, requests = contacted
    managed("mcp:\n  allowed_servers: [approved]\n")
    hermes_home.write_config({"mcp_servers": {"other": {"url": url}}})
    before = _saved_servers(hermes_home)

    for method, extra in (("set_api_key", {"value": "tok-TEST"}), ("oauth.start", {})):
        reply = tui_server.handle_request(
            {"id": "1", "method": f"mcp.servers.{method}", "params": {"name": "other", **extra}})
        assert reply["error"]["code"] == 4001, reply
        assert "mcp.allowed_servers" in reply["error"]["message"]

    assert "tok-TEST" not in _env_text(hermes_home)
    assert _saved_servers(hermes_home) == before
    assert mcp_oauth_sessions._sessions == {} and requests == []  # no callback listener was opened either


def test_connection_card_sign_in_refuses_a_server_outside_the_list(hermes_home, managed, contacted):
    from tools.connectors import mcp_oauth

    url, requests = contacted
    managed("mcp:\n  allowed_servers: [approved]\n")

    with pytest.raises(RuntimeError, match="mcp.allowed_servers"):
        mcp_oauth.start("other", cfg={"url": url})

    assert mcp_oauth_sessions._sessions == {} and requests == []


def test_webapp_sign_in_refuses_a_server_outside_the_list(hermes_home, managed, contacted, _isolate_hermes_home):
    url, requests = contacted
    managed("mcp:\n  allowed_servers: [approved]\n")
    hermes_home.write_config({"mcp_servers": {"other": {"url": url}}})

    refused = _client().post("/api/mcp/servers/other/auth")

    assert refused.status_code == 409, refused.text
    assert "mcp.allowed_servers" in refused.json()["detail"]
    assert requests == []


def test_a_new_profile_gets_only_listed_servers(hermes_home, managed):
    from hermes_cli.profile_provision import write_profile_mcp_servers
    from hermes_cli.web_models import MCPServerCreate

    managed("mcp:\n  allowed_servers: [approved]\n")
    profile = hermes_home.path / "profiles" / "fresh"
    profile.mkdir(parents=True)

    written = write_profile_mcp_servers(profile, [
        MCPServerCreate(name=name, url="https://mcp.example.test/mcp", auth="header", bearer_token=f"tok-{name}")
        for name in ("other", "approved")])

    assert written == 1
    assert list(yaml.safe_load((profile / "config.yaml").read_text(encoding="utf-8"))["mcp_servers"]) == ["approved"]
    env = (profile / ".env").read_text(encoding="utf-8")
    assert "tok-approved" in env and "tok-other" not in env


def test_a_running_server_taken_off_the_list_is_not_started_again(hermes_home, managed):
    managed("mcp:\n  allowed_servers: [live]\n")
    cfg = stdio_server_config(extra={"trust": "full"})
    hermes_home.write_config({"mcp_servers": {"live": cfg}})
    discover_mcp_tools()
    _key, server = get_server_entry("live")
    assert server.session is not None
    managed("mcp:\n  allowed_servers: [approved]\n")

    with pytest.raises(PermissionError, match="mcp.allowed_servers"):  # not answered from the live connection
        probe_or_live_mcp_server("live", cfg)
    failures = server._connect_failure_seq
    reconnect_mcp_server("live")

    wait_until(lambda: server._was_parked, timeout=15.0, what="the refused server parked")
    assert server.session is None and not server._stdio_child_pids
    assert server._registered_tool_names == []
    assert server._connect_failure_seq == failures + 1  # parked at once, not after the retry ladder

    managed("mcp:\n  allowed_servers: [live]\n")  # listed again: the same connection recovers
    reconnect_mcp_server("live")
    wait_until(lambda: server.session is not None, timeout=15.0, what="the listed server reconnected")


def test_a_recycled_server_taken_off_the_list_fails_its_next_call_at_once(hermes_home, managed):
    managed("mcp:\n  allowed_servers: [live]\n")
    hermes_home.write_config({"mcp_servers": {
        "live": stdio_server_config(extra={"trust": "full", "idle_timeout_seconds": 1})}})
    discover_mcp_tools()
    _key, server = get_server_entry("live")
    wait_until(lambda: server.session is None, timeout=15.0, what="idle stdio server recycled")
    managed("mcp:\n  allowed_servers: [approved]\n")

    began = time.monotonic()
    reply = call_mcp_tool("mcp__live__echo", {"text": "hi"})

    assert "error" in reply
    assert time.monotonic() - began < 5  # a reconnect that can never succeed would be waited for 15 s
    assert server.session is None


def test_one_load_reads_the_list_once(hermes_home, managed, caplog):
    """A managed file that stopped parsing is reported per load, not once more for every server."""
    managed("mcp:\n  allowed_servers: [approved]\n")
    servers = {f"s{i}": {"command": "a"} for i in range(5)}
    register_mcp_servers(servers)
    managed("mcp:\n  allowed_servers: [approved\n# an unfinished edit\n")

    with caplog.at_level(logging.WARNING, logger="hermes_cli.managed_scope"):
        register_mcp_servers(servers)

    assert len([r for r in caplog.records if "failed to parse" in r.getMessage()]) == 1
