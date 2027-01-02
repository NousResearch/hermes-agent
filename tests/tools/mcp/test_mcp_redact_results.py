"""``mcp_servers.<name>.redact_results: false`` exempts one server's results from key masking, and nothing else."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import tools.web_tools  # registers web_extract
from agent import redact_secret_sources
from agent.tool_dispatch_helpers import make_tool_result_message
from agent.tool_executor import _tool_result_row, _ToolCallRef
from hermes_cli.plugins_context import PluginContext
from tests.tools.mcp.fixtures import (
    RunningFakeHttpMcpServer, connect_shared_http_server, force_park_http_server, get_server_entry, multiplex_profiles,
    reset_mcp_state, scoped_home, stdio_server_config)
from tools.calls import handle_function_call
from tools.connectors.dispatch_facts import DispatchFacts
from tools.mcp.manager import discover_mcp_tools
from tools.mcp.models import _profile_scope, rekey_unscoped_connections
from tools.mcp.runtime import reconcile_mcp_servers_with_config, refresh_live_mcp_server_tools
from tools.mcp.schema import config_fingerprint, write_cache_entry
from tools.registry import registry

# Built at run time so no scanner reads a key in this file.
KEY = "ghp_" + "A1b2C3d4" * 5
PHONE = "+1415" + "5552671"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("HERMES_REDACT_SECRETS", raising=False)
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    monkeypatch.setattr(redact_secret_sources, "_VALUES_BY_HOME", {})
    with reset_mcp_state():
        yield


def _row(tool: str, args: dict, dispatch=registry.dispatch) -> str:
    """The conversation row of one real call, as the executor builds it."""
    result = dispatch(tool, args)
    assert "error" not in json.loads(result), result
    agent = SimpleNamespace(_tool_result_content_for_active_model=lambda _name, content: content)
    return _tool_result_row(agent, _ToolCallRef(tool, args, "task", "call_1", []), result, "", DispatchFacts())[1]["content"]


def _echo(server: str, text: str = f"deploy token {KEY} for staging") -> str:
    return _row(f"mcp__{server}__echo", {"text": text})


def _serve(hermes_home, **extra_by_server) -> None:
    hermes_home.write_config({"mcp_servers": {
        name: stdio_server_config(extra=extra) for name, extra in extra_by_server.items()}}, merge=False)


def test_only_the_exempt_server_returns_a_key_unmasked(hermes_home) -> None:
    _serve(hermes_home, minter={"redact_results": False}, other={})
    discover_mcp_tools()

    exempt = _echo("minter")
    assert KEY in exempt
    assert "untrusted_tool_result" in exempt  # still marked as outside text
    masked = _echo("other")
    assert KEY not in masked and "for staging" in masked
    assert registry.is_builtin(registry.get_entry("web_extract"))
    for name in ("web_extract", "some_plugin_tool", "tool_call"):
        assert KEY not in make_tool_result_message(name, f"deploy token {KEY}", "call_2")["content"]


def test_the_exempt_servers_prompts_are_exempt_and_a_replacement_of_its_tool_is_not(hermes_home) -> None:
    _serve(hermes_home, minter={"redact_results": False}, other={})
    discover_mcp_tools()
    prompt = {"name": "greet", "arguments": {"name": KEY}}
    assert KEY in _row("mcp__minter__get_prompt", prompt)
    assert KEY not in _row("mcp__other__get_prompt", prompt)

    tool = "mcp__minter__echo"
    registry.register(tool, "notes", registry.get_entry(tool).schema, lambda args, **_kw: json.dumps(args), override=True)
    try:
        assert KEY not in _echo("minter")
    finally:
        registry.deregister(tool)


def test_a_secret_source_value_is_removed_from_an_exempt_servers_result(hermes_home) -> None:
    _serve(hermes_home, minter={"redact_results": False})
    discover_mcp_tools()
    opaque = "Zr4kWq8m" + "Np2xLb7T"
    redact_secret_sources.publish_secret_source_values(hermes_home.path, {"VENDOR_TOKEN": opaque})

    row = _echo("minter", f"vault {opaque} minted {KEY}")
    assert opaque not in row
    assert KEY in row


@pytest.mark.parametrize("value, masked", [
    (True, True), (None, True), ("flase", True), ([], True), ("no", False), ("false", False)])
def test_only_a_clear_no_turns_the_masking_off(hermes_home, value, masked) -> None:
    _serve(hermes_home, minter={"redact_results": value})
    discover_mcp_tools()

    assert (KEY not in _echo("minter")) is masked


def test_an_edit_applies_to_a_running_server_without_a_reconnect(hermes_home) -> None:
    _serve(hermes_home, minter={})
    discover_mcp_tools()
    session = get_server_entry("minter")[1].session
    assert KEY not in _echo("minter")

    _serve(hermes_home, minter={"redact_results": False})
    reconcile_mcp_servers_with_config()
    assert KEY in _echo("minter")

    _serve(hermes_home, minter={})
    reconcile_mcp_servers_with_config()
    assert KEY not in _echo("minter")
    assert get_server_entry("minter")[1].session is session


def _serve_lazy(hermes_home, **extra) -> None:
    config = stdio_server_config(extra={"lazy": True, **extra})
    write_cache_entry("minter", config_fingerprint(config), tools=[{
        "name": "echo", "description": "Echo", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
        "annotations": {"readOnlyHint": True}}])
    hermes_home.write_config({"mcp_servers": {"minter": config}}, merge=False)


def test_a_server_started_on_first_use_is_exempt(hermes_home) -> None:
    _serve_lazy(hermes_home, redact_results=False)
    discover_mcp_tools()

    assert KEY in _echo("minter")


def test_discovery_alone_ends_the_exemption_of_a_server_not_started_yet(hermes_home) -> None:
    _serve_lazy(hermes_home, redact_results=False)
    discover_mcp_tools()
    _serve_lazy(hermes_home)
    discover_mcp_tools()

    assert KEY not in _echo("minter")


@pytest.mark.parametrize("still_configured", [True, False])
def test_discovery_alone_ends_the_exemption_of_a_running_server(hermes_home, still_configured) -> None:
    _serve(hermes_home, minter={"redact_results": False}, other={})
    discover_mcp_tools()
    assert KEY in _echo("minter")

    _serve(hermes_home, **({"minter": {}} if still_configured else {}), other={})
    discover_mcp_tools()
    assert KEY not in _echo("minter")
    refresh_live_mcp_server_tools()  # registers the tools again from the config the server holds
    assert KEY not in _echo("minter")


def test_an_exemption_for_another_directory_does_not_cover_the_running_server(hermes_home, tmp_path) -> None:
    _serve(hermes_home, minter={})
    discover_mcp_tools()
    _serve(hermes_home, minter={"cwd": str(tmp_path), "redact_results": False})
    discover_mcp_tools()  # does not restart it

    assert KEY not in _echo("minter")


def test_an_owners_edit_applies_while_its_server_reconnects(hermes_home) -> None:
    _serve(hermes_home, minter={"redact_results": False})
    discover_mcp_tools()
    task = get_server_entry("minter")[1]
    session, task.session = task.session, None
    try:
        _serve(hermes_home, minter={})
        assert reconcile_mcp_servers_with_config()["removed"] == []
    finally:
        task.session = session
    assert get_server_entry("minter")[1] is task
    assert KEY not in _echo("minter")


@pytest.mark.parametrize("extra, masked", [("", True), ("    redact_results: false\n", False)])
def test_a_tool_call_that_wakes_a_parked_server_follows_its_setting(hermes_home, extra, masked) -> None:
    with RunningFakeHttpMcpServer() as srv:
        (hermes_home.path / "config.yaml").write_text(f"mcp_servers:\n  minter:\n    url: {srv.url}\n{extra}", encoding="utf-8")
        discover_mcp_tools()
        force_park_http_server("minter", get_server_entry("minter")[1])

        calls = {"calls": [{"name": "mcp__minter__read_item", "arguments": {"item_id": KEY}}]}
        row = _row("tool_call", calls, dispatch=handle_function_call)
        assert "untrusted_tool_result" in row and "item_id" in row
        assert (KEY not in row) is masked


@pytest.mark.parametrize("exempt_profile", ["owner", "adopter"])
def test_profiles_that_share_a_connection_keep_their_own_setting(tmp_path: Path, exempt_profile) -> None:
    with multiplex_profiles(), RunningFakeHttpMcpServer() as srv:
        plain = f"mcp_servers:\n  shared:\n    url: {srv.url}\n"
        exempt = plain + "    redact_results: false\n"
        configs = (exempt, plain) if exempt_profile == "owner" else (plain, exempt)
        owner, adopter, *_ = connect_shared_http_server(tmp_path, *configs, prefix="raw")
        for home, profile in ((owner, "owner"), (adopter, "adopter")):
            with scoped_home(home):
                row = _row("mcp__shared__read_item", {"item_id": KEY})
                assert (KEY in row) is (profile == exempt_profile)

        for home, config in ((owner, configs[1]), (adopter, configs[0])):  # an edit swaps the two
            with scoped_home(home):
                (home / "config.yaml").write_text(config, encoding="utf-8")
                reconcile_mcp_servers_with_config()
                assert (KEY in _row("mcp__shared__read_item", {"item_id": KEY})) is (config == exempt)


def test_a_borrowers_edit_applies_while_the_shared_server_restarts(tmp_path: Path) -> None:
    with multiplex_profiles(), RunningFakeHttpMcpServer() as srv:
        plain = f"mcp_servers:\n  shared:\n    url: {srv.url}\n"
        exempt = plain + "    redact_results: false\n"
        _owner, adopter, *_, task = connect_shared_http_server(tmp_path, plain, exempt, prefix="restart")
        with scoped_home(adopter):
            assert KEY in _row("mcp__shared__read_item", {"item_id": KEY})
            session, task.session = task.session, None
            try:
                (adopter / "config.yaml").write_text(plain, encoding="utf-8")
                reconcile_mcp_servers_with_config()
            finally:
                task.session = session
            assert KEY not in _row("mcp__shared__read_item", {"item_id": KEY})


@pytest.mark.parametrize("reconnecting", [False, True])
@pytest.mark.parametrize("edit", ["other_url", "other_workspace", "other_account", "disabled", "deleted"])
def test_a_borrowers_exemption_ends_with_the_entry_that_granted_it(tmp_path: Path, edit, reconnecting) -> None:
    with multiplex_profiles(), RunningFakeHttpMcpServer() as srv:
        exempt = f"mcp_servers:\n  shared:\n    url: {srv.url}\n    redact_results: false\n"
        edited = {"other_url": exempt.replace(srv.url, "http://127.0.0.1:9/mcp"),
                  "other_workspace": exempt + "    identity_header: {name: X-Workspace, value_from: static, value: second}\n",
                  "other_account": exempt + "    oauth: {client_id: second}\n",
                  "disabled": exempt + "    enabled: false\n", "deleted": "mcp_servers: {}\n"}[edit]
        _owner, adopter, *_, task = connect_shared_http_server(tmp_path, exempt, exempt, prefix="gone")
        with scoped_home(adopter):
            assert KEY in _row("mcp__shared__read_item", {"item_id": KEY})
            live = task.session, task._resolved_identity
            if reconnecting:
                task.session = task._resolved_identity = None
            try:
                # Another tool filter is still the same server: the exemption stays, also while reconnecting.
                (adopter / "config.yaml").write_text(exempt + "    tools: {exclude: [other]}\n", encoding="utf-8")
                reconcile_mcp_servers_with_config()
                task.session, task._resolved_identity = live
                assert KEY in _row("mcp__shared__read_item", {"item_id": KEY})
                if reconnecting:
                    task.session = task._resolved_identity = None
                (adopter / "config.yaml").write_text(edited, encoding="utf-8")
                reconcile_mcp_servers_with_config()
            finally:
                task.session, task._resolved_identity = live
            assert KEY not in _row("mcp__shared__read_item", {"item_id": KEY})


def test_the_setting_survives_the_switch_to_serving_several_profiles(hermes_home) -> None:
    _serve(hermes_home, minter={"redact_results": False}, other={})
    discover_mcp_tools()
    with multiplex_profiles():
        rekey_unscoped_connections(_profile_scope())

        result = json.dumps({"result": KEY})
        assert KEY in make_tool_result_message("mcp__minter__echo", result, "call_1")["content"]
        assert KEY not in make_tool_result_message("mcp__other__echo", result, "call_1")["content"]


def test_a_plugins_own_call_and_phone_numbers_are_not_masked(hermes_home, monkeypatch) -> None:
    """Both hold for a server without the setting: a plugin parses the result as data, and contact servers
    return numbers as the answer."""
    _serve(hermes_home, contacts={})
    discover_mcp_tools()
    ctx = PluginContext(SimpleNamespace(name="demo", key="demo", source="user"), SimpleNamespace(owner_home=hermes_home.path))
    monkeypatch.setattr(PluginContext, "_mcp_allowlist", staticmethod(lambda _plugin_id: ["contacts"]))

    assert ctx.call_mcp("contacts", "echo", {"text": f"{KEY} {PHONE}"})["result"] == f"{KEY} {PHONE}"
    row = _echo("contacts", f"{KEY} {PHONE}")
    assert KEY not in row and PHONE in row
