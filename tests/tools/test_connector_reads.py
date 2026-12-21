"""Behaviour contracts for read-only connector calls from scripts (``hermes connectors call`` and
execute_code's ``connector_call``): only marked-read tools run, failures keep their class, a script
reads only what its session may call, and a call reads the profile it runs under."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.connectors_cmd import cmd_connectors
from hermes_cli.subcommands.connectors import build_connectors_parser
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tools.code_execution_rpc import _handle_rpc_request
from tools import calls as tool_calls
from tools.code_execution_tool import _sandbox_tools_for
from tools.connectors import reads
from tools.connectors.gateway.bridge import run_remote
from tools.connectors.gateway.errors import GatewayAuthError
from tools.connectors.gateway.merge import partition_calls
from tools.mcp import handlers, manager, policy
from tools.connectors.read_request import ConnectorReadError, Failure, ReadRequest
from tools.connectors.reads import connector_read


def _parse(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    build_connectors_parser(parser.add_subparsers(dest="command"))
    return parser.parse_args(list(argv))


@pytest.fixture
def hosted(monkeypatch):
    """A signed-in profile whose gmail listing has one read tool and one write tool."""
    dispatched: list[tuple[str, dict]] = []
    reply: dict = {"response": {"messages": [{"id": "m1"}]}, "account": "work"}
    tools = [SimpleNamespace(slug="GMAIL_FETCH_EMAILS", facet="read"),
             SimpleNamespace(slug="GMAIL_SEND_EMAIL", facet="write")]
    monkeypatch.setattr(reads.gateway_config, "connectors_available", lambda: True)
    monkeypatch.setattr(reads.gateway_config, "guest_identity_pending", lambda: False)
    monkeypatch.setattr(reads.portal_client, "PortalConnectorClient", lambda: object())
    monkeypatch.setattr(reads.tools_cache, "read_tools", lambda slug, client: SimpleNamespace(tools=tools))

    def handle(name, args, **_ids):
        dispatched.append((name, args))
        return json.dumps(reply)

    monkeypatch.setattr(tool_calls, "handle_function_call", handle)
    return SimpleNamespace(dispatched=dispatched, reply=reply)


def test_cli_call_refuses_a_write_tool_without_calling_it(hosted, capsys):
    assert cmd_connectors(_parse("connectors", "call", "gmail", "GMAIL_SEND_EMAIL", "--args", "{}")) == 2
    assert hosted.dispatched == []
    assert "GMAIL_SEND_EMAIL" in capsys.readouterr().err


def test_cli_call_prints_a_read_and_classes_its_failures(hosted, capsys):
    rc = cmd_connectors(_parse("connectors", "call", "gmail", "fetch_emails", "--account", "work",
                               "--args", '{"max_results": 2}'))
    assert rc == 0
    assert json.loads(capsys.readouterr().out) == hosted.reply
    assert hosted.dispatched == [("connectors__gmail__FETCH_EMAILS", {"max_results": 2, "connector_alias": "work"})]

    hosted.reply.clear()
    hosted.reply["error"] = {"code": "CONNECTION_EXPIRED", "message": "expired"}
    assert cmd_connectors(_parse("connectors", "call", "gmail", "GMAIL_FETCH_EMAILS")) == 3


def test_hosted_tool_off_the_allowlist_is_refused_even_when_portal_says_read(hosted, monkeypatch):
    monkeypatch.setattr(reads, "READ_ALLOWLIST", {"gmail": frozenset()})
    with pytest.raises(ConnectorReadError) as raised:
        connector_read(ReadRequest(app="gmail", tool="GMAIL_FETCH_EMAILS"))
    assert raised.value.failure is Failure.refused
    assert hosted.dispatched == []


def test_app_turned_off_for_this_agent_is_refused_without_a_portal_call(hosted, tmp_path, monkeypatch, capsys):
    home = tmp_path / "work"
    home.mkdir()
    (home / "config.yaml").write_text(json.dumps({"tools": {"connectors": {"disabled_connectors": ["gmail"]}}}))
    listed: list[str] = []
    monkeypatch.setattr(reads.tools_cache, "read_tools", lambda slug, client: listed.append(slug))
    token = set_hermes_home_override(str(home))
    try:
        assert cmd_connectors(_parse("connectors", "call", "gmail", "GMAIL_FETCH_EMAILS")) == 2
    finally:
        reset_hermes_home_override(token)
    assert "turned off for this agent" in capsys.readouterr().err
    assert hosted.dispatched == [] and listed == []


def test_script_reads_only_what_its_session_may_call():
    allowed = _sandbox_tools_for(["terminal", "mcp__inbox__list_messages"])
    dispatched: list[str] = []

    def call(tool, args):
        return _handle_rpc_request({"tool": tool, "args": args}, allowed_tools=allowed, tool_call_counter=[0],
                                   max_tool_calls=10, dispatch=lambda name, _a: dispatched.append(name) or "{}",
                                   tool_call_log=[], call_start=0.0, where="test")

    # A malformed frame is refused, not a crash of the RPC thread (an unhashable name raised TypeError).
    assert "error" in json.loads(call({}, {}))
    # The grant is not a dispatchable tool, and neither is the MCP tool it names.
    assert "error" in json.loads(call("mcp__inbox__list_messages", {}))
    assert "error" in json.loads(call("connector_call:mcp__inbox__list_messages", {}))
    refused = json.loads(call("connector_call", {"app": "gmail", "tool": "GMAIL_FETCH_EMAILS"}))
    assert refused["connector_error"] == "refused"
    assert dispatched == []
    call("connector_call", {"app": "inbox", "tool": "list_messages", "mcp": True})
    assert dispatched == ["connector_call"]


def test_mcp_read_uses_the_bound_profile_not_the_launch_profile(tmp_path, monkeypatch):
    launch, routed = tmp_path / "launch", tmp_path / "routed"
    for home, servers in ((launch, {}), (routed, {"only_routed": {"command": "true"}})):
        home.mkdir()
        (home / "config.yaml").write_text(json.dumps({"mcp_servers": servers}))
    monkeypatch.setenv("HERMES_HOME", str(launch))
    request = ReadRequest(app="only_routed", tool="list_messages", mcp=True)

    with pytest.raises(ConnectorReadError) as at_launch:
        connector_read(request)
    token = set_hermes_home_override(str(routed))
    try:
        with pytest.raises(ConnectorReadError) as at_routed:
            connector_read(request)
    finally:
        reset_hermes_home_override(token)
    assert "no MCP server" in str(at_launch.value)
    # The routed profile has the server (configured, never started here): past the lookup.
    assert "no MCP server" not in str(at_routed.value)


_COLD_IMPORT = """
import {module}
import tools.code_execution_tool
from tools.registry import registry
assert registry.get_entry("execute_code") is not None
"""


@pytest.mark.parametrize("module", ["tools.connectors.read_request", "tools.connectors.reads",
                                    "tools.connectors.read_allowlist"])
def test_importing_a_read_module_first_still_registers_execute_code(module):
    """The registry scan imports code_execution_tool, which imports the read modules: importing one of
    them first in a fresh process must not leave execute_code half-imported and unregistered."""
    root = Path(__file__).resolve().parents[2]
    proc = subprocess.run([sys.executable, "-c", _COLD_IMPORT.format(module=module)], capture_output=True,
                          text=True, timeout=180, cwd=str(root), env={**os.environ, "PYTHONPATH": str(root)},
                          check=False)
    assert proc.returncode == 0, proc.stderr
    assert "Could not import tool module" not in proc.stderr, proc.stderr


@pytest.mark.parametrize(("code", "failure"), [("TOOL_NOT_ALLOWED", Failure.refused),
                                               ("INVALID_ARGUMENTS", Failure.refused),
                                               ("SIGN_IN_EXPIRED", Failure.not_signed_in),
                                               ("PROVIDER_ERROR", Failure.failed)])
def test_hosted_call_errors_keep_their_class(hosted, code, failure):
    hosted.reply.clear()
    hosted.reply["error"] = {"code": code, "message": code}
    with pytest.raises(ConnectorReadError) as raised:
        connector_read(ReadRequest(app="gmail", tool="GMAIL_FETCH_EMAILS"))
    assert raised.value.failure is failure


def test_rejected_sign_in_at_execute_is_not_an_outage():
    class RejectingClient:
        def execute(self, *_args, **_kwargs):
            raise GatewayAuthError("token rejected", code="UNAUTHORIZED", status=401)

    planned = partition_calls([{"name": "connectors__gmail__FETCH_EMAILS", "arguments": {}}]).remote
    entries = run_remote(planned, "call-1", availability=lambda: True, client_factory=RejectingClient)
    assert entries[0]["error"]["code"] == "SIGN_IN_EXPIRED"


def test_mcp_handler_refuses_a_read_only_call_on_the_live_hints(monkeypatch):
    """The live session, not the schema cache, decides: once the call path connected the server, a
    tool it no longer marks read-only is refused before anything reaches it."""
    reached: list[str] = []
    monkeypatch.setattr(handlers, "_trust_gate_check", lambda *_a: None)
    monkeypatch.setattr(handlers, "_check_circuit_breaker", lambda _s: None)
    monkeypatch.setattr(handlers, "_acquire_call_server", lambda *_a: (reached.append("connected") or object(), None))
    monkeypatch.setattr(policy, "_untrusted", lambda _s: False)
    monkeypatch.setattr(policy, "classify_retry_safety", lambda *_a, **_k: policy.RetrySafety.UNSAFE_NO_REPLAY)
    handler = handlers._make_tool_handler("inbox", "list_messages", 5.0)

    with policy.read_only_call():
        refused = json.loads(handler({}))
    assert refused.get(policy.READ_ONLY_REFUSED) is True
    assert reached == ["connected"]


def test_mcp_read_runs_inside_a_read_only_call_and_keeps_the_refusal_class(monkeypatch):
    seen: list[bool] = []

    def handle(_name, *_a, **_k):
        seen.append(policy._READ_ONLY_CALL.get())
        return json.dumps({"error": "not read-only", policy.READ_ONLY_REFUSED: True})

    monkeypatch.setattr(reads.mcp_manager, "get_mcp_status", lambda: [{"name": "inbox", "status": "lazy"}])
    monkeypatch.setattr(reads, "registry", SimpleNamespace(get_entry=lambda _name: object()))
    monkeypatch.setattr(tool_calls, "handle_function_call", handle)
    with pytest.raises(ConnectorReadError) as raised:
        connector_read(ReadRequest(app="inbox", tool="list_messages", mcp=True))
    assert raised.value.failure is Failure.refused
    assert seen == [True]


def test_mcp_utility_tools_never_run_in_a_read_only_call(monkeypatch):
    """Resource/prompt/event utilities carry no readOnlyHint (subscribe_event writes): refused, not started."""
    started: list[str] = []
    monkeypatch.setattr(manager, "_get_connected_server_for_call", lambda name: started.append(name))
    with policy.read_only_call():
        refused = json.loads(handlers._UTILITY_HANDLER_FACTORIES["subscribe_event"]("inbox", 5.0)({}))
    assert refused.get(policy.READ_ONLY_REFUSED) is True
    assert started == []


def test_untrusted_server_is_refused_before_its_trust_gate_asks(monkeypatch):
    """Approval cannot make an untrusted server's tool read-only, so a read-only call never prompts."""
    asked: list[str] = []
    monkeypatch.setattr(policy, "_untrusted", lambda _s: True)
    monkeypatch.setattr(handlers, "_trust_gate_check", lambda *_a: asked.append("prompt"))
    with policy.read_only_call():
        refused = json.loads(handlers._make_tool_handler("inbox", "list_messages", 5.0)({}))
    assert refused.get(policy.READ_ONLY_REFUSED) is True
    assert asked == []


def test_parked_mcp_tool_goes_to_dispatch_where_the_call_path_revives_it(monkeypatch):
    """Parking drops the tool from the registry; the read must still reach tools.calls, whose parked-tool
    revival (after hooks) is the one recovery path, instead of failing as not connected."""
    dispatched: list[str] = []
    monkeypatch.setattr(reads.mcp_manager, "get_mcp_status", lambda: [{"name": "inbox", "status": "failed"}])
    monkeypatch.setattr(reads.mcp_manager, "lookup_parked_mcp_tool",
                        lambda name: "inbox" if name == "mcp__inbox__list_messages" else None)
    monkeypatch.setattr(reads, "registry", SimpleNamespace(get_entry=lambda _name: None))
    monkeypatch.setattr(tool_calls, "handle_function_call",
                        lambda name, *_a, **_k: dispatched.append(name) or json.dumps({"result": "[]"}))
    assert connector_read(ReadRequest(app="inbox", tool="list_messages", mcp=True)) == {"response": []}
    assert dispatched == ["mcp__inbox__list_messages"]


def test_a_crash_the_sdk_reports_bare_carries_the_reason_its_server_logged(monkeypatch):
    """The SDK answers a crashed tool with only "Error executing tool X" and logs the exception to the
    server's stderr: the read's error (the watcher's broken-account Details) quotes that line, redacted
    as log lines are. Only THAT server's stderr counts: another server failing meanwhile in the same
    profile (both copy into one shared log) is not this read's cause."""
    import io

    from tools.mcp.transport import _StderrTee

    secret = "ghp_" + "a" * 36
    traceback = ("╰──────────────╯\n"
                 "RuntimeError: 401 Unauthorized: the account's sign-in\n"
                 f"expired (token {secret}).\n"
                 "\n"
                 "UnexpectedToolError: Error executing\n"
                 "tool GMAIL_GET_PROFILE\n")
    shared = io.StringIO()
    inbox, other = _StderrTee(shared, server="inbox"), _StderrTee(shared, server="calendar")

    def handle(_name, *_a, **_k):
        inbox.sink.write(traceback.encode())
        other.sink.write(b"ValueError: calendar quota exceeded\n")  # logged after ours, by another server
        other.close()
        return json.dumps({"error": "Error executing tool GMAIL_GET_PROFILE"})

    monkeypatch.setattr(reads.mcp_manager, "get_mcp_status", lambda: [{"name": "inbox", "status": "connected"}])
    monkeypatch.setattr(reads, "registry", SimpleNamespace(get_entry=lambda _name: object()))
    monkeypatch.setattr(tool_calls, "handle_function_call", handle)
    with pytest.raises(ConnectorReadError) as raised:
        connector_read(ReadRequest(app="inbox", tool="GMAIL_GET_PROFILE", mcp=True))
    message = str(raised.value)
    assert message.startswith("Error executing tool GMAIL_GET_PROFILE: RuntimeError: 401 Unauthorized: "
                              "the account's sign-in expired")
    assert secret not in message and "calendar quota" not in message
    inbox.close()


def test_a_server_restarted_during_the_read_still_says_why(monkeypatch):
    """A parked or recycled server restarts mid-call with a fresh stderr capture: its crash line is
    read from the new capture's start, not from the old capture's byte count."""
    import io

    from tools.mcp.transport import _StderrTee

    shared = io.StringIO()
    old = _StderrTee(shared, server="inbox")
    old.sink.write(b"x" * 5000 + b"\n")  # a long-running server's earlier chatter
    old.close()
    fresh: list = []

    def handle(_name, *_a, **_k):
        new = _StderrTee(shared, server="inbox")  # the restart replaces the capture
        new.sink.write(b"RuntimeError: token revoked\n")
        fresh.append(new)
        return json.dumps({"error": "Error executing tool GMAIL_GET_PROFILE"})

    monkeypatch.setattr(reads.mcp_manager, "get_mcp_status", lambda: [{"name": "inbox", "status": "connected"}])
    monkeypatch.setattr(reads, "registry", SimpleNamespace(get_entry=lambda _name: object()))
    monkeypatch.setattr(tool_calls, "handle_function_call", handle)
    with pytest.raises(ConnectorReadError) as raised:
        connector_read(ReadRequest(app="inbox", tool="GMAIL_GET_PROFILE", mcp=True))
    assert str(raised.value) == "Error executing tool GMAIL_GET_PROFILE: RuntimeError: token revoked"
    fresh[0].close()
