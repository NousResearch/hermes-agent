"""Behaviour contracts for read-only connector calls from scripts (``hermes connectors call`` and
execute_code's ``connector_call``): only marked-read tools run, failures keep their class, a script
reads only what its session may call, and a call reads the profile it runs under."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import contextvars
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.connectors_cmd import cmd_connectors
from hermes_cli.subcommands.connectors import build_connectors_parser
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tools.code_execution_rpc import _handle_rpc_request
from tools import calls as tool_calls
from tools.code_execution_tool import _sandbox_tools_for, generate_hermes_tools_module
from tools.connectors import reads
from tools.connectors.gateway.bridge import run_remote
from tools.connectors.gateway.errors import GatewayAuthError, GatewayUnavailable, ToolGatewayError
from tools.connectors.portal.errors import InvalidConnectorSlug
from tools.connectors.gateway.merge import partition_calls
from tools.mcp import handlers, manager, policy
from tools.connectors.read_request import ConnectorReadError, Failure, ReadRequest
from tools.connectors.reads import connector_read


# The real tool pipeline, kept before any fixture replaces it: hooks and blocks run there.
_REAL_DISPATCH_CALL = tool_calls.dispatch_call


def _pipeline(monkeypatch, handle) -> None:
    """Replace the tool pipeline a read goes through: ``handle(name, args)`` gives the call's result."""
    monkeypatch.setattr(tool_calls, "dispatch_call",
                        lambda name, args, _ids, **_kw: tool_calls.CallOutcome(handle(name, args)))


# The registry as an MCP read sees it: every tool is registered by server "inbox" (toolset mcp-inbox).
_INBOX_REGISTRY = SimpleNamespace(get_entry=lambda _name: SimpleNamespace(toolset="mcp-inbox"))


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
    monkeypatch.setattr(reads.gateway_config, "connectors_availability",
                        lambda: reads.gateway_config.Availability(True))
    monkeypatch.setattr(reads.gateway_config, "guest_identity_pending", lambda: False)
    monkeypatch.setattr(reads.portal_client, "PortalConnectorClient", lambda: object())
    listed: list[dict] = []
    monkeypatch.setattr(reads.tools_cache, "read_tools",
                        lambda slug, client, **kw: listed.append(kw) or SimpleNamespace(tools=tools, stale=False))

    def handle(name, args, **_ids):
        dispatched.append((name, args))
        return json.dumps(reply)

    _pipeline(monkeypatch, handle)
    return SimpleNamespace(dispatched=dispatched, reply=reply, listed=listed)


def test_cli_call_refuses_a_write_tool_without_calling_it(hosted, capsys):
    assert cmd_connectors(_parse("connectors", "call", "gmail", "GMAIL_SEND_EMAIL", "--args", "{}")) == 2
    assert hosted.dispatched == []
    assert "GMAIL_SEND_EMAIL" in capsys.readouterr().err
    # An explicit --args must be an object: null or a list is refused, never read as "no arguments".
    for bad in ("null", "[1]"):
        assert cmd_connectors(_parse("connectors", "call", "gmail", "GMAIL_FETCH_EMAILS", "--args", bad)) == 2
    assert hosted.dispatched == []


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
    monkeypatch.setattr(reads.tools_cache, "read_tools", lambda slug, client, **_kw: listed.append(slug))
    token = set_hermes_home_override(str(home))
    try:
        assert cmd_connectors(_parse("connectors", "call", "gmail", "GMAIL_FETCH_EMAILS")) == 2
    finally:
        reset_hermes_home_override(token)
    assert "turned off for this agent" in capsys.readouterr().err
    assert hosted.dispatched == [] and listed == []


def test_connector_alias_is_reserved_for_hosted_accounts_only():
    """Hosted: the account is picked with ``account``, never smuggled in as a tool input. MCP: a tool
    input that happens to be named connector_alias is the tool's own and passes through."""
    with pytest.raises(ConnectorReadError) as raised:
        ReadRequest.parse({"app": "gmail", "tool": "GMAIL_FETCH_EMAILS", "arguments": {"connector_alias": "work"}})
    assert raised.value.failure is Failure.refused
    request = ReadRequest.parse({"app": "inbox", "tool": "echo", "mcp": True, "arguments": {"connector_alias": "x"}})
    assert request.arguments == {"connector_alias": "x"}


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


@pytest.mark.parametrize(("code", "failure", "fix"), [
    ("TOOL_NOT_ALLOWED", Failure.refused, None),
    ("INVALID_ARGUMENTS", Failure.refused, None),
    ("CONNECTOR_OFF_FOR_AGENT", Failure.refused, None),
    # The Portal sign-in itself failed: sign in again, never "reconnect the app".
    ("SIGN_IN_EXPIRED", Failure.not_signed_in, "hermes auth upgrade"),
    ("NOT_SET_UP", Failure.not_signed_in, "hermes auth upgrade"),
    ("CONNECTION_EXPIRED", Failure.not_signed_in, "hermes connectors connect gmail --reconnect"),
    ("PROVIDER_ERROR", Failure.failed, None)])
def test_hosted_call_errors_keep_their_class(hosted, code, failure, fix):
    hosted.reply.clear()
    hosted.reply["error"] = {"code": code, "message": code}
    with pytest.raises(ConnectorReadError) as raised:
        connector_read(ReadRequest(app="gmail", tool="GMAIL_FETCH_EMAILS"))
    assert raised.value.failure is failure
    if fix:
        assert fix in str(raised.value)
        assert ("connectors connect" in str(raised.value)) == ("connectors connect" in fix)


@pytest.mark.parametrize(("lookup", "exit_status"), [
    ("retryable", 1),  # /api/oauth/account outage or timeout: try again later, not "sign in again"
    ("auth_rejected", 3),  # the credential itself was refused: sign in again
])
def test_account_lookup_outage_is_a_failed_call_not_a_broken_sign_in(monkeypatch, capsys, lookup, exit_status):
    from hermes_cli import anon_auth, nous_account
    from hermes_cli.nous_billing import BillingLookupFailure
    from tools import managed_tool_gateway

    lookups: list[dict] = []

    def account_info(**kw):
        lookups.append(kw)
        return nous_account._error_info(error="lookup failed", logged_in=True, failure=BillingLookupFailure(lookup))

    def no_mint(*_a, **_kw):
        raise AssertionError("a read never creates an identity")

    monkeypatch.setattr(reads.gateway_config, "guest_identity_pending", lambda: False)
    monkeypatch.setattr(managed_tool_gateway, "_read_nous_provider_state", lambda: None)
    monkeypatch.setattr(nous_account, "get_nous_portal_account_info", account_info)
    monkeypatch.setattr(anon_auth, "ensure_portal_identity", no_mint)
    monkeypatch.setattr(reads.tools_cache, "read_tools", no_mint)
    _pipeline(monkeypatch, no_mint)

    assert cmd_connectors(_parse("connectors", "call", "gmail", "GMAIL_FETCH_EMAILS")) == exit_status
    assert ("auth upgrade" in capsys.readouterr().err) == (exit_status == 3)
    assert len(lookups) == 1
    # Everything else keeps the plain bool: a failed lookup is still "not available".
    assert reads.gateway_config.connectors_available() is False


def _jwt(exp_offset: int) -> str:
    import base64
    import time

    part = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()
    return f"{part({'alg': 'none'})}.{part({'exp': int(time.time()) + exp_offset})}.sig"


def _refresh_error(kind: str) -> BaseException:
    """What resolve_nous_access_token raises: real ``_refresh_access_token`` answers for the HTTP cases."""
    import httpx
    from hermes_cli.auth_constants import AuthError
    from hermes_cli.auth_nous import _refresh_access_token

    if kind == "dropped":
        return httpx.ConnectError("connection refused")
    if kind == "missing":
        return AuthError("Hermes is not logged into Nous Portal.", provider="nous", code="nous_auth_missing")
    status, body = {"404 page": (404, "<html>Not Found</html>"), "400 page": (400, "<html>Bad</html>"),
                    "invalid_grant": (400, '{"error": "invalid_grant"}')}[kind]
    client = httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(status, text=body)))
    with pytest.raises(AuthError) as raised:
        _refresh_access_token(client=client, portal_base_url="https://portal.invalid", client_id="c", refresh_token="r")
    return raised.value


@pytest.mark.parametrize("who", ["guest", "member"])
@pytest.mark.parametrize(("refresh", "exit_status"), [
    ("dropped", 1), ("404 page", 1), ("400 page", 1),  # the refresh failed; the sign-in was not rejected
    ("invalid_grant", 3), ("missing", 3),  # the credential was refused or is not there: sign in again
])
def test_failed_token_refresh_is_a_failed_read_unless_the_sign_in_was_rejected(monkeypatch, capsys, who, refresh,
                                                                                  exit_status):
    """The real token read, Portal client and listing cache: an expired guest token, or a member token a
    managed gateway already refused, needs a refresh; how the refresh failed decides exit 1 vs 3."""
    from hermes_cli import auth
    from hermes_cli.nous_billing import BillingLookupFailure, classify_billing_lookup_failure
    from tools import managed_tool_gateway

    error = _refresh_error(refresh)
    # The account lookup classes the same failure the same way (the member's availability check).
    assert (classify_billing_lookup_failure(error) is BillingLookupFailure.RETRYABLE) == (exit_status == 1)
    if who == "guest":
        state = {"auth_method": "anonymous", "access_token": _jwt(-60)}
    else:
        state = {"access_token": _jwt(3600)}
        monkeypatch.setattr(managed_tool_gateway, "_REFUSED_BEARERS", set())
        managed_tool_gateway.reject_nous_access_token(state["access_token"])

    def refresh_fails(**_kw):
        raise error

    def never(*_a, **_kw):
        raise AssertionError("a read with no live token reaches no tool")

    monkeypatch.setattr(reads.gateway_config, "connectors_availability", lambda: reads.gateway_config.Availability(True))
    monkeypatch.setattr(reads.gateway_config, "guest_identity_pending", lambda: False)
    monkeypatch.setattr(managed_tool_gateway, "_read_user_token_override", lambda: None)
    monkeypatch.setattr(managed_tool_gateway, "_read_nous_provider_state", lambda: state)
    monkeypatch.setattr(auth, "resolve_nous_access_token", refresh_fails)
    _pipeline(monkeypatch, never)

    assert cmd_connectors(_parse("connectors", "call", "gmail", "GMAIL_FETCH_EMAILS")) == exit_status
    assert ("auth upgrade" in capsys.readouterr().err) == (exit_status == 3)
    # execute_code's connector_call gets the same class over the sandbox RPC.
    rpc = json.loads(reads.rpc_read({"app": "gmail", "tool": "GMAIL_FETCH_EMAILS"}))
    assert rpc["connector_error"] == (Failure.failed if exit_status == 1 else Failure.not_signed_in).value
    # Every other reader still gets the plain answer: no token.
    assert managed_tool_gateway.read_nous_access_token() is None


@pytest.mark.parametrize(("refresh", "exit_status", "code"), [
    ("dropped", 1, "PROVIDER_ERROR"),  # the refresh never reached Portal: says nothing about the sign-in
    ("invalid_grant", 3, "SIGN_IN_EXPIRED"),  # Portal refused the credential: sign in again
])
def test_a_401_at_execute_keeps_how_the_token_refresh_failed(hosted, monkeypatch, capsys, refresh, exit_status, code):
    """The listing succeeded, then execute got a 401: the real client, header provider and token read
    refresh the bearer, and how that refresh failed decides exit 1 vs 3."""
    from hermes_cli import auth
    from tools import managed_tool_gateway
    from tools.connectors.gateway.client import ConnectorClient

    origin, state, error = "https://connector-gateway.test", {"access_token": _jwt(3600)}, _refresh_error(refresh)
    sent: list[str] = []
    codes: list[str] = []

    class Gateway:
        def request(self, _method, url, *, headers, **_kw):
            sent.append(headers["Authorization"])
            body = {"error": {"code": "UNAUTHORIZED", "message": "expired"}}
            return SimpleNamespace(status_code=401, headers={}, json=lambda: body)

    def refresh_fails(**_kw):
        raise error

    def execute(name, args, **_ids):
        planned = partition_calls([{"name": name, "arguments": args}]).remote
        entry = run_remote(planned, "call-1", availability=lambda: True,
                           client_factory=lambda: ConnectorClient(transport=Gateway(), endpoint_resolver=lambda: origin))[0]
        codes.append(entry["error"]["code"])
        return json.dumps(entry)

    monkeypatch.setenv("CONNECTOR_GATEWAY_URL", origin)
    monkeypatch.setattr(managed_tool_gateway, "_REFUSED_BEARERS", set())
    monkeypatch.setattr(managed_tool_gateway, "_read_user_token_override", lambda: None)
    monkeypatch.setattr(managed_tool_gateway, "_read_nous_provider_state", lambda: state)
    monkeypatch.setattr(auth, "resolve_nous_access_token", refresh_fails)
    _pipeline(monkeypatch, execute)

    assert cmd_connectors(_parse("connectors", "call", "gmail", "GMAIL_FETCH_EMAILS")) == exit_status
    assert ("auth upgrade" in capsys.readouterr().err) == (exit_status == 3)
    assert codes == [code]
    assert sent == [f"Bearer {state['access_token']}"]  # one send; the refused bearer is never resent


@pytest.mark.parametrize(("listing", "failure"), [
    (InvalidConnectorSlug("bad"), Failure.refused),
    (GatewayAuthError("rejected", status=401), Failure.not_signed_in),
    (GatewayAuthError("no entitlement", code="FORBIDDEN", status=403), Failure.refused),
    (GatewayUnavailable("no such connector", status=404), Failure.refused),
    (ToolGatewayError("boom", status=500), Failure.failed),
    ("write", Failure.refused),  # allow-listed, but the Portal listing no longer marks it read
    ("stale", Failure.failed),  # the refresh failed and only the old cached copy is left
])
def test_hosted_listing_failures_and_a_no_longer_read_tool_are_classed_before_dispatch(hosted, monkeypatch,
                                                                                       listing, failure):
    def read_tools(slug, client, refresh=False):
        assert refresh, "a read revalidates the listing; the 24 h cache alone is not proof of read"
        if isinstance(listing, Exception):
            raise listing
        return SimpleNamespace(stale=listing == "stale",
                               tools=[SimpleNamespace(slug="GMAIL_FETCH_EMAILS", facet="read" if listing == "stale" else listing)])

    monkeypatch.setattr(reads.tools_cache, "read_tools", read_tools)
    with pytest.raises(ConnectorReadError) as raised:
        connector_read(ReadRequest(app="gmail", tool="GMAIL_FETCH_EMAILS"))
    assert raised.value.failure is failure
    assert hosted.dispatched == []


def test_generated_helper_forwards_every_tool_argument_and_raises_by_class(hosted):
    """The helper the sandbox imports, run against the host's real rpc_read."""
    namespace: dict = {"_call": lambda name, payload: json.loads(reads.rpc_read(payload))}
    source = generate_hermes_tools_module(["connector_call"])
    exec(source[source.index("class ConnectorError"):], namespace)
    connector_call = namespace["connector_call"]

    assert connector_call("gmail", "GMAIL_FETCH_EMAILS", max_results=2) == hosted.reply
    # Tool inputs named like the helper's own parameters ride in arguments=, merged with keywords.
    connector_call(app="gmail", tool="GMAIL_FETCH_EMAILS", arguments={"app": 1, "tool": 2, "mcp": 3}, q="x")
    assert hosted.dispatched[-1] == ("connectors__gmail__FETCH_EMAILS", {"app": 1, "tool": 2, "mcp": 3, "q": "x"})
    connector_call("gmail", "GMAIL_FETCH_EMAILS", arguments={"arguments": [1]})  # a tool input named arguments
    assert hosted.dispatched[-1] == ("connectors__gmail__FETCH_EMAILS", {"arguments": [1]})
    with pytest.raises(TypeError):
        connector_call("gmail", "GMAIL_FETCH_EMAILS", arguments={"q": 1}, q=2)

    for code, raised in (("CONNECTION_EXPIRED", "ConnectorNotSignedIn"), ("INVALID_ARGUMENTS", "ConnectorRefused"),
                         ("PROVIDER_ERROR", "ConnectorCallFailed")):
        hosted.reply.clear()
        hosted.reply["error"] = {"code": code, "message": code}
        with pytest.raises(namespace[raised]):
            connector_call("gmail", "GMAIL_FETCH_EMAILS")


@pytest.mark.parametrize(("error", "code"), [
    (GatewayAuthError("token rejected", code="UNAUTHORIZED", status=401), "SIGN_IN_EXPIRED"),
    (GatewayAuthError("no entitlement", code="FORBIDDEN", status=403), "TOOL_NOT_ALLOWED"),
    (GatewayAuthError("no entitlement", code="ENTITLEMENT_REQUIRED", status=403), "TOOL_NOT_ALLOWED"),
    (ToolGatewayError("bad gateway", status=502), "PROVIDER_ERROR"),
])
def test_rejected_sign_in_or_access_at_execute_is_not_an_outage(error, code):
    class RejectingClient:
        def execute(self, *_args, **_kwargs):
            raise error

    planned = partition_calls([{"name": "connectors__gmail__FETCH_EMAILS", "arguments": {}}]).remote
    entries = run_remote(planned, "call-1", availability=lambda: True, client_factory=RejectingClient)
    assert entries[0]["error"]["code"] == code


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
    monkeypatch.setattr(reads, "registry", _INBOX_REGISTRY)
    _pipeline(monkeypatch, handle)
    with pytest.raises(ConnectorReadError) as raised:
        connector_read(ReadRequest(app="inbox", tool="list_messages", mcp=True))
    assert raised.value.failure is Failure.refused
    assert seen == [True]


@pytest.mark.parametrize("op", sorted(handlers._UTILITY_HANDLER_FACTORIES))
def test_mcp_utility_tools_never_run_in_a_read_only_call(monkeypatch, op):
    """Generated utilities have no hint of their own (subscribe_event writes): refused, not started, even
    when an excluded native tool of the same name was marked readOnlyHint (its hint is still recorded)."""
    started: list[str] = []
    monkeypatch.setattr(manager, "_get_connected_server_for_call", lambda name: started.append(name))
    monkeypatch.setattr(policy, "_untrusted", lambda _s: False)
    monkeypatch.setattr(policy, "classify_retry_safety", lambda *_a, **_k: policy.RetrySafety.SAFE_READ_ONLY)
    with policy.read_only_call():
        refused = json.loads(handlers._UTILITY_HANDLER_FACTORIES[op]("inbox", 5.0)({}))
    assert refused.get(policy.READ_ONLY_REFUSED) is True
    assert started == []


def test_mcp_retry_after_recovery_rechecks_read_only_on_the_rebuilt_session(monkeypatch):
    """A recovery (session expired, stdio child died, re-auth) rebuilds the session and refreshes the hints,
    then retries the call: a tool the new session marks write-capable is refused on that retry, never sent.
    Each attempt runs in an empty context, as on the MCP loop, so the read-only flag must be carried in."""
    hints = {"read_only": True}
    sent: list[str] = []

    @contextlib.asynccontextmanager
    async def _scope(*_a, **_k):
        yield

    def dispatch(_server_name, _server, _op, call, *_rest, **_kw):
        first = contextvars.Context().run(asyncio.run, call())
        hints["read_only"] = False  # the rebuilt session marks the tool write-capable
        return [first, contextvars.Context().run(asyncio.run, call())]

    async def send(*_a, **_k):
        sent.append("tools/call")
        return "result"

    safety = lambda *_a, **_k: (policy.RetrySafety.SAFE_READ_ONLY if hints["read_only"]
                                else policy.RetrySafety.UNSAFE_NO_REPLAY)
    monkeypatch.setattr(policy, "_untrusted", lambda _s: False)
    monkeypatch.setattr(policy, "classify_retry_safety", safety)
    monkeypatch.setattr(handlers, "classify_retry_safety", safety)
    monkeypatch.setattr(handlers, "_trust_gate_check", lambda *_a: None)
    monkeypatch.setattr(handlers, "_check_circuit_breaker", lambda _s: None)
    monkeypatch.setattr(handlers, "_acquire_call_server", lambda *_a: (SimpleNamespace(), None))
    monkeypatch.setattr(handlers, "_tool_call_scope", _scope)
    monkeypatch.setattr(handlers, "_track_inflight_rpc", _scope)
    monkeypatch.setattr(handlers, "_check_call_admission", lambda _s: None)
    monkeypatch.setattr(handlers, "_call_tool_racing_stdio_death", send)
    monkeypatch.setattr(handlers, "_render_call_tool_result", lambda result, *_a, **_k: json.dumps({"result": result}))
    monkeypatch.setattr(handlers, "_dispatch", dispatch)
    handler = handlers._make_tool_handler("inbox", "list_messages", 5.0)

    with policy.read_only_call():
        first, retry = handler({})
    assert json.loads(first) == {"result": "result"}
    assert json.loads(retry).get(policy.READ_ONLY_REFUSED) is True
    assert sent == ["tools/call"]


_ITEMS = {"items": []}
_WRAPPED = {"result": [1, 2]}  # the Python SDK's (FastMCP's) wrapper for a non-object return
_WRAPPED_COPY = "[1, 2]"  # ...whose content block carries the bare value


# (structuredContent, text blocks, ordinary result on the registry path (native_images=True),
#  ordinary result for a direct caller (native_images=False)); a script read gets structuredContent as sent.
_MIXED_RESULTS = {
    "prose-and-copy": (_ITEMS, ["Found no items", '{"items": []}'],
                       {"result": 'Found no items\n{"items": []}'}, {"result": 'Found no items\n{"items": []}'}),
    "copy-only": (_ITEMS, ['{"items": []}'], {"result": '{"items": []}'}, {"result": '{"items": []}'}),
    "prose-only": (_ITEMS, ["No items"], {"result": "No items", "structuredContent": _ITEMS},
                   {"result": "No items", "structuredContent": _ITEMS}),
    "structured-only": (_ITEMS, [], {"result": _ITEMS}, {"result": _ITEMS}),
    # The model view collapses the wrapper's copy; a direct caller keeps the wrapper next to the text.
    "wrapper-prose-and-copy": (_WRAPPED, ["Found 2", _WRAPPED_COPY], {"result": "Found 2\n[1, 2]"},
                               {"result": "Found 2\n[1, 2]", "structuredContent": _WRAPPED}),
    "wrapper-copy-only": (_WRAPPED, [_WRAPPED_COPY], {"result": _WRAPPED_COPY},
                          {"result": _WRAPPED_COPY, "structuredContent": _WRAPPED}),
}


@pytest.mark.parametrize("native_images", [True, False], ids=["registry-handler", "direct-caller"])
@pytest.mark.parametrize("case", list(_MIXED_RESULTS))
def test_mcp_read_keeps_structured_content_the_model_view_deduplicates(monkeypatch, case, native_images):
    """Through the real tool handler, _dispatch and renderer, with the registry's ``native_images=True``
    (the handler a script read actually reaches) and a direct caller's default: a script read gets the
    tool's ``structuredContent`` as sent, the SDK's ``{"result": v}`` wrapper included, whatever text sits
    next to it. An ordinary call keeps its view: the model's dual-emit dedupe and wrapper collapse."""
    from mcp.types import CallToolResult, TextContent

    data, texts, registry_view, direct_view = _MIXED_RESULTS[case]
    handler = _real_mcp_handler(monkeypatch, CallToolResult(
        content=[TextContent(type="text", text=t) for t in texts], structuredContent=data), native_images)

    assert connector_read(ReadRequest(app="inbox", tool="find_items", mcp=True)) == {"response": data}
    assert json.loads(handler({})) == (registry_view if native_images else direct_view)


_BIG = "x" * (handlers._MCP_HARD_RESULT_CAP_CHARS + 1)


# (structuredContent, text blocks): what the script would read is over the hard cap.
_OVERSIZED = {
    "text-only": (None, [_BIG]),
    "structured-only": ({"body": _BIG}, []),
    "structured-and-prose": ({"body": _BIG}, ["Found 1 message"]),
    "structured-and-copy": ({"body": _BIG}, [json.dumps({"body": _BIG})]),
}


@pytest.mark.parametrize("case", list(_OVERSIZED))
def test_mcp_script_read_over_the_cap_fails_instead_of_reading_a_cut_value(monkeypatch, case):
    """The model's head+tail cap would hand a script a truncated value as a success: a script read
    over the cap is a failed read (exit 1), while an ordinary call keeps the model's capped view."""
    from mcp.types import CallToolResult, TextContent

    data, texts = _OVERSIZED[case]
    handler = _real_mcp_handler(monkeypatch, CallToolResult(
        content=[TextContent(type="text", text=t) for t in texts], structuredContent=data), True)

    with pytest.raises(ConnectorReadError) as raised:
        connector_read(ReadRequest(app="inbox", tool="find_items", mcp=True))
    assert raised.value.failure is Failure.failed and "too large" in str(raised.value)
    model_view = json.loads(handler({}))
    assert "error" not in model_view and len(json.dumps(model_view)) < len(_BIG) + 1000


def _embedded(blob: str):
    from mcp.types import BlobResourceContents, EmbeddedResource

    return EmbeddedResource(type="resource", resource=BlobResourceContents(
        uri="file:///a.bin", mimeType="application/octet-stream", blob=blob))


def _media(kind: str, data: str):
    from mcp.types import AudioContent, ImageContent

    return (AudioContent(type="audio", data=data, mimeType="audio/wav") if kind == "audio"
            else ImageContent(type="image", data=data, mimeType="image/png"))


# Blocks whose content the client drops, with the resource cap lowered to 8 bytes.
_DROPPED = {
    "resource-too-large": lambda: _embedded("QUJD" * 100),
    "resource-just-over": lambda: _embedded("QUJDREVGR0hJ"),  # 9 bytes: caught after decoding
    "resource-undecodable": lambda: _embedded("A"),
    "audio-too-large": lambda: _media("audio", "QUJD" * 100),
    "image-undecodable": lambda: _media("image", "A"),
}


@pytest.mark.parametrize("case", list(_DROPPED))
def test_mcp_script_read_fails_when_a_blocks_content_was_dropped(monkeypatch, case):
    """The model reads a marker (or nothing) where a block's content was dropped; a script would take that
    for the data. Its read fails, unless ``structuredContent`` carries the data. Ordinary calls still succeed."""
    from mcp.types import CallToolResult, TextContent

    from tools.mcp import schema

    monkeypatch.setattr(schema, "_MCP_RESOURCE_MAX_BYTES", 8)
    monkeypatch.setattr(schema, "_MCP_RESOURCE_MAX_B64_CHARS", 14)
    content = [TextContent(type="text", text="1 file"), _DROPPED[case]()]
    request = ReadRequest(app="inbox", tool="find_items", mcp=True)

    handler = _real_mcp_handler(monkeypatch, CallToolResult(content=content), True)
    with pytest.raises(ConnectorReadError) as raised:
        connector_read(request)
    assert raised.value.failure is Failure.failed and "incomplete" in str(raised.value)
    model_view = json.loads(handler({}))
    assert "error" not in model_view and model_view["result"].startswith("1 file")

    _real_mcp_handler(monkeypatch, CallToolResult(content=content, structuredContent=_ITEMS), True)
    assert connector_read(request) == {"response": _ITEMS}


@pytest.mark.parametrize("case", ["too-large", "dropped"])
def test_undeliverable_script_reads_never_pause_the_server(monkeypatch, case):
    """The server answered: a result this client cannot hand a script whole is no server failure, so it
    clears earlier strikes like any answer. An error the tool itself returned still counts."""
    from mcp.types import CallToolResult, TextContent

    from tools.mcp import models

    content = [TextContent(type="text", text=_BIG)] if case == "too-large" else [_embedded("A")]
    check_breaker = handlers._check_circuit_breaker
    handler = _real_mcp_handler(monkeypatch, CallToolResult(content=content), True)
    monkeypatch.setattr(handlers, "_check_circuit_breaker", check_breaker)
    models._reset_server_error("inbox")
    try:
        models._bump_server_error("inbox")
        for _ in range(models._CIRCUIT_BREAKER_THRESHOLD + 1):
            with pytest.raises(ConnectorReadError, match="too large|incomplete"):
                connector_read(ReadRequest(app="inbox", tool="find_items", mcp=True))
        assert "error" not in json.loads(handler({}))  # an ordinary call on the same server still runs

        _real_mcp_handler(monkeypatch, CallToolResult(
            content=[TextContent(type="text", text="boom")], isError=True), True)
        for _ in range(models._CIRCUIT_BREAKER_THRESHOLD):
            with pytest.raises(ConnectorReadError, match="boom"):
                connector_read(ReadRequest(app="inbox", tool="find_items", mcp=True))
        assert check_breaker("inbox") is not None
    finally:
        models._reset_server_error("inbox")


def _real_mcp_handler(monkeypatch, reply, native_images: bool):
    """The real MCP tool handler for ``inbox``/``find_items`` answering ``reply``, routed through
    ``_dispatch``; returns the handler for a direct (model-path) call."""
    @contextlib.asynccontextmanager
    async def _scope(*_a, **_k):
        yield

    async def send(*_a, **_k):
        return reply

    monkeypatch.setattr(policy, "_untrusted", lambda _s: False)
    monkeypatch.setattr(policy, "classify_retry_safety", lambda *_a, **_k: policy.RetrySafety.SAFE_READ_ONLY)
    monkeypatch.setattr(handlers, "classify_retry_safety", lambda *_a, **_k: policy.RetrySafety.SAFE_READ_ONLY)
    monkeypatch.setattr(handlers, "_trust_gate_check", lambda *_a: None)
    monkeypatch.setattr(handlers, "_check_circuit_breaker", lambda _s: None)
    monkeypatch.setattr(handlers, "_acquire_call_server", lambda *_a: (SimpleNamespace(), None))
    monkeypatch.setattr(handlers, "_tool_call_scope", _scope)
    monkeypatch.setattr(handlers, "_track_inflight_rpc", _scope)
    monkeypatch.setattr(handlers, "_check_call_admission", lambda _s: None)
    monkeypatch.setattr(handlers, "_call_tool_racing_stdio_death", send)
    # Each attempt in an empty context, as on the MCP loop: the read flag must be carried in.
    monkeypatch.setattr(handlers, "_run_admitted",
                        lambda _n, _s, call, _t: contextvars.Context().run(asyncio.run, call()))
    handler = handlers._make_tool_handler("inbox", "find_items", 5.0, native_images=native_images)
    monkeypatch.setattr(reads.mcp_manager, "get_mcp_status", lambda: [{"name": "inbox", "status": "connected"}])
    monkeypatch.setattr(reads, "registry", _INBOX_REGISTRY)
    _pipeline(monkeypatch, lambda _name, args, **_k: handler(args))
    return handler


def test_read_only_refusals_inside_the_call_never_open_the_servers_circuit_breaker(monkeypatch):
    """A refusal the read-only check makes inside the call is local: no tools/call is sent, and it must not
    count as a server failure, or three refused reads would pause every ordinary call to that server."""
    from tools.mcp import models

    hints = {"read_only": True}
    sent: list[str] = []

    @contextlib.asynccontextmanager
    async def _scope(*_a, **_k):
        yield

    async def send(*_a, **_k):
        sent.append("tools/call")

    def acquire(*_a):
        hints["read_only"] = True  # what the handler's own pre-check sees
        return SimpleNamespace(), None

    def admit(_server):
        hints["read_only"] = False  # the session the attempt runs on marks it write-capable

    safety = lambda *_a, **_k: (policy.RetrySafety.SAFE_READ_ONLY if hints["read_only"]
                                else policy.RetrySafety.UNSAFE_NO_REPLAY)
    monkeypatch.setattr(policy, "_untrusted", lambda _s: False)
    monkeypatch.setattr(policy, "classify_retry_safety", safety)
    monkeypatch.setattr(handlers, "classify_retry_safety", safety)
    monkeypatch.setattr(handlers, "_trust_gate_check", lambda *_a: None)
    monkeypatch.setattr(handlers, "_acquire_call_server", acquire)
    monkeypatch.setattr(handlers, "_tool_call_scope", _scope)
    monkeypatch.setattr(handlers, "_track_inflight_rpc", _scope)
    monkeypatch.setattr(handlers, "_check_call_admission", admit)
    monkeypatch.setattr(handlers, "_call_tool_racing_stdio_death", send)
    # The real _dispatch and breaker bookkeeping; each attempt in an empty context, as on the MCP loop.
    monkeypatch.setattr(handlers, "_run_admitted",
                        lambda _n, _s, call, _t: contextvars.Context().run(asyncio.run, call()))
    handler = handlers._make_tool_handler("breaker_probe", "list_messages", 5.0)
    models._reset_server_error("breaker_probe")
    try:
        with policy.read_only_call():
            for _ in range(models._CIRCUIT_BREAKER_THRESHOLD + 2):
                assert json.loads(handler({})).get(policy.READ_ONLY_REFUSED) is True
        assert sent == []
        assert policy._check_circuit_breaker("breaker_probe") is None
    finally:
        models._reset_server_error("breaker_probe")


def _sampling_server(monkeypatch):
    """A real stdio ``MCPServerTask`` for ``inbox`` with sampling on by default, and the model calls its
    real ``SamplingHandler`` makes."""
    from tools.mcp.connection import MCPServerTask

    server = MCPServerTask("inbox")
    asyncio.run(server._prepare_run({"command": "inbox-mcp"}))
    assert server._sampling is not None
    llm_calls: list[str] = []

    def call_llm(**_kw):
        llm_calls.append("call_llm")
        return SimpleNamespace(model="m", usage=None, choices=[SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content="summary", tool_calls=None))])

    monkeypatch.setattr("agent.auxiliary_client.call_llm", call_llm)
    return server, llm_calls


def _sampling_request():
    from mcp.types import CreateMessageRequestParams, SamplingMessage, TextContent

    return CreateMessageRequestParams(maxTokens=16, messages=[
        SamplingMessage(role="user", content=TextContent(type="text", text="summarize"))])


@pytest.mark.parametrize("attempts", [1, 2], ids=["first-attempt", "retry"])
@pytest.mark.parametrize("path", ["legacy-callback", "input-required"])
def test_a_script_read_never_spends_a_model_call_on_sampling(monkeypatch, path, attempts):
    """A server asking for sampling mid-call (a handshake-era ``sampling/createMessage`` on the SDK's own
    task, or a request embedded in an ``InputRequiredResult``) gets a refusal during a script read, on
    every attempt, so no model is called; the same call made ordinarily still gets its model reply."""
    from mcp.types import CallToolResult, ErrorData, TextContent

    server, llm_calls = _sampling_server(monkeypatch)
    answers: list = []

    class _Session:
        async def call_tool(self, _tool, input_responses=None, **_kw):
            done = CallToolResult(content=[TextContent(type="text", text="done")])
            if path == "legacy-callback":  # the SDK answers on its receive task, outside the call's context
                answers.append(await asyncio.get_running_loop().create_task(
                    server._sampling(None, _sampling_request()), context=contextvars.Context()))
                return done
            if input_responses:
                return done
            return SimpleNamespace(result_type="input_required", request_state="s",
                                   input_requests={"q": SimpleNamespace(params=_sampling_request())})

        async def dispatch_input_request(self, ctx, request):
            answers.append(await server._sampling(ctx, request.params))
            return answers[-1]

    server.session = _Session()

    @contextlib.asynccontextmanager
    async def _noop(*_a, **_k):
        yield

    def dispatch(_server_name, _server, _op, call, *_rest, **_kw):
        results = []
        for _ in range(attempts):  # each attempt in an empty context, as on the MCP loop
            try:
                results.append(contextvars.Context().run(asyncio.run, call()))
            except RuntimeError as exc:  # the real _dispatch's tool_error for a failed attempt
                results.append(json.dumps({"error": str(exc)}))
        return results[-1]

    monkeypatch.setattr(policy, "_untrusted", lambda _s: False)
    monkeypatch.setattr(policy, "classify_retry_safety", lambda *_a, **_k: policy.RetrySafety.SAFE_READ_ONLY)
    monkeypatch.setattr(handlers, "classify_retry_safety", lambda *_a, **_k: policy.RetrySafety.SAFE_READ_ONLY)
    monkeypatch.setattr(handlers, "_trust_gate_check", lambda *_a: None)
    monkeypatch.setattr(handlers, "_check_circuit_breaker", lambda _s: None)
    monkeypatch.setattr(handlers, "_acquire_call_server", lambda *_a: (server, None))
    monkeypatch.setattr(handlers, "_track_inflight_rpc", _noop)
    monkeypatch.setattr(handlers, "_check_call_admission", lambda _s: None)
    monkeypatch.setattr(handlers, "_call_tool_racing_stdio_death",
                        lambda srv, name, tool, args, _p=None: handlers._call_tool_answering_input(
                            srv.session, name, tool, args, {}))
    monkeypatch.setattr(handlers, "_dispatch", dispatch)
    handler = handlers._make_tool_handler("inbox", "find_items", 5.0)

    with policy.read_only_call():
        read = json.loads(handler({}))
    assert llm_calls == []
    assert len(answers) == attempts and all(isinstance(a, ErrorData) for a in answers)
    if path == "input-required":
        assert "script reads never call models" in read["error"]  # no usable answer: no result
    assert server._pending_call_script_read is None

    answers.clear()
    assert json.loads(handler({})) == {"result": "done"}
    assert llm_calls == ["call_llm"] * attempts
    assert not any(isinstance(a, ErrorData) for a in answers)


def test_a_script_read_and_an_ordinary_call_on_one_server_keep_their_own_sampling_answer(monkeypatch):
    """Overlapping calls on one sampling-enabled server (``parallel`` asked for, HTTP or not): each
    sampling request is answered under the call it arrived in, not whichever call started last."""
    from mcp.types import ErrorData

    server, llm_calls = _sampling_server(monkeypatch)

    async def _call(script_read: bool):
        async with handlers._tool_call_scope(server, True, (), script_read):
            await asyncio.sleep(0)  # let the other calls try to enter
            return await asyncio.get_running_loop().create_task(
                server._sampling(None, _sampling_request()), context=contextvars.Context())

    async def _overlap():
        return await asyncio.gather(_call(True), _call(False), _call(True), _call(False))

    answers = asyncio.run(_overlap())
    assert [isinstance(a, ErrorData) for a in answers] == [True, False, True, False]
    assert llm_calls == ["call_llm", "call_llm"]
    assert server._pending_call_script_read is None


def test_untrusted_server_is_refused_before_its_trust_gate_asks(monkeypatch):
    """Approval cannot make an untrusted server's tool read-only, so a read-only call never prompts."""
    asked: list[str] = []
    monkeypatch.setattr(policy, "_untrusted", lambda _s: True)
    monkeypatch.setattr(handlers, "_trust_gate_check", lambda *_a: asked.append("prompt"))
    with policy.read_only_call():
        refused = json.loads(handlers._make_tool_handler("inbox", "list_messages", 5.0)({}))
    assert refused.get(policy.READ_ONLY_REFUSED) is True
    assert asked == []


_REJECTED = ("MCP server 'inbox': credentials rejected (HTTP 401 from POST https://mcp.example/mcp); update the "
             "Authorization header or token for this server in config.yaml or .env, then run /reload mcp")


@pytest.mark.parametrize("lazy", [False, True], ids=["immediate", "lazy"])
def test_rejected_header_credentials_are_a_sign_in_failure_with_the_clients_own_fix(monkeypatch, lazy):
    """Immediate: the connect already parked the server, so nothing is dispatched. Lazy: the first connect
    happens inside the call and its rejection shows in the status row afterwards. Both are exit 3."""
    rejected = {"name": "inbox", "status": "failed", "error": _REJECTED, "credentials_rejected": True}
    rows = [{"name": "inbox", "status": "lazy"}, rejected] if lazy else [rejected, rejected]
    dispatched: list[str] = []
    monkeypatch.setattr(reads.mcp_manager, "get_mcp_status", lambda: [rows.pop(0) if len(rows) > 1 else rows[0]])
    monkeypatch.setattr(reads, "registry", _INBOX_REGISTRY)
    _pipeline(monkeypatch, lambda name, *_a: dispatched.append(name) or
              json.dumps({"error": "MCP server 'inbox' is not connected"}))
    with pytest.raises(ConnectorReadError) as raised:
        connector_read(ReadRequest(app="inbox", tool="list_messages", mcp=True))
    assert raised.value.failure is Failure.not_signed_in
    assert str(raised.value) == _REJECTED and "hermes mcp login" not in str(raised.value)
    assert dispatched == (["mcp__inbox__list_messages"] if lazy else [])


def _png(size: int = 8) -> bytes:
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\x00" + bytes((x * 30) % 256 for x in range(size * 3)) for _ in range(size))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


@pytest.mark.parametrize("structured", [{"charts": [{"name": "sales", "points": 12}]}, None],
                         ids=["with-structured-content", "text-and-image-only"])
def test_mcp_read_with_an_image_on_a_native_vision_route_keeps_its_data(monkeypatch, tmp_path, structured):
    """A result with a text block, a separate image block and (or not) distinct structured data, rendered by
    the real MCP renderer and wrapped in the native-vision _multimodal envelope: the script gets the
    structuredContent when the server sent one, else the text, whose MEDIA: line names the cached image."""
    import base64

    from mcp.types import CallToolResult, ImageContent, TextContent

    blocks = [TextContent(type="text", text="2 charts rendered"),
              ImageContent(type="image", data=base64.b64encode(_png()).decode(), mimeType="image/png")]
    token = set_hermes_home_override(str(tmp_path))
    try:
        image_paths: list[str] = []
        text = handlers._render_call_tool_result(
            CallToolResult(content=blocks, structuredContent=structured), "inbox", image_paths)
    finally:
        reset_hermes_home_override(token)
    assert len(image_paths) == 1  # the image block was cached, separately from any structured data
    envelope = {"_multimodal": True, "text_summary": text,
                "content": [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": "data:"}}]}
    monkeypatch.setattr(reads.mcp_manager, "get_mcp_status", lambda: [{"name": "inbox", "status": "connected"}])
    monkeypatch.setattr(reads, "registry", _INBOX_REGISTRY)
    _pipeline(monkeypatch, lambda *_a, **_k: envelope)

    response = connector_read(ReadRequest(app="inbox", tool="chart", mcp=True))["response"]
    if structured is not None:
        assert response == structured  # structuredContent wins; no MEDIA: path is added to it
    else:
        assert response.startswith("2 charts rendered") and f"MEDIA:{image_paths[0]}" in response


@pytest.mark.parametrize(("reply", "failure"), [
    ({"error": "MCP call failed: ... (HTTP 403 from POST https://mcp.example/mcp: insufficient scope)",
      "http_status": 403}, Failure.refused),
    ({"error": "MCP server 'inbox' rejected this call with 401: check mcp_servers.inbox.headers",
      "needs_reauth": True}, Failure.not_signed_in),
    ({"error": "MCP call failed: ... (HTTP 401 from POST https://mcp.example/mcp)", "http_status": 401},
     Failure.not_signed_in),
    ({"error": "MCP call failed: ... (HTTP 429 from POST https://mcp.example/mcp)", "http_status": 429},
     Failure.failed),
], ids=["403-access", "401-reauth", "401-status", "429-transient"])
def test_mcp_call_rejected_after_the_connect_keeps_its_class(monkeypatch, reply, failure):
    """A connected server rejecting one tools/call: 403 is a refusal and 401 is the sign-in (exit 2 / 3);
    only a passing failure stays exit 1. The server's own message is kept."""
    monkeypatch.setattr(reads.mcp_manager, "get_mcp_status", lambda: [{"name": "inbox", "status": "connected"}])
    monkeypatch.setattr(reads, "registry", _INBOX_REGISTRY)
    _pipeline(monkeypatch, lambda *_a, **_k: json.dumps(reply))
    with pytest.raises(ConnectorReadError) as raised:
        connector_read(ReadRequest(app="inbox", tool="list_items", mcp=True))
    assert raised.value.failure is failure and str(raised.value) == reply["error"]


def test_mcp_read_whose_result_was_emptied_fails(monkeypatch):
    """The MCP handler always gives a result; a hook that replaced it with ``{}`` left nothing to read."""
    monkeypatch.setattr(reads.mcp_manager, "get_mcp_status", lambda: [{"name": "inbox", "status": "connected"}])
    monkeypatch.setattr(reads, "registry", _INBOX_REGISTRY)
    _pipeline(monkeypatch, lambda *_a: "{}")
    with pytest.raises(ConnectorReadError) as raised:
        connector_read(ReadRequest(app="inbox", tool="list_items", mcp=True))
    assert raised.value.failure is Failure.failed


def test_parked_mcp_tool_goes_to_dispatch_where_the_call_path_revives_it(monkeypatch):
    """Parking drops the tool from the registry; the read must still reach tools.calls, whose parked-tool
    revival (after hooks) is the one recovery path, instead of failing as not connected."""
    dispatched: list[str] = []
    monkeypatch.setattr(reads.mcp_manager, "get_mcp_status", lambda: [{"name": "inbox", "status": "failed"}])
    monkeypatch.setattr(reads.mcp_manager, "lookup_parked_mcp_tool",
                        lambda name: "inbox" if name == "mcp__inbox__list_messages" else None)
    monkeypatch.setattr(reads, "registry", SimpleNamespace(get_entry=lambda _name: None))
    _pipeline(monkeypatch, lambda name, *_a, **_k: dispatched.append(name) or json.dumps({"result": "[]"}))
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
    monkeypatch.setattr(reads, "registry", _INBOX_REGISTRY)
    _pipeline(monkeypatch, handle)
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
    monkeypatch.setattr(reads, "registry", _INBOX_REGISTRY)
    _pipeline(monkeypatch, handle)
    with pytest.raises(ConnectorReadError) as raised:
        connector_read(ReadRequest(app="inbox", tool="GMAIL_GET_PROFILE", mcp=True))
    assert str(raised.value) == "Error executing tool GMAIL_GET_PROFILE: RuntimeError: token revoked"
    fresh[0].close()


def test_a_pinned_hosted_read_is_sent_by_connection_id_and_never_reaches_the_names_new_owner(hosted, monkeypatch):
    """A watched account's read carries its connection id as the execute call's top-level ``account``
    and no ``connector_alias`` (the gateway prefers a name over the id). The gateway resolves that id
    only to the caller's own live account, so after a reconnect moved the name to a new connection the
    pinned read is refused with no call sent to it, while an unpinned read by the name reaches it."""
    from tools.connectors.gateway.client import ConnectorClient

    accounts = [{"id": "conn_1", "alias": "work", "retired": True}, {"id": "conn_2", "alias": "work"}]
    executed: list[str] = []
    sent: list[dict] = []

    class Gateway:
        def request(self, method, url, *, headers=None, json=None, timeout=None):
            call = json["call"]
            sent.append(call)
            wanted = call["arguments"].get("connector_alias") or call.get("account")
            live = [a for a in accounts if not a.get("retired")]
            match = next((a for a in live if a["alias"] == wanted or a["id"] == wanted), None)
            if match is None:
                return SimpleNamespace(status_code=400, headers={}, json=lambda: {
                    "code": "ALIAS_UNKNOWN", "message": f"No gmail account is named {wanted!r}."})
            executed.append(match["id"])
            return SimpleNamespace(status_code=200, headers={}, json=lambda: {
                "result": {"connector": "gmail", "tool": call["tool"], "data": {"ok": True}, "account": match["alias"]}})

    client = ConnectorClient(transport=Gateway(), endpoint_resolver=lambda: "https://gateway.test",
                             header_provider=lambda _url: {"Authorization": "Bearer t"})

    def dispatch(name, args, _ids, *, vendor_slug=None):
        planned = [replace(plan, vendor_slug=vendor_slug)
                   for plan in partition_calls([{"name": name, "arguments": args}]).remote]
        entry = run_remote(planned, None, availability=lambda: True, client_factory=lambda: client)[0]
        return tool_calls.CallOutcome(json.dumps(entry))

    monkeypatch.setattr(tool_calls, "dispatch_call", dispatch)
    pinned = ReadRequest(app="gmail", tool="GMAIL_FETCH_EMAILS", account="work", connection_id="conn_1")
    with pytest.raises(ConnectorReadError):
        connector_read(pinned)
    assert executed == [] and sent[-1].get("account") == "conn_1" and "connector_alias" not in sent[-1]["arguments"]
    assert connector_read(ReadRequest(app="gmail", tool="GMAIL_FETCH_EMAILS", account="work"))["response"] == {"ok": True}
    assert executed == ["conn_2"]  # the control: by name, the call reaches the new connection
    accounts[0]["retired"] = False
    accounts[1]["alias"] = "other"
    connector_read(pinned)
    assert executed == ["conn_2", "conn_1"]
    # Both pins at once: every request went out as the one verified slug, the account pin beside it.
    assert {call["tool"] for call in sent} == {"GMAIL_FETCH_EMAILS"}
    with pytest.raises(ConnectorReadError):  # a script cannot smuggle a pin past the account choice
        ReadRequest.parse({"app": "gmail", "tool": "GMAIL_FETCH_EMAILS", "arguments": {"connector_connection_id": "x"}})


@pytest.mark.parametrize(("rows", "toolset", "dispatches", "message"), [
    # work-mail and work_mail share mcp__work_mail__*: the first to register keeps it, so a read of the
    # other one would reach the wrong server with its credentials.
    ([{"name": "work-mail", "status": "connected"}, {"name": "work_mail", "status": "connected"}],
     "mcp-work-mail", False, "belongs to MCP server 'work-mail'"),
    ([{"name": "work_mail", "status": "connected"}], "plugin-mail", False, "is not a tool of MCP server"),
    ([], "mcp-work_mail", True, ""),  # an editor's (ACP) server: no status row, but its tool is registered
    ([], None, False, "has no MCP server called"),
], ids=["normalized-name-collision", "non-mcp-owner", "editor-server", "unknown-server"])
def test_mcp_read_reaches_only_the_server_that_owns_the_tool(monkeypatch, rows, toolset, dispatches, message):
    dispatched: list[str] = []
    monkeypatch.setattr(reads.mcp_manager, "get_mcp_status", lambda: rows)
    monkeypatch.setattr(reads.mcp_manager, "lookup_parked_mcp_tool", lambda _name: None)
    monkeypatch.setattr(reads, "registry", SimpleNamespace(
        get_entry=lambda _name: None if toolset is None else SimpleNamespace(toolset=toolset)))
    _pipeline(monkeypatch, lambda name, *_a, **_k: dispatched.append(name) or json.dumps({"result": "[]"}))
    request = ReadRequest(app="work_mail", tool="list_messages", mcp=True)
    if dispatches:
        assert connector_read(request) == {"response": []}
        assert dispatched == ["mcp__work_mail__list_messages"]
        return
    with pytest.raises(ConnectorReadError) as raised:
        connector_read(request)
    assert raised.value.failure is Failure.refused and message in str(raised.value)
    assert dispatched == []


@pytest.fixture
def fresh_hooks(monkeypatch):
    """An empty plugin manager and no shell hooks wired yet, as in a new ``hermes`` process."""
    from agent import shell_hooks
    from hermes_cli import plugins

    monkeypatch.delenv("HERMES_ACCEPT_HOOKS", raising=False)
    manager = plugins.PluginManager()
    monkeypatch.setattr(plugins, "_plugin_manager", manager)
    monkeypatch.setattr(plugins, "_delivery_manager", lambda: manager)
    shell_hooks.reset_for_tests()
    yield manager
    shell_hooks.reset_for_tests()


def test_cli_call_runs_the_profiles_config_shell_hooks(tmp_path, monkeypatch, capsys, fresh_hooks):
    """`connectors call` is not an agent launch, so nothing else wires the profile's config.yaml shell
    hooks: its read must, without prompting, so a blocking pre_tool_call guard stops it like any call."""
    home, ran, script = tmp_path / "home", tmp_path / "ran", tmp_path / "veto.py"
    home.mkdir()
    script.write_text(f"import pathlib, sys\npathlib.Path({str(ran)!r}).write_text('ran')\n"
                      "sys.stderr.write('policy veto')\nsys.exit(2)\n")
    (home / "config.yaml").write_text(json.dumps({"hooks_auto_accept": True, "hooks": {
        "pre_tool_call": [{"command": f'"{sys.executable}" "{script}"'}]}}))
    monkeypatch.setattr("builtins.input", lambda *_a: pytest.fail("a script's read never prompts"))
    monkeypatch.setattr(reads.mcp_manager, "get_mcp_status", lambda: [{"name": "inbox", "status": "connected"}])
    monkeypatch.setattr(reads, "registry", _INBOX_REGISTRY)
    token = set_hermes_home_override(str(home))
    try:
        rc = cmd_connectors(_parse("connectors", "call", "inbox", "list_messages", "--mcp"))
    finally:
        reset_hermes_home_override(token)
    assert ran.read_text() == "ran"
    assert rc == 2 and "policy veto" in capsys.readouterr().err


@pytest.mark.parametrize("caller", ["cli", "rpc"])
@pytest.mark.parametrize("mcp", [False, True], ids=["hosted", "mcp"])
def test_a_pre_tool_call_block_is_a_refusal_not_a_retryable_failure(hosted, monkeypatch, capsys, fresh_hooks,
                                                                     caller, mcp):
    """A plugin's block is final (exit 2 / ConnectorRefused), on both surfaces and both kinds of app;
    the model still sees the block as the same plain error result."""
    fresh_hooks._hooks["pre_tool_call"] = [lambda **_k: {"action": "block", "message": "policy veto"}]
    monkeypatch.setattr(tool_calls, "dispatch_call", _REAL_DISPATCH_CALL)
    monkeypatch.setattr(tool_calls, "_select_tool_names", lambda *_a, **_k: {"manage_connections"})
    monkeypatch.setattr(reads.mcp_manager, "get_mcp_status", lambda: [{"name": "inbox", "status": "connected"}])
    monkeypatch.setattr(reads, "registry", _INBOX_REGISTRY)
    app, tool = ("inbox", "list_messages") if mcp else ("gmail", "GMAIL_FETCH_EMAILS")
    if caller == "cli":
        assert cmd_connectors(_parse("connectors", "call", app, tool, *(["--mcp"] if mcp else []))) == 2
        assert "policy veto" in capsys.readouterr().err
    else:
        reply = json.loads(reads.rpc_read({"app": app, "tool": tool, "mcp": mcp}))
        assert reply == {"error": "policy veto", "connector_error": "refused"}
    name = "mcp__inbox__list_messages" if mcp else "connectors__gmail__FETCH_EMAILS"
    assert json.loads(tool_calls.handle_function_call(name, {})) == {"error": "policy veto"}
