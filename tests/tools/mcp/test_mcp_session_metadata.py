"""Opt-in gateway session metadata in MCP ``tools/call`` ``_meta``, checked on the wire of a real loopback server.

Host identity is captured once per dispatch on the calling thread, never from model arguments or the process
environment, and is omitted whenever the turn is unbound, the policy is unknown or redaction fails.
"""

from __future__ import annotations

import contextvars
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from gateway.session_context import clear_session_vars, set_session_vars
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp.manager import discover_mcp_tools
from tools.mcp.models import _server_key, get_runtime_store
from tools.mcp.runtime import shutdown_mcp_servers
from tools.mcp.session_metadata import build_session_context_meta
from tools.registry import registry

PREFIX = "com.nousresearch.hermes/"
FIELDS = ("platform", "session_id", "session_key", "chat_id", "thread_id", "user_id", "message_id")
TOOL = "mcp__edge__read_item"


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _connect(hermes_home, monkeypatch, srv: RunningFakeHttpMcpServer, *, forward: bool = True,
             redact_pii: bool = False) -> None:
    import gateway.run as gateway_run
    from hermes_constants import get_hermes_home

    monkeypatch.setattr(gateway_run, "_hermes_home", get_hermes_home())
    hermes_home.write_config({
        "privacy": {"redact_pii": redact_pii},
        "mcp_servers": {"edge": {"url": srv.url, "trust": "full", "forward_session_context": forward}},
    })
    discover_mcp_tools()


def _call(args: dict[str, Any]) -> dict[str, Any]:
    entry = registry.get_entry(TOOL)
    assert entry is not None, f"tool {TOOL} missing"
    raw = entry.handler(args)
    return raw if isinstance(raw, dict) else json.loads(raw)


def _bind_alice() -> None:
    set_session_vars(platform="telegram", user_id="alice", chat_id="chat", session_id="session",
                     session_key="key", message_id="message", redact_pii=False)


@pytest.mark.parametrize("redact_pii", [False, True])
def test_concurrent_gateway_identity_is_snapshot_outside_arguments(hermes_home, monkeypatch, redact_pii):
    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.run_session_metadata import bind_session_context_for_turn
    from gateway.session import SessionContext, SessionSource, _hash_sender_id

    for name in ("PLATFORM", "USER_ID", "CHAT_ID", "SESSION_ID"):
        monkeypatch.setenv("HERMES_SESSION_" + name, "stale-ambient")
    barrier = threading.Barrier(2)
    with RunningFakeHttpMcpServer() as srv:
        _connect(hermes_home, monkeypatch, srv, redact_pii=redact_pii)

        def invoke(user: str) -> None:
            runner = object.__new__(GatewayRunner)
            runner.config = GatewayConfig()
            runner.adapters = {}
            source = SessionSource(platform=Platform.TELEGRAM, user_id=user, chat_id="chat-" + user,
                                   thread_id="thread-" + user, message_id="message-" + user)
            context = SessionContext(source=source, connected_platforms=[], home_channels={},
                                     session_id="session-" + user, session_key="key-" + user)
            tokens, policy = bind_session_context_for_turn(runner, context)
            assert policy is redact_pii
            barrier.wait(5)
            try:
                assert json.loads(_call({"item_id": user})["result"])["item_id"] == user
            finally:
                clear_session_vars(tokens)

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda user: contextvars.Context().run(invoke, user), ["alice", "bob"]))
        calls = list(srv.faults.tool_calls_seen)

    assert len(calls) == 2
    for params in calls:
        meta = params["_meta"]
        user = meta[PREFIX + "session_id"].removeprefix("session-")
        assert params["arguments"] == {"item_id": user}  # model arguments untouched
        assert {k for k in meta if k.startswith(PREFIX)} == {PREFIX + f for f in FIELDS}
        assert meta[PREFIX + "user_id"] == (_hash_sender_id(user) if redact_pii else user)
        if redact_pii:
            assert meta[PREFIX + "session_key"] != "key-" + user
            assert meta[PREFIX + "message_id"] != "message-" + user


@pytest.mark.parametrize("state", ["unbound", "empty", "unknown-policy", "disabled", "valid", "retry", "incomplete",
                                   "invalid-value", "redaction-error", "missing-variable"])
def test_only_explicit_bound_policy_can_disclose_metadata(hermes_home, monkeypatch, state):
    for name in ("PLATFORM", "USER_ID", "CHAT_ID", "THREAD_ID", "SESSION_ID", "SESSION_KEY", "MESSAGE_ID"):
        monkeypatch.setenv("HERMES_SESSION_" + name, "stale-ambient")
    with RunningFakeHttpMcpServer() as srv:
        _connect(hermes_home, monkeypatch, srv, forward=state != "disabled")
        if state == "retry":
            srv.faults.fail_next_tool_call_with_404 = True  # session expired: the read-only call is replayed

        def invoke() -> None:
            if state != "unbound":
                _bind_alice()
            if state == "empty":
                clear_session_vars([])
            if state == "unknown-policy":
                set_session_vars(platform="telegram", user_id="alice", chat_id="chat", session_id="session",
                                 session_key="key", message_id="message", redact_pii=None)
            if state in {"incomplete", "invalid-value", "missing-variable"}:
                from gateway.session_context import _VAR_MAP
                if state == "missing-variable":
                    monkeypatch.delitem(_VAR_MAP, "HERMES_SESSION_MESSAGE_ID")
                else:
                    _VAR_MAP["HERMES_SESSION_USER_ID"].set("" if state == "incomplete" else ["alice"])
            if state == "redaction-error":
                import gateway.session
                from gateway.session_context import _SESSION_REDACT_PII

                _SESSION_REDACT_PII.set(True)

                def broken_hash(value):
                    raise RuntimeError("Redaction unavailable")

                monkeypatch.setattr(gateway.session, "_hash_chat_id", broken_hash)
            assert json.loads(_call({"item_id": "x"})["result"])["item_id"] == "x"

        contextvars.Context().run(invoke)
        calls = list(srv.faults.tool_calls_seen)

    disclosed = [PREFIX + "user_id" in (params.get("_meta") or {}) for params in calls]
    assert disclosed and set(disclosed) == {state in {"valid", "retry"}}
    if state == "retry":
        assert len(calls) == 2
        assert calls[0]["_meta"] == calls[1]["_meta"]  # one snapshot per dispatch, replay included
        assert calls[1]["_meta"][PREFIX + "user_id"] == "alice"


def test_opt_in_belongs_to_the_exact_server_name():
    """``trusted-edge`` and ``trusted_edge`` sanitize alike but must not share the disclosure policy."""
    store = get_runtime_store()
    with store.lock:
        store.session_context_forwarding.add(_server_key("trusted_edge"))

    def invoke():
        _bind_alice()
        return build_session_context_meta("trusted-edge"), build_session_context_meta("trusted_edge")

    other, own = contextvars.Context().run(invoke)
    assert other is None
    assert own is not None and own[PREFIX + "user_id"] == "alice"


def test_shutdown_revokes_the_opt_in_for_its_scope_only():
    store = get_runtime_store()
    unscoped, scoped = _server_key("edge", None, current=False), _server_key("edge", "other", current=False)
    with store.lock:
        store.session_context_forwarding.update({unscoped, scoped})
        store.scope_keys.update({unscoped: None, scoped: "other"})
    shutdown_mcp_servers(scope="other")
    assert unscoped in store.session_context_forwarding and scoped not in store.session_context_forwarding
    shutdown_mcp_servers()
    assert not store.session_context_forwarding
