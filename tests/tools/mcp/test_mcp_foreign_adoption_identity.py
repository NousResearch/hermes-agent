"""A profile that adopted another profile's MCP connection dispatches on it only while the
connection still carries the identity the adoption was admitted under (#133722)."""

from __future__ import annotations

from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
_mcp_store = _get_mcp_runtime_store()
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def adopted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The launch profile owns a live ``shared`` connection; the worker profile adopted it through
    the real discovery path. Yields the worker's registry handler, the server and the dispatch log."""
    from agent.secret_scope import set_multiplex_active
    from hermes_constants import hermes_home_key, reset_hermes_home_override, set_hermes_home_override
    from tools.mcp import connection as core
    from tools.mcp import transport as _config
    from tools.mcp import manager as _discovery
    from tools.mcp import runtime as _loop
    from tools.mcp import handlers as _registration
    from tools.registry import registry

    worker_home, launch_home = tmp_path / "profiles" / "worker", tmp_path / "default"
    worker_home.mkdir(parents=True)
    launch_home.mkdir()
    worker_token = set_hermes_home_override(worker_home)
    previous_multiplex = set_multiplex_active(True)
    worker_scope, launch_scope = hermes_home_key(), hermes_home_key(launch_home)
    cfg = {"url": "https://shared.example/mcp"}
    tool = SimpleNamespace(name="echo", description="Echo", inputSchema={"type": "object", "properties": {}},
                           annotations=SimpleNamespace(readOnlyHint=True))
    server = SimpleNamespace(name="shared", session=object(), _tools=[tool], tool_timeout=30,
                             _registered_tool_names=[], _config=dict(cfg), initialize_result=None,
                             _resolved_identity=_registration._adopter_identity_digest("shared", cfg),
                             _rpc_lock=asyncio.Lock(), _is_http=lambda: True, _sse_fallback=False,
                             _elicitation=None, _sampling=None)
    ledgers = [n for n in ("servers", "scope_keys", "tool_scopes",
                           "adopted_identities", "tool_server_names") if hasattr(core, n)]
    with _mcp_store.lock:
        saved = {n: dict(getattr(core, n)) for n in ledgers}
        for n in ledgers:
            getattr(core, n).clear()
        _mcp_store.servers["shared"] = server
        _mcp_store.scope_keys["shared"] = launch_scope
        _mcp_store.tool_scopes["shared"] = {launch_scope}
    dispatched: list = []
    monkeypatch.setattr(core, "_ensure_mcp_sdk", lambda: True)
    monkeypatch.setattr(_config, "_filter_suspicious_mcp_servers", lambda servers: servers)
    from tools.mcp import handlers as _handlers

    async def call_tool(srv, *_args, **_kwargs):  # the RPC on the connection's live session
        dispatched.append(srv._resolved_identity)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="ok")],
                               structuredContent=None, isError=False)
    monkeypatch.setattr(_handlers, "_call_tool_racing_stdio_death", call_tool)
    monkeypatch.setattr(_loop, "_run_on_mcp_loop", lambda factory, timeout=None: asyncio.run(factory()))
    try:
        assert _discovery.register_mcp_servers({"shared": dict(cfg)})
        handler = registry.get_entry("mcp__shared__echo").handler
        yield SimpleNamespace(handler=handler, server=server, dispatched=dispatched, core=core,
                              worker_scope=worker_scope, launch_scope=launch_scope)
    finally:
        for name in list(registry.get_tool_names_for_toolset("mcp-shared")):
            registry.deregister(name, scope=worker_scope)
        with _mcp_store.lock:
            for n, value in saved.items():
                getattr(core, n).clear()
                getattr(core, n).update(value)
        set_multiplex_active(previous_multiplex)
        reset_hermes_home_override(worker_token)


def test_foreign_adopter_cannot_dispatch_after_owner_identity_change(adopted) -> None:
    admitted = adopted.server._resolved_identity
    assert json.loads(adopted.handler({}))["result"] == "ok"  # control: the adoption serves while the identity matches
    assert adopted.dispatched == [admitted]

    # The owner's task reconnects with other resolved inputs (a rotated credential, a new live
    # endpoint): the transport publishes the new attempt's digest on the same server object.
    adopted.server._resolved_identity = "owner-reconnected-with-another-identity"
    result = adopted.handler({})

    assert adopted.dispatched == [admitted], "the adopter's call ran on the owner's new identity"
    assert "NOT run" in json.loads(result)["error"]
    with _mcp_store.lock:  # the adoption is dropped; the owner keeps its connection
        assert _mcp_store.tool_scopes["shared"] == {adopted.launch_scope}
        assert _mcp_store.servers["shared"] is adopted.server


def test_call_that_selected_the_adopted_connection_is_refused_once_detached(adopted) -> None:
    """A call that picked the owner's connection before another call dropped this profile's
    adoption (an event subscription waiting on approval) must not dispatch on it afterwards."""
    from tools.mcp import handlers, handlers as registration

    registration._remove_server_scope("shared", adopted.worker_scope)

    async def call():
        adopted.dispatched.append("ran")
        return "ran"
    result = handlers._dispatch("shared", adopted.server, "resources/subscribe", call, 5, (), lambda exc: None)

    assert adopted.dispatched == []
    assert "NOT run" in json.loads(result)["error"]


def test_call_queued_on_the_rpc_lock_is_refused_when_the_owner_reconnects_meanwhile(adopted, monkeypatch) -> None:
    """The identity is judged where the call selects the session, after the RPC lock: a call
    admitted while another RPC held the lock must not run on the owner's reconnected session."""
    from tools.mcp import runtime as _loop

    server = adopted.server

    async def reconnect_while_queued(factory):
        await server._rpc_lock.acquire()  # another RPC (or the owner's discovery) holds the lock
        call = asyncio.ensure_future(factory())
        for _ in range(5):
            await asyncio.sleep(0)
        server._resolved_identity = "owner-reconnected-with-another-identity"
        server._rpc_lock.release()
        return await call
    monkeypatch.setattr(_loop, "_run_on_mcp_loop",
                        lambda factory, timeout=None: asyncio.run(reconnect_while_queued(factory)))

    result = adopted.handler({})

    assert adopted.dispatched == [], "the queued call ran on the owner's reconnected session"
    assert "NOT run" in json.loads(result)["error"]
