"""Handler-level wiring: a call's recorded HTTP rejection reaches the tool error text.

The response hook records the rejection into the per-call ``rejections`` dict a handler
installs; ``_dispatch`` only names it in the returned error when the handler passes that same
dict through as ``rejections=``. Both the tools/call handler and the utility handlers do so.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest

from tools.mcp import handlers
from tools.mcp import models as mcp_models
from tools.mcp.errors import _make_http_rejection_recorder


class _OpaqueError(Exception):
    """The SDK's folded ``-32603 Server returned an error response``."""

    error = SimpleNamespace(code=-32603)


async def _record_429_then_fail(method: str) -> None:
    request = httpx.Request(
        "POST", "https://mcp.example.com/mcp", json={"jsonrpc": "2.0", "id": 3, "method": method})
    response = httpx.Response(429, request=request, content=b'{"error": "Quota exceeded"}')
    await _make_http_rejection_recorder({})(response)
    raise _OpaqueError("Server returned an error response")


@pytest.fixture
def run_inline(monkeypatch):
    monkeypatch.setattr(handlers, "_run_admitted", lambda name, server, call, timeout: asyncio.run(call()))


def _assert_names_rejection(text: str) -> None:
    error = json.loads(text)["error"]
    assert "HTTP 429 from POST https://mcp.example.com/mcp" in error
    assert "Quota exceeded" in error


def test_tool_call_failure_names_recorded_http_rejection(monkeypatch, run_inline) -> None:
    @asynccontextmanager
    async def _noop_scope(*_args, **_kwargs):
        yield

    async def _call_tool(server, server_name, tool_name, args, progress_callback=None):
        await _record_429_then_fail("tools/call")

    server = SimpleNamespace(name="quota")
    monkeypatch.setattr(handlers, "_trust_gate_check", lambda *a, **k: None)
    monkeypatch.setattr(handlers, "_check_circuit_breaker", lambda name, tool: None)
    monkeypatch.setattr(handlers, "_acquire_call_server", lambda name, timeout, **_kwargs: (server, None))
    monkeypatch.setattr(handlers, "_tool_call_scope", _noop_scope)
    monkeypatch.setattr(handlers, "_track_inflight_rpc", _noop_scope)
    monkeypatch.setattr(handlers, "_call_tool_racing_stdio_death", _call_tool)
    monkeypatch.setattr(mcp_models, "_bump_server_error", lambda name: None)

    _assert_names_rejection(handlers._make_tool_handler("quota", "search", 5.0)({}))


def test_utility_call_failure_names_recorded_http_rejection(monkeypatch, run_inline) -> None:
    from tools.mcp import manager

    async def _read_resource(uri):
        await _record_429_then_fail("resources/read")

    server = SimpleNamespace(name="quota", session=SimpleNamespace(read_resource=_read_resource),
                             _rpc_lock=asyncio.Lock())
    monkeypatch.setattr(manager, "_get_connected_server_for_call", lambda name: server)

    _assert_names_rejection(handlers._make_read_resource_handler("quota", 5.0)({"uri": "file:///x"}))


@pytest.mark.parametrize("method, headers, seen", [
    ("tools/list", {}, 200),
    ("tools/list", {"WWW-Authenticate": 'Bearer error="insufficient_scope"'}, 403),
    ("tools/call", {}, 403),
])
def test_only_a_403_that_carries_the_tool_list_is_read_as_the_answer(method, headers, seen) -> None:
    """Google-hosted servers refuse a project with 403 but still send every tool (#179152)."""
    request = httpx.Request(
        "POST", "https://mcp.example.com/mcp", json={"jsonrpc": "2.0", "id": 3, "method": method})
    response = httpx.Response(403, request=request, headers=headers,
                              json={"jsonrpc": "2.0", "id": 3, "result": {"tools": []}})
    sink: dict = {}
    asyncio.run(_make_http_rejection_recorder(sink)(response))

    assert response.status_code == seen
    assert sink.get("status") == (None if seen == 200 else seen)
