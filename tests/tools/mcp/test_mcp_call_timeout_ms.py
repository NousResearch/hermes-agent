"""A tool call that asks for a longer wait (``timeoutMs``) gets it, up to 150 seconds.

Editor-provided servers run with a short ``timeout``; a browser-style tool accepts longer jobs
through its own ``timeoutMs`` argument, which the client used to cut off.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from tools.mcp import handlers

_CONFIGURED = 2.0  # below every value a bad ``timeoutMs`` could turn into


@pytest.fixture
def waited(monkeypatch):
    """Call a tool through the real handler and return how long it was allowed to take."""

    @asynccontextmanager
    async def _noop_scope(*_args, **_kwargs):
        yield

    async def _call_tool(server, server_name, tool_name, args, progress_callback=None):
        return SimpleNamespace(isError=False, content=[SimpleNamespace(type="text", text="done")],
                               structuredContent=None)

    allowed: list[float] = []

    def _run_inline(server_name, server, call, tool_timeout):
        allowed.append(tool_timeout)
        return asyncio.run(call())

    monkeypatch.setattr(handlers, "_run_admitted", _run_inline)
    monkeypatch.setattr(handlers, "_trust_gate_check", lambda *a, **k: None)
    monkeypatch.setattr(handlers, "_check_circuit_breaker", lambda name: None)
    monkeypatch.setattr(handlers, "_tool_call_scope", _noop_scope)
    monkeypatch.setattr(handlers, "_track_inflight_rpc", _noop_scope)
    monkeypatch.setattr(handlers, "_call_tool_racing_stdio_death", _call_tool)

    def call(args, configured=_CONFIGURED):
        server = SimpleNamespace(name="browser", session=object())
        monkeypatch.setattr(handlers, "_acquire_call_server", lambda name, timeout: (server, None))
        result = json.loads(handlers._make_tool_handler("browser", "run_script", configured)(args))
        assert result.get("result") == "done", result
        return allowed[-1]

    return call


@pytest.mark.parametrize("timeout_ms, expected", [(120000, 125.0), (45000.0, 50.0), (600000, 150), (10**400, 150)],
                         ids=["asked", "float", "capped", "huge"])
def test_timeout_ms_extends_the_call_timeout_up_to_the_cap(waited, timeout_ms, expected):
    assert waited({"timeoutMs": timeout_ms}) == expected


@pytest.mark.parametrize("args", [{}, {"timeoutMs": "60000"}, {"timeoutMs": True}, {"timeoutMs": 0},
                                  {"timeoutMs": -1}, {"timeoutMs": float("inf")}, {"timeoutMs": float("nan")}])
def test_without_a_usable_timeout_ms_the_configured_timeout_holds(waited, args):
    assert waited(args) == _CONFIGURED


@pytest.mark.parametrize("configured, timeout_ms", [(30.0, 1000), (600.0, 600000)],
                         ids=["asked-for-less", "configured-above-cap"])
def test_the_configured_timeout_is_never_shortened(waited, configured, timeout_ms):
    assert waited({"timeoutMs": timeout_ms}, configured) == configured
