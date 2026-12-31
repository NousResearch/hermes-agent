"""Gateway entry coroutine runs on uvloop when present and falls back to asyncio."""

import asyncio
import sys
import types

from hermes_cli.gateway_event_loop import run_gateway_coro


async def _answer():
    return 42


def test_run_gateway_coro_uses_uvloop_run(monkeypatch):
    calls = []

    def _run(coro):
        calls.append(1)
        return asyncio.run(coro)

    monkeypatch.setitem(sys.modules, "uvloop", types.SimpleNamespace(run=_run))
    assert run_gateway_coro(_answer()) == 42
    assert calls == [1]


def test_run_gateway_coro_falls_back_without_uvloop_run(monkeypatch):
    monkeypatch.setitem(sys.modules, "uvloop", types.SimpleNamespace())
    assert run_gateway_coro(_answer()) == 42


def test_run_gateway_coro_falls_back_without_uvloop(monkeypatch):
    monkeypatch.setitem(sys.modules, "uvloop", None)
    assert run_gateway_coro(_answer()) == 42
