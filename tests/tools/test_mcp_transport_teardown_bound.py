"""Regression tests: leaving a remote MCP transport is time-bounded.

After a peer restart the MCP SDK's writer can block on a dead stream. An unbounded
``__aexit__`` on the session or stream pump then leaves the server stuck in ``degraded``
until the whole process restarts, because ``run()`` only reaches its retry/park loop after
``_serve_transport`` returns. Teardown must give up after ``_TRANSPORT_TEARDOWN_TIMEOUT``
and hand the lifecycle result back so reconnect proceeds.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

import anyio
import pytest

from tools.mcp import connection as mcp_conn
from tools.mcp import models as mcp_models
from tools.mcp.connection import MCPServerTask


@asynccontextmanager
async def _hanging_exit():
    """A context whose exit never finishes on its own (blocked write on a dead stream)."""
    yield (object(), object())
    await anyio.sleep_forever()


@asynccontextmanager
async def _hanging_task_group():
    """Stream pump shape: a TaskGroup whose child blocks forever so exit waits on it."""
    async with anyio.create_task_group() as tg:
        tg.start_soon(anyio.sleep_forever)
        yield (object(), object())


@asynccontextmanager
async def _clean():
    yield (object(), object())


def _task(monkeypatch, session_cm, lifecycle: str = "reconnect") -> MCPServerTask:
    task = MCPServerTask("demo")
    task._config = {"url": "http://127.0.0.1:1/mcp"}

    async def fake_serve_session(self, session, timeout, label):
        return lifecycle

    monkeypatch.setattr(MCPServerTask, "_serve_session", fake_serve_session)
    monkeypatch.setattr(MCPServerTask, "_session_kwargs", lambda self: {})
    monkeypatch.setattr(mcp_conn, "ClientSession", lambda *a, **k: session_cm(), raising=False)
    monkeypatch.setattr(mcp_models, "_TRANSPORT_TEARDOWN_TIMEOUT", 0.05)
    return task


async def _serve(task: MCPServerTask, transport_cm) -> str:
    return await asyncio.wait_for(task._serve_transport(transport_cm, "HTTP", 1.0), timeout=5)


@pytest.mark.parametrize("transport", [_hanging_exit, _hanging_task_group])
def test_hanging_transport_teardown_is_abandoned(monkeypatch, caplog, transport):
    task = _task(monkeypatch, _clean)
    with caplog.at_level(logging.WARNING, logger="tools.mcp.client"):
        assert asyncio.run(_serve(task, transport())) == "reconnect"
    assert "teardown exceeded" in caplog.text


def test_hanging_session_exit_is_abandoned(monkeypatch, caplog):
    task = _task(monkeypatch, _hanging_exit)
    with caplog.at_level(logging.WARNING, logger="tools.mcp.client"):
        assert asyncio.run(_serve(task, _clean())) == "reconnect"
    assert "teardown exceeded" in caplog.text


@pytest.mark.parametrize("lifecycle", ["reconnect", "shutdown", "recycle"])
def test_clean_teardown_returns_lifecycle_without_warning(monkeypatch, caplog, lifecycle):
    task = _task(monkeypatch, _clean, lifecycle=lifecycle)
    with caplog.at_level(logging.WARNING, logger="tools.mcp.client"):
        assert asyncio.run(_serve(task, _clean())) == lifecycle
    assert "teardown exceeded" not in caplog.text


def test_serving_itself_is_not_bounded(monkeypatch):
    """The teardown deadline arms only after serving returns: a long-lived session is never cut short."""
    task = _task(monkeypatch, _clean)

    async def slow_serve_session(self, session, timeout, label):
        await anyio.sleep(0.2)  # health: allow HX013 -- serving duration intentionally exceeds the 50ms teardown timeout under test
        return "shutdown"

    monkeypatch.setattr(MCPServerTask, "_serve_session", slow_serve_session)
    assert asyncio.run(_serve(task, _clean())) == "shutdown"
