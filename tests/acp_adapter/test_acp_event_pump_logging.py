"""Regression tests for #169735: ACP gateway event pump logs teardown cause at WARNING."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest

from acp_adapter.gateway_server import GatewayACPAgent


def _make_agent_with_queue() -> tuple[GatewayACPAgent, asyncio.Queue]:
    agent = GatewayACPAgent.__new__(GatewayACPAgent)
    queue: asyncio.Queue = asyncio.Queue()
    agent._gateway = SimpleNamespace(events=queue)
    agent._snapshots = {
        "sess-1": {
            "replay_epoch": "e1",
            "last_sequence": 0,
            "execution_generation": 1,
        }
    }
    agent._changed = asyncio.Condition()
    agent._failure = None
    return agent, queue


@pytest.mark.asyncio
async def test_event_pump_logs_transport_error_at_warning(caplog):
    agent, queue = _make_agent_with_queue()
    err = ConnectionResetError("socket closed")
    await queue.put(err)

    with caplog.at_level(logging.WARNING, logger="acp_adapter.gateway_server"):
        await agent._events()

    assert agent._failure is err
    records = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(records) == 1
    assert "transport error" in records[0].getMessage()
    assert "socket closed" in records[0].getMessage()
    assert records[0].exc_info is not None


@pytest.mark.asyncio
async def test_event_pump_logs_projection_failure_with_event_context(caplog, monkeypatch):
    agent, queue = _make_agent_with_queue()

    async def boom(_event):
        raise KeyError("missing_field")

    monkeypatch.setattr(agent, "_project", boom)
    await queue.put(
        {
            "params": {
                "session_id": "sess-1",
                "type": "exec.approval",
                "seq": 1,
                "replay_epoch": "e1",
            }
        }
    )

    with caplog.at_level(logging.WARNING, logger="acp_adapter.gateway_server"):
        await agent._events()

    assert isinstance(agent._failure, KeyError)
    records = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(records) == 1
    msg = records[0].getMessage()
    assert "projection failure" in msg
    assert "exec.approval" in msg
    assert "sess-1" in msg
    assert records[0].exc_info is not None


@pytest.mark.asyncio
async def test_event_pump_logs_recovery_failure_at_warning(caplog, monkeypatch):
    agent, queue = _make_agent_with_queue()

    async def boom(*_args):
        raise RuntimeError("recovery failed")

    monkeypatch.setattr(agent, "_recover", boom)
    await queue.put(("sess-1", "adm-1"))

    with caplog.at_level(logging.WARNING, logger="acp_adapter.gateway_server"):
        await agent._events()

    assert isinstance(agent._failure, RuntimeError)
    records = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(records) == 1
    assert "recovery failure" in records[0].getMessage()
    assert records[0].exc_info is not None
