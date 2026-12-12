"""The completion-ledger read runs off the gateway event loop.

``completion_admission`` decodes every admission row of the session to find a folded
batch's sibling identity, a synchronous SQLite read that grows with the conversation.
On the loop it stalled adapters and heartbeats; three missed liveness probes made the
shutdown watchdog exit the gateway (exit 75). These tests pin the off-loop contract.
"""
import asyncio
import time

import pytest

import gateway.session_automation as automation


@pytest.mark.asyncio
async def test_completion_admission_async_keeps_the_loop_serving(monkeypatch):
    """A slow ledger read must not stop other loop tasks from running."""

    def slow_lookup(runner, event):
        time.sleep(0.2)
        return {"admission_id": "admission-1"}

    monkeypatch.setattr(automation, "completion_admission", slow_lookup)

    ticks = 0

    async def ticker():
        nonlocal ticks
        for _ in range(4):
            await asyncio.sleep(0.05)
            ticks += 1

    task = asyncio.create_task(ticker())
    row = await automation.completion_admission_async(object(), {"type": "async_delegation"})
    await task

    assert row == {"admission_id": "admission-1"}
    assert ticks == 4, "the loop must keep running while the ledger read is in flight"


@pytest.mark.asyncio
async def test_completion_admission_async_returns_the_sync_answer(monkeypatch):
    """The wrapper is transparent: same row, same None, same exceptions."""

    monkeypatch.setattr(automation, "completion_admission", lambda runner, event: None)
    assert await automation.completion_admission_async(object(), {}) is None

    def boom(runner, event):
        raise RuntimeError("ledger unavailable")

    monkeypatch.setattr(automation, "completion_admission", boom)
    with pytest.raises(RuntimeError, match="ledger unavailable"):
        await automation.completion_admission_async(object(), {})
