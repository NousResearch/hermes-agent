"""Native completion cancellation must drain a sender parked in queue.Empty."""
import asyncio
from types import SimpleNamespace
import pytest
from gateway import run_turn_progress
from tests.gateway.test_full_progress_topics import make_turn, enqueue


@pytest.mark.asyncio
@pytest.mark.parametrize("revocation", [None, "stop", "stale"])
async def test_idle_completion_drains_only_current_entries(monkeypatch, revocation):
    parked = asyncio.Event()
    never = asyncio.Event()
    async def idle_sleep(delay):
        parked.set()
        await never.wait()
    monkeypatch.setattr(run_turn_progress, "asyncio", SimpleNamespace(sleep=idle_sleep, CancelledError=asyncio.CancelledError))
    turn, adapter = make_turn()
    sender = asyncio.create_task(turn.send_progress_messages())
    await asyncio.wait_for(parked.wait(), 2)
    enqueue(turn, {"label": "short"})
    if revocation == "stop":
        turn._ctx.agent_holder = [SimpleNamespace(is_interrupted=True)]
    elif revocation == "stale":
        turn._ctx._run_still_current = lambda: False
    sender.cancel()
    try:
        await sender
    except asyncio.CancelledError:
        pass
    assert bool(adapter.sent) is (revocation is None)
    assert turn._ctx.progress_queue.empty()


@pytest.mark.asyncio
async def test_repeated_cancel_reconciles_in_flight_receipt():
    entered, release = asyncio.Event(), asyncio.Event()
    turn, adapter = make_turn()
    original = adapter.send
    async def blocked_send(*args, **kwargs):
        entered.set()
        await release.wait()
        return await original(*args, **kwargs)
    adapter.send = blocked_send
    enqueue(turn, {"label": "in flight"})
    sender = asyncio.create_task(turn.send_progress_messages())
    await asyncio.wait_for(entered.wait(), 2)
    sender.cancel()
    await asyncio.sleep(0)
    sender.cancel()
    await asyncio.sleep(0)
    release.set()
    await asyncio.wait_for(sender, 2)
    assert len(adapter.sent) == 1
    assert turn._ctx._cleanup_msg_ids == ["1"]
