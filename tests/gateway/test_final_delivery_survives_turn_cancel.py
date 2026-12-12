"""The final reply must survive cancellation of the turn that produced it.

A websocket close restarts the platform adapter, and a drain cancels in-flight turns. The
final send used to run *inside* that turn task, so a cancel landing between "answer ready"
and the first send await dropped the reply before the delivery ledger recorded an
obligation — the user saw the tool cards and then silence, with nothing to redeliver.
"""
import asyncio
from types import SimpleNamespace

import pytest

from gateway.platforms.base import BasePlatformAdapter


def _host(send):
    """Minimal stand-in: the detached-dispatch helper only needs the send call, the task set
    and the failure logger."""
    host = SimpleNamespace(_background_tasks=set())
    host._send_final_text = send
    host._log_final_delivery_failure = BasePlatformAdapter._log_final_delivery_failure
    host._dispatch_final_text_detached = (
        BasePlatformAdapter._dispatch_final_text_detached.__get__(host))
    return host


def test_cancelled_turn_still_delivers_the_final():
    delivered = asyncio.Event()

    async def send(*_args, **_kwargs):
        await asyncio.sleep(0.05)
        delivered.set()

    host = _host(send)

    async def turn():
        await asyncio.shield(host._dispatch_final_text_detached(
            object(), "session", "answer", {}, False, 0, lambda _result: None))

    async def main():
        task = asyncio.create_task(turn())
        await asyncio.sleep(0)              # let the delivery task start
        task.cancel()                        # what a transport teardown does
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(delivered.wait(), timeout=1)
        await asyncio.sleep(0)               # let the done-callback drop the reference
        assert host._background_tasks == set()

    asyncio.run(main())


def test_failed_final_delivery_is_logged(caplog):
    async def send(*_args, **_kwargs):
        raise RuntimeError("platform gone")

    host = _host(send)

    async def main():
        task = host._dispatch_final_text_detached(
            object(), "session", "answer", {}, False, 0, lambda _result: None)
        with pytest.raises(RuntimeError):
            await task
        await asyncio.sleep(0)
        assert host._background_tasks == set()

    with caplog.at_level("ERROR"):
        asyncio.run(main())
    assert "Final delivery task failed" in caplog.text
