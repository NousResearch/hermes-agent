"""#142670: DiscordAdapter._cancel_bot_task must not hang forever on a stuck client.start() task."""
import asyncio
import logging

import pytest

from plugins.platforms.discord.adapter import DiscordAdapter


@pytest.mark.asyncio
async def test_cancel_bot_task_detaches_stuck_task_on_timeout(caplog):
    adapter = DiscordAdapter.__new__(DiscordAdapter)
    release = asyncio.Event()

    async def stuck_client_start():
        try:
            await release.wait()
        except asyncio.CancelledError:
            # Simulate discord.py WS receive / teardown not exiting promptly on cancel.
            await release.wait()

    task = asyncio.create_task(stuck_client_start())
    await asyncio.sleep(0)
    adapter._bot_task = task

    try:
        with caplog.at_level(logging.WARNING):
            await asyncio.wait_for(adapter._cancel_bot_task(timeout=0.05), timeout=1.0)
        assert adapter._bot_task is None
        assert "detaching" in caplog.text
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancel_bot_task_completes_cleanly_for_normal_task():
    adapter = DiscordAdapter.__new__(DiscordAdapter)
    started = asyncio.Event()

    async def normal_client_start():
        started.set()
        await asyncio.sleep(60)

    task = asyncio.create_task(normal_client_start())
    await started.wait()
    adapter._bot_task = task

    await asyncio.wait_for(adapter._cancel_bot_task(timeout=1.0), timeout=1.0)
    assert adapter._bot_task is None
    assert task.done()
