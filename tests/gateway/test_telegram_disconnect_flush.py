"""Telegram disconnect: a failed update-receipt flush must not skip the flood-window flush."""
import asyncio
from types import SimpleNamespace

import pytest

from plugins.platforms.telegram.telegram_flood_cooldown import land_persisted_state


@pytest.mark.asyncio
async def test_failed_receipt_does_not_skip_independent_flood_flush():
    loop = asyncio.get_running_loop()
    receipt, flood = loop.create_future(), loop.create_future()
    observed = []

    async def wait_step(awaitable, timeout, step):
        observed.append(step)
        if len(observed) == 1:
            receipt.set_exception(OSError("fixture write failed"))
        else:
            flood.set_result(None)
        await awaitable

    adapter = SimpleNamespace(_update_receipt_flush=receipt, _telegram_send_cooldown_flush=flood,
                              _await_disconnect_step=wait_step)
    try:
        await land_persisted_state(adapter)
        assert observed == ["update-receipt flush", "flood-window flush"]
    finally:
        if not flood.done():
            flood.cancel()


@pytest.mark.asyncio
async def test_cancelled_flush_still_propagates():
    loop = asyncio.get_running_loop()
    receipt, flood = loop.create_future(), loop.create_future()
    observed = []

    async def wait_step(awaitable, timeout, step):
        observed.append(step)
        receipt.cancel()
        await awaitable

    adapter = SimpleNamespace(_update_receipt_flush=receipt, _telegram_send_cooldown_flush=flood,
                              _await_disconnect_step=wait_step)
    try:
        with pytest.raises(asyncio.CancelledError):
            await land_persisted_state(adapter)
        assert observed == ["update-receipt flush"]
    finally:
        flood.cancel()
