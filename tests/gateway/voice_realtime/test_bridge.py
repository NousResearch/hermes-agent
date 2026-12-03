"""``DiscordVoiceTurnRunner``: gateway ops run in order on the gateway loop, and a failed op is
logged without breaking the ops queued behind it."""

import asyncio
import logging
import threading
from types import SimpleNamespace

import pytest

from gateway.voice_realtime.bridge import DiscordVoiceTurnRunner


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    loop.close()


class _Gateway:
    def __init__(self):
        self.tasks = []

    async def _handle_voice_channel_input(self, guild_id, user_id, task, *, consult, adapter):
        self.tasks.append(task)
        if task == "first":
            raise RuntimeError("bound channel gone")


def test_failed_op_is_logged_and_the_next_op_still_runs(loop, caplog):
    gateway = _Gateway()
    adapter = SimpleNamespace(_voice_realtime_last_transcribed={5: "42"})
    turn_runner = DiscordVoiceTurnRunner(gateway, adapter, 5, loop)

    with caplog.at_level(logging.ERROR, logger="gateway.voice_realtime.bridge"):
        assert turn_runner.submit("first")
        first_op = turn_runner._op_tail
        assert turn_runner.submit("second")
        turn_runner._op_tail.result(timeout=5)

    assert gateway.tasks == ["first", "second"]
    assert first_op.exception(timeout=0) is None
    assert "voice turn runner: gateway op failed" in caplog.text
    assert "bound channel gone" in caplog.text
