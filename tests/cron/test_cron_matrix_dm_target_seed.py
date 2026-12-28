"""A continuable cron brief delivered to a Matrix DM must be in the session the reply continues.

Contract: for a job whose origin does not say what kind of chat it targets (no origin, or one saved
without ``chat_type``), the KEY of the seeded session equals the KEY an in-thread reply builds, in a
DM and in a room alike (#141429).
"""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from cron.scheduler_delivery import _deliver_result
from gateway.config import Platform
from gateway.session import SessionSource, build_session_key

ROOM = "!room:example.org"
ROOT = "$root"


class _MatrixLikeAdapter:
    """The parts of the Matrix adapter a cron delivery uses; ``chat_type`` None = the lookup fails."""

    supports_inchannel_continuable = False

    def __init__(self, chat_type):
        self.chat_type = chat_type
        self.lookups = 0
        self._session_store = MagicMock()

    async def get_chat_info(self, chat_id):
        self.lookups += 1
        if self.chat_type is None:
            raise ConnectionError("homeserver unreachable")
        return {"name": chat_id, "type": self.chat_type}

    async def create_handoff_thread(self, chat_id, name):
        return ROOT

    async def send(self, chat_id, content, reply_to=None, metadata=None, **kwargs):
        return SimpleNamespace(success=True, message_id="$brief", error=None, raw_response={"ok": True})


@pytest.fixture
def loop():
    running = asyncio.new_event_loop()
    thread = threading.Thread(target=running.run_forever, daemon=True)
    thread.start()
    yield running
    running.call_soon_threadsafe(running.stop)
    thread.join(timeout=5)
    running.close()


def _deliver(adapter, loop, **job_fields):
    job = {"id": "j1", "name": "brief", "deliver": f"matrix:{ROOM}", "attach_to_session": True, **job_fields}
    config = MagicMock()
    config.platforms = {Platform.MATRIX: SimpleNamespace(enabled=True, extra={}, token="t")}
    config.get_home_channel.return_value = None
    with patch("gateway.config.load_gateway_config", return_value=config), \
            patch("gateway.mirror.mirror_to_session", return_value=True):
        error = _deliver_result(job, "Shall I send it?", adapters={Platform.MATRIX: adapter}, loop=loop)
    assert error is None


def _seeded_key(adapter):
    adapter._session_store.get_or_create_session.assert_called_once()
    return build_session_key(adapter._session_store.get_or_create_session.call_args[0][0])


def _reply_key(chat_type):
    return build_session_key(SessionSource(
        platform=Platform.MATRIX, chat_id=ROOM, chat_type=chat_type, user_id="@alice:example.org", thread_id=ROOT))


@pytest.mark.parametrize("origin", [
    None,
    {"platform": "matrix", "chat_id": ROOM, "user_id": "@alice:example.org"},
], ids=["no-origin", "origin-without-chat-type"])
@pytest.mark.parametrize("chat_type", ["dm", "group"])
def test_seed_key_matches_reply_key(loop, chat_type, origin):
    adapter = _MatrixLikeAdapter(chat_type)
    _deliver(adapter, loop, origin=origin)
    assert _seeded_key(adapter) == _reply_key(chat_type)


def test_recorded_chat_type_wins_without_a_lookup(loop):
    adapter = _MatrixLikeAdapter("group")
    _deliver(adapter, loop, origin={"platform": "matrix", "chat_id": ROOM, "chat_type": "dm"})
    assert _seeded_key(adapter) == _reply_key("dm")
    assert adapter.lookups == 0


def test_failed_lookup_keeps_the_room_key_and_the_delivery(loop):
    adapter = _MatrixLikeAdapter(None)
    _deliver(adapter, loop)
    assert _seeded_key(adapter) == _reply_key("group")


def test_job_that_is_not_continuable_does_no_lookup(loop):
    adapter = _MatrixLikeAdapter("dm")
    _deliver(adapter, loop, attach_to_session=False)
    assert adapter.lookups == 0
    adapter._session_store.get_or_create_session.assert_not_called()
