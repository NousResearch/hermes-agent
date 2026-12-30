"""Unit tests for the key-requesting Matrix decryption dispatcher (#126392).

Covers the dispatcher installed by ``_install_key_requesting_dispatcher``:
a withheld inbound Megolm session is requested in the background (one
request per session, with the dict-of-devices payload mautrix 0.21.1
accepts), and every event waiting on that session is decrypted and
redispatched once the key arrives.  Fake mautrix modules only; no network.
"""

import asyncio
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import plugins.platforms.matrix.adapter as matrix_mod
from plugins.platforms.matrix.adapter import _install_key_requesting_dispatcher


@pytest.fixture(autouse=True)
def _fast_poll(monkeypatch):
    monkeypatch.setattr(matrix_mod, "_ROOM_KEY_POLL_INTERVAL", 0)
    monkeypatch.setattr(matrix_mod, "_ROOM_KEY_REQUEST_TIMEOUT", 0.5)


def _make_crypto(decrypt_side_effect, has_session_side_effect, request_side_effect=None):
    crypto = MagicMock()
    crypto.decrypt_megolm_event = AsyncMock(side_effect=decrypt_side_effect)
    crypto.request_room_key = AsyncMock(
        return_value=False, side_effect=request_side_effect
    )
    crypto.crypto_store = MagicMock()
    crypto.crypto_store.has_group_session = AsyncMock(side_effect=has_session_side_effect)
    return crypto


def _make_fake_mautrix():
    mautrix = types.ModuleType("mautrix")

    client_mod = types.ModuleType("mautrix.client")

    class DecryptionDispatcher:
        event_type = "m.room.encrypted"

        def __init__(self, client):
            self.client = client

        async def handle(self, evt):  # pragma: no cover - replaced by subclasses
            raise NotImplementedError

    client_mod.DecryptionDispatcher = DecryptionDispatcher

    errors = types.ModuleType("mautrix.errors")

    class DecryptionError(Exception):
        pass

    class SessionNotFound(DecryptionError):
        def __init__(self, session_id, sender_key=None):
            super().__init__(
                f"Failed to decrypt megolm event: no session with given ID {session_id} found"
            )
            self.session_id = session_id

    errors.DecryptionError = DecryptionError
    errors.SessionNotFound = SessionNotFound

    util = types.ModuleType("mautrix.util")
    background_task = types.ModuleType("mautrix.util.background_task")
    background_task.created = []

    def _create(coro, **kwargs):
        background_task.created.append(coro)
        return MagicMock(name="background_task")

    background_task.create = _create
    util.background_task = background_task

    mautrix.client = client_mod
    mautrix.errors = errors
    mautrix.util = util

    return {
        "mautrix": mautrix,
        "mautrix.client": client_mod,
        "mautrix.errors": errors,
        "mautrix.util": util,
        "mautrix.util.background_task": background_task,
    }


def _make_encrypted_event(event_id="$evt1:example.org", device_id="DEV9"):
    content = types.SimpleNamespace(
        ciphertext="ciphertext",
        session_id="SID42",
        _sender_key="CURVEKEY42",
        _device_id=device_id,
    )
    return types.SimpleNamespace(
        event_id=event_id,
        room_id="!room:example.org",
        sender="@alice:example.org",
        source="sync",
        content=content,
    )


def _install_and_get_dispatcher(fake, client):
    with patch.dict(sys.modules, fake):
        _install_key_requesting_dispatcher(client)
    disp_cls = client.add_dispatcher.call_args[0][0]
    return disp_cls(client)


def test_missing_session_requests_key_and_redispatches():
    fake = _make_fake_mautrix()
    with patch.dict(sys.modules, fake):
        from mautrix.errors import SessionNotFound

        client = MagicMock()
        crypto = _make_crypto(
            [SessionNotFound("SID42"), {"decrypted": True}],
            [False, True],  # key arrives on the second poll
        )
        client.crypto = crypto

        disp = _install_and_get_dispatcher(fake, client)
        asyncio.run(disp.handle(_make_encrypted_event()))
        # handle() must not block on the key wait: it parks the retry in the
        # background and returns.
        crypto.request_room_key.assert_not_awaited()
        bg = fake["mautrix.util.background_task"]
        assert len(bg.created) == 1
        asyncio.run(bg.created[0])

    crypto.request_room_key.assert_awaited_once_with(
        "!room:example.org",
        "CURVEKEY42",
        "SID42",
        from_devices={"@alice:example.org": {"DEV9": None}},
        timeout=0,
    )
    assert crypto.crypto_store.has_group_session.await_count == 2
    client.dispatch_event.assert_called_once_with({"decrypted": True}, "sync")


def test_concurrent_events_share_one_request():
    fake = _make_fake_mautrix()
    with patch.dict(sys.modules, fake):
        from mautrix.errors import SessionNotFound

        client = MagicMock()
        crypto = _make_crypto(
            [SessionNotFound("SID42"), SessionNotFound("SID42"), {"decrypted": 1}, {"decrypted": 2}],
            [True],  # key already in store when retry starts
        )
        client.crypto = crypto

        disp = _install_and_get_dispatcher(fake, client)
        asyncio.run(disp.handle(_make_encrypted_event("$e1:example.org")))
        asyncio.run(disp.handle(_make_encrypted_event("$e2:example.org")))
        bg = fake["mautrix.util.background_task"]
        assert len(bg.created) == 1
        asyncio.run(bg.created[0])

    assert crypto.request_room_key.await_count == 1
    assert client.dispatch_event.call_count == 2


def test_no_key_shared_keeps_events_dropped_and_clears_pending(monkeypatch):
    monkeypatch.setattr(matrix_mod, "_ROOM_KEY_REQUEST_TIMEOUT", 0)
    fake = _make_fake_mautrix()
    with patch.dict(sys.modules, fake):
        from mautrix.errors import SessionNotFound

        client = MagicMock()
        crypto = _make_crypto([SessionNotFound("SID42")], [False])
        client.crypto = crypto

        disp = _install_and_get_dispatcher(fake, client)
        asyncio.run(disp.handle(_make_encrypted_event()))
        asyncio.run(fake["mautrix.util.background_task"].created[0])

    client.dispatch_event.assert_not_called()
    assert disp._pending == {}


def test_no_sender_routing_skips_request():
    fake = _make_fake_mautrix()
    with patch.dict(sys.modules, fake):
        from mautrix.errors import SessionNotFound

        client = MagicMock()
        crypto = _make_crypto([SessionNotFound("SID42")], [False])
        client.crypto = crypto

        disp = _install_and_get_dispatcher(fake, client)
        asyncio.run(disp.handle(_make_encrypted_event(device_id="")))
        assert fake["mautrix.util.background_task"].created == []

    crypto.request_room_key.assert_not_awaited()
    client.dispatch_event.assert_not_called()
