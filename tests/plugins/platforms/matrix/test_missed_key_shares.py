"""A device skipped by the first room-key share gets the key on a later message (#175467).

CI has neither mautrix nor libolm, so ``_Olm`` reproduces the part of mautrix 0.21.2's share that
matters: a device without a usable Olm session is skipped and the session still counts as shared.
"""
import asyncio
import copy
import sys
import types
from collections import defaultdict
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.matrix import adapter as matrix_adapter
from plugins.platforms.matrix import adapter_crypto
from tests.gateway.test_matrix import _make_fake_mautrix

ROOM = "!room:hs"
KEY_MISSING = object()


class _Session:
    def __init__(self, session_id):
        self.id, self.room_id, self.index = session_id, ROOM, 0
        self.users_shared_with, self.users_ignored = set(), set()

    @property
    def share_content(self):
        return self.id, self.index


class _Olm:
    def __init__(self, client=None, crypto_store=None, state_store=None):
        self.client, self.crypto_store = client, self
        self.devices, self.blocked, self.olm_sessions = [], set(), set()
        self.one_time_keys: set = set()
        self.claims, self.key_sends = 0, []  # (session id, message index of the key, devices)
        self.stored, self.created = None, 0
        self._olm_lock, self._claim_keys_lock = asyncio.Lock(), asyncio.Lock()
        self.server_up = asyncio.Event()
        self.server_up.set()
        self.load = self.share_keys = AsyncMock()

    async def get_outbound_group_session(self, room_id):
        return copy.deepcopy(self.stored)

    async def get_device(self, user_id, device_id):
        return (user_id, device_id)

    async def _find_olm_sessions(self, session, user_id, device_id, device):
        key = (user_id, device_id)
        if key in session.users_shared_with or key in session.users_ignored:
            return None
        if key in self.blocked:
            session.users_ignored.add(key)
            return "withheld"
        if key not in self.olm_sessions:
            return KEY_MISSING
        session.users_shared_with.add(key)
        return ("olm", device)

    async def _create_outbound_sessions(self, users):
        async with self._claim_keys_lock:
            await self._create_outbound_sessions_locked(users)

    async def _create_outbound_sessions_locked(self, users):
        self.claims += 1
        await self.server_up.wait()
        self.olm_sessions |= {(u, d) for u, ds in users.items() for d in ds} & self.one_time_keys

    async def _encrypt_olm_event(self, olm_session, device, event_type, content):
        assert self._olm_lock.locked()
        return content

    async def send_to_device(self, event_type, messages):
        await self.server_up.wait()
        sent = {(u, d): content for u, ds in messages.items() for d, content in ds.items()}
        self.key_sends.append((*next(iter(sent.values())), set(sent)))

    async def _encrypt_and_share_group_session(self, session, found):
        await self.send_to_device("encrypted", {
            u: {d: await self._encrypt_olm_event(*result, "key", session.share_content) for d, result in ds.items()}
            for u, ds in found.items()})

    async def share_group_session(self, room_id, users):
        self.created += 1
        session, found, missing = _Session(self.created), defaultdict(dict), defaultdict(dict)
        for user_id, device_id in self.devices:
            result = await self._find_olm_sessions(session, user_id, device_id, None)
            (missing if result is KEY_MISSING else found)[user_id][device_id] = result
        if missing:
            await self._create_outbound_sessions(missing)
        for user_id, device_id in [(u, d) for u, ds in missing.items() for d in ds]:
            result = await self._find_olm_sessions(session, user_id, device_id, None)
            if isinstance(result, tuple):
                found[user_id][device_id] = result
        async with self._olm_lock:
            await self._encrypt_and_share_group_session(session, found)
        self.stored = copy.deepcopy(session)

    async def encrypt_megolm_event(self, room_id, event_type, content):
        self.stored.index += 1
        return content


@pytest.fixture
def connect(tmp_path, monkeypatch):
    """The Olm machine exactly as the adapter's own E2EE setup leaves it."""
    async def _connect(members, **state):
        mods = _make_fake_mautrix()
        mods["mautrix.crypto"].OlmMachine = _Olm
        mods["mautrix.types"].EventType.ROOM_KEY = "m.room_key"
        mods["mautrix.types"].EventType.TO_DEVICE_ENCRYPTED = "m.room.encrypted"
        mods["mautrix.crypto.encrypt_megolm"] = types.SimpleNamespace(key_missing=KEY_MISSING)
        mods["mautrix.util"].background_task = types.SimpleNamespace(create=asyncio.ensure_future)
        for name, module in mods.items():
            monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setattr(matrix_adapter, "_check_e2ee_deps", lambda: True)
        adapter = matrix_adapter.MatrixAdapter(PlatformConfig(
            enabled=True, token="t", extra={"homeserver": "https://hs", "user_id": "@bot:hs"}))
        adapter._store_dir, adapter._encryption, adapter._e2ee_mode = tmp_path, True, "required"
        client = MagicMock(device_id=None)
        client.state_store.get_members = AsyncMock(side_effect=lambda room: list(members))
        with patch.multiple(adapter, _verify_device_keys_on_server=AsyncMock(return_value=True),
                            _verify_or_bootstrap_cross_signing=AsyncMock(),
                            _migrate_legacy_crypto_pickle=AsyncMock(return_value=True)):
            assert await adapter._connect_setup_e2ee(client, MagicMock(), MagicMock())
        vars(client.crypto).update(state)
        client.send_to_device = client.crypto.send_to_device
        return client.crypto
    return _connect


async def _send(olm):
    await olm.encrypt_megolm_event(ROOM, "m.room.message", {})
    await asyncio.gather(*(t for t in asyncio.all_tasks() if t is not asyncio.current_task()))


@pytest.mark.asyncio
async def test_missed_device_gets_the_original_key_but_a_departed_or_blocked_one_does_not(connect):
    good, late, left, blocked = ("@al:hs", "GOOD"), ("@al:hs", "LATE"), ("@ex:hs", "LEFT"), ("@al:hs", "BLOCKED")
    members = {"@al:hs", "@ex:hs"}
    olm = await connect(members, devices=[good, late, left, blocked], olm_sessions={good})
    await olm.share_group_session(ROOM, [])
    await _send(olm)
    await _send(olm)
    assert (olm.claims, olm.key_sends) == (1, [(1, 0, {good})])  # claims are spaced out, not one per message

    members.remove("@ex:hs")
    olm.blocked.add(blocked)
    olm.olm_sessions |= {late, left, blocked}
    await _send(olm)
    await _send(olm)
    # Index 0: the messages sent while the device was waiting become readable too.
    assert olm.key_sends == [(1, 0, {good}), (1, 0, {late})]


@pytest.mark.asyncio
async def test_retry_follows_rotation_to_the_new_session(connect):
    good, late = ("@al:hs", "GOOD"), ("@al:hs", "LATE")
    olm = await connect({"@al:hs"}, devices=[good, late], olm_sessions={good})
    for _ in range(2):  # first session, then its rotation: neither share reaches LATE
        await olm.share_group_session(ROOM, [])
        await _send(olm)
    olm.olm_sessions.add(late)
    await _send(olm)
    assert olm.key_sends == [(1, 0, {good}), (2, 0, {good}), (2, 0, {late})]


@pytest.mark.asyncio
@pytest.mark.parametrize("key_ready", [False, True], ids=["claiming", "sending"])
async def test_retry_waiting_for_the_server_does_not_hold_up_other_rooms(connect, monkeypatch, key_ready):
    """A first message in another room needs both of mautrix's locks, for its own claim and its own share."""
    good, late = ("@al:hs", "GOOD"), ("@al:hs", "LATE")
    if not key_ready:
        monkeypatch.setattr(adapter_crypto, "_RESHARE_INTERVAL", 0.0)
    olm = await connect({"@al:hs"}, devices=[good, late], olm_sessions={good})
    await olm.share_group_session(ROOM, [])
    if key_ready:
        olm.olm_sessions.add(late)
    else:
        olm.one_time_keys.add(late)
    olm.server_up.clear()
    await olm.encrypt_megolm_event(ROOM, "m.room.message", {})
    for _ in range(50):  # let the retry run until it waits for the server
        await asyncio.sleep(0)
    waiting = asyncio.all_tasks() - {asyncio.current_task()}
    assert waiting and not olm._olm_lock.locked() and not olm._claim_keys_lock.locked()
    olm.server_up.set()
    await asyncio.gather(*waiting)
    assert olm.key_sends[-1] == (1, 0, {late})
