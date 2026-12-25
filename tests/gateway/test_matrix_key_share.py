"""Regression tests for answering ``m.room_key_request`` from room members' devices.

Context: the adapter builds a mautrix ``OlmMachine`` and lowers its trust thresholds, but
mautrix's default ``allow_key_share`` silently rejects (``RejectKeyShare(code=None)``)
every key request from a *different* user.  A member device that missed the bot's
``m.room_key`` to-device share (e.g. the bot rotated its outbound Megolm session at the
100-message limit) can then never obtain the session key and stays on "Waiting for this
message" (UTD) forever.

The policy tests below run everywhere (mautrix is stubbed, like ``test_matrix.py``).  The
end-to-end tests drive the real mautrix ``OlmMachine.handle_room_key_request`` over a
synthetic SQLite crypto store and are skipped when the ``matrix-e2ee`` extra is absent.
"""
from __future__ import annotations

import asyncio
import json
import sys
import types
from datetime import UTC, datetime, timedelta
from enum import Enum
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from plugins.platforms.matrix import adapter_crypto

BOT_USER = "@bot:example.org"
BOT_DEVICE = "BOTDEV"
BOT_OTHER_DEVICE = "BOTOTHER"
ROOM = "!room:example.org"
MEMBER_USER = "@alice:example.org"
MEMBER_DEVICE = "ALICEDEV"


# ── Stub mautrix modules (no matrix-e2ee extra needed) ───────────────────────


class _FakeMembership(Enum):
    JOIN = "join"
    LEAVE = "leave"


class _FakeRoomKeyWithheldCode(Enum):
    BLACKLISTED = "blacklisted"
    UNAVAILABLE = "unavailable"
    UNVERIFIED = "unverified"


class _FakeTrustState(Enum):
    UNVERIFIED = 0
    VERIFIED = 1
    BLACKLISTED = -100


class _FakeRejectKeyShare(Exception):
    def __init__(self, log_message="", code=None, reason=None):
        super().__init__(log_message)
        self.code = code
        self.reason = reason


class _FakeEventType:
    ROOM_MEMBER = "m.room.member"


def _stub_mautrix_modules():
    """Minimal mautrix surface imported lazily by install_key_share_policy."""
    mautrix = types.ModuleType("mautrix")
    mautrix.__path__ = []
    mautrix_crypto = types.ModuleType("mautrix.crypto")
    mautrix_crypto.__path__ = []
    mautrix_key_share = types.ModuleType("mautrix.crypto.key_share")
    mautrix_key_share.RejectKeyShare = _FakeRejectKeyShare
    mautrix_types = types.ModuleType("mautrix.types")
    mautrix_types.EventType = _FakeEventType
    mautrix_types.Membership = _FakeMembership
    mautrix_types.RoomID = str
    mautrix_types.UserID = str
    mautrix_types.RoomKeyWithheldCode = _FakeRoomKeyWithheldCode
    mautrix_types.TrustState = _FakeTrustState
    mautrix.crypto = mautrix_crypto
    mautrix.types = mautrix_types
    mautrix_crypto.key_share = mautrix_key_share
    return {
        "mautrix": mautrix,
        "mautrix.crypto": mautrix_crypto,
        "mautrix.crypto.key_share": mautrix_key_share,
        "mautrix.types": mautrix_types,
    }


class _FakeDevice:
    def __init__(self, user_id, device_id, trust=_FakeTrustState.UNVERIFIED):
        self.user_id = user_id
        self.device_id = device_id
        self.trust = trust


class _FakeRequest:
    def __init__(self, room_id=ROOM, session_id="SESSION1"):
        self.room_id = room_id
        self.session_id = session_id


class _FakeStateStore:
    def __init__(self, members=None):
        self.members = members or {}
        self.queries = []

    async def get_member(self, room_id, user_id):
        self.queries.append((room_id, user_id))
        return self.members.get((room_id, user_id))


class _FakeMember:
    def __init__(self, membership):
        self.membership = membership


class _FakePolicyClient:
    def __init__(self, memberships=None, state_store=None):
        self.mxid = BOT_USER
        self.device_id = BOT_DEVICE
        self.memberships = memberships or {}
        self.state_store = state_store if state_store is not None else _FakeStateStore()
        self.state_queries = []
        self.state_error = None

    async def get_state_event(self, room_id, event_type, state_key=""):
        self.state_queries.append((room_id, event_type, state_key))
        if self.state_error is not None:
            raise self.state_error
        return _FakeMember(self.memberships.get(state_key, _FakeMembership.LEAVE))


class _FakePolicyOlm:
    def __init__(self):
        self.default_calls = []
        self.allow_key_share = None

    async def default_allow_key_share(self, device, request):
        self.default_calls.append((device, request))
        return True


async def _ask(olm, device, request):
    """Call the installed policy with the stub mautrix modules active."""
    with patch.dict("sys.modules", _stub_mautrix_modules()):
        return await olm.allow_key_share(device, request)


def _install_policy(joined_rooms, memberships=None, state_store=None):
    installer = getattr(adapter_crypto, "install_key_share_policy", None)
    assert installer is not None, (
        "adapter_crypto must install a cross-user key-share policy: mautrix's default "
        "allow_key_share silently rejects m.room_key_request from other users, so a member "
        "device that missed a room-key share can never recover (permanent UTD)"
    )
    olm = _FakePolicyOlm()
    client = _FakePolicyClient(memberships, state_store)
    installer(olm, client, joined_rooms)
    return olm, client


@pytest.mark.asyncio
async def test_member_device_request_is_allowed_and_membership_checked():
    olm, client = _install_policy({ROOM}, memberships={MEMBER_USER: _FakeMembership.JOIN})
    device = _FakeDevice(MEMBER_USER, MEMBER_DEVICE)

    assert await _ask(olm, device, _FakeRequest()) is True
    assert client.state_queries == [(ROOM, _FakeEventType.ROOM_MEMBER, MEMBER_USER)]


@pytest.mark.asyncio
async def test_cached_member_in_state_store_skips_homeserver_query():
    state_store = _FakeStateStore({(ROOM, MEMBER_USER): _FakeMember(_FakeMembership.JOIN)})
    olm, client = _install_policy({ROOM}, state_store=state_store)

    assert await _ask(olm, _FakeDevice(MEMBER_USER, MEMBER_DEVICE), _FakeRequest()) is True
    assert client.state_queries == []


@pytest.mark.asyncio
async def test_non_member_request_is_ignored():
    olm, _ = _install_policy({ROOM}, memberships={MEMBER_USER: _FakeMembership.LEAVE})
    assert await _ask(olm, _FakeDevice(MEMBER_USER, MEMBER_DEVICE), _FakeRequest()) is False


@pytest.mark.asyncio
async def test_membership_lookup_failure_is_ignored():
    olm, client = _install_policy({ROOM}, memberships={MEMBER_USER: _FakeMembership.JOIN})
    client.state_error = RuntimeError("homeserver unreachable")
    assert await _ask(olm, _FakeDevice(MEMBER_USER, MEMBER_DEVICE), _FakeRequest()) is False


@pytest.mark.asyncio
async def test_request_for_unjoined_room_is_ignored_without_membership_query():
    olm, client = _install_policy(set(), memberships={MEMBER_USER: _FakeMembership.JOIN})
    assert await _ask(olm, _FakeDevice(MEMBER_USER, MEMBER_DEVICE), _FakeRequest()) is False
    assert client.state_queries == []


@pytest.mark.asyncio
async def test_joined_rooms_set_is_read_live():
    joined_rooms = set()
    olm, _ = _install_policy(joined_rooms, memberships={MEMBER_USER: _FakeMembership.JOIN})
    device = _FakeDevice(MEMBER_USER, MEMBER_DEVICE)
    assert await _ask(olm, device, _FakeRequest()) is False
    joined_rooms.add(ROOM)  # the adapter mutates its live set as rooms are joined
    assert await _ask(olm, device, _FakeRequest()) is True


@pytest.mark.asyncio
async def test_blacklisted_device_is_rejected_with_withheld_code():
    olm, _ = _install_policy({ROOM}, memberships={MEMBER_USER: _FakeMembership.JOIN})
    device = _FakeDevice(MEMBER_USER, MEMBER_DEVICE, trust=_FakeTrustState.BLACKLISTED)

    with pytest.raises(_FakeRejectKeyShare) as exc_info:
        await _ask(olm, device, _FakeRequest())
    assert exc_info.value.code == _FakeRoomKeyWithheldCode.BLACKLISTED


@pytest.mark.asyncio
async def test_own_user_device_delegates_to_mautrix_default_policy():
    olm, _ = _install_policy({ROOM}, memberships={})
    device = _FakeDevice(BOT_USER, BOT_OTHER_DEVICE)
    request = _FakeRequest()

    assert await _ask(olm, device, request) is True
    assert olm.default_calls == [(device, request)]


# ── End-to-end over the real mautrix OlmMachine (needs matrix-e2ee extra) ────


def _require_mautrix():
    pytest.importorskip("olm")
    pytest.importorskip("mautrix.crypto")
    import olm
    from mautrix.client.state_store import MemoryStateStore
    from mautrix.crypto import OlmMachine
    from mautrix.crypto.account import OlmAccount
    from mautrix.crypto.sessions import InboundGroupSession, OutboundGroupSession
    from mautrix.crypto.store.asyncpg import PgCryptoStore
    from mautrix.types import (
        DeviceID,
        DeviceIdentity,
        EventType,
        Member,
        Membership,
        RoomID,
        RoomKeyWithheldCode,
        ToDeviceEvent,
        TrustState,
        UserID,
    )
    from mautrix.util.async_db import Database

    return types.SimpleNamespace(**locals())


class _E2EClient:
    """Just enough of mautrix.Client for OlmMachine key-request handling."""

    def __init__(self, m, memberships=None):
        self.m = m
        self.mxid = m.UserID(BOT_USER)
        self.device_id = BOT_DEVICE
        self.sent = []
        self.state_store = m.MemoryStateStore()
        self.memberships = memberships or {}
        self.state_queries = []

    def add_event_handler(self, *args, **kwargs):
        pass

    def dispatch_event(self, *args, **kwargs):
        pass

    async def send_to_one_device(self, event_type, user_id, device_id, content):
        self.sent.append((event_type, user_id, device_id, content))

    async def send_to_device(self, event_type, content):
        self.sent.append((event_type, None, None, content))

    async def get_state_event(self, room_id, event_type, state_key=""):
        self.state_queries.append((room_id, event_type, state_key))
        membership = self.memberships.get(state_key, self.m.Membership.LEAVE)
        return self.m.Member(membership=membership)

    async def query_keys(self, *args, **kwargs):
        raise AssertionError("key-share policy must not query device keys from the homeserver")

    async def claim_keys(self, *args, **kwargs):
        raise AssertionError("an existing olm session must be reused, not newly claimed")


class _E2EHarness:
    def __init__(self, db, store, client, olm_machine, bot_account, outbound):
        self.db = db
        self.store = store
        self.client = client
        self.olm = olm_machine
        self.bot_account = bot_account
        self.outbound = outbound
        self.outbound_id = outbound.id


async def _build_e2e_harness(tmp_path, memberships=None) -> _E2EHarness:
    m = _require_mautrix()
    db = m.Database.create(
        f"sqlite:///{tmp_path / 'crypto.db'}", upgrade_table=m.PgCryptoStore.upgrade_table
    )
    await db.start()
    store = m.PgCryptoStore(account_id=BOT_USER, pickle_key=f"{BOT_USER}:{BOT_DEVICE}", db=db)
    await store.open()

    bot_account = m.OlmAccount()
    await store.put_account(bot_account)

    outbound = m.OutboundGroupSession(ROOM)
    inbound = m.InboundGroupSession(
        session_key=outbound.session_key,
        signing_key=bot_account.signing_key,
        sender_key=bot_account.identity_key,
        room_id=ROOM,
        received_at=datetime.now(UTC).replace(tzinfo=None),  # mautrix stores naive UTC
        max_age=timedelta(days=7),
        max_messages=100,
    )
    await store.put_group_session(ROOM, bot_account.identity_key, outbound.id, inbound)

    client = _E2EClient(m, memberships)
    state = adapter_crypto._CryptoStateStore(m.MemoryStateStore(), {ROOM}, client)
    olm_machine = m.OlmMachine(client, store, state)
    olm_machine.share_keys_min_trust = m.TrustState.UNVERIFIED
    olm_machine.send_keys_min_trust = m.TrustState.UNVERIFIED
    await olm_machine.load()
    return _E2EHarness(db, store, client, olm_machine, bot_account, outbound)


async def _add_e2e_device(m, store, bot_account, user_id, device_id, trust=None):
    """Store a user's device plus an existing Olm session the bot can encrypt to."""
    trust = trust if trust is not None else m.TrustState.UNVERIFIED
    account = m.OlmAccount()
    account.generate_one_time_keys(1)
    otk = next(iter(account.one_time_keys["curve25519"].values()))
    identity = m.DeviceIdentity(
        user_id=m.UserID(user_id),
        device_id=m.DeviceID(device_id),
        identity_key=account.identity_key,
        signing_key=account.signing_key,
        trust=trust,
        deleted=False,
        name="test",
    )
    await store.put_devices(m.UserID(user_id), {m.DeviceID(device_id): identity})
    session = bot_account.new_outbound_session(account.identity_key, otk)
    await store.add_session(account.identity_key, session)
    return account


def _key_request(m, user_id, device_id, session_id, room_id=ROOM):
    return m.ToDeviceEvent.deserialize({
        "type": "m.room_key_request",
        "sender": user_id,
        "content": {
            "action": "request",
            "requesting_device_id": device_id,
            "request_id": "req-1",
            "body": {
                "algorithm": "m.megolm.v1.aes-sha2",
                "room_id": room_id,
                "sender_key": "unused-for-the-policy-check",
                "session_id": session_id,
            },
        },
    })


@pytest.mark.asyncio
async def test_member_device_gets_requested_megolm_session_forwarded(tmp_path):
    m = _require_mautrix()
    h = await _build_e2e_harness(tmp_path, memberships={MEMBER_USER: m.Membership.JOIN})
    member_account = await _add_e2e_device(
        m, h.store, h.bot_account, MEMBER_USER, MEMBER_DEVICE)
    adapter_crypto.install_key_share_policy(h.olm, h.client, {ROOM})

    evt = _key_request(m, MEMBER_USER, MEMBER_DEVICE, h.outbound_id)
    await h.olm.handle_room_key_request(evt, raise_exceptions=True)

    forwards = [s for s in h.client.sent if s[0] == m.EventType.TO_DEVICE_ENCRYPTED]
    assert len(forwards) == 1, f"expected the session to be forwarded, sent={h.client.sent}"
    _, user_id, device_id, content = forwards[0]
    assert (str(user_id), str(device_id)) == (MEMBER_USER, MEMBER_DEVICE)
    assert str(content.sender_key) == str(h.olm.account.identity_key)
    assert h.client.state_queries, "membership must be checked against the homeserver"

    # The requesting device must be able to decrypt the Olm payload and import the key.
    ciphertext = content.ciphertext[member_account.identity_key]
    inbound_session = member_account.new_inbound_session(content.sender_key, ciphertext.body)
    payload = json.loads(inbound_session.decrypt(ciphertext))
    assert payload["type"] == "m.forwarded_room_key"
    forwarded = payload["content"]
    assert forwarded["room_id"] == ROOM
    assert forwarded["session_id"] == h.outbound_id
    assert forwarded["sender_key"] == str(h.olm.account.identity_key)
    assert forwarded["sender_claimed_ed25519_key"] == str(h.olm.account.signing_key)

    # ... and the forwarded session key actually decrypts a message from the outbound session.
    import olm

    h.outbound.shared = True
    megolm_ciphertext = h.outbound.encrypt("hello")
    imported = olm.InboundGroupSession.import_session(forwarded["session_key"])
    plaintext, _ = imported.decrypt(megolm_ciphertext)
    assert plaintext == "hello"


@pytest.mark.asyncio
async def test_non_member_key_request_is_ignored_e2e(tmp_path):
    m = _require_mautrix()
    h = await _build_e2e_harness(tmp_path, memberships={MEMBER_USER: m.Membership.LEAVE})
    await _add_e2e_device(m, h.store, h.bot_account, MEMBER_USER, MEMBER_DEVICE)
    adapter_crypto.install_key_share_policy(h.olm, h.client, {ROOM})

    evt = _key_request(m, MEMBER_USER, MEMBER_DEVICE, h.outbound_id)
    await h.olm.handle_room_key_request(evt, raise_exceptions=True)

    assert h.client.sent == []
    assert any(q[0] == ROOM and q[1] == m.EventType.ROOM_MEMBER for q in h.client.state_queries)


@pytest.mark.asyncio
async def test_blacklisted_device_gets_withheld_instead_of_key_e2e(tmp_path):
    m = _require_mautrix()
    h = await _build_e2e_harness(tmp_path, memberships={MEMBER_USER: m.Membership.JOIN})
    await _add_e2e_device(
        m, h.store, h.bot_account, MEMBER_USER, MEMBER_DEVICE, trust=m.TrustState.BLACKLISTED)
    adapter_crypto.install_key_share_policy(h.olm, h.client, {ROOM})

    evt = _key_request(m, MEMBER_USER, MEMBER_DEVICE, h.outbound_id)
    await h.olm.handle_room_key_request(evt, raise_exceptions=True)

    types_sent = [s[0] for s in h.client.sent]
    assert m.EventType.TO_DEVICE_ENCRYPTED not in types_sent
    withheld = [s for s in h.client.sent if s[0] == m.EventType.ROOM_KEY_WITHHELD]
    assert len(withheld) == 1
    assert withheld[0][3].code == m.RoomKeyWithheldCode.BLACKLISTED


@pytest.mark.asyncio
async def test_coherent_crypto_store_reloads_olm_session_after_other_process_encrypts(tmp_path):
    """The crypto SQLite DB is shared by the gateway and out-of-process senders (cron
    workers).  PgCryptoStore caches Olm sessions in memory and only re-reads SQLite on a
    miss, so a cached session keeps encrypting from a stale ratchet state after another
    process advanced it — the recipient sees a replayed Olm message and drops the
    room-key share (UTD).  make_crypto_store must re-read a session the DB has moved on."""
    m = _require_mautrix()
    h = await _build_e2e_harness(tmp_path)
    device_account = await _add_e2e_device(m, h.store, h.bot_account, MEMBER_USER, MEMBER_DEVICE)

    gateway_store = adapter_crypto.make_crypto_store(
        account_id=BOT_USER, pickle_key=f"{BOT_USER}:{BOT_DEVICE}", db=h.db)
    await gateway_store.open()
    cached = await gateway_store.get_latest_session(device_account.identity_key)

    other_process_store = adapter_crypto.make_crypto_store(
        account_id=BOT_USER, pickle_key=f"{BOT_USER}:{BOT_DEVICE}", db=h.db)
    await other_process_store.open()
    fresh = await other_process_store.get_latest_session(device_account.identity_key)
    fresh.encrypt("hello")
    await other_process_store.update_session(device_account.identity_key, fresh)

    reloaded = await gateway_store.get_latest_session(device_account.identity_key)
    assert reloaded is not cached
    assert reloaded.last_encrypted > cached.last_encrypted

    # An unchanged row still reuses the cached object (in-process session identity).
    assert await gateway_store.get_latest_session(device_account.identity_key) is reloaded


# ── Wiring: _connect_setup_e2ee must install the policy on the OlmMachine ────


class TestKeySharePolicyWiring:
    @pytest.mark.asyncio
    async def test_connect_setup_e2ee_installs_key_share_policy(self):
        from gateway.config import PlatformConfig
        from plugins.platforms.matrix.adapter import MatrixAdapter
        from tests.gateway.test_matrix import _make_fake_mautrix

        installer = getattr(adapter_crypto, "install_key_share_policy", None)
        assert installer is not None, "adapter_crypto must define install_key_share_policy"

        config = PlatformConfig(
            enabled=True,
            token="syt_test_access_token",
            extra={
                "homeserver": "https://matrix.example.org",
                "user_id": BOT_USER,
                "encryption": True,
            },
        )
        adapter = MatrixAdapter(config)

        class FakeWhoamiResponse:
            def __init__(self, user_id, device_id):
                self.user_id = user_id
                self.device_id = device_id

        fake_mautrix_mods = _make_fake_mautrix()

        mock_client = MagicMock()
        mock_client.mxid = BOT_USER
        mock_client.device_id = None
        mock_client.state_store = MagicMock()
        mock_client.sync_store = MagicMock()
        mock_client.crypto = None
        mock_client.whoami = AsyncMock(return_value=FakeWhoamiResponse(BOT_USER, "DEV123"))
        mock_client.sync = AsyncMock(return_value={"rooms": {"join": {"!room:server": {}}}})
        mock_client.add_event_handler = MagicMock()
        mock_client.handle_sync = MagicMock(return_value=[])
        mock_client.query_keys = AsyncMock(return_value={
            "device_keys": {BOT_USER: {"DEV123": {
                "keys": {"ed25519:DEV123": "fake_ed25519_key"},
            }}},
        })
        mock_client.api = MagicMock()
        mock_client.api.token = "syt_test_access_token"
        mock_client.api.session = MagicMock()
        mock_client.api.session.close = AsyncMock()

        mock_olm = MagicMock()
        mock_olm.load = AsyncMock()
        mock_olm.share_keys = AsyncMock()
        mock_olm.share_keys_min_trust = None
        mock_olm.send_keys_min_trust = None
        mock_olm.allow_key_share = None
        mock_olm.account = MagicMock()
        mock_olm.account.identity_keys = {"ed25519": "fake_ed25519_key"}

        fake_mautrix_mods["mautrix.client"].Client = MagicMock(return_value=mock_client)
        fake_mautrix_mods["mautrix.crypto"].OlmMachine = MagicMock(return_value=mock_olm)

        import plugins.platforms.matrix.adapter as matrix_mod

        calls = []

        def spy(olm, client, joined_rooms):
            calls.append((olm, client, joined_rooms))
            return installer(olm, client, joined_rooms)

        with patch.object(matrix_mod, "_check_e2ee_deps", return_value=True):
            with patch.dict("sys.modules", fake_mautrix_mods):
                with patch.object(adapter_crypto, "install_key_share_policy", spy):
                    with patch.object(adapter, "_refresh_dm_cache", AsyncMock()):
                        with patch.object(adapter, "_sync_loop", AsyncMock(return_value=None)):
                            assert await adapter.connect() is True

        assert len(calls) == 1
        assert calls[0][0] is mock_olm
        assert calls[0][1] is mock_client
        assert calls[0][2] is adapter._joined_rooms
        assert callable(mock_olm.allow_key_share)

        await adapter.disconnect()


class TestEphemeralSenderDeviceIdentityGuard:
    """An out-of-process one-shot sender (``hermes send`` / cron fallback) shares crypto.db with
    the gateway but must never manage the device identity: no device-key upload, no
    ``DELETE /devices/{id}``, no crypto-store reset, no cross-signing bootstrap. A second writer
    doing that wiped LEONIDAHERMESDEV's server keys and broke every Olm session (2026-12-21)."""

    @staticmethod
    def _ephemeral_adapter():
        from tests.gateway.test_matrix import _make_adapter

        adapter = _make_adapter()
        adapter._ephemeral_send = True
        return adapter

    @staticmethod
    def _client_and_olm(server_ed25519):
        client = MagicMock()
        client.device_id = BOT_DEVICE
        client.mxid = BOT_USER
        client.query_keys = AsyncMock(return_value=types.SimpleNamespace(
            device_keys={BOT_USER: {BOT_DEVICE: types.SimpleNamespace(
                keys={f"ed25519:{BOT_DEVICE}": server_ed25519})}}))
        client.api = MagicMock()
        client.api.request = AsyncMock()
        olm = MagicMock()
        olm.share_keys = AsyncMock()
        olm.account = MagicMock()
        olm.account.identity_keys = {"ed25519": "local_ed25519"}
        olm.account.shared = True
        return client, olm

    @pytest.mark.asyncio
    async def test_verify_refuses_to_delete_device_when_server_keys_differ(self, caplog):
        import logging

        adapter = self._ephemeral_adapter()
        client, olm = self._client_and_olm("someone_elses_ed25519")
        olm.account.shared = False  # the gateway path would DELETE /devices/{id} + re-upload here

        with caplog.at_level(logging.ERROR):
            assert await adapter._verify_device_keys_on_server(client, olm) is False

        olm.share_keys.assert_not_awaited()
        client.api.request.assert_not_awaited()
        assert olm.account.shared is False
        assert "out-of-process" in caplog.text

    @pytest.mark.asyncio
    async def test_verify_refuses_to_upload_missing_device_keys(self, caplog):
        import logging

        adapter = self._ephemeral_adapter()
        client, olm = self._client_and_olm("local_ed25519")
        client.query_keys = AsyncMock(return_value=types.SimpleNamespace(device_keys={BOT_USER: {}}))

        with caplog.at_level(logging.ERROR):
            assert await adapter._verify_device_keys_on_server(client, olm) is False

        olm.share_keys.assert_not_awaited()
        assert "out-of-process" in caplog.text

    @pytest.mark.asyncio
    async def test_verify_passes_when_server_keys_match(self):
        adapter = self._ephemeral_adapter()
        client, olm = self._client_and_olm("local_ed25519")

        assert await adapter._verify_device_keys_on_server(client, olm) is True
        olm.share_keys.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_reset_refuses_to_wipe_shared_store(self, caplog):
        import logging

        adapter = self._ephemeral_adapter()
        store = MagicMock()
        store.get_device_id = AsyncMock(return_value="OLDDEVICE")
        store.delete = AsyncMock()

        with caplog.at_level(logging.ERROR):
            assert await adapter._reset_crypto_store_if_device_changed(store, "NEWDEVICE") is False

        store.delete.assert_not_awaited()
        assert "out-of-process" in caplog.text

    @pytest.mark.asyncio
    async def test_ephemeral_connect_skips_share_keys_and_cross_signing(self):
        from gateway.config import PlatformConfig
        from plugins.platforms.matrix.adapter import MatrixAdapter
        from tests.gateway.test_matrix import _make_fake_mautrix

        config = PlatformConfig(
            enabled=True,
            token="syt_test_access_token",
            extra={"homeserver": "https://matrix.example.org", "user_id": BOT_USER, "encryption": True},
        )
        adapter = MatrixAdapter(config)
        adapter._ephemeral_send = True

        fake_mautrix_mods = _make_fake_mautrix()

        mock_client = MagicMock()
        mock_client.mxid = BOT_USER
        mock_client.device_id = None
        mock_client.state_store = MagicMock()
        mock_client.sync_store = MagicMock()
        mock_client.crypto = None
        mock_client.whoami = AsyncMock(return_value=types.SimpleNamespace(user_id=BOT_USER, device_id="DEV123"))
        mock_client.sync = AsyncMock(return_value={"rooms": {"join": {"!room:server": {}}}})
        mock_client.add_event_handler = MagicMock()
        mock_client.handle_sync = MagicMock(return_value=[])
        mock_client.query_keys = AsyncMock(return_value=types.SimpleNamespace(
            device_keys={BOT_USER: {"DEV123": types.SimpleNamespace(
                keys={"ed25519:DEV123": "fake_ed25519_key"})}}))
        mock_client.api = MagicMock()
        mock_client.api.token = "syt_test_access_token"
        mock_client.api.session = MagicMock()
        mock_client.api.session.close = AsyncMock()

        mock_olm = MagicMock()
        mock_olm.load = AsyncMock()
        mock_olm.share_keys = AsyncMock()
        mock_olm.share_keys_min_trust = None
        mock_olm.send_keys_min_trust = None
        mock_olm.allow_key_share = None
        mock_olm.account = MagicMock()
        mock_olm.account.identity_keys = {"ed25519": "fake_ed25519_key"}

        fake_mautrix_mods["mautrix.client"].Client = MagicMock(return_value=mock_client)
        fake_mautrix_mods["mautrix.crypto"].OlmMachine = MagicMock(return_value=mock_olm)

        import plugins.platforms.matrix.adapter as matrix_mod

        with patch.object(matrix_mod, "_check_e2ee_deps", return_value=True), \
                patch.dict("sys.modules", fake_mautrix_mods), \
                patch.object(matrix_mod, "_create_matrix_session", MagicMock()), \
                patch.object(adapter, "_verify_or_bootstrap_cross_signing", AsyncMock()) as bootstrap, \
                patch.object(adapter, "_refresh_dm_cache", AsyncMock()), \
                patch.object(adapter, "_sync_loop", AsyncMock(return_value=None)):
            assert await adapter.connect() is True

        mock_olm.share_keys.assert_not_awaited()
        bootstrap.assert_not_awaited()
        assert mock_client.crypto is mock_olm  # E2EE still active for sending

        await adapter.disconnect()


# ── Missing Megolm session: request the key from the sending device ──────────


class _FakeSessionNotFound(Exception):
    def __init__(self, session_id, sender_key=None):
        super().__init__(
            f"Failed to decrypt megolm event: no session with given ID {session_id} found")
        self.session_id = session_id
        self._sender_key = sender_key


class _FakeEncryptedContent:
    def __init__(self, session_id, sender_key=None, device_id=None):
        self.session_id = session_id
        self._sender_key = sender_key
        self._device_id = device_id


class _FakeEncryptedEvent:
    def __init__(self, room_id=ROOM, sender=MEMBER_USER, session_id="SESSION1",
                 sender_key="SENDERKEY", device_id=MEMBER_DEVICE):
        self.room_id = room_id
        self.sender = sender
        self.content = _FakeEncryptedContent(session_id, sender_key, device_id)
        self.source = "timeline"


class _FakeRequesterDevice:
    def __init__(self, identity_key):
        self.identity_key = identity_key


class _FakeRequesterStore:
    def __init__(self, devices=None, present=None):
        self.devices = devices or {}
        self.present = set(present or ())

    async def get_devices(self, user_id):
        return self.devices.get(user_id)

    async def get_device(self, user_id, device_id):
        return (self.devices.get(user_id) or {}).get(device_id)

    async def has_group_session(self, room_id, session_id):
        return (room_id, session_id) in self.present


class _FakeRequesterOlm:
    def __init__(self, store, fail_with=None, deliver=True):
        self.crypto_store = store
        self.fail_with = fail_with
        self.deliver = deliver
        self.calls = []
        self.decrypt_calls = 0
        self.dispatched = []

    async def decrypt_megolm_event(self, evt):
        self.decrypt_calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        return {"type": "m.room.message", "content": {"body": "decrypted"}}

    async def request_room_key(self, room_id, sender_key, session_id, from_devices, timeout=None):
        self.calls.append((room_id, sender_key, session_id, from_devices, timeout))
        if self.deliver:
            self.crypto_store.present.add((room_id, session_id))
            self.fail_with = None
            return True
        return False


def _install_requester(olm, client_mxid=BOT_USER):
    installer = getattr(adapter_crypto, "install_missing_session_requester", None)
    assert installer is not None, (
        "adapter_crypto must install a missing-session requester: without it a lost "
        "to-device room-key share leaves the bot deaf to that Megolm session forever"
    )
    installer(olm, types.SimpleNamespace(
        mxid=client_mxid, dispatch_event=lambda evt, source: olm.dispatched.append((evt, source))))
    return olm


async def _until(predicate):
    """Let background recovery tasks run until *predicate* holds (bounded)."""
    for _ in range(200):
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not reached")


@pytest.mark.asyncio
async def test_missing_session_recovers_when_key_arrives_with_a_later_sync(tmp_path):
    """The sync loop awaits event handlers, so the key can only arrive after decryption gave up."""
    m = _require_mautrix()
    import olm
    from mautrix.types import EncryptedEvent, EncryptionAlgorithm, ForwardedRoomKeyEventContent

    h = await _build_e2e_harness(tmp_path)
    member = await _add_e2e_device(m, h.store, h.bot_account, MEMBER_USER, MEMBER_DEVICE)
    dispatched = []
    h.client.dispatch_event = lambda evt, source: dispatched.append((evt, source))
    adapter_crypto.install_missing_session_requester(h.olm, h.client)

    outbound = m.OutboundGroupSession(ROOM)
    exported_key = olm.InboundGroupSession(outbound.session_key).export_session(0)
    outbound.shared = True
    events = []
    for n in range(2):
        evt = EncryptedEvent.deserialize({
            "type": "m.room.encrypted", "room_id": ROOM, "sender": MEMBER_USER,
            "event_id": f"$event{n}", "origin_server_ts": 1000 + n,
            "content": {
                "algorithm": "m.megolm.v1.aes-sha2",
                "sender_key": str(member.identity_key),
                "device_id": MEMBER_DEVICE,
                "session_id": outbound.id,
                "ciphertext": outbound.encrypt(json.dumps({
                    "type": "m.room.message", "room_id": ROOM,
                    "content": {"msgtype": "m.text", "body": f"hello {n}"},
                })),
            },
        })
        evt.source = "timeline"
        events.append(evt)

    for evt in events:
        with pytest.raises(Exception, match="no session with given ID"):
            await asyncio.wait_for(h.olm.decrypt_megolm_event(evt), timeout=2)
    await _until(lambda: h.client.sent)
    assert dispatched == []

    await h.olm._receive_forwarded_room_key(types.SimpleNamespace(
        sender=MEMBER_USER, sender_device=MEMBER_DEVICE, sender_key=member.identity_key,
        content=ForwardedRoomKeyEventContent(
            algorithm=EncryptionAlgorithm.MEGOLM_V1, room_id=ROOM, session_id=outbound.id,
            session_key=exported_key, sender_key=member.identity_key,
            signing_key=member.signing_key, forwarding_key_chain=[],
            beeper_max_age_ms=604800000, beeper_max_messages=100)))
    await _until(lambda: len(dispatched) == 2)

    assert [(evt.content.body, source) for evt, source in dispatched] == [
        ("hello 0", "timeline"), ("hello 1", "timeline")]
    # One request for both events, and no cancellation once the key was received.
    requests = [s for s in h.client.sent if s[0] == m.EventType.ROOM_KEY_REQUEST]
    assert [list(s[3][MEMBER_USER]) for s in requests] == [[MEMBER_DEVICE]]


@pytest.mark.asyncio
async def test_missing_megolm_session_requests_key_from_sending_device_and_dispatches():
    store = _FakeRequesterStore({MEMBER_USER: {MEMBER_DEVICE: _FakeRequesterDevice("SENDERKEY")}})
    olm = _install_requester(_FakeRequesterOlm(
        store, fail_with=_FakeSessionNotFound("SESSION1", "SENDERKEY")))

    with pytest.raises(_FakeSessionNotFound):
        await olm.decrypt_megolm_event(_FakeEncryptedEvent())
    await _until(lambda: olm.dispatched)

    [(event, source)] = olm.dispatched
    assert (event["content"]["body"], source) == ("decrypted", "timeline")
    [(room_id, sender_key, session_id, from_devices, _timeout)] = olm.calls
    assert (room_id, sender_key, session_id) == (ROOM, "SENDERKEY", "SESSION1")
    assert {user: list(devices) for user, devices in from_devices.items()} == {
        MEMBER_USER: [MEMBER_DEVICE]}


@pytest.mark.asyncio
async def test_missing_session_request_falls_back_to_device_matching_sender_key():
    store = _FakeRequesterStore({MEMBER_USER: {
        "OTHERDEV": _FakeRequesterDevice("OTHERKEY"),
        MEMBER_DEVICE: _FakeRequesterDevice("SENDERKEY"),
    }})
    olm = _install_requester(_FakeRequesterOlm(
        store, fail_with=_FakeSessionNotFound("SESSION1", "SENDERKEY")))

    with pytest.raises(_FakeSessionNotFound):
        await olm.decrypt_megolm_event(_FakeEncryptedEvent(device_id=None))
    await _until(lambda: olm.calls)

    assert list(olm.calls[0][3][MEMBER_USER]) == [MEMBER_DEVICE]


@pytest.mark.asyncio
async def test_other_decryption_errors_do_not_trigger_key_requests():
    store = _FakeRequesterStore({MEMBER_USER: {MEMBER_DEVICE: _FakeRequesterDevice("SENDERKEY")}})
    olm = _install_requester(_FakeRequesterOlm(store, fail_with=RuntimeError("bad MAC")))

    with pytest.raises(RuntimeError, match="bad MAC"):
        await olm.decrypt_megolm_event(_FakeEncryptedEvent())

    await asyncio.sleep(0.05)
    assert olm.calls == []


@pytest.mark.asyncio
async def test_own_sender_does_not_trigger_key_request():
    store = _FakeRequesterStore({BOT_USER: {BOT_OTHER_DEVICE: _FakeRequesterDevice("SENDERKEY")}})
    olm = _install_requester(_FakeRequesterOlm(
        store, fail_with=_FakeSessionNotFound("SESSION1", "SENDERKEY")))

    with pytest.raises(_FakeSessionNotFound):
        await olm.decrypt_megolm_event(_FakeEncryptedEvent(sender=BOT_USER))

    await asyncio.sleep(0.05)
    assert olm.calls == []


@pytest.mark.asyncio
async def test_repeated_missing_session_does_not_spam_key_requests():
    store = _FakeRequesterStore({MEMBER_USER: {MEMBER_DEVICE: _FakeRequesterDevice("SENDERKEY")}})
    olm = _install_requester(_FakeRequesterOlm(
        store, fail_with=_FakeSessionNotFound("SESSION1", "SENDERKEY"), deliver=False))

    for _ in range(3):
        with pytest.raises(_FakeSessionNotFound):
            await olm.decrypt_megolm_event(_FakeEncryptedEvent())
        await asyncio.sleep(0.01)  # let the unanswered request finish

    assert len(olm.calls) == 1
    assert olm.dispatched == []
