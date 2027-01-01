"""vodozemac backend for mautrix E2EE (replaces deprecated python-olm/libolm).

Covers the python-olm-compatible layer (``plugins/platforms/matrix/olm_vodozemac.py``), the
libolm -> vodozemac crypto-store migration (``crypto_migration.py``) against golden libolm
pickles (so CI needs no python-olm), and, when python-olm happens to be installed,
cross-implementation interop in a subprocess (``matrix_olm_interop_check.py``).
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("vodozemac")

from plugins.platforms.matrix import olm_vodozemac as vz


@pytest.fixture(autouse=True, scope="module")
def _fresh_matrix_modules():
    """CI runs many files in one process, and other Matrix tests leave a fake ``mautrix`` or second
    copies of the plugin's modules loaded. mautrix binds ``olm`` once, so this file loads its own."""
    import plugins.platforms.matrix as package

    prefix = package.__name__ + "."

    def loaded() -> dict:
        return {name: module for name, module in sys.modules.items()
                if name.partition(".")[0] in ("mautrix", "olm", "_libolm") or name.startswith(prefix)}

    def forget() -> None:
        for name in loaded():
            del sys.modules[name]
        # A patched-and-restored sys.modules leaves submodules reachable only as package attributes.
        for name, value in list(vars(package).items()):
            if isinstance(value, types.ModuleType) and value.__name__.startswith(prefix):
                delattr(package, name)

    modules, attributes = loaded(), dict(vars(package))
    forget()
    sys.modules[vz.__name__] = package.olm_vodozemac = vz
    yield
    forget()
    sys.modules.update(modules)
    vars(package).update(attributes)


FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "matrix_libolm_pickles.json").read_text())
PASS = FIXTURES["passphrase"]
_TS = "2026-10-01 12:00:00"  # timestamp columns as mautrix/aiosqlite store them


def _otk(account: vz.Account) -> str:
    account.generate_one_time_keys(1)
    key = next(iter(account.one_time_keys["curve25519"].values()))
    account.mark_keys_as_published()
    return key


# ------------------------------------------------------------------ python-olm compatible API


def test_pk_signing_rfc8032_vector():
    """Cross-signing keys: RFC 8032 section 7.1, test 1 (libolm produced the same bytes)."""
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    signer = vz.PkSigning(seed)
    assert vz._b64decode(signer.public_key).hex() == (
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    assert vz._b64decode(signer.sign(b"")).hex() == (
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065"
        "224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b")
    vz.ed25519_verify(signer.public_key, "", signer.sign(""))
    with pytest.raises(vz.OlmVerifyError):
        vz.ed25519_verify(signer.public_key, "tampered", signer.sign(""))
    with pytest.raises(vz.PkSigningError):
        vz.PkSigning(b"short")


def test_olm_round_trip_and_first_prekey_plaintext():
    alice, bob = vz.Account(), vz.Account()
    out = vz.OutboundSession(alice, bob.identity_keys["curve25519"], _otk(bob))
    first = out.encrypt("hello bob")
    assert isinstance(first, vz.OlmPreKeyMessage)
    inbound = vz.InboundSession(bob, vz.OlmPreKeyMessage(first.ciphertext), alice.identity_keys["curve25519"])
    # mautrix pickles the new session and reloads it before decrypting the same pre-key message
    reloaded = vz.Session.from_pickle(inbound.pickle("k"), "k")
    assert reloaded.matches(vz.OlmPreKeyMessage(first.ciphertext))
    assert reloaded.decrypt(vz.OlmPreKeyMessage(first.ciphertext)) == "hello bob"
    with pytest.raises(vz.OlmSessionError):  # consumed once; a replay is rejected like libolm
        reloaded.decrypt(vz.OlmPreKeyMessage(first.ciphertext))
    reply = reloaded.encrypt("hi alice")
    assert isinstance(reply, vz.OlmMessage)
    assert out.decrypt(reply) == "hi alice"
    assert out.id == reloaded.id
    with pytest.raises(TypeError):
        vz.Session()


def test_new_contact_session_checks_who_sent_it():
    """mautrix 0.21.2 opens a new contact's session without naming the sender, then asks matches().

    Both halves matter: refusing the first loses every new contact's room keys, and a matches()
    that ignores the sender accepts one device's message under another device's identity.
    """
    pytest.importorskip("mautrix")
    vz.install()  # what crypto_backend.select_backend() does before mautrix.crypto is imported
    from mautrix.crypto.account import OlmAccount

    bot, alice, mallory = OlmAccount(), OlmAccount(), OlmAccount()
    for claimed, accepted in ((alice, True), (mallory, False)):
        message = alice.new_outbound_session(bot.identity_key, _otk(bot)).encrypt("room key")
        if accepted:
            assert bot.new_inbound_session(claimed.identity_key, message.body).decrypt(message) == "room key"
        else:
            with pytest.raises(vz.OlmSessionError):
                bot.new_inbound_session(claimed.identity_key, message.body)


@pytest.mark.parametrize("field", ["body", "sender_key"])
def test_a_strangers_number_is_refused_not_allocated(field):
    """Any Matrix user can put a JSON number where to-device events carry text. bytes(n) allocated n
    bytes on the event loop, before the allowlist. Later events must still be handled."""
    pytest.importorskip("mautrix")
    import tracemalloc

    vz.install()
    from mautrix.client import Client
    from mautrix.client.state_store import MemoryStateStore
    from mautrix.crypto import MemoryCryptoStore, OlmMachine

    async def receive():
        client = Client(mxid="@hermes:example.org", device_id="HERMESDEV", base_url="http://127.0.0.1:9",
                        state_store=MemoryStateStore())
        try:
            bot = OlmMachine(client, MemoryCryptoStore("@hermes:example.org", "key"), MemoryStateStore())
            await bot.load()
            stranger = vz.Account()

            def event(**changes):
                body = vz.OutboundSession(stranger, bot.account.identity_key, _otk(bot.account)).encrypt("{}").ciphertext
                sent = {"body": body, "sender_key": stranger.identity_keys["curve25519"], **changes}
                return {
                    "type": "m.room.encrypted", "sender": "@stranger:example.org", "content": {
                        "algorithm": "m.olm.v1.curve25519-aes-sha2", "sender_key": sent["sender_key"],
                        "ciphertext": {bot.account.identity_key: {"type": 0, "body": sent["body"]}}}}

            async def sync(sent):
                await asyncio.gather(*client.handle_sync({"next_batch": "1", "to_device": {"events": [sent]}}))

            hostile, ordinary = event(**{field: 50_000_000}), event()
            tracemalloc.start()
            try:
                await sync(hostile)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            assert peak < 5_000_000
            assert not bot.crypto_store._olm_sessions
            await sync(ordinary)
            assert list(bot.crypto_store._olm_sessions) == [stranger.identity_keys["curve25519"]]
        finally:
            await client.api.session.close()

    asyncio.run(receive())


def test_an_empty_sender_key_does_not_skip_the_sender_check():
    bot, alice = vz.Account(), vz.Account()
    message = vz.OutboundSession(alice, bot.identity_keys["curve25519"], _otk(bot)).encrypt("room key")
    received = vz.OlmPreKeyMessage(message.ciphertext)
    session = vz.InboundSession(bot, received)
    assert session.matches(received, alice.identity_keys["curve25519"])
    assert not session.matches(received, "")


@pytest.mark.parametrize("value", [50_000_000, True, [1, 2, 3], {"a": 1}, 1.5])
def test_only_text_or_bytes_reach_the_crypto_library(value):
    inbound = vz.InboundGroupSession(vz.OutboundGroupSession().session_key)
    for call in (vz.OlmPreKeyMessage, vz.OlmMessage, inbound.decrypt, vz.InboundGroupSession,
                 vz.InboundGroupSession.import_session, lambda v: vz.ed25519_verify(v, "message", "signature"),
                 lambda v: vz.ed25519_verify(vz.Account().identity_keys["ed25519"], "message", v)):
        with pytest.raises((ValueError, vz.OlmGroupSessionError, vz.OlmVerifyError), match="expected text or bytes"):
            call(value)


def test_megolm_round_trip_padding_and_tamper():
    out = vz.OutboundGroupSession()
    inbound = vz.InboundGroupSession(out.session_key)
    ciphertexts = [out.encrypt("x" * (150 + i)) for i in range(4)]
    for i, ct in enumerate(ciphertexts):
        padded = ct + "=" * (-len(ct) % 4)  # padded base64 is valid per spec (#138108)
        assert inbound.decrypt(padded) == ("x" * (150 + i), i)
    raw = bytearray(vz._b64decode(ciphertexts[0]))
    raw[-1] ^= 1
    with pytest.raises(vz.OlmGroupSessionError):
        inbound.decrypt(vz._b64encode(bytes(raw)))
    exported = inbound.export_session(2)
    late = vz.InboundGroupSession.import_session(exported)
    assert late.first_known_index == 2
    assert late.decrypt(ciphertexts[3]) == ("x" * 153, 3)
    with pytest.raises(vz.OlmGroupSessionError):
        late.decrypt(ciphertexts[0])


def test_pickles_round_trip_and_reject_wrong_key():
    acct = vz.Account()
    assert vz.Account.from_pickle(acct.pickle(PASS), PASS).identity_keys == acct.identity_keys
    with pytest.raises(vz.OlmAccountError):
        vz.Account.from_pickle(acct.pickle(PASS), "wrong")
    out = vz.OutboundGroupSession()
    assert vz.OutboundGroupSession.from_pickle(out.pickle(PASS), PASS).id == out.id
    inbound = vz.InboundGroupSession(out.session_key)
    assert vz.InboundGroupSession.from_pickle(inbound.pickle(PASS), PASS).id == inbound.id


# ------------------------------------------------------------------ golden libolm pickles


def test_libolm_account_pickle_keeps_identity():
    account = vz.Account.from_pickle(FIXTURES["account"]["pickle"].encode(), PASS)
    assert account.identity_keys == FIXTURES["account"]["identity_keys"]
    assert account.sign("hello") == FIXTURES["account"]["signature_of_hello"]


def test_libolm_olm_session_pickle_continues_conversation():
    data = FIXTURES["olm_session"]
    session = vz.Session.from_pickle(data["pickle"].encode(), PASS)
    assert session.id == data["session_id"]
    msg_cls = vz.OlmPreKeyMessage if data["next_message"]["type"] == 0 else vz.OlmMessage
    assert session.decrypt(msg_cls(data["next_message"]["body"])) == data["next_plaintext"]


def test_libolm_inbound_group_session_pickle_keeps_history():
    data = FIXTURES["megolm_inbound"]
    session = vz.InboundGroupSession.from_pickle(data["pickle"].encode(), PASS)
    assert session.id == data["session_id"]
    for key in ("before", "after"):
        assert session.decrypt(data[key]["ciphertext"]) == (data[key]["plaintext"], data[key]["index"])


def test_libolm_outbound_group_session_pickle_is_rejected():
    with pytest.raises(vz.OlmGroupSessionError):
        vz.OutboundGroupSession.from_pickle(FIXTURES["megolm_outbound"]["pickle"].encode(), PASS)


# ------------------------------------------------------------------ crypto.db migration


def _seed_libolm_store(db_path: Path, account_id: str) -> None:
    """A mautrix 0.21 crypto.db as python-olm left it (schema created by mautrix itself)."""
    vz.install()
    async def create_schema():
        from mautrix.crypto.store.asyncpg import PgCryptoStore
        from mautrix.util.async_db import Database
        db = Database.create(f"sqlite:///{db_path}", upgrade_table=PgCryptoStore.upgrade_table)
        await db.start()
        await db.stop()
    asyncio.run(create_schema())
    import sqlite3
    with sqlite3.connect(db_path) as conn:
        conn.execute("INSERT INTO crypto_account (account_id, device_id, shared, sync_token, account) "
                     "VALUES (?, 'HERMESDEV', 1, '', ?)", (account_id, FIXTURES["account"]["pickle"].encode()))
        olm_session = FIXTURES["olm_session"]
        conn.execute("INSERT INTO crypto_olm_session (account_id, session_id, sender_key, session, created_at, "
                     "last_encrypted, last_decrypted) VALUES (?, ?, ?, ?, ?, ?, ?)",
                     (account_id, olm_session["session_id"], olm_session["peer_curve25519"],
                      olm_session["pickle"].encode(), _TS, _TS, _TS))
        inbound = FIXTURES["megolm_inbound"]
        conn.execute("INSERT INTO crypto_megolm_inbound_session (account_id, session_id, sender_key, signing_key, "
                     "room_id, session, forwarding_chains) VALUES (?, ?, ?, ?, '!room:example.org', ?, '')",
                     (account_id, inbound["session_id"], inbound["sender_curve25519"], inbound["sender_ed25519"],
                      inbound["pickle"].encode()))
        outbound = FIXTURES["megolm_outbound"]
        conn.execute("INSERT INTO crypto_megolm_outbound_session (account_id, room_id, session_id, session, shared, "
                     "max_messages, message_count, max_age, created_at, last_used) VALUES "
                     "(?, '!room:example.org', ?, ?, 1, 100, 1, 604800000, ?, ?)",
                     (account_id, outbound["session_id"], outbound["pickle"].encode(), _TS, _TS))


def _with_store(db_path: Path, use):
    """Run ``use(db)`` on the store through mautrix's own database layer."""
    async def run():
        from mautrix.crypto.store.asyncpg import PgCryptoStore
        from mautrix.util.async_db import Database
        db = Database.create(f"sqlite:///{db_path}", upgrade_table=PgCryptoStore.upgrade_table)
        await db.start()
        try:
            return await use(db)
        finally:
            await db.stop()
    return asyncio.run(run())


def _rows(db_path: Path) -> dict:
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(db_path)) as conn:
        return {table: conn.execute(f"SELECT {column} FROM {table}").fetchall() for table, column in (
            ("crypto_account", "account"), ("crypto_olm_session", "session"),
            ("crypto_megolm_inbound_session", "session"), ("crypto_megolm_outbound_session", "session"))}


@pytest.mark.parametrize("keys", [(PASS,), ("current-key", PASS)], ids=["current-key", "older-key"])
def test_crypto_store_migration_backs_up_and_preserves_keys(tmp_path, keys):
    pytest.importorskip("mautrix")
    pytest.importorskip("aiosqlite")
    from plugins.platforms.matrix import crypto_migration

    vz.install()
    from mautrix.crypto.store.asyncpg import PgCryptoStore
    from mautrix.types import IdentityKey, RoomID, SessionID

    account_id = "@hermes:example.org"
    db_path = tmp_path / "crypto 100%.db"  # a home may hold characters a file: URI must escape
    _seed_libolm_store(db_path, account_id)
    before = _rows(db_path)

    backup = crypto_migration.backup_if_libolm_store(db_path, account_id, keys)
    assert backup is not None
    # Restoring message-by-message keys would encrypt with ones the recipients already used.
    assert _rows(backup) == {**before, "crypto_olm_session": [], "crypto_megolm_outbound_session": []}
    assert _rows(db_path) == before

    async def migrate_and_use(db):
        report = await crypto_migration.migrate_store_to_vodozemac(db, account_id, keys)
        store = PgCryptoStore(account_id=account_id, pickle_key=keys[0], db=db)
        await store.open()
        return (report, await store.get_account(),
                await store.get_group_session(
                    RoomID("!room:example.org"), SessionID(FIXTURES["megolm_inbound"]["session_id"])),
                await store.get_sessions(IdentityKey(FIXTURES["olm_session"]["peer_curve25519"])),
                await store.get_outbound_group_session(RoomID("!room:example.org")))

    report, account, inbound, sessions, outbound = _with_store(db_path, migrate_and_use)
    assert report == crypto_migration.MigrationReport(True, 1, 1, 1, 0)
    assert account.identity_keys == FIXTURES["account"]["identity_keys"]
    for key in ("before", "after"):
        data = FIXTURES["megolm_inbound"][key]
        assert inbound.decrypt(data["ciphertext"]) == (data["plaintext"], data["index"])
    assert len(sessions) == 1 and sessions[0].id == FIXTURES["olm_session"]["session_id"]
    assert outbound is None  # rotated: mautrix creates and shares a new one on the next send
    # Second start: nothing left to back up.
    assert crypto_migration.backup_if_libolm_store(db_path, account_id, keys) is None


def test_failed_migration_leaves_the_libolm_store_untouched(tmp_path, monkeypatch):
    """A half-converted store is readable by neither library as a whole."""
    pytest.importorskip("mautrix")
    pytest.importorskip("aiosqlite")
    import vodozemac
    from plugins.platforms.matrix import crypto_migration

    db_path = tmp_path / "crypto.db"
    _seed_libolm_store(db_path, "@hermes:example.org")
    before = _rows(db_path)

    real_account = vodozemac.Account

    class _Account:  # the account is saved last: everything before it is already written
        @staticmethod
        def from_libolm_pickle(*args):
            real_account.from_libolm_pickle(*args)
            return types.SimpleNamespace(pickle=lambda _key: 1 / 0)

    monkeypatch.setattr(vodozemac, "Account", _Account)
    with pytest.raises(ZeroDivisionError):
        _with_store(db_path, lambda db: crypto_migration.migrate_store_to_vodozemac(
            db, "@hermes:example.org", (PASS,)))
    assert _rows(db_path) == before


@pytest.mark.parametrize("failing", ["open", "migrate"])
def test_a_failed_connect_leaves_the_libolm_store_and_no_backup(tmp_path, monkeypatch, failing):
    """Any failure before the store is converted: a retry would write another copy of the private keys."""
    pytest.importorskip("mautrix")
    pytest.importorskip("aiosqlite")
    import sqlite3
    import threading
    from contextlib import closing
    from unittest.mock import AsyncMock, MagicMock

    from gateway.config import PlatformConfig
    from plugins.platforms.matrix import adapter as matrix_adapter, crypto_backend, crypto_migration

    monkeypatch.setattr(crypto_backend, "_selected", None)
    monkeypatch.delenv(crypto_backend.ENV_VAR, raising=False)
    bot = matrix_adapter.MatrixAdapter(PlatformConfig(enabled=True, token="syt_test", extra={
        "homeserver": "https://matrix.example.org", "user_id": "@hermes:example.org", "e2ee_mode": "required"}))
    bot._store_dir = tmp_path
    db_path = tmp_path / "crypto.db"
    _seed_libolm_store(db_path, "@hermes:example.org")

    def account() -> list:
        with closing(sqlite3.connect(db_path)) as conn:
            return conn.execute("SELECT device_id, account FROM crypto_account").fetchall()

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("UPDATE crypto_account SET device_id=''")  # a store from before device IDs were kept
        conn.commit()
    before = account()
    copied_on: list[threading.Thread] = []
    create = crypto_migration._create_private_file
    monkeypatch.setattr(crypto_migration, "_create_private_file",
                        lambda path: (copied_on.append(threading.current_thread()), create(path))[1])
    failure = AsyncMock(side_effect=OSError("disk full"))
    if failing == "open":
        vz.install()
        from mautrix.crypto.store.asyncpg import PgCryptoStore
        monkeypatch.setattr(PgCryptoStore, "open", failure)
    else:
        from plugins.platforms.matrix import crypto_store
        monkeypatch.setattr(crypto_store, "migrate_store_to_vodozemac", failure)
    api = MagicMock(session=MagicMock(close=AsyncMock()))
    assert asyncio.run(bot._connect_setup_e2ee(MagicMock(device_id="HERMESDEV"), api, MagicMock())) is False
    failure.assert_awaited_once()
    assert account() == before
    assert not list(tmp_path.glob("*backup*"))
    # The copy can be large: made on the event loop, it would stall every other adapter.
    assert copied_on and copied_on[0] is not threading.main_thread()


@pytest.mark.parametrize("cancelled_during", ["copy", "commit"])
def test_a_cancelled_connect_keeps_only_a_backup_it_needs(tmp_path, monkeypatch, cancelled_during):
    """The gateway cancels a slow connect, but neither the copying thread nor a queued commit stops."""
    pytest.importorskip("mautrix")
    pytest.importorskip("aiosqlite")
    import threading
    from unittest.mock import AsyncMock

    from plugins.platforms.matrix import crypto_backend, crypto_migration, crypto_store

    vz.install()
    monkeypatch.setattr(crypto_backend, "_selected", crypto_backend.VODOZEMAC)
    db_path = tmp_path / "crypto.db"
    _seed_libolm_store(db_path, "@hermes:example.org")
    copying, release = threading.Event(), threading.Event()

    def slow_backup(*args):
        copying.set()
        release.wait(30)
        return crypto_migration.backup_if_libolm_store(*args)

    async def committed_then_cancelled(*args):
        await crypto_migration.migrate_store_to_vodozemac(*args)
        raise asyncio.CancelledError

    async def connect():
        opening = asyncio.ensure_future(crypto_store.open_crypto_store(
            db_path, "@hermes:example.org", "HERMESDEV", "HERMESDEV",
            reset_if_device_changed=AsyncMock(return_value=False), repickle_legacy_account=AsyncMock()))
        if cancelled_during == "copy":
            await asyncio.to_thread(copying.wait, 30)
            opening.cancel()
        with pytest.raises(asyncio.CancelledError):
            await opening
        release.set()  # and the loop shuts down now, as a one-off cron delivery's does

    if cancelled_during == "copy":
        monkeypatch.setattr(crypto_store, "backup_if_libolm_store", slow_backup)
    else:
        monkeypatch.setattr(crypto_store, "migrate_store_to_vodozemac", committed_then_cancelled)
    asyncio.run(connect())
    converted = not crypto_migration.holds_libolm_account(db_path, "@hermes:example.org", (PASS,))
    assert converted is (cancelled_during == "commit")
    assert len(list(tmp_path.glob("*backup*"))) == int(converted)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("path", ["/home/u/crypto.db", "data/crypto.db", "/a%20b/crypto.db", "/a#b/crypto.db"])
def test_the_store_path_is_the_one_mautrix_hands_sqlite(path):
    pytest.importorskip("mautrix")
    pytest.importorskip("aiosqlite")
    vz.install()
    from mautrix.crypto.store.asyncpg import PgCryptoStore
    from mautrix.util.async_db import Database
    from plugins.platforms.matrix.crypto_store import _opened_path

    url = f"sqlite:///{path}"
    db = Database.create(url, upgrade_table=PgCryptoStore.upgrade_table)
    assert str(_opened_path(url)) == os.path.realpath(db._path)


@pytest.mark.parametrize("home", ["a%20b", "a#b"])
def test_the_backup_follows_the_store_mautrix_opens(tmp_path, monkeypatch, home):
    """mautrix decodes the path in its database URL; looking at the literal one skipped the conversion."""
    pytest.importorskip("mautrix")
    pytest.importorskip("aiosqlite")
    from unittest.mock import AsyncMock

    from plugins.platforms.matrix import crypto_backend, crypto_migration, crypto_store

    monkeypatch.setattr(crypto_backend, "_selected", crypto_backend.VODOZEMAC)
    named = tmp_path / home / "crypto.db"
    real = tmp_path / {"a%20b": "a b/crypto.db", "a#b": "a"}[home]
    named.parent.mkdir()
    real.parent.mkdir(exist_ok=True)
    _seed_libolm_store(real, "@hermes:example.org")

    async def connect():
        db, _store = await crypto_store.open_crypto_store(
            named, "@hermes:example.org", "HERMESDEV", "HERMESDEV",
            reset_if_device_changed=AsyncMock(return_value=False), repickle_legacy_account=AsyncMock())
        await db.stop()

    asyncio.run(connect())
    assert not crypto_migration.holds_libolm_account(real, "@hermes:example.org", (PASS,))
    assert len(list(real.parent.glob("*backup*"))) == 1


def test_accounts_that_cannot_migrate_write_no_backup(tmp_path):
    """Another user's leftover account, or one no key opens, made every start write a new key copy."""
    pytest.importorskip("mautrix")
    pytest.importorskip("aiosqlite")
    from plugins.platforms.matrix import crypto_migration

    db_path = tmp_path / "crypto.db"
    _seed_libolm_store(db_path, "@old-bot:example.org")
    assert crypto_migration.backup_if_libolm_store(db_path, "@hermes:example.org", (PASS,)) is None
    assert crypto_migration.backup_if_libolm_store(db_path, "@old-bot:example.org", ("wrong",)) is None
    assert not list(tmp_path.glob("*backup*"))


# ------------------------------------------------------------------ backend selection


def test_select_backend_prefers_vodozemac(monkeypatch):
    from plugins.platforms.matrix import crypto_backend
    monkeypatch.setattr(crypto_backend, "_selected", None)
    monkeypatch.delenv(crypto_backend.ENV_VAR, raising=False)
    if "olm" in sys.modules and sys.modules["olm"] is not vz:
        pytest.skip("real python-olm already imported in this process")
    assert crypto_backend.select_backend() == crypto_backend.VODOZEMAC
    assert sys.modules["olm"] is vz
    assert sys.modules["_libolm"].ffi is None
    assert crypto_backend.select_backend() == crypto_backend.VODOZEMAC  # idempotent


def _fresh_backend(monkeypatch, requested: str | None, *, vodozemac: bool, python_olm: bool):
    """crypto_backend in a state where only the given implementations are importable."""
    import importlib.util
    from plugins.platforms.matrix import crypto_backend
    monkeypatch.setattr(crypto_backend, "_selected", None)
    if requested is None:
        monkeypatch.delenv(crypto_backend.ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(crypto_backend.ENV_VAR, requested)
    monkeypatch.delitem(sys.modules, "olm", raising=False)
    monkeypatch.delitem(sys.modules, "_libolm", raising=False)
    real_find_spec = importlib.util.find_spec
    present = {"vodozemac": vodozemac, "olm": python_olm}
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: (
        (real_find_spec("json") if present[name] else None) if name in present else real_find_spec(name, *a)))
    return crypto_backend


def test_explicit_vodozemac_never_falls_back_to_libolm(monkeypatch):
    backend = _fresh_backend(monkeypatch, "vodozemac", vodozemac=False, python_olm=True)
    assert backend.select_backend() == backend.NONE
    assert "olm" not in sys.modules


def test_explicit_libolm_never_installs_the_vodozemac_layer(monkeypatch):
    backend = _fresh_backend(monkeypatch, "libolm", vodozemac=True, python_olm=True)
    assert backend.select_backend() == backend.LIBOLM
    assert backend.e2ee_extra() == "matrix-libolm"  # what connect, setup and update install
    assert "pip install mautrix python-olm" in backend.install_command()
    assert "olm" not in sys.modules  # the real python-olm is imported by mautrix later, not us


def test_auto_falls_back_to_libolm_only_without_vodozemac(monkeypatch):
    backend = _fresh_backend(monkeypatch, None, vodozemac=False, python_olm=True)
    assert backend.select_backend() == backend.LIBOLM
    backend = _fresh_backend(monkeypatch, "auto", vodozemac=False, python_olm=False)
    assert backend.select_backend() == backend.NONE


def test_a_vodozemac_that_does_not_load_leaves_plain_matrix_running(monkeypatch):
    """Optional mode and encrypted media reach the selection; it must report, not raise."""
    import plugins.platforms.matrix as package

    backend = _fresh_backend(monkeypatch, None, vodozemac=True, python_olm=False)
    monkeypatch.delattr(package, "olm_vodozemac")
    monkeypatch.delitem(sys.modules, "plugins.platforms.matrix.olm_vodozemac")
    monkeypatch.setitem(sys.modules, "vodozemac", None)  # importing it raises ImportError
    assert backend.select_backend() == backend.NONE


def test_importing_the_adapter_loads_no_crypto():
    """Plain Matrix must not depend on a native library it never uses."""
    code = "import sys, plugins.platforms.matrix.adapter; sys.exit('vodozemac' in sys.modules or 'olm' in sys.modules)"
    root = Path(__file__).resolve().parents[2]
    proc = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr


def test_unknown_backend_selects_nothing(monkeypatch):
    backend = _fresh_backend(monkeypatch, "olm-please", vodozemac=True, python_olm=True)
    assert backend.select_backend() == backend.NONE
    assert "olm" not in sys.modules


# ------------------------------------------------------------------ fail-closed store handling


def test_backup_failure_raises_and_leaves_no_partial_copy(tmp_path, monkeypatch):
    pytest.importorskip("mautrix")
    pytest.importorskip("aiosqlite")
    from plugins.platforms.matrix import crypto_migration

    db_path = tmp_path / "crypto.db"
    _seed_libolm_store(db_path, "@hermes:example.org")

    import sqlite3

    class _FailingBackup:  # a connection whose copy fails mid-way (disk full, I/O error)
        def __init__(self, conn):
            self._conn = conn

        def __getattr__(self, name):
            return getattr(self._conn, name)

        def backup(self, target, *args, **kwargs):
            raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(crypto_migration, "sqlite3", types.SimpleNamespace(
        connect=lambda *a, **k: _FailingBackup(sqlite3.connect(*a, **k)), Error=sqlite3.Error))
    with pytest.raises(crypto_migration.CryptoStoreBackupError):
        crypto_migration.backup_if_libolm_store(db_path, "@hermes:example.org", (PASS,))
    assert not list(tmp_path.glob("*backup*"))


@pytest.mark.platforms("posix")  # Windows files take the folder's ACL, as crypto.db itself does
def test_backup_is_never_world_readable_even_with_open_umask(tmp_path):
    pytest.importorskip("mautrix")
    pytest.importorskip("aiosqlite")
    from plugins.platforms.matrix import crypto_migration

    db_path = tmp_path / "crypto.db"
    _seed_libolm_store(db_path, "@hermes:example.org")
    old = os.umask(0)
    try:
        first = crypto_migration.backup_if_libolm_store(db_path, "@hermes:example.org", (PASS,))
        second = crypto_migration.backup_if_libolm_store(db_path, "@hermes:example.org", (PASS,))  # same second: no clobber
    finally:
        os.umask(old)
    assert first is not None and second is not None and first != second
    for backup in (first, second):
        assert stat.S_IMODE(os.stat(backup).st_mode) == 0o600


def test_first_prekey_plaintext_expires(monkeypatch):
    monkeypatch.setattr(vz, "_first_plaintext", type(vz._first_plaintext)())
    clock = [1000.0]
    monkeypatch.setattr(vz.time, "monotonic", lambda: clock[0])
    vz._remember_first_plaintext("sid", b"ct", b"room key")
    clock[0] += vz._FIRST_PLAINTEXT_TTL + 1
    assert vz._take_first_plaintext("sid", b"ct") is None
    vz._remember_first_plaintext("sid", b"ct", b"room key")
    assert vz._take_first_plaintext("sid", b"ct") == b"room key"
    assert vz._take_first_plaintext("sid", b"ct") is None  # one-shot


# ------------------------------------------------------------------ interop with real libolm


def test_interop_with_real_python_olm_if_installed():
    """Byte-level interop vs libolm. Runs in a subprocess so the real `olm` package never meets
    the vodozemac backend registered as `olm` here; skipped when python-olm is not installed
    (e.g. `uv run --with python-olm==3.2.16 pytest ...` to enable)."""
    script = Path(__file__).parent / "matrix_olm_interop_check.py"
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120,
                          check=False)
    if proc.returncode == 77:
        pytest.skip(proc.stdout.strip() or "python-olm not installed")
    assert proc.returncode == 0, proc.stdout + proc.stderr
