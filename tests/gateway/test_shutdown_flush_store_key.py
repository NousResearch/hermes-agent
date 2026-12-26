"""A shutdown flush must replay on the next boot when a platform overrides per-user isolation (#136189).

``_pending_messages`` slots are keyed by the adapter's own isolation flags
(``PlatformConfig.extra``), while ``SessionStore`` routes by the gateway-wide
``group_sessions_per_user`` / ``thread_sessions_per_user``. Boot recovery resolves a payload's
key through the store only, so a flush written under the adapter key stranded in
``pending_messages/`` with a "Cannot recover pending message" warning on every boot.

Both tests drive the real shutdown entry points (``adapter.cancel_background_tasks()``,
``runner.stop()``) and the real boot pass (``recover_gateway_pending``) against a real store.
"""

import sqlite3
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionEntry, SessionStore
from gateway.session_display import HIDDEN, PLUGIN_DISPLAY_METADATA
from gateway.shutdown_flush import recover_gateway_pending
from session_rules.machinery_kind import PLUGIN_NOTICE_METADATA_KEY
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_session
from tests.gateway.restart_test_helpers import make_restart_runner, make_restart_source

# Same thread, two keys: the platform keys threads per user, the store shares them.
ADAPTER_KEY = "agent:main:telegram:group:900:900:u1"
STORE_KEY = "agent:main:telegram:group:900:900"


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    return root


def _event(text: str) -> MessageEvent:
    return MessageEvent(text=text, message_type=MessageType.TEXT, message_id=text,
                        source=make_restart_source(chat_id="900", chat_type="group", thread_id="900"))


def _plugin_event(text: str, *, hidden: bool) -> MessageEvent:
    """An internal plugin injection as the standalone host builds it, with or without the hidden opt-in."""
    metadata = {"hermes_plugin_injection": True, "hermes_plugin_id": "p"}
    if hidden:
        metadata[PLUGIN_DISPLAY_METADATA] = HIDDEN
    event = _event(text)
    event.internal = True
    event.metadata = metadata
    return event


def _next_boot_rows(root, routed_key: str):
    """Recover the spool the way the next boot does; return the session's full transcript rows."""
    store = _boot_store(root, routed_key)
    recover_gateway_pending(SimpleNamespace(config=store.config, session_store=store))
    return transcript_rows(store._persistence_for_key(routed_key), "sid-900")


def _boot_store(root, routed_key: str):
    """A store as a boot loads it: one routed session at *routed_key* with its durable row."""
    with patch("gateway.session.SessionStore._ensure_loaded"):
        store = SessionStore(sessions_dir=root / "sessions", config=GatewayConfig())
    store._loaded = True
    now = datetime.now()
    store._entries[routed_key] = SessionEntry(
        session_key=routed_key, session_id="sid-900", created_at=now, updated_at=now,
        origin=make_restart_source(chat_id="900", chat_type="group", thread_id="900"),
        platform=Platform.TELEGRAM, chat_type="group",
    )
    return store


def _wire(root, routed_key: str):
    """Runner + adapter whose thread isolation disagrees with the store, one session at *routed_key*."""
    runner, adapter = make_restart_runner()
    store = _boot_store(root, routed_key)
    runner.session_store = store
    adapter.set_session_store(store)
    adapter.config.extra["thread_sessions_per_user"] = True
    seed_session(store._persistence_for_key(routed_key), "sid-900", "telegram", session_key=routed_key)
    return runner, adapter, store


def _next_boot(root, routed_key: str):
    """Recover the spool the way the next boot does; return the count and the session's rows."""
    store = _boot_store(root, routed_key)
    recovered = recover_gateway_pending(SimpleNamespace(config=store.config, session_store=store))
    rows = [m["content"] for m in transcript_rows(store._persistence_for_key(routed_key), "sid-900")]
    return recovered, rows


@pytest.mark.asyncio
@pytest.mark.parametrize("routed_key", [STORE_KEY, ADAPTER_KEY], ids=["store-key", "slot-key-only"])
async def test_adapter_shutdown_flush_replays_into_the_routed_session(home, routed_key):
    """A slot key the store cannot land falls back to the store's key; one it knows stays put."""
    _runner, adapter, store = _wire(home, routed_key)
    assert adapter._event_session_key(_event("x")) == ADAPTER_KEY
    assert store._generate_session_key(_event("x").source) == STORE_KEY
    adapter._pending_messages[ADAPTER_KEY] = _event("queued while busy")

    await adapter.cancel_background_tasks()

    assert _next_boot(home, routed_key) == (1, ["queued while busy"])
    assert not list(home.glob("pending_messages/*.json"))


@pytest.mark.asyncio
async def test_runner_shutdown_flush_replays_queue_head_and_fifo_tail(home):
    """``runner.stop()`` flushes the adapter-keyed queue head and FIFO tail; both replay in order."""
    runner, _adapter, _store = _wire(home, STORE_KEY)
    runner._pending_messages[ADAPTER_KEY] = _event("head")
    runner._session_state(ADAPTER_KEY).conversation.queued_events.append(_event("tail"))

    with patch("gateway.status.remove_pid_file"), patch("gateway.status.publish_runtime_status"):
        await runner.stop()

    assert _next_boot(home, STORE_KEY) == (2, ["head", "tail"])
    assert not list(home.glob("pending_messages/*.json"))


def _seed_slot(adapter, runner, where: str, event: MessageEvent) -> None:
    if where == "adapter-slot":
        adapter._pending_messages[ADAPTER_KEY] = event
    else:
        runner._session_state(ADAPTER_KEY).conversation.queued_events.append(event)


async def _shutdown(adapter, runner, where: str) -> None:
    if where == "adapter-slot":
        await adapter.cancel_background_tasks()
    else:
        with patch("gateway.status.remove_pid_file"), patch("gateway.status.publish_runtime_status"):
            await runner.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["adapter-slot", "runner-fifo-tail"])
async def test_hidden_plugin_notice_recovers_as_a_hidden_marked_row(home, where):
    """A hidden plugin notice spooled at shutdown comes back as machinery, not a visible user bubble."""
    runner, adapter, _store = _wire(home, STORE_KEY)
    _seed_slot(adapter, runner, where, _plugin_event("plugin says hi", hidden=True))

    await _shutdown(adapter, runner, where)

    [row] = _next_boot_rows(home, STORE_KEY)
    assert (row["role"], row["content"], row["display_kind"]) == ("user", "plugin says hi", HIDDEN)
    assert row["display_metadata"] == {PLUGIN_NOTICE_METADATA_KEY: True}


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["adapter-slot", "runner-fifo-tail"])
async def test_plain_plugin_event_recovers_as_an_ordinary_user_row(home, where):
    """A plugin event without the hidden opt-in keeps today's visible, unmarked recovery."""
    runner, adapter, _store = _wire(home, STORE_KEY)
    _seed_slot(adapter, runner, where, _plugin_event("plugin says hi", hidden=False))

    await _shutdown(adapter, runner, where)

    [row] = _next_boot_rows(home, STORE_KEY)
    assert (row["role"], row["content"]) == ("user", "plugin says hi")
    assert not row["display_kind"]
    assert not row["display_metadata"]


@pytest.mark.asyncio
async def test_failed_slot_key_lookup_keeps_the_spool_instead_of_falling_back(home, monkeypatch):
    """A transient error on the authoritative slot-key lookup is not a miss: no other session gets the row."""
    _runner, adapter, _store = _wire(home, ADAPTER_KEY)
    adapter._pending_messages[ADAPTER_KEY] = _event("queued while busy")
    await adapter.cancel_background_tasks()

    boot = _boot_store(home, ADAPTER_KEY)
    now = datetime.now()
    boot._entries[STORE_KEY] = SessionEntry(
        session_key=STORE_KEY, session_id="sid-other", created_at=now, updated_at=now,
        origin=make_restart_source(chat_id="900", chat_type="group", thread_id="900"),
        platform=Platform.TELEGRAM, chat_type="group",
    )
    db = boot._persistence_for_key(STORE_KEY)
    seed_session(db, "sid-other", "telegram", session_key=STORE_KEY)
    peek = boot.peek_session_id

    def flaky_peek(key):
        if key == ADAPTER_KEY:
            raise sqlite3.OperationalError("database is locked")
        return peek(key)

    monkeypatch.setattr(boot, "peek_session_id", flaky_peek)
    assert recover_gateway_pending(SimpleNamespace(config=boot.config, session_store=boot)) == 0
    assert transcript_rows(db, "sid-other") == []
    assert len(list(home.glob("pending_messages/*.json"))) == 1

    monkeypatch.setattr(boot, "peek_session_id", peek)
    assert _next_boot(home, ADAPTER_KEY) == (1, ["queued while busy"])


@pytest.mark.asyncio
async def test_failed_durable_row_lookup_keeps_the_spool_instead_of_falling_back(home, monkeypatch):
    """With the slot key pruned from the routing map, an error reading its durable row is not a miss either."""
    _runner, adapter, _store = _wire(home, ADAPTER_KEY)
    adapter._pending_messages[ADAPTER_KEY] = _event("queued while busy")
    await adapter.cancel_background_tasks()

    boot = _boot_store(home, ADAPTER_KEY)
    now = datetime.now()
    del boot._entries[ADAPTER_KEY]  # pruned: only the slot key's durable row still names sid-900
    boot._entries[STORE_KEY] = SessionEntry(
        session_key=STORE_KEY, session_id="sid-other", created_at=now, updated_at=now,
        origin=make_restart_source(chat_id="900", chat_type="group", thread_id="900"),
        platform=Platform.TELEGRAM, chat_type="group",
    )
    db = boot._persistence_for_key(STORE_KEY)
    seed_session(db, "sid-other", "telegram", session_key=STORE_KEY)
    slot_store = boot._persistence_for_key(ADAPTER_KEY)
    assert slot_store is not None
    routing = slot_store.routing
    latest = routing.latest_session_for_peer

    def flaky_latest(**kwargs):
        if kwargs.get("session_key") == ADAPTER_KEY:
            raise sqlite3.OperationalError("database is locked")
        return latest(**kwargs)

    monkeypatch.setattr(routing, "latest_session_for_peer", flaky_latest)
    assert recover_gateway_pending(SimpleNamespace(config=boot.config, session_store=boot)) == 0
    assert transcript_rows(db, "sid-other") == []
    assert len(list(home.glob("pending_messages/*.json"))) == 1

    monkeypatch.setattr(routing, "latest_session_for_peer", latest)
    assert recover_gateway_pending(SimpleNamespace(config=boot.config, session_store=boot)) == 1
    assert [m["content"] for m in transcript_rows(db, "sid-900")] == ["queued while busy"]
    assert transcript_rows(db, "sid-other") == []
