"""Regression tests for exact durable active-turn restart recovery.

A long-running gateway turn can outlive the legacy 120-second
``updated_at`` crash heuristic.  These tests require an exact persisted
marker, compare-and-swap cleanup, and promotion into the existing
``resume_pending`` recovery path after an unclean exit.
"""

import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner
from gateway.session import SessionEntry, SessionSource, SessionStore


ACTIVE_TURN_MAX_AGE_SECONDS = 60 * 60


def _make_source(chat_id: str = "active-turn-chat") -> SessionSource:
    return SessionSource(
        platform=Platform.DISCORD,
        chat_id=chat_id,
        user_id="user-1",
        chat_type="channel",
        thread_id="thread-1",
    )


def _make_store(tmp_path) -> SessionStore:
    store = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    # Exercise the legacy JSON fallback deterministically.  ``_save_entry``
    # must still persist correctly when state.db is unavailable.
    store._db = None
    return store


def _make_db_store(tmp_path) -> SessionStore:
    sessions_dir = tmp_path / "sessions"
    return SessionStore(sessions_dir=sessions_dir, config=GatewayConfig())


def _close_store_handles(store: SessionStore) -> None:
    assert store.persistence is not None
    store.close_all_db_handles()


def _entry_for(store: SessionStore, source: SessionSource) -> SessionEntry:
    key = store._generate_session_key(source)
    with store._lock:
        store._ensure_loaded_locked()
        return store._entries[key]


def test_active_turn_fields_round_trip_and_legacy_payload_defaults(tmp_path):
    store = _make_store(tmp_path)
    source = _make_source()
    entry = store.get_or_create_session(source)

    token = store.mark_turn_active(entry.session_key)
    assert token

    payload = _entry_for(store, source).to_dict()
    assert payload["active_turn_token"] == token
    assert payload["active_turn_started_at"] is not None

    restored = SessionEntry.from_dict(payload)
    assert restored.active_turn_token == token
    assert restored.active_turn_started_at is not None

    payload.pop("active_turn_token")
    payload.pop("active_turn_started_at")
    legacy = SessionEntry.from_dict(payload)
    assert legacy.active_turn_token is None
    assert legacy.active_turn_started_at is None

    payload["active_turn_token"] = {"invalid": "not-a-token"}
    payload["active_turn_started_at"] = datetime.now().isoformat()
    corrupt = SessionEntry.from_dict(payload)
    assert corrupt.active_turn_token is None
    assert corrupt.active_turn_started_at is None


def test_mark_refreshes_updated_at_for_legacy_upgrade_fallback(tmp_path):
    store = _make_store(tmp_path)
    source = _make_source()
    entry = store.get_or_create_session(source)
    old_updated_at = datetime.now() - timedelta(hours=2)
    with store._lock:
        store._entries[entry.session_key].updated_at = old_updated_at

    token = store.mark_turn_active(entry.session_key)

    assert token is not None
    assert _entry_for(store, source).updated_at > old_updated_at


def test_active_turn_clear_is_compare_and_swap(tmp_path):
    store = _make_store(tmp_path)
    source = _make_source()
    entry = store.get_or_create_session(source)

    first = store.mark_turn_active(entry.session_key)
    second = store.mark_turn_active(entry.session_key)
    assert first is not None
    assert second is not None
    assert first != second

    assert store.clear_turn_active(entry.session_key, first) is False
    assert _entry_for(store, source).active_turn_token == second

    assert store.clear_turn_active(entry.session_key, second) is True
    current = _entry_for(store, source)
    assert current.active_turn_token is None
    assert current.active_turn_started_at is None


def test_failed_mark_persistence_does_not_leak_marker_into_later_save(tmp_path):
    store = _make_store(tmp_path)
    source = _make_source()
    entry = store.get_or_create_session(source)
    real_save_entry = store._save_entry
    store._save_entry = MagicMock(side_effect=OSError("disk unavailable"))

    with pytest.raises(OSError, match="disk unavailable"):
        store.mark_turn_active(entry.session_key)

    current = _entry_for(store, source)
    assert current.active_turn_token is None
    assert current.active_turn_started_at is None

    # A later unrelated save must not make the failed marker durable.
    store._save_entry = real_save_entry
    with store._lock:
        store._entries[entry.session_key].updated_at = datetime.now()
        store._save()

    reloaded = _make_store(tmp_path)
    assert reloaded.recover_interrupted_turns() == 0
    assert _entry_for(reloaded, source).active_turn_token is None


def test_failed_clear_persistence_keeps_token_retryable_and_durable_clear_wins(tmp_path):
    store = _make_store(tmp_path)
    source = _make_source()
    entry = store.get_or_create_session(source)
    token = store.mark_turn_active(entry.session_key)
    assert token is not None

    real_save_entry = store._save_entry
    store._save_entry = MagicMock(side_effect=OSError("disk unavailable"))

    with pytest.raises(OSError, match="disk unavailable"):
        store.clear_turn_active(entry.session_key, token)

    current = _entry_for(store, source)
    assert current.active_turn_token == token
    assert current.active_turn_started_at is not None

    store._save_entry = real_save_entry
    assert store.clear_turn_active(entry.session_key, token) is True

    reloaded = _make_store(tmp_path)
    persisted = _entry_for(reloaded, source)
    assert persisted.active_turn_token is None
    assert persisted.active_turn_started_at is None


def test_state_db_failure_atomic_marker_round_trip(tmp_path):
    store = _make_db_store(tmp_path)
    source = _make_source("state-db-active-turn")
    entry = store.get_or_create_session(source)
    real_save_entry = store._save_entry

    store._save_entry = MagicMock(side_effect=OSError("state.db unavailable"))
    with pytest.raises(OSError, match="state.db unavailable"):
        store.mark_turn_active(entry.session_key)
    assert _entry_for(store, source).active_turn_token is None

    store._save_entry = real_save_entry
    token = store.mark_turn_active(entry.session_key)
    assert token is not None

    store._save_entry = MagicMock(side_effect=OSError("state.db unavailable"))
    with pytest.raises(OSError, match="state.db unavailable"):
        store.clear_turn_active(entry.session_key, token)
    assert _entry_for(store, source).active_turn_token == token

    store._save_entry = real_save_entry
    assert store.clear_turn_active(entry.session_key, token) is True
    _close_store_handles(store)

    reloaded = _make_db_store(tmp_path)
    assert reloaded.recover_interrupted_turns() == 0
    persisted = _entry_for(reloaded, source)
    assert persisted.active_turn_token is None
    assert persisted.active_turn_started_at is None
    _close_store_handles(reloaded)


def test_state_db_commit_survives_legacy_mirror_failure(tmp_path, monkeypatch):
    store = _make_db_store(tmp_path)
    source = _make_source("state-db-mirror-failure")
    entry = store.get_or_create_session(source)
    routing_store = store._routing_persistence
    assert routing_store is not None
    monkeypatch.setattr(routing_store.routing, "upsert_routing_entry", MagicMock(
        side_effect=OSError("fast upsert unavailable")
    ))
    store._save_sessions_json = MagicMock(
        side_effect=OSError("legacy mirror unavailable")
    )

    token = store.mark_turn_active(entry.session_key)
    assert token is not None
    _close_store_handles(store)

    reloaded = _make_db_store(tmp_path)
    recovered = _entry_for(reloaded, source)
    assert recovered.active_turn_token == token
    _close_store_handles(reloaded)


def test_exact_old_active_turn_recovers_even_when_updated_at_is_stale(tmp_path):
    store = _make_store(tmp_path)
    source = _make_source()
    entry = store.get_or_create_session(source)
    token = store.mark_turn_active(entry.session_key)

    with store._lock:
        current = store._entries[entry.session_key]
        current.updated_at = datetime.now() - timedelta(hours=2)
        current.active_turn_started_at = datetime.now() - timedelta(minutes=10)
        store._save()

    # Prove the marker survives a fresh SessionStore and is not relying on the
    # in-memory object that wrote it.
    reloaded = _make_store(tmp_path)
    assert reloaded.recover_interrupted_turns(
        max_age_seconds=ACTIVE_TURN_MAX_AGE_SECONDS
    ) == 1

    recovered = _entry_for(reloaded, source)
    assert recovered.resume_pending is True
    assert recovered.resume_reason == "restart_interrupted"
    assert recovered.last_resume_marked_at is not None
    assert recovered.last_resume_marked_at > datetime.now() - timedelta(seconds=5)
    assert recovered.active_turn_token is None
    assert recovered.active_turn_started_at is None
    assert token


def test_suspended_active_turn_is_cleared_without_resume(tmp_path):
    store = _make_store(tmp_path)
    source = _make_source()
    entry = store.get_or_create_session(source)
    store.mark_turn_active(entry.session_key)

    with store._lock:
        store._entries[entry.session_key].suspended = True

    assert store.recover_interrupted_turns() == 0
    recovered = _entry_for(store, source)
    assert recovered.suspended is True
    assert recovered.resume_pending is False
    assert recovered.active_turn_token is None
    assert recovered.active_turn_started_at is None


def test_existing_resume_reason_and_freshness_are_preserved(tmp_path):
    store = _make_store(tmp_path)
    source = _make_source()
    entry = store.get_or_create_session(source)
    store.mark_turn_active(entry.session_key)
    original_mark = datetime.now() - timedelta(minutes=2)

    with store._lock:
        current = store._entries[entry.session_key]
        current.resume_pending = True
        current.resume_reason = "shutdown_timeout"
        current.last_resume_marked_at = original_mark

    assert store.recover_interrupted_turns() == 0
    recovered = _entry_for(store, source)
    assert recovered.resume_pending is True
    assert recovered.resume_reason == "shutdown_timeout"
    assert recovered.last_resume_marked_at == original_mark
    assert recovered.active_turn_token is None
    assert recovered.active_turn_started_at is None


def test_ancient_active_marker_is_cleared_without_auto_resume(tmp_path):
    store = _make_store(tmp_path)
    source = _make_source()
    entry = store.get_or_create_session(source)
    store.mark_turn_active(entry.session_key)

    with store._lock:
        current = store._entries[entry.session_key]
        current.active_turn_started_at = datetime.now() - timedelta(hours=2)

    assert store.recover_interrupted_turns(
        max_age_seconds=ACTIVE_TURN_MAX_AGE_SECONDS
    ) == 0
    recovered = _entry_for(store, source)
    assert recovered.resume_pending is False
    assert recovered.active_turn_token is None
    assert recovered.active_turn_started_at is None


def test_clean_startup_discards_orphan_markers_without_resuming(tmp_path):
    store = _make_store(tmp_path)
    source = _make_source()
    entry = store.get_or_create_session(source)
    store.mark_turn_active(entry.session_key)

    assert store.discard_active_turn_markers() == 1

    recovered = _entry_for(store, source)
    assert recovered.resume_pending is False
    assert recovered.active_turn_token is None
    assert recovered.active_turn_started_at is None


@pytest.mark.asyncio
async def test_clean_shutdown_marker_is_not_consumed_when_discard_fails(tmp_path):
    marker = tmp_path / ".clean_shutdown"
    marker.write_text("clean", encoding="utf-8")
    runner = object.__new__(GatewayRunner)
    async_store = MagicMock()
    async_store.discard_active_turn_markers = AsyncMock(
        side_effect=OSError("state store unavailable")
    )

    with patch.object(
        GatewayRunner,
        "async_session_store",
        new_callable=PropertyMock,
        return_value=async_store,
    ):
        with pytest.raises(OSError, match="state store unavailable"):
            await runner._consume_clean_shutdown_marker(marker)

    assert marker.exists()


@pytest.mark.asyncio
async def test_clean_shutdown_marker_is_unlinked_after_durable_discard(tmp_path):
    marker = tmp_path / ".clean_shutdown"
    marker.write_text("clean", encoding="utf-8")
    runner = object.__new__(GatewayRunner)
    async_store = MagicMock()
    async_store.discard_active_turn_markers = AsyncMock(return_value=2)

    with patch.object(
        GatewayRunner,
        "async_session_store",
        new_callable=PropertyMock,
        return_value=async_store,
    ):
        discarded = await runner._consume_clean_shutdown_marker(marker)

    assert discarded == 2
    assert not marker.exists()


@pytest.mark.asyncio
async def test_runner_active_turn_carrier_clears_the_exact_resolved_key():
    runner = object.__new__(GatewayRunner)
    runner.session_store = MagicMock()
    mark_active = AsyncMock(return_value="token-1")
    clear_active = AsyncMock(return_value=True)
    runner._async_session_store = SimpleNamespace(_store=runner.session_store, mark_turn_active=mark_active, clear_turn_active=clear_active)
    event = SimpleNamespace()

    await runner._mark_durable_active_turn(
        cast(Any, event), "resolved-session-key"
    )

    assert event._gateway_active_turn_session_key == "resolved-session-key"
    assert event._gateway_active_turn_token == "token-1"

    await runner._clear_durable_active_turn(cast(Any, event))

    clear_active.assert_awaited_once_with("resolved-session-key", "token-1")
    assert not hasattr(event, "_gateway_active_turn_session_key")
    assert not hasattr(event, "_gateway_active_turn_token")


@pytest.mark.asyncio
async def test_runner_active_turn_clear_is_best_effort():
    runner = object.__new__(GatewayRunner)
    runner.session_store = MagicMock()
    clear_active = AsyncMock(
        side_effect=[OSError("disk unavailable"), True]
    )
    runner._async_session_store = SimpleNamespace(_store=runner.session_store, clear_turn_active=clear_active)
    event = SimpleNamespace(
        _gateway_active_turn_session_key="resolved-session-key",
        _gateway_active_turn_token="token-1",
    )

    await runner._clear_durable_active_turn(cast(Any, event))

    assert clear_active.await_count == 2
    assert not hasattr(event, "_gateway_active_turn_session_key")
    assert not hasattr(event, "_gateway_active_turn_token")


@pytest.mark.asyncio
async def test_runner_active_turn_clear_stops_after_bounded_retries():
    runner = object.__new__(GatewayRunner)
    runner.session_store = MagicMock()
    clear_active = AsyncMock(side_effect=OSError("disk unavailable"))
    runner._async_session_store = SimpleNamespace(_store=runner.session_store, clear_turn_active=clear_active)
    event = SimpleNamespace(
        _gateway_active_turn_session_key="resolved-session-key",
        _gateway_active_turn_token="token-1",
    )

    assert await runner._clear_durable_active_turn(cast(Any, event)) is False

    assert clear_active.await_count == 3
    assert not hasattr(event, "_gateway_active_turn_session_key")
    assert not hasattr(event, "_gateway_active_turn_token")


def _db_runner(tmp_path) -> tuple[GatewayRunner, SessionStore]:
    runner = object.__new__(GatewayRunner)
    runner.session_store = _make_db_store(tmp_path)
    return runner, runner.session_store


def _turn(store: SessionStore, chat_id: str, *, marked: bool, reply: str | None, **prompt: Any) -> SessionSource:
    source = _make_source(chat_id)
    entry = store.get_or_create_session(source)
    if marked:
        store.mark_turn_active(entry.session_key)
    store.append_to_transcript(entry.session_id, {"role": "user", "content": f"question {chat_id}", **prompt})
    if reply is not None:
        store.append_to_transcript(entry.session_id, {"role": "assistant", "content": reply})
    return source


@pytest.mark.asyncio
async def test_unclean_restart_resumes_only_the_turn_left_in_flight(tmp_path):
    """A kill re-arms the marked turn that had no reply yet, never a chat whose turn finished just
    before it (the removed 120 s recency sweep re-answered every recently active chat)."""
    runner, store = _db_runner(tmp_path)
    finished = _turn(store, "finished", marked=False, reply="answered and delivered")
    in_flight = _turn(store, "in-flight", marked=True, reply=None)

    assert await runner._recover_unclean_sessions() == (1, 0)

    assert not _entry_for(store, finished).resume_pending
    resumed = _entry_for(store, in_flight)
    assert (resumed.resume_pending, resumed.resume_reason) == (True, "restart_interrupted")
    _close_store_handles(store)


@pytest.mark.asyncio
async def test_unclean_restart_delivers_a_persisted_unledgered_reply_instead_of_regenerating(tmp_path):
    """Killed after the reply was persisted but before it reached the delivery ledger: the stored
    reply is ledgered for this boot's sweep (marked, it may already be on screen), not resumed."""
    from gateway.delivery_ledger import sweep_recoverable

    runner, store = _db_runner(tmp_path)
    source = _turn(store, "replied", marked=True, reply="the stored answer")

    assert await runner._recover_unclean_sessions() == (0, 1)

    entry = _entry_for(store, source)
    assert (entry.resume_pending, entry.active_turn_token) == (False, None)
    rows = sweep_recoverable(deliverable_platforms={"discord"})
    assert [(r["content"], r["needs_marker"], r["chat_id"], r["thread_id"]) for r in rows] == [
        ("the stored answer", True, "replied", "thread-1")]
    _close_store_handles(store)


_WAKE = {"display_kind": "internal_notification"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("reply", "prompt", "owed"), [
    ("[SILENT]", _WAKE, []),
    ("NO_REPLY", _WAKE, []),
    ("disk is 91% full", {**_WAKE, "display_metadata": {"notification_category": "diagnostic"}}, []),
    ("NO_REPLY", {}, ["⚠️ The model returned only a silence marker for a message that needed a reply. "
                      "Try again or rephrase."]),
    ("NO_REPLY", {"display_metadata": {"reply_expected": False}}, []),
])
async def test_unclean_restart_never_redelivers_a_reply_live_delivery_suppressed(tmp_path, reply, prompt, owed):
    """A crash-left reply is owed exactly what live delivery would have sent: nothing for a silence
    marker on a machinery turn, a muted diagnostic wake or a message the adapter reported as not
    addressed to the bot (and the finished turn is not resumed), the unexpected-silence notice for
    any other human turn, never the raw marker."""
    from gateway.delivery_ledger import sweep_recoverable

    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text("display: {suppress_warning_notifications: true}\n", encoding="utf-8")
    runner, store = _db_runner(tmp_path)
    source = _turn(store, "quiet", marked=True, reply=reply, **prompt)

    assert await runner._recover_unclean_sessions() == (0, len(owed))

    entry = _entry_for(store, source)
    assert (entry.resume_pending, entry.active_turn_token) == (False, None)
    assert [r["content"] for r in sweep_recoverable(deliverable_platforms={"discord"})] == owed
    _close_store_handles(store)


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(time, "tzset"), reason="needs a POSIX process timezone switch")
async def test_turn_marker_start_survives_a_timezone_change_across_the_crash(tmp_path):
    """The dead process's local zone is not the new one's (DST, container vs unit TZ): the marked
    turn still resumes, and the previous turn's answer persisted a minute before it is not re-sent
    (a naive wall-clock marker read in the new zone was 7 h off and dropped the turn as stale)."""
    from gateway.delivery_ledger import sweep_recoverable

    runner, store = _db_runner(tmp_path)
    source = _make_source("tz")
    entry = store.get_or_create_session(source)
    store.append_to_transcript(entry.session_id, {"role": "user", "content": "earlier question"})
    store.append_to_transcript(entry.session_id, {"role": "assistant", "content": "earlier answer",
                                                  "timestamp": time.time() - 60})
    original_tz = os.environ.get("TZ")
    try:
        os.environ["TZ"] = "Etc/GMT+7"  # UTC-7 when the turn starts ...
        time.tzset()
        store.mark_turn_active(entry.session_key)
        os.environ["TZ"] = "UTC"  # ... UTC when the gateway comes back
        time.tzset()
        assert await runner._recover_unclean_sessions() == (1, 0)
    finally:
        if original_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = original_tz
        time.tzset()

    assert _entry_for(store, source).resume_pending is True
    assert sweep_recoverable(deliverable_platforms={"discord"}) == []
    _close_store_handles(store)


@pytest.mark.asyncio
async def test_a_turn_killed_mid_flight_at_every_boot_is_suspended_not_replayed_forever(tmp_path, monkeypatch):
    """#96181: a resumed turn that hangs until the next SIGKILL never reaches shutdown's stuck-loop
    count, so without counting the crash-left marker it was re-armed and replayed at every boot.
    A marker too old for recovery to replay spends no count."""
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    runner, store = _db_runner(tmp_path)
    source = _turn(store, "stuck", marked=True, reply=None)
    stale = _turn(store, "stale", marked=True, reply=None)
    stale_key = _entry_for(store, stale).session_key
    store._update_entry(stale_key, lambda e: setattr(
        e, "active_turn_started_at", e.active_turn_started_at - timedelta(days=1)) or True)
    threshold = GatewayRunner._STUCK_LOOP_THRESHOLD
    for boot in range(1, threshold + 1):
        _close_store_handles(store)
        runner.session_store = store = _make_db_store(tmp_path)  # the process died mid-turn
        await runner._recover_unclean_sessions()
        runner._suspend_stuck_loop_sessions()
        entry = _entry_for(store, source)
        if boot < threshold:
            assert (entry.resume_pending, entry.suspended) == (True, False)
            store.mark_turn_active(entry.session_key)  # the auto-resume turn starts and hangs
    assert entry.suspended is True
    from gateway.stuck_loop_counts import read_restart_failure_counts
    assert stale_key not in read_restart_failure_counts(tmp_path / GatewayRunner._STUCK_LOOP_FILE)
    _close_store_handles(store)


@pytest.mark.asyncio
async def test_strikes_belong_to_the_session_they_hit_not_its_replacement(tmp_path, monkeypatch):
    """Two crash strikes, then /new: one crash of the replacement conversation is its first strike,
    never the old one's third (the route key outlives /new, so it used to suspend the new chat)."""
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    runner, store = _db_runner(tmp_path)
    source = _turn(store, "replaced", marked=True, reply=None)
    key = _entry_for(store, source).session_key
    threshold = GatewayRunner._STUCK_LOOP_THRESHOLD
    for boot in range(threshold):
        if boot == threshold - 1:
            replacement = store.reset_session(key)  # /new between the crashes
            store.mark_turn_active(key)
        _close_store_handles(store)
        runner.session_store = store = _make_db_store(tmp_path)  # the process died mid-turn
        await runner._recover_unclean_sessions()
        assert runner._suspend_stuck_loop_sessions() == 0
        if boot < threshold - 2:
            store.mark_turn_active(key)  # the auto-resume turn starts and hangs
    entry = _entry_for(store, source)
    assert (entry.session_id, entry.suspended) == (replacement.session_id, False)
    from gateway.stuck_loop_counts import read_restart_failure_counts
    assert read_restart_failure_counts(tmp_path / GatewayRunner._STUCK_LOOP_FILE) == {key: 1}

    # Compression is not a replacement: a conversation that rotates to a compression child before
    # every crash is still the same loop, so its strikes keep counting and it is suspended on time.
    for boot in range(threshold - 1):
        rotated = f"{_entry_for(store, source).session_id}-c{boot}"
        assert store.adopt_compression_child(key, _entry_for(store, source).session_id, rotated)
        store.mark_turn_active(key)
        _close_store_handles(store)
        runner.session_store = store = _make_db_store(tmp_path)
        await runner._recover_unclean_sessions()
        suspended = runner._suspend_stuck_loop_sessions()
    assert suspended == 1 and _entry_for(store, source).suspended
    _close_store_handles(store)


@pytest.mark.asyncio
async def test_held_plugin_route_accumulates_strikes_and_is_suspended_at_threshold(tmp_path, monkeypatch):
    """A held plugin-platform row in _unparsed_routes (whose plugin registers after startup recovery)
    must accumulate crash strikes and be suspended at threshold just like parsed _entries."""
    from datetime import UTC, datetime

    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    runner, store = _db_runner(tmp_path)
    key = "agent:main:lateplugin:dm:42"
    created = datetime.now(UTC).isoformat()
    threshold = GatewayRunner._STUCK_LOOP_THRESHOLD

    for boot in range(1, threshold + 1):
        store._ensure_loaded()
        with store._lock:
            store._unparsed_routes[key] = {
                "session_key": key,
                "session_id": f"sid-held-{boot}",
                "created_at": created,
                "updated_at": datetime.now(UTC).isoformat(),
                "origin": {"platform": "lateplugin", "chat_id": "42", "chat_type": "dm"},
                "active_turn_token": f"tok-{boot}",
                "active_turn_started_at": datetime.now(UTC).isoformat(),
                "suspended": False,
            }
        store._save()
        await runner._recover_unclean_sessions()
        suspended = runner._suspend_stuck_loop_sessions()
        if boot < threshold:
            assert suspended == 0
            assert store._unparsed_routes[key].get("suspended") is False
    assert suspended == 1
    assert store._unparsed_routes[key].get("suspended") is True
    _close_store_handles(store)


def _stop_runner(tmp_path) -> tuple[GatewayRunner, SessionStore]:
    runner, store = _db_runner(tmp_path)
    r = cast(Any, runner)
    r.config = GatewayConfig()
    r.adapters = {}
    r._hooks = None
    return runner, store


@pytest.mark.asyncio
async def test_stop_clears_active_turn_and_resume_pending_on_running_turn(tmp_path):
    """User /stop durably CAS-clears active_turn_token + resume_pending so a crash before
    unwind never resurrects the stopped turn or counts a stuck-loop strike."""
    from gateway.platforms.base import MessageEvent
    from gateway.run_restored_delivery import resume_pending_candidates

    runner, store = _stop_runner(tmp_path)
    source = _make_source("stop-hung")
    entry = await runner.async_session_store.get_or_create_session(source)
    key = entry.session_key
    assert store.mark_resume_pending(key, reason="restart_interrupted") is True

    event = MessageEvent(text="hung turn", source=source)
    assert await runner._mark_durable_active_turn(event, key) is True
    state = runner._session_state(key)
    state.turn.agent = SimpleNamespace(session_id=entry.session_id, interrupt=lambda *a, **kw: None)
    state.turn.event = event
    runner._begin_session_run_generation(key)

    await runner._interrupt_and_clear_session(
        key, source, interrupt_reason="stop", invalidation_reason="stop_command",
    )
    _close_store_handles(store)

    restarted, rstore = _stop_runner(tmp_path)
    try:
        assert rstore.turn_strikes(ACTIVE_TURN_MAX_AGE_SECONDS) == {}
        assert rstore.recover_interrupted_turns(ACTIVE_TURN_MAX_AGE_SECONDS) == 0
        assert [e.session_key for e in (resume_pending_candidates(restarted) or [])] == []
        reloaded = _entry_for(rstore, source)
        assert (reloaded.active_turn_token, reloaded.resume_pending) == (None, False)
    finally:
        _close_store_handles(rstore)


@pytest.mark.asyncio
async def test_idle_stop_clears_resume_pending_and_preserves_delivery_handoff_token(tmp_path):
    from gateway.platforms.base import MessageEvent

    runner, store = _stop_runner(tmp_path)
    idle_src = _make_source("stop-idle")
    idle_entry = await runner.async_session_store.get_or_create_session(idle_src)
    assert store.mark_resume_pending(idle_entry.session_key, reason="restart_timeout") is True
    await runner._handle_stop_command(MessageEvent(text="/stop", source=idle_src))
    assert _entry_for(store, idle_src).resume_pending is False

    # A completed turn whose marker was handed off to delivery keeps its token across idle /stop.
    handoff_src = _make_source("stop-handoff")
    handoff_entry = await runner.async_session_store.get_or_create_session(handoff_src)
    handoff_tok = store.mark_turn_active(handoff_entry.session_key)
    assert handoff_tok is not None
    await runner._handle_stop_command(MessageEvent(text="/stop", source=handoff_src))
    assert _entry_for(store, handoff_src).active_turn_token == handoff_tok
    _close_store_handles(store)


def test_clear_stopped_turn_state_guards_each_owner_condition_independently(tmp_path):
    store = _make_db_store(tmp_path)
    try:
        source = _make_source("stop-cas-matrix")
        entry = store.get_or_create_session(source)
        key, sid = entry.session_key, entry.session_id
        tok1 = store.mark_turn_active(key)
        assert store.mark_resume_pending(key, reason="restart_interrupted") is True
        mark1 = _entry_for(store, source).last_resume_marked_at

        # 1. Wrong session_id preserves resume_pending (e.g. /new or compression rotation), while
        # an exact UUID4 expected_token match still clears its own stopped token.
        assert store.clear_stopped_turn_state(
            key, expected_session_id="other-sid", expected_token=None,
            clear_resume=True, expected_resume_marked_at=mark1,
        ) == (False, False)
        assert store.clear_stopped_turn_state(
            key, expected_session_id="other-sid", expected_token=tok1,
            clear_resume=True, expected_resume_marked_at=mark1,
        ) == (True, False)
        assert (_entry_for(store, source).active_turn_token, _entry_for(store, source).resume_pending) == (None, True)
        tok1 = store.mark_turn_active(key)

        # 2. Newer resume mark alone keeps resume_pending while still clearing matching tok1.
        assert store.mark_resume_pending(key, reason="restart_timeout") is True
        assert store.clear_stopped_turn_state(
            key, expected_session_id=sid, expected_token=tok1,
            clear_resume=True, expected_resume_marked_at=mark1,
        ) == (True, False)
        assert (_entry_for(store, source).active_turn_token, _entry_for(store, source).resume_pending) == (None, True)

        # 3. Successor token alone keeps resume_pending even when mark matches.
        mark2 = _entry_for(store, source).last_resume_marked_at
        tok2 = store.mark_turn_active(key)
        assert store.clear_stopped_turn_state(
            key, expected_session_id=sid, expected_token=tok1,
            clear_resume=True, expected_resume_marked_at=mark2,
        ) == (False, False)
        assert (_entry_for(store, source).active_turn_token, _entry_for(store, source).resume_pending) == (tok2, True)

        # 4. Resume-only clear when token is absent returns (False, True).
        assert tok2 is not None
        assert store.clear_turn_active(key, tok2) is True
        assert store.clear_stopped_turn_state(
            key, expected_session_id=sid, expected_token="pending-tok",
            clear_resume=True, expected_resume_marked_at=mark2,
        ) == (False, True)
        assert _entry_for(store, source).resume_pending is False
    finally:
        _close_store_handles(store)


@pytest.mark.asyncio
async def test_mark_durable_active_turn_cancellation_aborts_late_worker_and_compensates_inflight_save(tmp_path):
    """Covers all three cancel orderings: (1) cancel before worker prepare aborts with no write,
    (2) cancel BETWEEN _prepare and _publish (while SQLite save is in flight) publishes then
    durably compensates so disk/memory never split, and (3) cancel after commit lets finally CAS-clear."""
    import asyncio
    from gateway.platforms.base import MessageEvent

    runner, store = _stop_runner(tmp_path)
    source = _make_source("stop-mid-write")
    entry = await runner.async_session_store.get_or_create_session(source)
    key = entry.session_key

    # 1. Late worker arriving after CancelledError sees cancel_event set and aborts before write.
    captured: list[Any] = []
    event_late = MessageEvent(text="late", source=source)

    async def _cancel_before_worker(sk: str, *, token=None, expected_session_id=None, cancel_event=None):
        captured.append((sk, token, expected_session_id, cancel_event))
        raise asyncio.CancelledError

    cast(Any, runner)._async_session_store = SimpleNamespace(
        _store=store, mark_turn_active=_cancel_before_worker, clear_turn_active=runner.async_session_store.clear_turn_active,
    )
    with pytest.raises(asyncio.CancelledError):
        await runner._mark_durable_active_turn(event_late, key, expected_session_id=entry.session_id)
    sk, tok, exp_sid, cancel_ev = captured[0]
    assert store.mark_turn_active(sk, token=tok, expected_session_id=exp_sid, cancel_event=cancel_ev) is None
    assert _entry_for(store, source).active_turn_token is None

    # 2. Wrong session_id aborts mark_turn_active.
    assert store.mark_turn_active(key, expected_session_id="rotated-sid") is None
    assert _entry_for(store, source).active_turn_token is None

    # 3. Cancel BETWEEN _prepare and _publish (during _save_entry): must compensate durably so
    # reopening the store from SQLite sees no orphan marker and zero strikes/resumes.
    import threading
    inflight_cancel = threading.Event()
    real_save = store._save_entry

    def _save_and_cancel(*args, **kwargs):
        res = real_save(*args, **kwargs)
        inflight_cancel.set()
        return res

    store._save_entry = _save_and_cancel  # type: ignore[method-assign]
    try:
        assert store.mark_turn_active(
            key, token="tok-inflight", expected_session_id=entry.session_id, cancel_event=inflight_cancel,
        ) is None
    finally:
        store._save_entry = real_save  # type: ignore[method-assign]
    assert _entry_for(store, source).active_turn_token is None
    _close_store_handles(store)
    reopened = _make_db_store(tmp_path)
    try:
        assert reopened.turn_strikes(ACTIVE_TURN_MAX_AGE_SECONDS) == {}
        assert reopened.recover_interrupted_turns(ACTIVE_TURN_MAX_AGE_SECONDS) == 0
        assert _entry_for(reopened, source).active_turn_token is None
    finally:
        _close_store_handles(reopened)

    # 4. Committed-before-cancel keeps pre-attached token on event for finally CAS cleanup.
    runner2, store2 = _stop_runner(tmp_path)
    event_committed = MessageEvent(text="committed", source=source)

    async def _write_then_cancel(sk: str, *, token=None, expected_session_id=None, cancel_event=None):
        assert store2.mark_turn_active(sk, token=token, expected_session_id=expected_session_id, cancel_event=cancel_event) == token
        raise asyncio.CancelledError

    cast(Any, runner2)._async_session_store = SimpleNamespace(
        _store=store2, mark_turn_active=_write_then_cancel, clear_turn_active=runner2.async_session_store.clear_turn_active,
    )
    with pytest.raises(asyncio.CancelledError):
        await runner2._mark_durable_active_turn(event_committed, key, expected_session_id=entry.session_id)
    assert await runner2._clear_durable_active_turn(event_committed) is True
    assert _entry_for(store2, source).active_turn_token is None
    _close_store_handles(store2)


@pytest.mark.asyncio
async def test_idle_stop_does_not_adopt_resume_mark_installed_during_session_resolve_await(tmp_path):
    """A resume_pending mark installed while _handle_stop_command awaits get_or_create_session
    must survive because the idle snapshot is taken before the first await."""
    from gateway.platforms.base import MessageEvent

    runner, store = _stop_runner(tmp_path)
    source = _make_source("stop-idle-race")
    entry = await runner.async_session_store.get_or_create_session(source)
    key = entry.session_key
    real_get = runner.async_session_store.get_or_create_session

    async def _get_and_mark(src):
        resolved = await real_get(src)
        store.mark_resume_pending(key, reason="restart_timeout")
        return resolved

    cast(Any, runner)._async_session_store = SimpleNamespace(
        _store=store,
        get_or_create_session=_get_and_mark,
        clear_stopped_turn_state=runner.async_session_store.clear_stopped_turn_state,
    )
    await runner._handle_stop_command(MessageEvent(text="/stop", source=source))
    try:
        assert _entry_for(store, source).resume_pending is True
        assert _entry_for(store, source).resume_reason == "restart_timeout"
    finally:
        _close_store_handles(store)


def test_mark_turn_active_cancel_during_snapshot_retry_reconciles_sqlite_and_preserves_newer_state(tmp_path):
    """If _save_entry commits token T, a concurrent full routing snapshot advances
    last_full_snapshot_generation before _publish (with its flush delayed), and cancel
    arrives before the retry's _prepare, the shared _persist_entry_candidate protocol must
    durably reconcile SQLite to memory before returning False — without wiping shutdown-drain
    resume_pending or a successor turn's active_turn_token."""
    import threading

    # Case A: delayed full snapshot + shutdown drain resume_pending + cancel during retry.
    store = _make_db_store(tmp_path / "case_a")
    source = _make_source("stop-snapshot-retry")
    entry = store.get_or_create_session(source)
    key = entry.session_key

    cancel = threading.Event()
    delayed_snapshot: list[tuple[dict[str, Any], int]] = []
    real_save = store._save_entry
    injected = False

    def _save_then_delayed_snapshot_and_cancel(*args, **kwargs):
        nonlocal injected
        res = real_save(*args, **kwargs)
        if not injected:
            injected = True
            with store._lock:
                # Simulate a concurrent shutdown-drain resume mark + full snapshot whose flush is delayed.
                entry.resume_pending = True
                entry.resume_reason = "restart_timeout"
                delayed_snapshot.append(store._snapshot_routing_locked())
            cancel.set()
        return res

    store._save_entry = _save_then_delayed_snapshot_and_cancel  # type: ignore[method-assign]
    try:
        assert store.mark_turn_active(
            key, token="tok-retry-orphan", expected_session_id=entry.session_id, cancel_event=cancel,
        ) is None
    finally:
        store._save_entry = real_save  # type: ignore[method-assign]

    assert _entry_for(store, source).active_turn_token is None
    assert _entry_for(store, source).resume_pending is True
    # Reopen from SQLite WHILE the delayed full snapshot is still held back (simulating crash).
    reopened_before_flush = _make_db_store(tmp_path / "case_a")
    try:
        reopened_entry = _entry_for(reopened_before_flush, source)
        assert reopened_entry.active_turn_token is None
        assert reopened_entry.resume_pending is True
        assert reopened_entry.resume_reason == "restart_timeout"
        assert reopened_before_flush.turn_strikes(ACTIVE_TURN_MAX_AGE_SECONDS) == {}
    finally:
        _close_store_handles(reopened_before_flush)

    # Now flush the delayed full snapshot and confirm no regression on reopen.
    snap_data, snap_gen = delayed_snapshot[0]
    store._persist_routing_data(snap_data, snap_gen)
    _close_store_handles(store)
    reopened_after_flush = _make_db_store(tmp_path / "case_a")
    try:
        after_entry = _entry_for(reopened_after_flush, source)
        assert after_entry.active_turn_token is None
        assert after_entry.resume_pending is True
    finally:
        _close_store_handles(reopened_after_flush)

    # Case B: successor active_turn_token installed in memory before retry abort must survive.
    store_b = _make_db_store(tmp_path / "case_b")
    source_b = _make_source("stop-snapshot-retry-successor")
    entry_b = store_b.get_or_create_session(source_b)
    key_b = entry_b.session_key
    cancel_b = threading.Event()
    real_save_b = store_b._save_entry
    injected_b = False

    def _save_then_successor_and_cancel(*args, **kwargs):
        nonlocal injected_b
        res = real_save_b(*args, **kwargs)
        if not injected_b:
            injected_b = True
            with store_b._lock:
                entry_b.active_turn_token = "tok-successor"
                store_b._snapshot_routing_locked()
            cancel_b.set()
        return res

    store_b._save_entry = _save_then_successor_and_cancel  # type: ignore[method-assign]
    try:
        assert store_b.mark_turn_active(
            key_b, token="tok-old", expected_session_id=entry_b.session_id, cancel_event=cancel_b,
        ) is None
    finally:
        store_b._save_entry = real_save_b  # type: ignore[method-assign]
    _close_store_handles(store_b)
    reopened_b = _make_db_store(tmp_path / "case_b")
    try:
        assert _entry_for(reopened_b, source_b).active_turn_token == "tok-successor"
    finally:
        _close_store_handles(reopened_b)


@pytest.mark.asyncio
async def test_wedged_marker_writer_does_not_block_stop_or_finalizer_and_preserves_successor(tmp_path, monkeypatch):
    """A real persistence thread stalled inside _save_entry holding key_write_lock must not block
    /stop (slot release) or turn finalizer cleanup (lease release), must track exactly one task in
    _background_tasks without stacking waiters, must retain 3-attempt retry on transient CAS errors,
    must survive direct background-task cancellation, and must reconcile SQLite cleanly on unblock."""
    import asyncio
    import threading
    from gateway.platforms.base import MessageEvent
    from gateway.run import _AGENT_PENDING_SENTINEL
    import gateway.run_turn_setup_guard as setup_guard

    monkeypatch.setattr(setup_guard, "DURABLE_CLEANUP_WAIT_S", 0.05)

    async def _run_case(case_dir, *, start_successor: bool, fail_first_cas: bool = False) -> None:
        runner, store = _stop_runner(case_dir)
        source = _make_source(f"stop-wedged-{'succ' if start_successor else 'solo'}-{'retry' if fail_first_cas else 'ok'}")
        entry = await runner.async_session_store.get_or_create_session(source)
        key = entry.session_key
        store.mark_resume_pending(key, reason="restart_interrupted")

        entered_save = threading.Event()
        release_save = threading.Event()
        real_save = store._save_entry
        stalled_once = False

        def _stalling_save(*args, **kwargs):
            nonlocal stalled_once
            if not stalled_once:
                stalled_once = True
                entered_save.set()
                release_save.wait(timeout=10.0)
            return real_save(*args, **kwargs)

        store._save_entry = _stalling_save  # type: ignore[method-assign]
        if fail_first_cas:
            real_clear = store.clear_stopped_turn_state
            cas_calls = 0

            def _flaky_clear(*args, **kwargs):
                nonlocal cas_calls
                cas_calls += 1
                if cas_calls == 1:
                    raise RuntimeError("transient sqlite busy")
                return real_clear(*args, **kwargs)

            store.clear_stopped_turn_state = _flaky_clear  # type: ignore[method-assign]

        from gateway.turn_lease import SessionTurnLeaseRegistry
        runner._turn_leases = SessionTurnLeaseRegistry()
        event1 = MessageEvent(text="wedged", source=source)
        state = runner._session_state(key)
        state.turn.agent = _AGENT_PENDING_SENTINEL
        state.turn.event = event1
        gen = runner._begin_session_run_generation(key)
        await runner._hmwa_acquire_turn_lease(key, gen, entry, [])

        mark_t1 = asyncio.create_task(
            runner._mark_durable_active_turn(event1, key, expected_session_id=entry.session_id)
        )
        try:
            await asyncio.to_thread(entered_save.wait, 5.0)
            assert entered_save.is_set()

            # /stop must complete and release the turn slot while _save_entry still holds key_write_lock.
            await asyncio.wait_for(
                runner._interrupt_and_clear_session(
                    key, source, interrupt_reason="user_stop", invalidation_reason="stop_command_pending",
                ),
                timeout=1.5,
            )
            assert runner._running_agents.get(key) is None
            assert len(runner._background_tasks) == 1
            pending = cast(Any, runner)._pending_durable_cleanups
            assert len(pending) == 1

            # Turn finalizer cleanup must reuse the tracked stop task without adding a waiter, and
            # the real turn lease must be released so a successor can acquire it immediately.
            await asyncio.wait_for(runner._clear_durable_active_turn(event1), timeout=1.5)
            runner._release_running_agent_state(key, run_generation=gen)
            runner._release_turn_lease(key, gen)
            assert runner._held_turn_lease(key, gen) is None
            assert len(runner._background_tasks) == 1
            assert len(pending) == 1

            # Verify a successor can immediately acquire the released turn lease.
            gen2 = runner._begin_session_run_generation(key)
            await asyncio.wait_for(runner._hmwa_acquire_turn_lease(key, gen2, entry, []), timeout=1.0)
            assert runner._release_turn_lease(key, gen2) is True

            event2 = None
            mark_t2 = None
            if start_successor:
                event2 = MessageEvent(text="successor", source=source)
                mark_t2 = asyncio.create_task(
                    runner._mark_durable_active_turn(event2, key, expected_session_id=entry.session_id)
                )

            # Unblock the wedged writer and drain the tracked background cleanup task.
            release_save.set()
            await asyncio.wait_for(mark_t1, timeout=5.0)
            if mark_t2 is not None:
                assert await asyncio.wait_for(mark_t2, timeout=5.0) is True
            bg = list(runner._background_tasks)
            if bg:
                await asyncio.wait_for(asyncio.gather(*bg, return_exceptions=True), timeout=5.0)
            assert len(runner._background_tasks) == 0
            assert len(pending) == 0
            if fail_first_cas:
                assert cas_calls >= 2
        finally:
            release_save.set()
            store._save_entry = real_save  # type: ignore[method-assign]
            _close_store_handles(store)

        reopened = _make_db_store(case_dir)
        try:
            reopened_entry = _entry_for(reopened, source)
            if start_successor:
                assert event2 is not None
                assert reopened_entry.active_turn_token == getattr(event2, "_gateway_active_turn_token", None)
                assert reopened_entry.active_turn_token is not None
            else:
                assert reopened_entry.active_turn_token is None
                assert reopened_entry.resume_pending is False
                assert reopened.turn_strikes(ACTIVE_TURN_MAX_AGE_SECONDS) == {}
                assert reopened.recover_interrupted_turns(ACTIVE_TURN_MAX_AGE_SECONDS) == 0
        finally:
            _close_store_handles(reopened)

    await _run_case(tmp_path / "solo", start_successor=False)
    await _run_case(tmp_path / "solo_retry", start_successor=False, fail_first_cas=True)
    await _run_case(tmp_path / "successor", start_successor=True)

    # Direct cancellation of a tracked background cleanup task (e.g. shutdown sweep) must not
    # propagate CancelledError into the foreground caller and abort slot/lease release.
    monkeypatch.setattr(setup_guard, "DURABLE_CLEANUP_WAIT_S", 5.0)
    runner_c, store_c = _stop_runner(tmp_path / "direct_cancel")
    try:
        started = asyncio.Event()
        gate = asyncio.Event()

        async def _slow_cleanup() -> bool:
            started.set()
            await gate.wait()
            return True

        key_c = setup_guard.DurableCleanupKey(kind="token", session_key="k-cancel", expected_token="tok-c")
        caller = asyncio.create_task(setup_guard.run_bounded_durable_cleanup(runner_c, key_c, _slow_cleanup))
        await started.wait()
        bg_task = next(iter(runner_c._background_tasks))
        bg_task.cancel()
        assert await asyncio.wait_for(caller, timeout=1.0) == (False, False)
        assert bg_task.cancelled()

        # Same guarantee while the foreground turn is ALREADY unwinding a cancellation (cancelling()==1).
        started_u = asyncio.Event()
        entered_finally = asyncio.Event()
        reached_release = False

        async def _slow_cleanup_u() -> bool:
            started_u.set()
            await gate.wait()
            return True

        async def _cancelled_turn() -> None:
            nonlocal reached_release
            try:
                await gate.wait()
            finally:
                entered_finally.set()
                key_u = setup_guard.DurableCleanupKey(kind="token", session_key="k-unwind", expected_token="tok-u")
                res = await setup_guard.run_bounded_durable_cleanup(runner_c, key_u, _slow_cleanup_u)
                assert res == (False, False)
                reached_release = True

        turn_task = asyncio.create_task(_cancelled_turn())
        await asyncio.sleep(0)
        turn_task.cancel()
        await entered_finally.wait()
        await started_u.wait()
        bg_u = next(iter(runner_c._background_tasks))
        bg_u.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(turn_task, timeout=1.0)
        assert reached_release is True
        assert bg_u.cancelled()

        # Cancelling /stop itself while awaiting durable CAS must propagate CancelledError AND
        # still drop the invalidated turn slot (never leaving the invalidated generation stranded).
        src_s = _make_source("stop-self-cancel")
        entry_s = await runner_c.async_session_store.get_or_create_session(src_s)
        key_s = entry_s.session_key
        store_c.mark_resume_pending(key_s, reason="restart_interrupted")
        ev_s = MessageEvent(text="running", source=src_s)
        st_s = runner_c._session_state(key_s)
        st_s.turn.agent = _AGENT_PENDING_SENTINEL
        st_s.turn.event = ev_s
        runner_c._begin_session_run_generation(key_s)

        cas_entered = asyncio.Event()

        async def _hanging_cas(*args, **kwargs):
            cas_entered.set()
            await gate.wait()
            return (False, False)

        cast(Any, runner_c)._async_session_store = SimpleNamespace(
            _store=store_c, clear_stopped_turn_state=_hanging_cas,
        )
        stop_task = asyncio.create_task(
            runner_c._interrupt_and_clear_session(
                key_s, src_s, interrupt_reason="user_stop", invalidation_reason="stop_command_pending",
            )
        )
        await cas_entered.wait()
        stop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(stop_task, timeout=1.0)
        assert runner_c._running_agents.get(key_s) is None
        for t in list(runner_c._background_tasks):
            t.cancel()

        # Cancelling /stop during adapter.interrupt_session_activity must STILL have cleared
        # durable recovery state (scheduled before the adapter await) AND dropped the turn slot.
        src_a = _make_source("stop-adapter-cancel")
        entry_a = store_c.get_or_create_session(src_a)
        key_a = entry_a.session_key
        store_c.mark_resume_pending(key_a, reason="restart_interrupted")
        ev_a = MessageEvent(text="running", source=src_a)
        tok_a = store_c.mark_turn_active(key_a)
        ev_a._gateway_active_turn_session_key = key_a
        ev_a._gateway_active_turn_token = tok_a
        st_a = runner_c._session_state(key_a)
        st_a.turn.agent = _AGENT_PENDING_SENTINEL
        st_a.turn.event = ev_a
        runner_c._begin_session_run_generation(key_a)

        adapter_entered = asyncio.Event()

        class _HangingAdapter:
            async def interrupt_session_activity(self, session_key, chat_id):
                adapter_entered.set()
                await gate.wait()

        cast(Any, runner_c)._async_session_store = None
        runner_c.adapters[src_a.platform] = _HangingAdapter()  # type: ignore[assignment]
        stop_adapter_task = asyncio.create_task(
            runner_c._interrupt_and_clear_session(
                key_a, src_a, interrupt_reason="user_stop", invalidation_reason="stop_command_pending",
            )
        )
        await adapter_entered.wait()
        stop_adapter_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(stop_adapter_task, timeout=1.0)
        assert runner_c._running_agents.get(key_a) is None
        assert _entry_for(store_c, src_a).active_turn_token is None
        assert _entry_for(store_c, src_a).resume_pending is False
    finally:
        _close_store_handles(store_c)
