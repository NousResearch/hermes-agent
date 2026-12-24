"""Regression tests for exact durable active-turn restart recovery.

A long-running gateway turn can outlive the legacy 120-second
``updated_at`` crash heuristic.  These tests require an exact persisted
marker, compare-and-swap cleanup, and promotion into the existing
``resume_pending`` recovery path after an unclean exit.
"""

import os
import time
from datetime import UTC, datetime, timedelta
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
async def test_stale_marker_records_a_notice_instead_of_clearing_silently(tmp_path):
    """A marker past the resume window is never resumed, but not cleared silently either: the boot
    leaves one durable notice (not re-run, may have partly run) for the sweep to deliver."""
    from gateway.delivery_ledger import sweep_recoverable
    from gateway.session_settlement_recovery import EXPIRED_TURN_NOTICE

    runner, store = _db_runner(tmp_path)
    source = _turn(store, "stale", marked=True, reply=None)
    _entry_for(store, source).active_turn_started_at = datetime.now(UTC) - timedelta(hours=2)

    assert await runner._recover_unclean_sessions() == (0, 1)

    entry = _entry_for(store, source)
    assert (entry.active_turn_token, entry.resume_pending) == (None, False)
    rows = sweep_recoverable(deliverable_platforms={"discord"})
    assert [(r["content"], r["needs_marker"], r["chat_id"], r["thread_id"]) for r in rows] == [
        (EXPIRED_TURN_NOTICE, False, "stale", "thread-1")]
    _close_store_handles(store)


@pytest.mark.asyncio
async def test_stale_marker_past_the_notice_window_is_cleared_without_notice(tmp_path):
    """Past the 7-day notice window the marker is only cleared: an upgrade must not notify months-old sessions."""
    from gateway.delivery_ledger import sweep_recoverable

    runner, store = _db_runner(tmp_path)
    source = _turn(store, "ancient", marked=True, reply=None)
    _entry_for(store, source).active_turn_started_at = datetime.now(UTC) - timedelta(days=8)

    assert await runner._recover_unclean_sessions() == (0, 0)

    entry = _entry_for(store, source)
    assert (entry.active_turn_token, entry.resume_pending) == (None, False)
    assert sweep_recoverable(deliverable_platforms={"discord"}) == []
    _close_store_handles(store)


@pytest.mark.asyncio
async def test_fresh_marker_resume_records_no_notice(tmp_path):
    """A turn that still resumes gets the resume, never the expired-turn notice."""
    from gateway.delivery_ledger import sweep_recoverable

    runner, store = _db_runner(tmp_path)
    source = _turn(store, "fresh", marked=True, reply=None)

    assert await runner._recover_unclean_sessions() == (1, 0)

    entry = _entry_for(store, source)
    assert (entry.resume_pending, entry.active_turn_token) == (True, None)
    assert sweep_recoverable(deliverable_platforms={"discord"}) == []
    _close_store_handles(store)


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
