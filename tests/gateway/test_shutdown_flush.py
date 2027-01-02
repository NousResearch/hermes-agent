"""Tests for gateway/shutdown_flush.py — pending message durability (#72680)."""

from datetime import datetime
import json
import os
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from gateway.shutdown_flush import (
    acknowledge_durable_inbound_event,
    flush_overflow_to_file,
    flush_pending_to_file,
    record_durable_inbound_event,
    recover_durable_inbound_events,
    recover_pending_to_db,
)
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from persistence.conversation.messages import NewMessage
from tests.gateway.durable_crash import run_crashing_child


def _make_flush_dir(tmp_path: Path) -> Path:
    """Create a temp flush dir and monkeypatch _get_flush_dir to use it."""
    flush_dir = tmp_path / "pending_messages"
    flush_dir.mkdir(parents=True, exist_ok=True)
    return flush_dir


def test_flush_writes_string_pending_to_file(tmp_path, monkeypatch):
    flush_dir = _make_flush_dir(tmp_path)
    monkeypatch.setattr(
        "gateway.shutdown_flush._get_flush_dir", lambda: flush_dir
    )
    pending = {"agent:main:telegram:supergroup:123": "hello world"}
    count = flush_pending_to_file(pending, reason="shutdown")
    assert count == 1
    files = list(flush_dir.glob("*.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert payload["session_key"] == "agent:main:telegram:supergroup:123"
    assert payload["reason"] == "shutdown"
    assert payload["data"]["text"] == "hello world"
    assert ":" not in files[0].name
    assert "telegram" not in files[0].name


def test_flush_writes_message_event_to_file(tmp_path, monkeypatch):
    flush_dir = _make_flush_dir(tmp_path)
    monkeypatch.setattr(
        "gateway.shutdown_flush._get_flush_dir", lambda: flush_dir
    )
    event = MagicMock()
    event.text = "user message"
    event.session_id = "20260728_120000_abc"
    event.platform = "telegram"
    event.sender_id = "456"
    event.sender_name = "Alice"
    event.reply_to = None
    event.media = None
    event.raw_event = None

    count = flush_pending_to_file({"session_key_1": event}, reason="adapter_shutdown")
    assert count == 1
    files = list(flush_dir.glob("*.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert payload["data"]["text"] == "user message"
    assert payload["data"]["session_id"] == "20260728_120000_abc"


def test_recover_inserts_via_append_message_and_deletes_file(tmp_path, monkeypatch):
    flush_dir = _make_flush_dir(tmp_path)
    monkeypatch.setattr(
        "gateway.shutdown_flush._get_flush_dir", lambda: flush_dir
    )
    ts = int(time.time())
    # Write a flush file with session_id
    payload = {
        "session_key": "agent:main:telegram:supergroup:123",
        "reason": "shutdown",
        "ts": ts,
        "data": {
            "text": "lost message",
            "session_id": "20260728_120000_abc",
        },
    }
    flush_file = flush_dir / "test_session_123.json"
    flush_file.write_text(json.dumps(payload), encoding="utf-8")

    mock_store = MagicMock()
    count = recover_pending_to_db(mock_store)

    assert count == 1
    mock_store.messages.append.assert_called_once_with(
        "20260728_120000_abc",
        NewMessage(role="user", content="lost message", timestamp=ts),
    )
    assert not flush_file.exists()


def test_recover_payload_without_session_id_uses_resolver_and_deletes_file(
    tmp_path, monkeypatch
):
    """A str-pending payload carries session_key but no session_id; a resolver
    maps key→id so the message replays and the file is removed."""
    flush_dir = _make_flush_dir(tmp_path)
    monkeypatch.setattr("gateway.shutdown_flush._get_flush_dir", lambda: flush_dir)
    ts = int(time.time())
    payload = {
        "session_key": "agent:main:whatsapp:dm:15551234567",
        "reason": "shutdown",
        "ts": ts,
        "data": {"text": "lost message"},
    }
    flush_file = flush_dir / "no_sid.json"
    flush_file.write_text(json.dumps(payload), encoding="utf-8")

    mock_store = MagicMock()
    routed_store = MagicMock()  # the handle on the store owning the key, as the resolver reports it
    resolver = MagicMock(return_value=("sid-resolved", routed_store))
    count = recover_pending_to_db(mock_store, session_resolver=resolver)

    assert count == 1
    resolver.assert_called_once_with("agent:main:whatsapp:dm:15551234567", not_after=ts)
    routed_store.messages.append.assert_called_once_with(
        "sid-resolved", NewMessage(role="user", content="lost message", timestamp=ts)
    )
    # The resolver's store is authoritative: the owned default store never sees a resolved payload.
    mock_store.messages.append.assert_not_called()
    assert not flush_file.exists()

    # A resolver that names an id but no store (fail-closed profile home) preserves the file
    # instead of appending to the owned root store.
    flush_file.write_text(json.dumps(payload), encoding="utf-8")
    resolver = MagicMock(return_value=("sid-resolved", None))
    assert recover_pending_to_db(mock_store, session_resolver=resolver) == 0
    mock_store.messages.append.assert_not_called()
    assert flush_file.exists()


def test_recover_closes_owned_db_when_unexpected_exception_escapes(
    tmp_path, monkeypatch
):
    """The owned store handle must close even when recovery is interrupted."""
    flush_dir = _make_flush_dir(tmp_path)
    monkeypatch.setattr(
        "gateway.shutdown_flush._get_flush_dir", lambda: flush_dir
    )
    (flush_dir / "pending.json").write_text(
        json.dumps(
            {
                "session_key": "agent:main:telegram:123",
                "data": {"text": "message", "session_id": "sid"},
            }
        ),
        encoding="utf-8",
    )

    class InterruptingStore:
        released = False

        def __init__(self):
            self.messages = self

        def append(self, *_args, **_kwargs):
            raise KeyboardInterrupt

        def close(self):
            self.released = True

    store = InterruptingStore()
    monkeypatch.setattr("persistence_assembly.open_persistence", lambda _scope, eager=False: store)

    with pytest.raises(KeyboardInterrupt):
        recover_pending_to_db()

    assert store.released is True


def _write_flush_file(flush_dir: Path, name: str, session_id: str, text: str) -> Path:
    """Write one well-formed pending-message flush file."""
    path = flush_dir / name
    path.write_text(
        json.dumps(
            {
                "session_key": "agent:main:telegram:supergroup:123",
                "reason": "shutdown",
                "ts": 1700000000,
                "data": {"text": text, "session_id": session_id},
            }
        ),
        encoding="utf-8",
    )
    return path


def test_recover_skips_failing_payload_and_continues(tmp_path, monkeypatch):
    """One unrecoverable file must not abort recovery of the others.

    Recovery walks ``sorted(glob("*.json"))``, so a file that raises an
    ordinary exception used to propagate out of the whole pass.  Because
    that file is never unlinked it would then re-poison every subsequent
    boot, stranding a different subset of messages each time.
    """
    flush_dir = _make_flush_dir(tmp_path)
    monkeypatch.setattr(
        "gateway.shutdown_flush._get_flush_dir", lambda: flush_dir
    )
    bad = _write_flush_file(flush_dir, "pending-a.json", "sid-bad", "first")
    good = _write_flush_file(flush_dir, "pending-b.json", "sid-good", "second")

    class PartiallyFailingStore:
        def __init__(self):
            self.appended = []
            self.messages = self

        def append(self, session_id, message):
            if session_id == "sid-bad":
                raise RuntimeError("session is closed")
            self.appended.append(session_id)

    store = PartiallyFailingStore()
    assert recover_pending_to_db(store) == 1
    assert store.appended == ["sid-good"]
    # The good file is consumed; the bad one is preserved for a retry.
    assert not good.exists()
    assert bad.exists()


def _spool_before_exit(tmp_path, source, key):
    for revision in (None, "edit-1"):
        event = MessageEvent(
            text="question", source=source, message_id="789", edit_revision=revision,
            timestamp=datetime(2026, 1, 1),
        )
        assert record_durable_inbound_event(key, event)
    os._exit(73)


def test_restart_keeps_edits_and_deduplicates_late_retries(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="123", user_id="456")
    key = "agent:main:telegram:dm:123"
    run_crashing_child(tmp_path, _spool_before_exit, source, key)
    retry = MessageEvent(
        text="question", source=source, message_id="789", edit_revision="edit-1",
        timestamp=datetime(2026, 1, 2),
    )
    assert record_durable_inbound_event(key, retry)
    assert [(event.edit_revision, event.timestamp) for event in recover_durable_inbound_events()] == [
        (None, datetime(2026, 1, 1)), ("edit-1", datetime(2026, 1, 1)),
    ]


def test_idless_inputs_are_distinct_but_writing_one_twice_is_safe(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="123", user_id="456")
    for _ in range(2):
        event = MessageEvent(text="same", source=source, timestamp=datetime(2026, 1, 1))
        assert record_durable_inbound_event("agent:main:telegram:dm:123", event)
        assert record_durable_inbound_event("agent:main:telegram:dm:123", event)
    assert len(recover_durable_inbound_events()) == 2


def test_durable_queued_inbound_round_trips_once_before_ack(tmp_path, monkeypatch):
    flush_dir = _make_flush_dir(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    event = MessageEvent(
        text="finish the original request too",
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="123", user_id="456"),
        message_id="789",
    )

    assert record_durable_inbound_event("agent:main:telegram:dm:123", event)
    assert record_durable_inbound_event("agent:main:telegram:dm:123", event)
    assert len(list(flush_dir.glob("inbound-*.json"))) == 1
    saved = json.loads(next(flush_dir.glob("inbound-*.json")).read_text(encoding="utf-8"))
    assert "input_members" not in saved["data"]
    # Startup drains ordinary transcript rows before restoring the input queue.
    store = MagicMock()
    assert recover_pending_to_db(store, session_resolver=lambda *a, **kw: ("live", store)) == 0
    store.messages.append.assert_not_called()
    assert flush_overflow_to_file({"agent:main:telegram:dm:123": [event]}) == 0
    restored = recover_durable_inbound_events()
    assert [item.text for item in restored] == ["finish the original request too"]
    acknowledge_durable_inbound_event(restored[0])
    assert recover_durable_inbound_events() == []


def test_legacy_grouped_input_members_restore_and_ack_all_rows(tmp_path, monkeypatch):
    from gateway import shutdown_flush

    flush_dir = _make_flush_dir(tmp_path)
    monkeypatch.setattr(shutdown_flush, "_get_inbound_dir", lambda: flush_dir)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="123", user_id="456")
    first = MessageEvent(text="first", source=source, message_id="first")
    second = MessageEvent(text="second", source=source, message_id="second")
    for event in (first, second):
        assert record_durable_inbound_event("agent:main:telegram:dm:123", event)

    members = [
        {"inbound_id": shutdown_flush.durable_inbound_obligation_id(event)}
        for event in (first, second)
    ]
    first_path = next(flush_dir.glob(f"inbound-*-{members[0]['inbound_id']}.json"))
    payload = json.loads(first_path.read_text(encoding="utf-8"))
    payload["data"]["input_members"] = members
    first_path.write_text(json.dumps(payload), encoding="utf-8")

    recovered = recover_durable_inbound_events()
    grouped = next(event for event in recovered if event.message_id == "first")
    assert grouped.input_members == members
    acknowledge_durable_inbound_event(grouped)
    assert recover_durable_inbound_events() == []


def test_durable_inbound_replays_in_arrival_order_not_hash_order(tmp_path, monkeypatch):
    from gateway import shutdown_flush

    flush_dir = _make_flush_dir(tmp_path)
    monkeypatch.setattr(shutdown_flush, "_get_inbound_dir", lambda: flush_dir)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="123", user_id="456")
    for text, message_id in (("first", "z"), ("second", "a"), ("third", "m")):
        assert record_durable_inbound_event(
            "agent:main:telegram:dm:123",
            MessageEvent(text=text, source=source, message_id=message_id),
        )
    assert [item.text for item in recover_durable_inbound_events()] == [
        "first", "second", "third",
    ]


def test_recovery_transfers_existing_outbound_reply_without_rerunning_input(tmp_path, monkeypatch):
    from gateway import delivery_ledger as ledger
    from gateway import shutdown_flush
    from persistence_assembly import profile_scope

    flush_dir = _make_flush_dir(tmp_path)
    monkeypatch.setattr(shutdown_flush, "_get_inbound_dir", lambda: flush_dir)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(ledger, "_scope", lambda: profile_scope(home=home))
    session_key = "agent:main:telegram:dm:123"
    event = MessageEvent(
        text="finish the original request",
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="123", user_id="456"),
        message_id="789",
    )
    assert record_durable_inbound_event(session_key, event)
    inbound_id = shutdown_flush.durable_inbound_obligation_id(event)
    outbound_id = ledger.compute_obligation_id(
        session_key, "", "", stable_inbound_id=inbound_id,
    )
    assert ledger.record_obligation(
        obligation_id=outbound_id, session_key=session_key, platform="telegram", chat_id="123",
        thread_id=None, content="canonical first reply", preserve_existing=True,
    )
    assert recover_durable_inbound_events() == []
    assert ledger.obligation_state(outbound_id) == "pending"


# ── FIFO overflow tail durability (#99882) ─────────────────────────────


def _overflow_event(text: str, session_id: str = "20260901_120000_fifo"):
    event = MagicMock()
    event.text = text
    event.session_id = session_id
    event.platform = "telegram"
    event.sender_id = "1572286605"
    event.sender_name = "tester"
    event.reply_to = None
    event.media = None
    event.raw_event = None
    return event


def test_flush_overflow_writes_one_payload_per_event_in_arrival_order(tmp_path, monkeypatch):
    """The FIFO tail (queued_events) must survive shutdown like the slot does.

    Each overflow entry is its own recover_pending_to_db-compatible payload,
    with ``seq`` recording arrival order inside the session.
    """
    flush_dir = _make_flush_dir(tmp_path)
    monkeypatch.setattr("gateway.shutdown_flush._get_flush_dir", lambda: flush_dir)

    count = flush_overflow_to_file(
        {
            "agent:main:telegram:dm:1": [
                _overflow_event("follow-up B"),
                _overflow_event("follow-up C"),
            ],
            "agent:main:telegram:dm:2": [],
            "": [_overflow_event("keyless — skipped")],
        },
        reason="shutdown",
    )
    assert count == 2
    payloads = sorted(
        (json.loads(f.read_text(encoding="utf-8")) for f in flush_dir.glob("*.json")),
        key=lambda p: p["seq"],
    )
    assert [p["data"]["text"] for p in payloads] == ["follow-up B", "follow-up C"]
    assert {p["session_key"] for p in payloads} == {"agent:main:telegram:dm:1"}
    assert all(p["reason"] == "shutdown" for p in payloads)


def test_drain_transcript_spool_skips_parseable_non_dict_payload(tmp_path, monkeypatch):
    """A scalar/list JSON spool file must not abort the drain; the healthy payload still replays."""
    from gateway.shutdown_flush import drain_transcript_spool, spool_dropped_transcript_message

    flush_dir = _make_flush_dir(tmp_path)
    monkeypatch.setattr("gateway.shutdown_flush._get_flush_dir", lambda: flush_dir)
    (flush_dir / "pending-00-scalar.json").write_text("42", encoding="utf-8")
    (flush_dir / "pending-01-list.json").write_text("[1, 2]", encoding="utf-8")
    spool_dropped_transcript_message("sess-1", {"role": "user", "content": "hi"})

    replayed = []
    assert drain_transcript_spool("sess-1", replayed.append) == (1, 0)
    assert replayed == [{"role": "user", "content": "hi"}]
