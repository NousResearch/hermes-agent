"""``sessions.last_completed_at`` is materialized on the write that moves it, so no listing walks a
compression chain to order chats. These pin the maintenance contract that the read-time expression used
to satisfy on every read."""

from __future__ import annotations

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionQuery, SessionWindow

SID = SessionId("s")


def _listed(store, session_id=SID):
    [entry] = store.sessions.list_sessions(
        SessionQuery(ids=[session_id]) if "ids" in SessionQuery.__dataclass_fields__ else SessionQuery(),
        SessionWindow(limit=10), compact_rows=True)
    return entry.as_list_row()["last_completed_at"]


def test_a_finished_reply_is_stored_at_append_time(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SID, source="cli"))
    assert _listed(store) is None
    for extra, stamp in (({"tool_calls": [{"id": "call"}]}, 1.5), ({"finish_reason": "error"}, 2.5),
                         ({"content": ""}, 3.5), ({"display_kind": "internal_notification"}, 4.5)):
        store.messages.append(SID, NewMessage(**{"role": "assistant", "content": "work", "timestamp": stamp, **extra}))
        assert _listed(store) is None
    store.messages.append(SID, NewMessage(role="assistant", content="done", timestamp=5.5, finish_reason="stop"))
    assert _listed(store) == 5.5


def test_a_reply_written_inside_a_live_turn_waits_for_the_turn(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SID, source="cli"))
    store.messages.append(SID, NewMessage(role="assistant", content="first", timestamp=10.0))
    store.sessions.touch_activity(SID, at=20.0, turn_started_at=11.0)
    store.messages.append(SID, NewMessage(role="assistant", content="second", timestamp=21.0))
    # The chat keeps the reply the reader has already been shown until the turn settles.
    assert _listed(store) == 10.0
    store.sessions.clear_activity_labels(SID)
    assert _listed(store) == 21.0


def test_deactivating_rows_re_derives_the_clock(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SID, source="cli"))
    store.messages.append(SID, NewMessage(role="assistant", content="keep", timestamp=10.0))
    store.messages.append(SID, NewMessage(role="assistant", content="pivot", timestamp=20.0,
                                          display_kind="final"))
    assert _listed(store) == 20.0
    assert store.messages.deactivate_messages_by_display_kind(SID, "final") == 1
    assert _listed(store) == 10.0


def test_importing_a_session_stores_its_clock(backend, scope_a, scope_b):
    from hermes_cli.session_export import to_legacy_export_dict

    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SID, source="cli"))
    store.messages.append(SID, NewMessage(role="user", content="hi", timestamp=1.0))
    store.messages.append(SID, NewMessage(role="assistant", content="done", timestamp=2.0, finish_reason="stop"))
    payload = to_legacy_export_dict(store.maintenance.export_session(SID))
    payload["id"] = "copy"
    other = backend.open(scope_b)
    assert other.maintenance.import_sessions([payload]).ok
    [entry] = other.sessions.list_sessions(SessionQuery(), SessionWindow(limit=10), compact_rows=True)
    assert entry.as_list_row()["last_completed_at"] == 2.0


def test_a_summary_only_handoff_inherits_the_parents_reply(backend, scope_a):
    """A rotation publishes a summary-only handoff: the child has no reply of its own yet, so it continues the
    chain's newest finished reply (never the summary row, never NULL)."""
    from persistence.conversation.lineage import CompressionChild

    store = backend.open(scope_a)
    parent, child = SessionId("root"), SessionId("tip")
    store.sessions.create(NewSession(session_id=parent, source="desktop"))
    store.messages.append(parent, NewMessage(role="user", content="ask", timestamp=1.0))
    store.messages.append(parent, NewMessage(role="assistant", content="answer", timestamp=2.0, finish_reason="stop"))
    store.lineage.publish_compression_child(
        parent, CompressionChild(session_id=child, source="desktop"),
        [NewMessage(role="user", content="[CONTEXT COMPACTION] handoff", timestamp=3.0)],
        require_compression_lease=False)
    [entry] = [e for e in store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=10), compact_rows=True)
               if e.session.session_id == child]
    assert entry.as_list_row()["last_completed_at"] == 2.0


def test_a_branch_carries_the_replies_it_was_cut_from(tmp_path):
    """A canonical branch clones the parent's replies into the child: its rank is the branch point's, not NULL."""
    import json

    from persistence.authority.bindings import local_session_id
    from persistence.sqlite.authority._mutation_publish import branch_in_transaction
    from persistence.sqlite.conversation._store.local import POLICY_PREFIX
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    db = open_persistence(profile_scope(home=tmp_path))
    parent_id = local_session_id(str(tmp_path), "local", "req-parent")
    seed_session(db, parent_id, "desktop", title="Auth refactor")
    db.messages.append_batch(parent_id, [
        NewMessage(role="user", content="Parent opening prompt", timestamp=100.0),
        NewMessage(role="assistant", content="Parent final reply", timestamp=103.0, finish_reason="stop"),
    ])
    receipt = {
        "profile_id": str(tmp_path), "principal_id": "local", "request_id": "req-parent",
        "route": f"local:{parent_id}", "session_id": parent_id,
        "entry": {"session_id": parent_id, "origin": {"platform": "local", "profile": "default"}},
        "policy": {"source": "desktop", "model": "test-model", "cwd": str(tmp_path)},
    }
    holder = db._bound_store().holder()

    def _run_branch(conn):
        conn.execute("INSERT INTO state_meta(key, value) VALUES(?, ?)",
                     (POLICY_PREFIX + parent_id, json.dumps(receipt)))
        return branch_in_transaction(holder, conn, parent_id, {})[1]

    child_id = holder._execute_write(_run_branch)["branched_session_id"]
    [entry] = [e for e in db.sessions.list_sessions(SessionQuery(), SessionWindow(limit=20), compact_rows=True)
               if str(e.session.session_id) == str(child_id)]
    assert entry.as_list_row()["last_completed_at"] == 103.0


def test_rewinding_a_turn_drops_its_reply(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SID, source="cli"))
    store.messages.append(SID, NewMessage(role="user", content="keep", timestamp=1.0))
    store.messages.append(SID, NewMessage(role="assistant", content="kept", timestamp=2.0, finish_reason="stop"))
    store.messages.append(SID, NewMessage(role="user", content="again", timestamp=3.0))
    store.messages.append(SID, NewMessage(role="assistant", content="undone", timestamp=4.0, finish_reason="stop"))
    assert _listed(store) == 4.0
    store.messages.rewind_user_turn(SID, -1)
    assert _listed(store) == 2.0


def test_replacing_the_transcript_rewrites_the_clock(backend, scope_a):
    from persistence.conversation.messages import ReplaceMode

    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SID, source="cli"))
    store.messages.append(SID, NewMessage(role="user", content="ask", timestamp=1.0))
    store.messages.append(SID, NewMessage(role="assistant", content="old", timestamp=2.0, finish_reason="stop"))
    # No assistant reply in the replacement: the chat has no finished reply to order by.
    store.messages.replace_transcript(SID, [NewMessage(role="user", content="ask", timestamp=1.0)],
                                      ReplaceMode.ARCHIVE_DROPPED)
    assert _listed(store) is None


def test_clearing_the_transcript_clears_the_clock(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SID, source="cli"))
    store.messages.append(SID, NewMessage(role="assistant", content="done", timestamp=2.0, finish_reason="stop"))
    assert _listed(store) == 2.0
    store.messages.clear_transcript(SID)
    assert _listed(store) is None


def test_ending_a_session_with_a_live_turn_unfences_its_reply(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SID, source="cli"))
    store.messages.append(SID, NewMessage(role="assistant", content="first", timestamp=1.0, finish_reason="stop"))
    store.sessions.touch_activity(SID, at=5.0, turn_started_at=3.0)
    store.messages.append(SID, NewMessage(role="assistant", content="second", timestamp=4.0, finish_reason="stop"))
    assert _listed(store) == 1.0
    store.sessions.end(SID, "ws_disconnect")  # the end clears the turn clock, so its fence goes with it
    assert _listed(store) == 4.0


def test_a_settled_silent_reply_starts_counting(tmp_path):
    from persistence.sqlite.conversation._store.reply_delivery import settle_reply_visibility
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "s", "cli")
        [row_id] = seed_messages(store, "s", {
            "role": "assistant", "content": "quiet answer", "timestamp": 2.0, "finish_reason": "stop",
            "display_kind": "hidden", "display_metadata": {"pending_silence_turn": "turn-1"}})
        assert store.sessions.summary("s").as_list_row()["last_completed_at"] is None
        holder = store._bound_store().holder()
        assert settle_reply_visibility(holder, "s", row_id, turn_id="turn-1", hidden=False)
        assert store.sessions.summary("s").as_list_row()["last_completed_at"] == 2.0


def test_backfill_fills_a_compression_tip_with_no_rows_of_its_own(tmp_path):
    """A tip that holds no row of its own still inherits its parent's reply: the backfill re-derives it."""
    import sqlite3
    from contextlib import closing

    from persistence.sqlite.conversation._store.reply_clock import backfill_last_completed
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "root", "chat")
        seed_messages(store, "root", {"role": "assistant", "content": "answer", "timestamp": 2.0,
                                      "finish_reason": "stop"})
        seed_session(store, "tip", "chat", parent_session_id="root")
        store.sessions.end("root", "compression")
    with closing(sqlite3.connect(tmp_path / "state.db")) as conn:
        conn.execute("UPDATE sessions SET last_completed_at = NULL")
        conn.execute("UPDATE sessions SET message_count = 0")
        conn.commit()
        assert backfill_last_completed(conn) == 1  # only the tip has no rows of its own
        conn.commit()
        assert conn.execute("SELECT last_completed_at FROM sessions WHERE id = 'tip'").fetchone()[0] == 2.0


def test_an_interrupted_upgrade_resumes_the_backfill(tmp_path):
    """The column exists but rows are still NULL (the store crashed mid-backfill): the next write open finishes it."""
    import sqlite3
    from contextlib import closing

    from persistence.sqlite._schema import LAST_COMPLETED_BACKFILL_KEY
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "s", "cli")
        seed_messages(store, "s", {"role": "assistant", "content": "answer", "timestamp": 2.0,
                                   "finish_reason": "stop"})
    with closing(sqlite3.connect(tmp_path / "state.db")) as conn:
        conn.execute("UPDATE sessions SET last_completed_at = NULL")
        conn.execute("DELETE FROM state_meta WHERE key = ?", (LAST_COMPLETED_BACKFILL_KEY,))
        conn.commit()
    with open_persistence(profile_scope(home=tmp_path)) as store:
        assert store.sessions.summary("s").as_list_row()["last_completed_at"] == 2.0
    with closing(sqlite3.connect(tmp_path / "state.db")) as conn:
        assert conn.execute("SELECT value FROM state_meta WHERE key = ?",
                            (LAST_COMPLETED_BACKFILL_KEY,)).fetchone()[0] == "1"


def test_an_imported_continuation_with_no_reply_of_its_own_takes_its_chains(tmp_path):
    """A summary-only continuation imported with its parent takes the chain's finished reply."""
    from hermes_cli.session_export import to_legacy_export_dict
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    source, target = tmp_path / "source", tmp_path / "target"
    with open_persistence(profile_scope(home=source)) as store:
        seed_session(store, "root", "chat")
        seed_messages(store, "root", {"role": "assistant", "content": "answer", "timestamp": 2.0,
                                      "finish_reason": "stop"})
        seed_session(store, "tip", "chat", parent_session_id="root")
        store.sessions.end("root", "compression")
        payload = [to_legacy_export_dict(store.maintenance.export_session("root")),
                   {**to_legacy_export_dict(store.maintenance.export_session("tip")), "parent_session_id": "root"}]
    with open_persistence(profile_scope(home=target)) as other:
        assert other.maintenance.import_sessions(payload).ok
        rows = {str(e.session.session_id): e.as_list_row()["last_completed_at"] for e in
                other.sessions.list_sessions(SessionQuery(), SessionWindow(limit=10), compact_rows=True)}
        assert rows["tip"] == 2.0
