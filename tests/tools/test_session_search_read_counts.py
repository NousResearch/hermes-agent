"""Discovery reads compaction state only for the asking session's lineage (or its own id), and
a single transient metadata read failure never changes what a call returns."""
import collections
import json
import sqlite3
from typing import Any
from unittest.mock import patch

import pytest

from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search


class _Counting:
    def __init__(self, inner, calls, ns=None):
        self._inner, self._calls, self._ns = inner, calls, ns

    def __getattr__(self, name):
        value = getattr(self._inner, name)
        if self._ns is None:
            return _Counting(value, self._calls, name) if name in ("sessions", "messages") else value
        if not callable(value):
            return value

        def wrapped(*args, **kwargs):
            self._calls[(self._ns, name, args[0] if args else None)] += 1
            return value(*args, **kwargs)
        return wrapped


@pytest.fixture
def store(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        prev = None
        for depth in range(4):  # a 4-hop compression lineage holding many matches
            sid = f"deep_{depth}"
            seed_session(db, sid, "cli")
            seed_messages(db, sid, *({"role": "user", "content": f"deploy kraken step {i}"} for i in range(15)))
            raw_holder(db)._execute_write(lambda c, sid=sid, prev=prev, depth=depth: c.execute(
                "UPDATE sessions SET parent_session_id=?, end_reason=? WHERE id=?",
                (prev, "compression" if depth < 3 else None, sid)))
            prev = sid
        db.sessions.set_title("deep_3", "kraken")
        for k in range(3):
            seed_session(db, f"other_{k}", "cli")
            seed_messages(db, f"other_{k}", {"role": "user", "content": "deploy kraken elsewhere " + "unrelated filler words " * 30})
        # Fault fixtures: a child whose first hit is a recall-only echo, and a session whose
        # in-place compacted (archived) rows match the query.
        seed_session(db, "parent", "cli")
        seed_session(db, "echochild", "cli", parent_session_id="parent")
        seed_messages(db, "echochild", {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call", "type": "function", "function": {
                "name": "session_search", "arguments": json.dumps({"query": "recallprobe"})}}]},
            {"role": "user", "content": "recallprobe evidence"}, {"role": "user", "content": "recallprobe more"})
        seed_session(db, "current", "cli", parent_session_id="parent")
        seed_messages(db, "current", *({"role": "user", "content": f"archiveprobe {i}"} for i in range(2)))
        db.messages.compact("current", [NewMessage.from_live({"role": "assistant", "content": "summary"})])
        seed_messages(db, "current", {"role": "user", "content": "archiveprobe live"})
        raw_holder(db)._execute_write(lambda c: c.execute("UPDATE messages SET timestamp=1700000000+id"))
    with open_persistence_reader(tmp_path) as reader:
        yield reader


def test_compaction_state_is_read_only_for_the_asking_lineage(store):
    calls = collections.Counter()
    out = json.loads(session_search(query="deploy kraken", limit=3, persistence=_Counting(store, calls)))
    assert out["success"] and out["count"] == 3
    assert not any(k[:2] == ("messages", "message_storage_state") for k in calls), calls
    calls.clear()
    out = json.loads(session_search(query="deploy kraken", limit=3, current_session_id="other_0",
                                    persistence=_Counting(store, calls)))
    assert out["success"]
    # Only other_0's own matching row is checked, never the 60 rows of the unrelated lineage.
    assert sum(v for k, v in calls.items() if k[:2] == ("messages", "message_storage_state")) <= 1, calls


@pytest.mark.parametrize("query,kwargs,fail_sid,nth", [
    ("recallprobe", {"exclude_session_ids": ["parent"]}, "echochild", 1),
    ("recallprobe", {"current_session_id": "parent"}, "echochild", 1),
    # A real hit (not a recall echo) must not make a partial walk look like a verified root.
    ("evidence OR more", {"current_session_id": "parent"}, "echochild", 1),
    ("recallprobe", {}, "echochild", 1),
    # A failed parent read must not split two segments of the same compressed conversation.
    ("deploy kraken", {"sort": "newest", "limit": 5}, "deep_0", 2),
    ("kraken", {"sort": "newest", "limit": 5}, "deep_2", 1),  # also a title hit
    ("archiveprobe", {"current_session_id": "current", "sort": "newest"}, "current", 1),
    ("archiveprobe", {"current_session_id": "current", "sort": "newest"}, "current", 2),
])
def test_one_transient_session_read_failure_does_not_change_results(store, query, kwargs, fail_sid, nth):
    call_kwargs: dict[str, Any] = {"sort": "oldest", **kwargs}
    clean = session_search(query=query, persistence=store, **call_kwargs)
    get, seen = type(store.sessions).get, []

    def flaky(self, sid, *a, **kw):
        seen.append(sid)
        if sid == fail_sid and seen.count(sid) == nth:
            raise sqlite3.OperationalError("single transient read error")
        return get(self, sid, *a, **kw)

    with patch.object(type(store.sessions), "get", flaky):
        faulted = session_search(query=query, persistence=store, **call_kwargs)
    assert seen.count(fail_sid) >= nth  # the fault actually fired
    assert json.loads(faulted) == json.loads(clean)


def _long_session(db, n=80):
    rows = []
    for i in range(n // 2):
        call = {"id": f"c{i}", "type": "function", "function": {
            "name": "write_file", "arguments": json.dumps({"path": f"東京/{i}.txt", "content": "🚀 é " * 200}, ensure_ascii=bool(i % 2))}}
        rows += [{"role": "assistant", "content": "", "tool_calls": [call]},
                 {"role": "tool", "content": f"\x1b[32m完了 {i}\x1b[0m " + "данные " * 500, "tool_call_id": f"c{i}", "tool_name": "write_file"}]
    seed_session(db, "long", "cli")
    return seed_messages(db, "long", *rows)


def test_read_legacy_store_without_transcript_revision(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        ids = _long_session(db, 40)
    with sqlite3.connect(tmp_path / "state.db") as conn:
        conn.execute("DROP TRIGGER IF EXISTS messages_transcript_revision_update")
        conn.execute("DROP TRIGGER IF EXISTS messages_display_revision_update")
        conn.execute("ALTER TABLE sessions DROP COLUMN transcript_revision")
    with open_persistence_reader(tmp_path) as reader:
        out = json.loads(session_search(session_id="long", persistence=reader))
    assert out["success"], out
    assert out["message_count"] == 40
    assert [m["id"] for m in out["messages"]] == ids[:20] + ids[-10:]


def test_truncated_read_loads_only_the_rows_it_returns(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        ids = _long_session(db)
        db.messages.deactivate_message("long", ids[0])  # an undone row is neither shown nor counted
        read, loaded = type(db.messages).read_transcript, []

        def counting(self, *a, **kw):
            rows = read(self, *a, **kw)
            loaded.append(len(rows))
            return rows

        with patch.object(type(db.messages), "read_transcript", counting):
            out = json.loads(session_search(session_id="long", persistence=db))
    assert (out["message_count"], out["truncated"]) == (79, True)
    assert [m["id"] for m in out["messages"]] == ids[1:21] + ids[-10:]
    assert out["messages"][-1]["content"].startswith("完了 39 данные")
    paths = [m["tool_calls"][0]["function"]["arguments"] for m in out["messages"][-4:] if m.get("tool_calls")]
    assert "東京/38.txt" in paths[0] and "\\u6771\\u4eac/39.txt" in paths[1]  # both stored spellings come back as stored
    assert sum(loaded) <= 41, loaded  # head + tail + one probe row + tail, never the middle


def test_read_without_a_free_pool_slot_uses_one_transcript_read(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        _long_session(db)
        expected = session_search(session_id="long", persistence=db)
        messages = db.messages
        read = type(messages).read_transcript
        with patch.object(raw_holder(db), "_checkout_read_conn", return_value=None), \
                patch.object(type(messages), "read_transcript", autospec=True, side_effect=read) as calls:
            assert session_search(session_id="long", persistence=db) == expected
        assert calls.call_count == 1


@pytest.mark.parametrize("own_reader", [True, False])
def test_read_never_mixes_two_generations_of_a_session(tmp_path, own_reader):
    """Rows undone between the head read and the tail read: the reply is the session before or after, not both."""
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        ids = _long_session(db, 40)
        with open_persistence_reader(tmp_path) as reader:
            store = reader if own_reader else db
            before = session_search(session_id="long", persistence=store)
            read, calls = type(store.messages).read_transcript, []

            def racing(self, *a, **kw):
                calls.append(a)
                if len(calls) == 2:
                    for mid in ids[15:]:
                        db.messages.deactivate_message("long", mid)
                return read(self, *a, **kw)

            with patch.object(type(store.messages), "read_transcript", racing):
                raced = session_search(session_id="long", persistence=store)
            assert raced in (before, session_search(session_id="long", persistence=store))


def _read_while_writer_holds(db, checkout):
    """session_search on a writable store whose writer mutex another thread takes right after the session lookup and
    holds until the transcript is first read (or 3 s pass): the reply, and whether the call waited on the writer before
    reading the transcript."""
    import threading

    import tools.session_search_tool as tool

    holder, messages = raw_holder(db), db.messages
    held, reached, waited = threading.Event(), threading.Event(), threading.Event()
    read, lookup = type(messages).read_transcript, tool._get_session_meta

    def hold_writer():
        with holder._lock:
            held.set()
            if not reached.wait(3):
                waited.set()

    writer = threading.Thread(target=hold_writer, daemon=True)

    def looked_up(*a, **kw):
        meta = lookup(*a, **kw)
        writer.start()
        assert held.wait(10)
        return meta

    def reading(self, *a, **kw):
        reached.set()
        return read(self, *a, **kw)

    with patch.object(holder, "_checkout_read_conn", side_effect=lambda: checkout(reached.is_set())), \
            patch.object(tool, "_get_session_meta", looked_up), \
            patch.object(type(messages), "read_transcript", reading):
        try:
            out = session_search(session_id="long", persistence=db)
        finally:
            reached.set()
            writer.join(10)
    return out, waited.is_set()


@pytest.mark.parametrize("pool", ["saturated", "freed_during_the_write"])
def test_read_without_a_free_reader_never_waits_on_the_writer_first(tmp_path, pool):
    """No pooled reader free when the read starts: no wait on the writer mutex before the single transcript read,
    which keeps its own pool wait (taking a reader freed meanwhile) and its writer timeout."""
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        _long_session(db)
        expected = session_search(session_id="long", persistence=db)
        real = raw_holder(db)._checkout_read_conn

        def checkout(transcript_read_started):  # a reader frees once the snapshot has found none
            return real() if pool == "freed_during_the_write" and transcript_read_started else None
        out, waited = _read_while_writer_holds(db, checkout)
    assert not waited, "the read waited on the writer mutex before reading the transcript"
    if pool == "freed_during_the_write":
        assert out == expected


def test_read_on_a_store_without_a_read_pool_never_waits_on_the_writer_first(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        _long_session(db)
        expected = session_search(session_id="long", persistence=db)
        with patch.object(raw_holder(db), "_wal_active", False):
            real = raw_holder(db)._checkout_read_conn
            out, waited = _read_while_writer_holds(db, lambda _started: real())
    assert not waited, "the read waited on the writer mutex before reading the transcript"
    assert out == expected
