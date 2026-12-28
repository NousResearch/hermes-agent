"""Held replies are searched on a reader, never inside a write, and a segment is read whole only once (#176442)."""

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import append_messages_batch, archive_and_compact
from persistence.sqlite.conversation._store import rare_rows, reply_hold_rows
from persistence.sqlite.conversation._store.reply_delivery import pending_reply_holds, settle_reply_visibility
from persistence.sqlite.conversation._store.sessions import create_session


def _held(turn, **extra):
    return {"role": "assistant", "content": "Chatter.", "display_kind": "hidden",
            "display_metadata": {"pending_silence_turn": turn, "silence_admission_id": f"adm-{turn}"}, **extra}


def _seed(db, sid, rows):
    create_session(db, sid, "desktop")
    append_messages_batch(db, sid, [
        *({"role": "assistant" if i % 2 else "user", "content": f"message {i}"} for i in range(rows)),
        _held("t1"), _held("t2")])


def _count_steps(conn, call):
    steps = 0

    def tick():
        nonlocal steps
        steps += 1
        return 0

    conn.set_progress_handler(tick, 1)
    try:
        call()
    finally:
        conn.set_progress_handler(None, 0)
    return steps


def _count_writes(db, monkeypatch):
    """The SQLite steps of every write *db* runs from here on."""
    real_write, writes = db._execute_write, []

    def write(fn, *args, **kwargs):
        def counted(conn):
            result = []
            writes.append(_count_steps(conn, lambda: result.append(fn(conn))))
            return result[0]
        return real_write(counted, *args, **kwargs)

    monkeypatch.setattr(db, "_execute_write", write)
    return writes


def _ids(db, sid="chat"):
    return [row[0] for row in db._read_all("SELECT id FROM messages WHERE session_id = ? ORDER BY id", (sid,))]


def test_settling_a_reply_does_not_search_the_transcript_inside_the_write(tmp_path, monkeypatch):
    with StoreHolder(tmp_path / "state.db") as db:
        for sid, rows in (("short", 4), ("long", 2000)):
            _seed(db, sid, rows)
        writes = _count_writes(db, monkeypatch)
        for sid in ("short", "long"):
            assert not settle_reply_visibility(db, sid, None, turn_id="absent", hidden=False)
        assert writes == []
        for sid in ("short", "long"):
            assert settle_reply_visibility(db, sid, None, turn_id="t1", hidden=False)
            assert pending_reply_holds(db, sid) == (("t2", "adm-t2"),)
        short, long = writes
        assert long < 2 * short


def test_settling_decides_on_the_rows_as_they_are_inside_the_write(tmp_path, monkeypatch):
    """Between the search and the write another writer takes one found reply back and adds one of the same turn."""
    with StoreHolder(tmp_path / "state.db") as db:
        create_session(db, "chat", "desktop")
        append_messages_batch(db, "chat", [_held("t1"), _held("t1")])
        first, second = _ids(db)
        real_write, raced = db._execute_write, []

        def write(fn, *args, **kwargs):
            if not raced:
                raced.append(True)
                real_write(lambda conn: conn.execute("UPDATE messages SET active = 0 WHERE id = ?", (first,)))
                append_messages_batch(db, "chat", [_held("t1")])
            return real_write(fn, *args, **kwargs)

        monkeypatch.setattr(db, "_execute_write", write)
        assert settle_reply_visibility(db, "chat", None, turn_id="t1", hidden=False)
        kinds = dict(tuple(row) for row in db._read_all("SELECT id, display_kind FROM messages"))
        assert kinds.pop(first) == "hidden"
        assert kinds.pop(second) is None and list(kinds.values()) == [None]


def test_a_second_check_reads_only_new_rows_and_known_holds(tmp_path):
    with StoreHolder(tmp_path / "state.db") as db:
        steps = {}
        for sid, rows in (("short", 4), ("long", 2000)):
            _seed(db, sid, rows)
            assert pending_reply_holds(db, sid) == (("t1", "adm-t1"), ("t2", "adm-t2"))
            with db._read_ctx() as conn:
                steps[sid] = _count_steps(conn, lambda sid=sid: pending_reply_holds(db, sid))
        assert steps["long"] < 2 * steps["short"]


def test_a_remembered_check_sees_every_change_another_process_makes(tmp_path):
    path = tmp_path / "state.db"
    with StoreHolder(path) as db, StoreHolder(path) as other:
        _seed(db, "chat", 6)

        def check():
            seen = pending_reply_holds(db, "chat")
            db.checked_reply_holds.clear()
            fresh = pending_reply_holds(db, "chat")
            assert seen == fresh
            return [turn for turn, _admission_id in seen]

        def seen_after(change):
            pending_reply_holds(db, "chat")
            other._execute_write(change)
            return check()

        t2 = _ids(db)[-1]
        assert check() == ["t1", "t2"]
        assert seen_after(lambda c: c.execute("UPDATE messages SET active = 0 WHERE id = ?", (t2,))) == ["t1"]
        assert seen_after(lambda c: c.execute("UPDATE messages SET active = 1 WHERE id = ?", (t2,))) == ["t1", "t2"]
        pending_reply_holds(db, "chat")
        assert settle_reply_visibility(other, "chat", None, turn_id="t1", hidden=True)
        append_messages_batch(other, "chat", [_held("t3")])
        assert check() == ["t2", "t3"]
        archive_and_compact(other, "chat", [{"role": "user", "content": "summary", "_compressed_summary": True}])
        assert check() == ["t2", "t3"]


def test_rewriting_a_released_reply_does_not_hide_it_again(tmp_path):
    """The live copy of a reply keeps the hold it was written with when the release happened elsewhere."""
    with StoreHolder(tmp_path / "state.db") as db:
        create_session(db, "chat", "desktop")
        live = _held("t1")
        append_messages_batch(db, "chat", [live])
        assert pending_reply_holds(db, "chat") == (("t1", "adm-t1"),)
        assert settle_reply_visibility(db, "chat", None, turn_id="t1", hidden=False)
        assert live["display_metadata"]["pending_silence_turn"] == "t1"
        live["content"] = "edited"
        append_messages_batch(db, "chat", [live])
        row, = db._read_all("SELECT content, display_kind FROM messages")
        assert tuple(row) == ("edited", None)
        assert pending_reply_holds(db, "chat") == ()


@pytest.mark.parametrize("same_store", [True, False])
@pytest.mark.parametrize("during_check", [True, False])
def test_a_hold_added_to_an_already_checked_row_is_found(tmp_path, monkeypatch, same_store, during_check):
    """A rewrite can put a hold on an old row, from any store on the file, also between a check's read and its end."""
    from persistence.sqlite.conversation._store import reply_delivery

    path = tmp_path / "state.db"
    with StoreHolder(path) as db, StoreHolder(path) as other:
        create_session(db, "chat", "desktop")
        reply = {"role": "assistant", "content": "plain"}
        append_messages_batch(db, "chat", [reply])

        def add_hold():
            reply.update({**_held("late"), "content": "edited"})
            append_messages_batch(db if same_store else other, "chat", [reply])

        real_read = reply_delivery._in_one_read

        def read(holder, fn):
            result = real_read(holder, fn)
            monkeypatch.setattr(reply_delivery, "_in_one_read", real_read)
            add_hold()
            return result

        if during_check:
            monkeypatch.setattr(reply_delivery, "_in_one_read", read)
        assert pending_reply_holds(db, "chat") == ()
        if not during_check:
            add_hold()
        assert len(_ids(db)) == 1
        assert pending_reply_holds(db, "chat") == (("late", "adm-late"),)
        assert settle_reply_visibility(db, "chat", None, turn_id="late", hidden=False)
        assert pending_reply_holds(db, "chat") == ()


def test_a_slow_check_does_not_forget_what_a_newer_one_found(tmp_path, monkeypatch):
    from persistence.sqlite.conversation._store import reply_delivery

    with StoreHolder(tmp_path / "state.db") as db:
        create_session(db, "chat", "desktop")
        append_messages_batch(db, "chat", [{"role": "user", "content": "hi"}])
        real_read, raced = reply_delivery._in_one_read, []

        def read(holder, fn):
            result = real_read(holder, fn)
            if not raced:
                raced.append(True)
                append_messages_batch(db, "chat", [_held("t1")])
                assert pending_reply_holds(db, "chat") == (("t1", "adm-t1"),)
            return result

        monkeypatch.setattr(reply_delivery, "_in_one_read", read)
        assert pending_reply_holds(db, "chat") == ()
        assert pending_reply_holds(db, "chat") == (("t1", "adm-t1"),)


def _without_list(conn):
    """The store as a version before the list left it."""
    for name in ("insert", "update", "release"):
        conn.execute(f"DROP TRIGGER IF EXISTS messages_reply_holds_{name}")
    conn.execute("DROP TABLE IF EXISTS message_reply_holds")


def test_the_first_check_after_a_restart_does_not_read_the_chat(tmp_path):
    path, steps = tmp_path / "state.db", {}
    with StoreHolder(path) as db:
        for sid, rows in (("short", 4), ("long", 2000)):
            _seed(db, sid, rows)
        db._execute_write(_without_list)
    with StoreHolder(path) as db:
        reply_hold_rows.backfill_reply_holds(db)
    with StoreHolder(path) as db:
        for sid in ("short", "long"):
            with db._read_ctx() as conn:
                steps[sid] = _count_steps(conn, lambda sid=sid: pending_reply_holds(db, sid))
            assert pending_reply_holds(db, sid) == (("t1", "adm-t1"), ("t2", "adm-t2"))
    assert steps["long"] < 2 * steps["short"]


def test_holds_are_complete_at_every_point_of_the_walk(tmp_path, monkeypatch):
    """Every kind of change, on rows the walk has reached and on rows it has not."""
    monkeypatch.setattr(rare_rows, "_BACKFILL_CHUNK", 7)
    ticks = iter(range(10_000))
    monkeypatch.setattr(rare_rows.time, "monotonic", lambda: next(ticks))
    with StoreHolder(tmp_path / "state.db") as db:
        create_session(db, "chat", "desktop")
        append_messages_batch(db, "chat", [
            row for i in range(20) for row in ({"role": "user", "content": f"q{i}"}, _held(f"t{i}"))])
        db._execute_write(_without_list)
        expected = {f"t{i}" for i in range(20)}

        def check():
            db.checked_reply_holds.clear()
            assert {turn for turn, _admission in pending_reply_holds(db, "chat")} == expected

        check()
        step, covered = 0, None
        while covered != 0:
            reply_hold_rows.backfill_reply_holds(db, budget_s=2)  # one chunk a tick
            covered = db._read_retrying_ioerr(lambda conn: rare_rows.covered_from(conn, "message_reply_holds"))
            check()
            for turn in (f"t{step}", f"t{19 - step}"):  # one the walk has not reached, one it has
                assert settle_reply_visibility(db, "chat", None, turn_id=turn, hidden=False)
                expected.discard(turn)
            append_messages_batch(db, "chat", [_held(f"new{step}")])
            expected.add(f"new{step}")
            check()
            step += 1
        assert step > 3
        listed = db._read_all("SELECT id FROM message_reply_holds WHERE session_id = 'chat'")
        assert len(listed) == len(expected)  # released replies left the list
