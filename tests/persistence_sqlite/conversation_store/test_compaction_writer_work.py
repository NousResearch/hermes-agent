"""A compaction must not re-read a long chat's archive while it holds the state.db writer (#173523)."""

import random

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import messages
from persistence.sqlite.conversation._store.sessions import create_session

SUMMARY = {"role": "user", "content": "[CONTEXT COMPACTION — REFERENCE ONLY] s", "_compressed_summary": True}


# The key check runs on a pooled WAL reader; without one the write walks the whole chat, as before.
pytestmark = pytest.mark.requires_wal


def _turns(start, count):
    return [{"role": "assistant" if i % 2 else "user", "content": f"message {i}", "timestamp": 1727000000.0 + i}
            for i in range(start, start + count)]


def _compact(db, sid, tail):
    live = messages.get_messages_as_conversation(db, sid)
    messages.archive_and_compact(db, sid, [dict(SUMMARY), *live[len(live) - tail:]], tail_count=tail,
                                 watermark=messages.get_active_message_watermark(db, sid))


@pytest.fixture
def hashed(monkeypatch):
    """How many display keys were hashed while the writer was held."""
    count = {"writer": 0}
    real_identity, real_write, writing = messages._display_identity, StoreHolder._execute_write, []

    def identity(key):
        count["writer"] += bool(writing)
        return real_identity(key)

    def write(self, fn, *args, **kwargs):
        def inside(conn):
            writing.append(1)
            try:
                return fn(conn)
            finally:
                writing.pop()
        return real_write(self, inside, *args, **kwargs)

    monkeypatch.setattr(messages, "_display_identity", identity)
    monkeypatch.setattr(StoreHolder, "_execute_write", write)
    return count


def test_keys_hashed_inside_the_write_do_not_grow_with_the_archive(tmp_path, hashed):
    work = []
    with StoreHolder(tmp_path / "state.db") as db:
        for sid, archived in (("short", 40), ("long", 1200)):
            create_session(db, sid, source="desktop")
            messages.append_messages_batch(db, sid, _turns(0, archived))
            _compact(db, sid, 0)
            messages.append_messages_batch(db, sid, _turns(archived, 6))
            hashed["writer"] = 0
            _compact(db, sid, 4)
            work.append(hashed["writer"])
    assert work[1] == work[0]


def test_keys_hashed_inside_the_write_do_not_grow_with_every_carried_tail(tmp_path, hashed):
    """Each compaction carries a tail and leaves a summary behind; neither may be keyed again by the next ones."""
    work = []
    with StoreHolder(tmp_path / "state.db") as db:
        create_session(db, "chat", source="desktop")
        for cycle in range(12):
            messages.append_messages_batch(db, "chat", _turns(cycle * 10, 10))
            hashed["writer"] = 0
            _compact(db, "chat", 5)
            work.append(hashed["writer"])
    assert work[-1] == work[1]


class _Rollback(Exception):
    pass


def _disturb(rng, conn):
    """What another writer can do between the key check and the write: edit, take back or archive shown rows."""
    ids = [row[0] for row in conn.execute("SELECT id FROM messages WHERE active = 1 OR compacted = 1")]
    for _ in range(rng.randint(0, 3)):
        row, other = rng.choice(ids), rng.choice(ids)
        conn.execute(*rng.choice([
            ("UPDATE messages SET (role, content, timestamp) = (SELECT role, content, timestamp FROM messages "
             "WHERE id = ?) WHERE id = ?", (other, row)),
            ("UPDATE messages SET active = 0, compacted = 0 WHERE id = ?", (row,)),
            ("UPDATE messages SET active = 0, compacted = 1 WHERE id = ?", (row,)),
        ]))


def _break_slots(rng, conn):
    """What older builds left behind: a foreign slot or key, a shared or missing uid."""
    ids = [row[0] for row in conn.execute("SELECT id FROM messages")]
    for _ in range(rng.randint(0, 3)):
        column = rng.choice(["display_order", "display_identity", "message_uid"])
        value = "NULL" if rng.random() < 0.3 else f"(SELECT {column} FROM messages WHERE id = {rng.choice(ids)})"
        conn.execute(f"UPDATE messages SET {column} = {value} WHERE id = ?", (rng.choice(ids),))


def test_a_checked_write_leaves_the_same_rows_as_a_walk_of_the_whole_chat(tmp_path):
    from persistence.sqlite.conversation._store.display_reconcile import check_display_keys, reconcile_display_orders

    moved = 0
    for seed in range(4):
        rng = random.Random(seed)
        with StoreHolder(tmp_path / f"{seed}.db") as db:
            create_session(db, "s", source="desktop")
            for step in range(6):
                messages.append_messages_batch(db, "s", [
                    {**turn, "content": rng.choice(["go", "ok", "long " * 700]), "timestamp": 1727000000.0 + step // 2}
                    for turn in _turns(step, rng.randint(2, 6))])
                if rng.random() < 0.6:
                    _compact(db, "s", rng.randint(0, 4))
                db._execute_write(lambda conn, rng=rng: _break_slots(rng, conn))
                check = check_display_keys(db, "s")
                assert check is not None
                results, disturbance = [], rng.random()

                def write(conn, checked, results=results, disturbance=disturbance):
                    _disturb(random.Random(disturbance), conn)
                    sql = "SELECT id, display_order, display_identity FROM messages WHERE active = 1 OR compacted = 1"
                    before = [tuple(row) for row in conn.execute(sql)]
                    reconcile_display_orders(db, conn, "s", checked)
                    results.append([tuple(row) for row in conn.execute(sql)])
                    results.append(before)
                    raise _Rollback

                for checked in (None, check):
                    try:
                        db._execute_write(lambda conn, checked=checked: write(conn, checked))
                    except _Rollback:
                        pass
                assert results[2] == results[0], (seed, step)
                moved += results[0] != results[1]
    assert moved > 6  # the histories really had slots to repair
