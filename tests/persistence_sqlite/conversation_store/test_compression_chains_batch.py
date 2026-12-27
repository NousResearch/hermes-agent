"""``get_compression_chains`` walks every root of a list page in one query and gives each the chain the hop-by-hop walk
gives, whatever the children, their order and the shape of the parent links."""

import json
import random
from contextlib import closing

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.compression import get_compression_chain, get_compression_chains
from persistence.sqlite.conversation._store.session_list import project_compression_tips

COLUMNS = ("id", "parent_session_id", "source", "created_source", "model_config", "end_reason", "ended_at", "started_at",
           "last_activity_at")
CONFIGS = (None, None, None, None, "{broken", json.dumps({"_branched_from": "x"}), json.dumps({"_delegate_from": "x"}),
           json.dumps({"_reset_from": "x"}), json.dumps({"_delegate_from": "x", "_chat_adopted": 1}))


def _insert(holder, rows):
    marks = ", ".join("?" for _ in COLUMNS)
    with holder._lock:
        holder._conn.execute("PRAGMA foreign_keys=OFF")  # a child is stored before its parent, and a loop has no first row
    holder._execute_write(lambda conn: conn.executemany(
        f"INSERT INTO sessions({', '.join(COLUMNS)}) VALUES({marks})", rows))


def _graph(rng, prefix):
    """Sessions with random parents, so some share a parent, some loop, and few values: ties are common."""
    ids = [f"{prefix}-{number}" for number in range(24)]
    rows, messages = [], []
    for sid in ids:
        end = rng.choice(("compression",) * 5 + ("ws_orphan_reap", None))
        rows.append((sid, rng.choice([*ids, None]), rng.choice(("cli", "cli", "cli", "tool", "subagent", None)) or "",
                     rng.choice((None, "cli", "subagent")), rng.choice(CONFIGS), end, rng.choice((5.0, 6.0)) if end else None,
                     float(rng.randrange(3)), rng.choice((None, None, 7.0, 8.0))))
        messages += [(sid, "user", "m", float(rng.randrange(12))) for _ in range(rng.randrange(3))]
    return ids, rows, messages


@pytest.fixture(params=("current", "no created_source"))
def store(request, tmp_path):
    with closing(StoreHolder(tmp_path / "state.db")) as holder:
        yield holder, request.param == "current"


def _finish(holder, current):
    """An old store: every reader falls back to the step without ``created_source``."""
    if current:
        return
    def drop(conn):
        for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger' AND sql LIKE '%created_source%'").fetchall():
            conn.execute(f"DROP TRIGGER {name}")
        for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index' AND sql LIKE '%created_source%'").fetchall():
            conn.execute(f"DROP INDEX {name}")
        conn.execute("ALTER TABLE sessions DROP COLUMN created_source")
    holder._execute_write(drop)


def test_random_graphs_walk_as_hop_by_hop(store):
    holder, current = store
    everything = []
    for seed in range(40):
        ids, rows, messages = _graph(random.Random(seed), f"g{seed}")
        _insert(holder, rows)
        holder._execute_write(lambda conn: conn.executemany(
            "INSERT INTO messages(session_id, role, content, timestamp) VALUES(?, ?, ?, ?)", messages))
        everything += ids
    _finish(holder, current)
    expected = {sid: get_compression_chain(holder, sid) for sid in everything}
    assert get_compression_chains(holder, everything) == expected
    assert max(map(len, expected.values())) > 4  # the graphs do hold chains


def _row(sid, parent, *, end="compression", activity=None, started=1.0):
    return (sid, parent, "cli", "cli", None, end, 2.0 if end else None, started, activity)


def test_long_looping_and_absent_chains(store):
    holder, current = store
    long = [f"l{number}" for number in range(1100)]
    _insert(holder, [_row(sid, long[number - 1] if number else None) for number, sid in enumerate(long)])
    _insert(holder, [_row("a", "c"), _row("b", "a"), _row("c", "b"), _row("self", "self"), _row("into", None), _row("alone", None),
                     _row("x", "z"), _row("y", "x"), _row("z", "y")])
    holder._write_sql("UPDATE sessions SET parent_session_id = 'into' WHERE id = 'a'")
    _finish(holder, current)
    asked = [long[0], long[400], "a", "b", "self", "into", "x", "z", "alone", "missing", long[-1]]
    chains = get_compression_chains(holder, asked)
    assert chains == {sid: get_compression_chain(holder, sid) for sid in asked}
    assert chains[long[400]] == long[400:]
    assert len(chains[long[0]]) == 1001  # the walk's own bound
    assert (chains["into"], chains["self"], chains["missing"]) == (["into", "a", "b", "c"], ["self"], ["missing"])
    assert (chains["x"], chains["z"]) == (["x", "y", "z"], ["z", "x", "y"])
    assert get_compression_chains(holder, []) == {}


def test_a_page_of_compressed_chats_takes_one_chain_query(tmp_path):
    with closing(StoreHolder(tmp_path / "state.db")) as holder:
        _insert(holder, [_row(f"r{root}-{hop}", f"r{root}-{hop - 1}" if hop else None, end="compression" if hop < 5 else None)
                         for root in range(12) for hop in range(6)])
        statements = []
        with holder._read_ctx() as conn:
            conn.set_trace_callback(statements.append)
            page = project_compression_tips(
                holder, [{"id": f"r{root}-0", "end_reason": "compression", "title": None} for root in range(12)], True)
            conn.set_trace_callback(None)
        assert [row["id"] for row in page] == [f"r{root}-5" for root in range(12)]
        assert page[3]["_lineage_ids"] == [f"r3-{hop}" for hop in range(6)]
        assert len([sql for sql in statements if "parent_session_id = parent.id" in sql]) == 1
