"""On a WAL store one session_search reply shows one stored state while another connection commits, through a
tool-opened reader and the agent's own handle; no lock of the handle is held meanwhile. Rollback-journal stores keep
their separate reads: no snapshot, no refusal."""
import json
import re
import sqlite3
import threading
from contextlib import contextmanager

import pytest

import tools.session_search_tool as tool
from persistence.sqlite._holder import StoreHolder
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture(params=["wal", "delete"])
def store(request, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(f"database:\n  journal_mode: {request.param}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    with open_persistence(profile_scope(home=home), eager=True) as db:
        seed_session(db, "c", "cli", title="v1|topic")
        ids = seed_messages(db, "c", *[{"role": "user", "content": f"v1|row {i} needle"} for i in range(6)])
        yield home, db, ids


@pytest.mark.parametrize("store", ["wal"], indirect=True)
@pytest.mark.parametrize("route", ["reader", "agent"])
@pytest.mark.parametrize("shape", ["scroll", "read", "discover", "insession"])
def test_a_reply_never_mixes_two_stored_states(store, monkeypatch, route, shape):
    home, db, ids = store
    args = {"scroll": dict(session_id="c", around_message_id=ids[2]), "read": dict(session_id="c"),
            "discover": dict(query="needle"), "insession": dict(query="needle", session_id="c")}[shape]
    other, version, orig = sqlite3.connect(home / "state.db", isolation_level=None, timeout=0), [1], StoreHolder._read_ctx_gen

    def commit(sql):
        if not sql.lstrip().startswith("SELECT"):
            return
        version[0] += 1
        other.execute("BEGIN IMMEDIATE")
        other.execute("UPDATE messages SET content = ? || substr(content, instr(content, '|'))", (f"v{version[0]}",))
        other.execute("UPDATE sessions SET title = ? WHERE id = 'c'", (f"v{version[0]}|topic",))
        other.execute("COMMIT")

    @contextmanager
    def traced(self, **kw):
        with orig(self, **kw) as conn:
            if conn is not None:
                conn.set_trace_callback(commit)
            yield conn
    monkeypatch.setattr(StoreHolder, "_read_ctx_gen", traced)
    reply = json.loads(tool.session_search(**args, persistence=db if route == "agent" else None))
    other.close()
    assert reply["success"], reply
    assert version[0] > 1
    assert len(set(re.findall(r"v(\d+)\|", json.dumps(reply)))) == 1, reply


def test_another_thread_uses_the_handle_while_a_reply_is_built(store, monkeypatch):
    home, _, ids = store
    with open_persistence_reader(home) as reader:
        reader.ready()
        holder, inside, leave, orig = raw_holder(reader), threading.Event(), threading.Event(), tool._dispatch

        def slow(*args, **kwargs):
            out = orig(*args, **kwargs)
            holder.get_meta("x")  # takes the handle's own lock
            inside.set()
            leave.wait(10)
            return out
        monkeypatch.setattr(tool, "_dispatch", slow)
        replies = []
        worker = threading.Thread(target=lambda: replies.append(json.loads(tool.session_search(
            session_id="c", around_message_id=ids[2], persistence=reader))), daemon=True)
        worker.start()
        try:
            assert inside.wait(5)
            assert holder._lock.acquire(timeout=1)
            holder._lock.release()
        finally:
            leave.set()
        worker.join(5)
        assert replies and replies[0]["success"]


@pytest.mark.parametrize("store", ["delete"], indirect=True)
@pytest.mark.parametrize("route", ["reader", "agent"])
def test_a_rollback_journal_store_gets_no_snapshot(store, route):
    home, db, _ = store
    with open_persistence_reader(home) as reader:
        reader.ready()
        handle = db if route == "agent" else reader
        holder, seen = raw_holder(handle), []
        holder._conn.set_trace_callback(seen.append)
        with holder._lock, handle.messages.read_snapshot(pin_only=True) as check:  # would hang if it took the lock
            assert not check.pinned and not check()
        assert seen == [] and holder._pinned_read_conn() is None
        with sqlite3.connect(home / "state.db", timeout=0) as other, handle.messages.read_snapshot(pin_only=True):
            handle.sessions.get("c")
            other.execute("UPDATE sessions SET title = 'v2|topic' WHERE id = 'c'")
            other.commit()  # no read transaction is left open to hold it up


@pytest.mark.parametrize("store", ["wal"], indirect=True)
@pytest.mark.parametrize("route", ["reader", "agent"])
def test_at_the_reader_limit_a_reply_is_read_as_before(store, monkeypatch, route):
    home, db, ids = store
    with open_persistence_reader(home) as reader:
        reader.ready()
        handle = db if route == "agent" else reader
        holder = raw_holder(handle)
        while holder._evict_one_idle_read_conn():
            pass
        monkeypatch.setattr(type(holder._read_budget), "acquire", lambda self, owner: False)
        monkeypatch.setattr("persistence.sqlite._state.readpool._READ_POOL_WAIT_S", 0.0)
        reply = json.loads(tool.session_search(session_id="c", around_message_id=ids[2], persistence=handle))
    assert reply["success"], reply


@pytest.mark.parametrize("store", ["wal"], indirect=True)
def test_a_read_only_snapshot_returns_its_reader_slot(store):
    home, _, _ = store
    with open_persistence_reader(home) as reader:
        reader.ready()
        for _ in range(20):  # more than the per-file limit
            with reader.messages.read_snapshot(pin_only=True) as check:
                assert check.pinned and check()
        with pytest.raises(RuntimeError), reader.messages.read_snapshot(pin_only=True):
            raise RuntimeError
        with reader.messages.read_snapshot(pin_only=True) as check:
            assert check.pinned
        with reader.messages.read_snapshot() as check:  # other callers keep the checked reads
            assert not check.pinned


@pytest.mark.parametrize("store", ["wal"], indirect=True)
def test_search_snapshot_reserves_capacity_before_checkout_and_releases_on_fallback(store, monkeypatch):
    _, db, _ = store
    holder = raw_holder(db)
    permit = threading.BoundedSemaphore(1)
    monkeypatch.setattr(holder._read_budget, "search_permits", permit)
    checkout = holder._checkout_read_conn
    for available in (True, False):
        def checked(**kwargs):
            assert not permit.acquire(blocking=False), "snapshot bypassed search admission"
            return checkout(**kwargs) if available else None

        monkeypatch.setattr(holder, "_checkout_read_conn", checked)
        with db.messages.read_snapshot(pin_only=True) as check:
            assert check.pinned is available
            if not available:
                assert permit.acquire(blocking=False), "fallback would wait on its own permit"
                permit.release()
        assert permit.acquire(blocking=False)
        permit.release()


@pytest.mark.parametrize("store", ["wal"], indirect=True)
def test_a_snapshot_that_ends_early_is_read_again(store, monkeypatch):
    _, db, ids = store
    holder, orig, calls = raw_holder(db), tool._dispatch, []

    def ends_early(*args, **kwargs):
        out = orig(*args, **kwargs)
        calls.append(1)
        if len(calls) == 1:
            holder._pinned_read_conn().execute("ROLLBACK")
        return out
    monkeypatch.setattr(tool, "_dispatch", ends_early)
    assert json.loads(tool.session_search(session_id="c", around_message_id=ids[2], persistence=db))["success"]
    assert len(calls) == 2
