"""The accounting queue applies a burst from many sessions in one write, with the totals of applying each delta alone,
and falls back to one write per delta when one of them fails."""

import logging
import random
import sqlite3
import threading
from contextlib import closing

import pytest

from persistence import PermanentStoreError
from persistence.sqlite import _holder
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.write import WriterMutexTimeout
from persistence.sqlite.conversation import usage as sqlite_usage
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.usage import update_token_counts
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder

SESSIONS = tuple(f"s{number}" for number in range(5))
ROUTE = {"billing_provider": "prov", "billing_base_url": "https://api.example.test", "source": "cli"}


@pytest.fixture
def db(tmp_path):
    with closing(StoreHolder(tmp_path / "state.db")) as holder:
        for session_id in SESSIONS:
            create_session(holder, session_id, "cli")
        yield holder


@pytest.fixture
def applied(monkeypatch):
    calls, apply = [], sqlite_usage.update_token_counts

    def recording(holder, session_id, **kwargs):
        calls.append((session_id, kwargs["input_tokens"]))
        if kwargs.get("model") == "bad":
            raise sqlite3.IntegrityError("this delta cannot be stored")
        return apply(holder, session_id, **kwargs)

    monkeypatch.setattr(sqlite_usage, "update_token_counts", recording)
    return calls


def _delta(session_id, tokens, model="m", **more):
    return session_id, {"input_tokens": tokens, "output_tokens": 1, "api_call_count": 1, "model": model, **ROUTE, **more}


def _stored(holder):
    skipped = {"started_at", "first_seen", "last_seen"}
    return [[{key: row[key] for key in row.keys() if key not in skipped} for row in holder._read_all(sql)] for sql in (
        "SELECT * FROM sessions ORDER BY id",
        "SELECT * FROM session_model_usage ORDER BY session_id, model, billing_provider, billing_base_url, billing_mode, task")]


def _input_tokens(holder):
    return {row[0]: row[1] for row in holder._read_all("SELECT id, input_tokens FROM sessions")}


def test_an_interleaved_burst_is_one_write_with_a_run_per_session(db, applied):
    writes = db._write_count
    assert db._apply_token_batch([_delta(sid, tokens) for tokens in (1, 10, 100) for sid in SESSIONS]) is True
    assert applied == [(sid, 111) for sid in SESSIONS]
    assert db._write_count == writes + 1
    assert _input_tokens(db) == dict.fromkeys(SESSIONS, 111)


def test_a_route_change_or_an_absolute_report_ends_only_its_own_sessions_run(db, applied):
    a, b = SESSIONS[:2]
    db._apply_token_batch([
        _delta(a, 1), _delta(b, 1), _delta(a, 2, "other"), _delta(b, 2), _delta(a, 4), _delta(a, 8),
        _delta(b, 50, absolute=True), _delta(a, 16), _delta(b, 4)])
    assert applied == [(a, 1), (b, 3), (a, 2), (a, 28), (b, 50), (b, 4)]
    totals = _input_tokens(db)
    assert (totals[a], totals[b]) == (31, 54)


@pytest.mark.parametrize("seed", range(6))
def test_random_bursts_store_what_single_deltas_store(tmp_path, db, seed):
    rng = random.Random(seed)
    batch = []
    for _ in range(rng.choice((2, 40, 200))):
        session_id, kwargs = _delta(
            rng.choice((*SESSIONS, "not created yet")), rng.randrange(1000), rng.choice(("m", "m", "m", "other", None)),
            cache_read_tokens=rng.randrange(9), task=rng.choice(("", "", "", "voice_chat")),
            estimated_cost_usd=rng.choice((None, 0.25, 0.5)), actual_cost_usd=rng.choice((None, None, 0.125)),
            cost_status=rng.choice((None, "estimated")), prompt_cache_clock=rng.choice((None, None, "c1", "c2")))
        if rng.random() < 0.05:
            kwargs["absolute"] = True
        batch.append((session_id, kwargs))
    db._apply_token_batch([(session_id, dict(kwargs)) for session_id, kwargs in batch])
    alone = tmp_path / "alone" / "state.db"
    alone.parent.mkdir()
    with closing(StoreHolder(alone)) as other:
        for session_id in SESSIONS:
            create_session(other, session_id, "cli")
        for session_id, kwargs in batch:
            update_token_counts(other, session_id, **kwargs)
        assert _stored(db) == _stored(other)


def test_one_bad_delta_loses_only_itself(db, applied, caplog):
    a, b, c = SESSIONS[:3]
    with caplog.at_level(logging.WARNING, logger="hermes_state"):
        assert db._apply_token_batch([_delta(a, 1), _delta(b, 2, "bad"), _delta(c, 4)]) is True
    totals = _input_tokens(db)
    assert (totals[a], totals[b], totals[c]) == (1, 0, 4)
    assert [record.getMessage() for record in caplog.records] == [
        f"async token accounting: apply failed (session={b}): this delta cannot be stored"]
    assert db._joined_write is None


def test_deltas_are_not_applied_again_after_a_failed_commit(db, applied, caplog):
    """The commit may have landed: a second pass could count every delta twice."""
    class LandedThenFailed:
        def __init__(self, conn):
            self._conn = conn

        def commit(self):
            self._conn.commit()
            raise sqlite3.OperationalError("disk I/O error")

        def __getattr__(self, name):
            return getattr(self._conn, name)

    real = db._conn
    db._conn = LandedThenFailed(real)
    try:
        with caplog.at_level(logging.WARNING, logger="hermes_state"):
            assert db._apply_token_batch([_delta(SESSIONS[0], 1), _delta(SESSIONS[1], 2)]) is True
    finally:
        db._conn = real
    assert len(applied) == 2
    assert _input_tokens(db)[SESSIONS[1]] == 2
    assert "commit of 2 delta(s) failed" in caplog.text


@pytest.mark.parametrize("writer_blocks_the_retry", [False, True])
def test_a_commit_that_rolled_back_loses_no_delta(tmp_path, monkeypatch, writer_blocks_the_retry):
    """Under ``journal_mode: delete`` a reader blocks COMMIT and leaves the transaction open, so nothing landed. The
    batch must still be stored, also when the last retry then fails before it reaches the deltas."""
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("database:\n  journal_mode: delete\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    path, retries = home / "state.db", []
    with closing(StoreHolder(path)) as db, closing(sqlite3.connect(path, isolation_level=None)) as reader, \
            closing(sqlite3.connect(path, isolation_level=None)) as writer:
        assert writer.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        for session_id in SESSIONS[:2]:
            create_session(db, session_id, "cli")
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM sessions").fetchone()

        def retry(*_args):
            retries.append(None)
            if writer_blocks_the_retry and len(retries) == 1:
                writer.execute("BEGIN IMMEDIATE")
                return True
            for conn in (reader, writer):
                if conn.in_transaction:
                    conn.rollback()
            return False

        monkeypatch.setattr(db, "_sleep_before_write_retry", retry)
        assert db._apply_token_batch([_delta(SESSIONS[0], 11), _delta(SESSIONS[1], 22)]) is True
        assert len(retries) == 1 + writer_blocks_the_retry
        stored = {SESSIONS[0]: 11, SESSIONS[1]: 22}
        assert _input_tokens(db) == stored
        assert dict(map(tuple, db._read_all("SELECT session_id, input_tokens FROM session_model_usage"))) == stored


def test_a_busy_writer_mutex_hands_the_rest_back_in_order(db, applied, monkeypatch):
    """The second write of a long backlog is refused: the first stays applied, the rest waits its turn, in order."""
    monkeypatch.setattr(StoreHolder, "_TOKEN_DELTAS_PER_WRITE", 2)
    write, writes = db._execute_write, []

    def refusing(fn, patience_s=None, **options):
        if db._joined_write is None:
            writes.append(fn)
            if len(writes) == 2:
                raise WriterMutexTimeout("busy")
        return write(fn, patience_s=patience_s, **options)

    monkeypatch.setattr(db, "_execute_write", refusing)
    batch = [_delta(sid, number) for number, sid in enumerate(SESSIONS, 1)]
    assert db._apply_token_batch(batch) is False
    assert [(sid, kwargs["input_tokens"]) for sid, kwargs in db._token_queue] == [("s2", 3), ("s3", 4), ("s4", 5)]
    assert db.flush_token_counts() is True
    assert _input_tokens(db) == {sid: number for number, sid in enumerate(SESSIONS, 1)}


def test_flush_and_close_see_a_whole_burst(tmp_path):
    path = tmp_path / "burst" / "state.db"
    path.parent.mkdir()
    db = StoreHolder(path)
    for session_id in SESSIONS:
        create_session(db, session_id, "cli")

    def report(session_id):
        for tokens in range(1, 101):
            db.queue_token_counts(session_id, **_delta(session_id, tokens)[1])

    threads = [threading.Thread(target=report, args=(session_id,)) for session_id in SESSIONS]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert db.flush_token_counts() is True
    assert _input_tokens(db) == dict.fromkeys(SESSIONS, 5050)
    for session_id in SESSIONS * 20:
        db.queue_token_counts(session_id, **_delta(session_id, 1)[1])
    db.close()
    with closing(StoreHolder(path, read_only=True)) as reader:
        assert _input_tokens(reader) == dict.fromkeys(SESSIONS, 5070)


def test_only_the_applying_thread_joins_the_batch(db, monkeypatch):
    """Another thread's write during a batch waits for it; it must not slip into the open transaction."""
    apply, other, order = _holder._token_delta_applier, [], []

    def applying(holder, session_id, kwargs):
        if not other:
            other.append(threading.Thread(target=lambda: (holder.set_meta("probe", "1"), order.append("other"))))
            other[0].start()
            other[0].join(0.2)
            assert other[0].is_alive()
        apply(holder, session_id, kwargs)
        order.append("delta")

    monkeypatch.setattr(_holder, "_token_delta_applier", applying)
    db._apply_token_batch([_delta(SESSIONS[0], 1), _delta(SESSIONS[1], 2)])
    other[0].join(10)
    assert order == ["delta", "delta", "other"]
    assert db.get_meta("probe") == "1"


@pytest.mark.parametrize(("case", "outcome", "rows"), [
    ("conflict", False, ("active", "existing")),
    ("abort", "child refused", ("active", None)),
    ("success", True, ("cleared", "active")),
])
def test_joined_meta_replacement_is_atomic_inside_accounting_batch(tmp_path, monkeypatch, case, outcome, rows):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        db = raw_holder(store)
        a, b = SESSIONS[:2]
        for sid in (a, b):
            create_session(db, sid, "cli")
        meta = store.state_meta
        meta.set("parent", "active")
        if case == "conflict":
            meta.set("child", "existing")
        if case == "abort":
            db._write_sql(
                "CREATE TRIGGER refuse_child BEFORE INSERT ON state_meta "
                "WHEN NEW.key = 'child' BEGIN SELECT RAISE(ABORT, 'child refused'); END"
            )

        # Handle the refusal between two real deltas so the outer batch commits.
        apply = _holder._token_delta_applier
        outcomes = []

        def applying(holder, session_id, kwargs):
            apply(holder, session_id, kwargs)
            if session_id == a:
                try:
                    outcomes.append(meta.replace_many(
                        {"parent": "active", "child": None}, {"parent": "cleared", "child": "active"}))
                except PermanentStoreError as exc:
                    outcomes.append(str(exc))

        monkeypatch.setattr(_holder, "_token_delta_applier", applying)
        assert db._apply_in_one_write([_delta(a, 11), _delta(b, 22)])
        assert outcomes == [outcome]
        totals = _input_tokens(db)
        assert (totals[a], totals[b]) == (11, 22)
        assert meta.get_many(("parent", "child")) == rows
