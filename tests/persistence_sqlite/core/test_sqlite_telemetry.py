"""In-process SQLite telemetry (``sqlite_telemetry``): the busy/lock/commit numbers, proved without
depending on wall-clock luck, and the guarantee that a default install pays nothing.

The one number these tests cannot fake is a real ``busy_timeout`` expiry: SQLite's busy handler only
gives up after the whole timeout, so a 300 ms timeout yields a lock-wait sample of at least 300 ms by
construction (it is a lower bound, not a race). Everything else — how many increments, which labels,
what the exposition looks like — is exact.
"""

from __future__ import annotations

import re
import sqlite3
import sys
import threading

import pytest

import sqlite_telemetry
from hermes_cli import sqlite_util

_SAMPLE = re.compile(r'([A-Za-z_:][\w:]*)(?:\{([^}]*)\})? (\S+)')


@pytest.fixture(autouse=True)
def _fresh_registry(monkeypatch, tmp_path):
    """Every test starts with an empty registry and a config gate it chose itself."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_SQLITE_TELEMETRY", raising=False)
    sqlite_telemetry.reset()
    yield
    sqlite_telemetry.reset()


@pytest.fixture
def telemetry_on(monkeypatch):
    monkeypatch.setenv("HERMES_SQLITE_TELEMETRY", "1")
    sqlite_telemetry.reset()
    assert sqlite_telemetry.enabled() is True


def _series(kind: str, name: str) -> list[dict]:
    return [entry for entry in sqlite_telemetry.snapshot()[kind] if entry["name"] == name]


def _histogram(name: str, **labels) -> dict | None:
    """The one series matching ``labels`` (``None`` when absent)."""
    for entry in _series("histograms", name):
        if all(entry["labels"].get(key) == value for key, value in labels.items()):
            return entry
    return None


def _counter(name: str, **labels) -> int:
    total = 0
    for entry in _series("counters", name):
        if all(entry["labels"].get(key) == value for key, value in labels.items()):
            total += entry["value"]
    return total


def _open(db_path, **kwargs):
    kwargs.setdefault("wal", False)
    kwargs.setdefault("db_label", "board.db")
    return sqlite_util.open_db(db_path, **kwargs)


def _hold_exclusive(db_path: str) -> sqlite3.Connection:
    """A second connection holding the write lock, so the next writer must wait the busy timeout."""
    holder = sqlite3.connect(db_path, timeout=5)
    holder.execute("BEGIN EXCLUSIVE")
    holder.execute("INSERT INTO t VALUES (0)")
    return holder


# ---------------------------------------------------------------------------
# off by default: no factory, no series, no exposition
# ---------------------------------------------------------------------------


def test_telemetry_is_off_by_default_and_costs_nothing(tmp_path):
    assert sqlite_telemetry.enabled() is False

    conn = _open(tmp_path / "off.db")
    try:
        conn.execute("CREATE TABLE t (x)")
        conn.commit()
    finally:
        conn.close()

    # Not merely "not recorded": the instrumented subclass is never instantiated.
    assert type(conn) is sqlite3.Connection
    assert sqlite_telemetry.snapshot()["histograms"] == []
    assert sqlite_telemetry.snapshot()["counters"] == []
    assert sqlite_telemetry.render_prometheus() == ""


def test_env_flag_enables_and_the_config_key_defaults_off(monkeypatch):
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["database"]["telemetry"] is False

    monkeypatch.setenv("HERMES_SQLITE_TELEMETRY", "true")
    sqlite_telemetry.reset()
    assert sqlite_telemetry.enabled() is True

    monkeypatch.setenv("HERMES_SQLITE_TELEMETRY", "0")
    sqlite_telemetry.reset()
    assert sqlite_telemetry.enabled() is False


# ---------------------------------------------------------------------------
# acceptance: one forced lock -> exactly one busy increment, one lock wait >= timeout
# ---------------------------------------------------------------------------


def test_forced_lock_yields_one_busy_increment_and_one_lock_wait_at_least_the_timeout(tmp_path, telemetry_on):
    db_path = str(tmp_path / "board.db")
    setup = _open(db_path, busy_timeout_ms=50)
    setup.execute("CREATE TABLE t (x)")
    setup.commit()
    setup.close()

    busy_timeout_ms = 300
    # Opened before the lock exists, which is how a gateway holds these: connections are long-lived
    # and contention arrives later. That also proves the labels were stamped at open time.
    writer = _open(db_path, busy_timeout_ms=busy_timeout_ms)
    holder = _hold_exclusive(db_path)
    try:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            with sqlite_util.write_txn(writer):  # BEGIN IMMEDIATE is what blocks
                writer.execute("INSERT INTO t VALUES (1)")
    finally:
        holder.rollback()
        holder.close()
        writer.close()

    # Exactly one expiry: the failed BEGIN IMMEDIATE, and nothing else on that path.
    assert _counter(sqlite_telemetry.BUSY_METRIC, db_label="board.db", op="begin_immediate") == 1

    # A lower bound SQLite itself guarantees: the busy handler only gives up at the deadline, so this
    # is not a race with the scheduler — it cannot come in under the timeout.
    lock_wait = _histogram(sqlite_telemetry.LOCK_WAIT_METRIC, db_label="board.db", op="begin_immediate")
    assert lock_wait is not None
    assert lock_wait["count"] == 1
    assert lock_wait["sum"] >= busy_timeout_ms / 1000

    # Attribution came from open_db, not a default: the label and the mode are the store's own.
    assert lock_wait["labels"]["journal_mode"] == "delete"

    # And the wait is visible in the statement histogram too, which is what a p95 panel reads.
    stmt = _histogram(sqlite_telemetry.STMT_METRIC, db_label="board.db", journal_mode="delete")
    assert stmt is not None and stmt["sum"] >= busy_timeout_ms / 1000


def test_blocked_reader_records_lock_wait_even_though_it_owns_no_timer(tmp_path, telemetry_on):
    """A read that never gets its SHARED lock has no begin/commit statement to time; the connection
    books the statement's whole duration as lock wait, which is the only read-lock signal."""
    db_path = str(tmp_path / "board.db")
    setup = _open(db_path, busy_timeout_ms=50)
    setup.execute("CREATE TABLE t (x)")
    setup.commit()
    setup.close()

    holder = _hold_exclusive(db_path)
    try:
        reader = _open(db_path, busy_timeout_ms=200)
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            reader.execute("SELECT count(*) FROM t")
        reader.close()
    finally:
        holder.rollback()
        holder.close()

    assert _counter(sqlite_telemetry.BUSY_METRIC, db_label="board.db", op="execute") == 1
    lock_wait = _histogram(sqlite_telemetry.LOCK_WAIT_METRIC, db_label="board.db", op="execute")
    assert lock_wait is not None and lock_wait["sum"] >= 0.2


# ---------------------------------------------------------------------------
# commit / rollback / statement histograms
# ---------------------------------------------------------------------------


def test_commit_and_rollback_are_booked_by_kind(tmp_path, telemetry_on):
    db_path = str(tmp_path / "board.db")
    conn = _open(db_path)
    conn.execute("CREATE TABLE t (x)")

    with sqlite_util.write_txn(conn) as writer:
        writer.execute("INSERT INTO t VALUES (1)")

    with pytest.raises(RuntimeError):
        with sqlite_util.write_txn(conn) as writer:
            writer.execute("INSERT INTO t VALUES (2)")
            raise RuntimeError("mid-transaction")

    commit = _histogram(sqlite_telemetry.COMMIT_METRIC, db_label="board.db", op="commit")
    rollback = _histogram(sqlite_telemetry.COMMIT_METRIC, db_label="board.db", op="rollback")
    assert commit is not None and commit["count"] == 1
    assert rollback is not None and rollback["count"] == 1
    # The rollback really happened: the failed row is not in the table.
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 1
    conn.close()


def test_transaction_shape_closes_and_rolls_back_with_telemetry_on(tmp_path, telemetry_on):
    """The one-shot ``transaction`` helper keeps its #69567 contract (always close) while timed."""
    db_path = str(tmp_path / "board.db")
    conn = _open(db_path)
    conn.execute("CREATE TABLE t (x)")
    conn.commit()

    with pytest.raises(RuntimeError):
        with sqlite_util.transaction(conn, immediate=True) as inner:
            inner.execute("INSERT INTO t VALUES (1)")
            raise RuntimeError("boom")
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")  # closed

    assert _histogram(sqlite_telemetry.COMMIT_METRIC, db_label="board.db", op="rollback")["count"] == 1
    assert _histogram(sqlite_telemetry.LOCK_WAIT_METRIC, db_label="board.db", op="begin_immediate")["count"] == 1
    with sqlite3.connect(db_path) as check:
        assert check.execute("SELECT count(*) FROM t").fetchone()[0] == 0


def test_statement_histogram_counts_connection_executes(tmp_path, telemetry_on):
    db_path = str(tmp_path / "board.db")
    conn = _open(db_path)
    conn.execute("CREATE TABLE t (x)")
    for i in range(5):
        conn.execute("INSERT INTO t VALUES (?)", (i,))
    conn.commit()  # the DB-API call, not a statement: not counted
    conn.close()

    stmt = _histogram(sqlite_telemetry.STMT_METRIC, db_label="board.db", journal_mode="delete")
    assert stmt is not None and stmt["count"] == 6  # the CREATE TABLE plus five INSERTs


def test_open_db_records_the_journal_mode_it_produced(tmp_path, telemetry_on):
    """The WAL path books the pragma stack against the mode it settled on; wal=False reads it back."""
    wal_conn = _open(tmp_path / "wal.db", wal=True, db_label="state.db")
    assert sqlite_telemetry.connect_factory(wal_conn)[1] in ("wal", "delete")
    wal_conn.close()

    plain = _open(tmp_path / "plain.db", wal=False, db_label="session-store.db")
    assert sqlite_telemetry.connect_factory(plain) == ("session-store.db", "delete")
    plain.close()

    assert _histogram(sqlite_telemetry.LOCK_WAIT_METRIC, db_label="state.db", op="journal_mode") is not None


def test_journal_mode_decision_is_untouched_by_telemetry(tmp_path, monkeypatch):
    """Instrumentation must not move the mode: same on-disk result with the gate on and off."""
    off = _open(tmp_path / "off.db", wal=True, db_label="state.db")
    off_mode = off.execute("PRAGMA journal_mode").fetchone()[0]
    off.close()

    monkeypatch.setenv("HERMES_SQLITE_TELEMETRY", "1")
    sqlite_telemetry.reset()
    on = _open(tmp_path / "on.db", wal=True, db_label="state.db")
    on_mode = on.execute("PRAGMA journal_mode").fetchone()[0]
    on.close()

    assert off_mode in ("wal", "delete")
    assert on_mode == off_mode


# ---------------------------------------------------------------------------
# the record path: thread safe, and the exposition Prometheus actually gets
# ---------------------------------------------------------------------------


def test_concurrent_records_from_many_threads_are_not_lost(telemetry_on):
    """Per-thread accumulators: no lock on the record path, and a snapshot that still adds up."""
    per_thread, threads = 200, 8

    def work():
        for _ in range(per_thread):
            sqlite_telemetry.record_busy("kanban.db", "begin_immediate", journal_mode="delete")
            sqlite_telemetry.record_commit("kanban.db", "commit", 0.002, journal_mode="delete")

    workers = [threading.Thread(target=work) for _ in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    assert _counter(sqlite_telemetry.BUSY_METRIC, db_label="kanban.db") == per_thread * threads
    assert _histogram(sqlite_telemetry.COMMIT_METRIC, db_label="kanban.db")["count"] == per_thread * threads


def test_scrape_concurrent_with_first_observations_never_raises(telemetry_on):
    """A scrape must never iterate a dict the record path is growing.

    Regression for the 500 this shipped with: ``merge()`` held the registry lock but the record path
    inserted a thread's *first* ``(metric, db_label, journal_mode, op)`` key without it, so a scrape
    landing on that resize raised ``RuntimeError: dictionary changed size during iteration``. Every
    observation below is a first observation for its key, and the switch interval is forced down to
    10 µs — at the 5 ms default the window is narrow enough that the original probe saw 0 failures
    in 4232 scrapes, so leaving it unforced would make this a coin flip instead of a regression.
    """
    writers, per_writer = 6, 800
    previous_interval = sys.getswitchinterval()
    stop = threading.Event()
    errors: list[str] = []
    scrapes = [0]

    def write(tid: int) -> None:
        for n in range(per_writer):
            sqlite_telemetry.record_commit(f"db{tid}", "commit", 0.001, journal_mode=f"m{n}")
            sqlite_telemetry.record_busy(f"db{tid}", f"op{n}", journal_mode="delete")

    def scrape() -> None:
        while not stop.is_set():
            try:
                sqlite_telemetry.render_prometheus()
            except BaseException as exc:  # noqa: BLE001 - the failure under test is any exception
                errors.append(f"{type(exc).__name__}: {exc}")
                stop.set()
                return
            scrapes[0] += 1

    worker_threads = [threading.Thread(target=write, args=(tid,)) for tid in range(writers)]
    scraper = threading.Thread(target=scrape)
    sys.setswitchinterval(1e-5)
    try:
        scraper.start()
        for thread in worker_threads:
            thread.start()
        for thread in worker_threads:
            thread.join()
        stop.set()
        scraper.join()
        # One scrape after the writers are gone: still must not raise, and must show every key.
        sqlite_telemetry.render_prometheus()
    finally:
        sys.setswitchinterval(previous_interval)

    assert errors == [], f"scrape raised while a writer inserted its first key: {errors}"
    assert scrapes[0] > 0

    # Nothing lost or double-booked while the snapshots were copying: the merged view adds up to
    # exactly what the writer threads recorded.
    snapshot = sqlite_telemetry.snapshot()
    histogram_counts: dict[str, int] = {}
    for entry in snapshot["histograms"]:
        if entry["name"] == sqlite_telemetry.COMMIT_METRIC:
            label = entry["labels"]["db_label"]
            histogram_counts[label] = histogram_counts.get(label, 0) + entry["count"]
    counter_totals: dict[str, int] = {}
    for entry in snapshot["counters"]:
        if entry["name"] == sqlite_telemetry.BUSY_METRIC:
            label = entry["labels"]["db_label"]
            counter_totals[label] = counter_totals.get(label, 0) + entry["value"]

    expected = {f"db{tid}": per_writer for tid in range(writers)}
    assert histogram_counts == expected
    assert counter_totals == expected
    commit_series = [e for e in snapshot["histograms"]
                     if e["name"] == sqlite_telemetry.COMMIT_METRIC]
    assert len(commit_series) == writers * per_writer  # one series per key: nothing dropped


def test_an_update_takes_no_lock_but_a_first_observation_does(telemetry_on):
    """The record path's cost property, pinned: updating an existing key never takes the bucket lock
    (a mutex on every statement is how instrumentation becomes the outage), while growing a dict —
    the one write a scrape must not race — always does."""

    class _Forbidden:
        """A bucket lock that fails the test if the record path acquires it."""

        def __enter__(self):
            raise AssertionError("the record path took the bucket lock to update an existing key")

        def __exit__(self, *exc_info):
            return False

    # Pre-warm this thread's bucket with all three keys, so the loop below is pure update traffic.
    sqlite_telemetry.record_commit("kanban.db", "commit", 0.001, journal_mode="delete")
    sqlite_telemetry.record_busy("kanban.db", "begin_immediate", journal_mode="delete")
    sqlite_telemetry.record_stmt("kanban.db", 0.001, journal_mode="delete")
    bucket, shared = sqlite_telemetry._registry.bucket()
    assert not shared

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bucket, "lock", _Forbidden())
        for _ in range(100):
            sqlite_telemetry.record_commit("kanban.db", "commit", 0.001, journal_mode="delete")
            sqlite_telemetry.record_busy("kanban.db", "begin_immediate", journal_mode="delete")
            sqlite_telemetry.record_stmt("kanban.db", 0.001, journal_mode="delete")

        # ... and the complement: a brand-new key must take it, which is what keeps a scrape from
        # iterating a dict mid-resize.
        with pytest.raises(AssertionError, match="took the bucket lock"):
            sqlite_telemetry.record_commit("kanban.db", "commit", 0.001, journal_mode="wal")
        with pytest.raises(AssertionError, match="took the bucket lock"):
            sqlite_telemetry.record_busy("kanban.db", "commit", journal_mode="wal")

    # The rejected first observations left no partial state behind.
    assert _histogram(sqlite_telemetry.COMMIT_METRIC, db_label="kanban.db", journal_mode="wal") is None
    commit = _histogram(sqlite_telemetry.COMMIT_METRIC, db_label="kanban.db")
    assert commit is not None and commit["count"] == 101


def test_prometheus_exposition_is_well_formed(tmp_path, telemetry_on):
    conn = _open(tmp_path / "board.db")
    conn.execute("CREATE TABLE t (x)")
    conn.commit()
    with sqlite_util.write_txn(conn) as writer:
        writer.execute("INSERT INTO t VALUES (1)")
    conn.close()

    text = sqlite_telemetry.render_prometheus()
    assert "# TYPE sqlite_lock_wait_seconds histogram" in text
    assert "SELECT" not in text and "CREATE" not in text  # never labelled by SQL text

    # Every histogram series must expose a monotonic _bucket set ending at +Inf == its _count;
    # a mismatch is what makes histogram_quantile silently lie.
    series: dict[tuple[str, tuple], dict] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.fullmatch(line)
        assert match, line
        name, labels, value = match.group(1), match.group(2) or "", float(match.group(3))
        parts = dict(piece.split("=", 1) for piece in labels.split(",")) if labels else {}
        if name.endswith("_bucket"):
            boundary = parts.pop("le")
            entry = series.setdefault((name.removesuffix("_bucket"), tuple(sorted(parts.items()))),
                                      {"le": {}, "count": None})
            entry["le"][boundary] = value
        elif name.endswith("_count"):
            entry = series.setdefault((name.removesuffix("_count"), tuple(sorted(parts.items()))),
                                      {"le": {}, "count": None})
            entry["count"] = value

    assert series, "no histogram series rendered"
    for key, entry in series.items():
        assert entry["count"] is not None and entry["count"] > 0, key
        assert entry["le"].pop('"+Inf"') == entry["count"], key
        bounds = sorted(entry["le"].items(), key=lambda item: float(item[0].strip('"')))
        cumulative = [value for _, value in bounds]
        assert cumulative == sorted(cumulative), key
        assert all(value <= entry["count"] for value in cumulative), key

    # The documented label set, in the documented order: db_label, journal_mode, op.
    for metric in (sqlite_telemetry.LOCK_WAIT_METRIC, sqlite_telemetry.STMT_METRIC,
                   sqlite_telemetry.COMMIT_METRIC):
        counts = [line for line in text.splitlines() if line.startswith(f"{metric}_count{{")]
        assert counts
        for line in counts:
            assert re.fullmatch(
                r'\w+_count\{db_label="[^"]*",journal_mode="[^"]*",op="[^"]*"\} \d+', line), line


def test_prometheus_counter_exposition(telemetry_on):
    sqlite_telemetry.record_busy("kanban.db", "begin_immediate", journal_mode="delete")
    sqlite_telemetry.record_busy("kanban.db", "begin_immediate", journal_mode="delete")
    text = sqlite_telemetry.render_prometheus()
    assert "# TYPE sqlite_busy_timeout_total counter" in text
    assert 'sqlite_busy_timeout_total{db_label="kanban.db",journal_mode="delete",op="begin_immediate"} 2' in text


def test_snapshot_exposes_quantile_inputs(tmp_path, telemetry_on):
    conn = _open(tmp_path / "board.db")
    conn.execute("CREATE TABLE t (x)")
    conn.commit()
    conn.close()

    snapshot = sqlite_telemetry.snapshot()
    assert snapshot["pid"] > 0
    assert snapshot["histograms"]
    for entry in snapshot["histograms"]:
        assert set(entry["labels"]) == {"db_label", "journal_mode", "op"}
        # The last bucket row is +Inf and equals count, so a client can compute p50/p95 itself.
        assert entry["buckets"][-1] == [None, entry["count"]]
