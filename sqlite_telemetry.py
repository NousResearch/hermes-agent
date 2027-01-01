"""In-process SQLite lock-wait / commit / busy telemetry for the shared stores.

``PRAGMA busy_timeout`` is set explicitly by :func:`sqlite_support.open_db` "so it is observable", but
nothing ever observed it: the only way to learn that a gateway turn spent four seconds waiting for a
lock was to infer it from mount-level probes and a log tail. This module is the in-process half of
that picture — the cost as *this* process experiences it, attributed to the store it belongs to.

Off unless ``database.telemetry: true`` (or ``HERMES_SQLITE_TELEMETRY=1`` for a one-off probe), so no
other deployment pays for it.

What is collected, all keyed by ``(db_label, journal_mode, op)``:

``sqlite_lock_wait_seconds``   histogram — time inside the statement that takes a lock: ``BEGIN
                               IMMEDIATE``, ``COMMIT``/``ROLLBACK`` (both in
                               ``hermes_cli.sqlite_util``) and the journal-mode pragma stack
                               (``apply_wal_with_fallback``, which needs exclusivity to leave WAL).
``sqlite_commit_seconds``      histogram — ``COMMIT`` and ``ROLLBACK`` duration, i.e. the
                               journal/fsync cost of *that* store rather than of a synthetic probe.
``sqlite_stmt_seconds``        histogram — ``Connection.execute`` duration (never labelled by SQL
                               text: bounded cardinality beats per-query insight here).
``sqlite_busy_timeout_total``  counter — one increment per ``OperationalError`` whose text is
                               ``database is locked``/``busy``: the busy handler gave up. Note that
                               the journal-mode flip under ``busy_timeout=0`` reports the same text,
                               so ``op`` separates a real timeout from that immediate refusal.

Cost: the fast path is one module-global ``bool`` read, a ``threading.local`` lookup, a
``time.perf_counter_ns()`` (~80 ns on CPython 3.14) and a plain dict update into the calling
thread's own accumulator — **a key that already exists is updated without taking any lock**, because
a telemetry mutex on every statement in the gateway is how instrumentation becomes the outage. The
one record-path operation that must be serialized is the *first* observation of a key, whose
``dict.__setitem__`` resizes a dict a concurrent scrape may be reading: growth and the scrape's copy
take the same per-bucket lock, so ``GET /metrics`` merges from snapshots it owns rather than
iterating dicts other threads are growing.

Threads are registered once, on their first record. Past ``_MAX_THREAD_BUCKETS`` live accumulators
the remainder share one overflow bucket guarded by the snapshot lock: still correct, just locked.

Read the numbers with :func:`snapshot` (JSON, for an external exporter) or
:func:`render_prometheus` (text, served at ``GET /metrics`` by the gateway's API server).
"""

from __future__ import annotations

import bisect
import contextlib
import os
import sqlite3
import threading
import time
from typing import Any

__all__ = [
    "BUSY_METRIC",
    "COMMIT_METRIC",
    "COUNTER_METRICS",
    "HISTOGRAM_METRICS",
    "LOCK_WAIT_METRIC",
    "STMT_METRIC",
    "TelemetryConnection",
    "busy_error",
    "connect_factory",
    "enabled",
    "now_ns",
    "prepare_key",
    "record_busy",
    "record_commit",
    "record_lock_wait",
    "record_prepared",
    "record_stmt",
    "render_prometheus",
    "reset",
    "snapshot",
    "stamp",
    "statement_op",
]

LOCK_WAIT_METRIC = "sqlite_lock_wait_seconds"
COMMIT_METRIC = "sqlite_commit_seconds"
STMT_METRIC = "sqlite_stmt_seconds"
BUSY_METRIC = "sqlite_busy_timeout_total"

# Upper bounds of the histogram buckets, in seconds. Log-ish spacing so a p95 of "a busy timeout
# expired" (5 s default) and a p95 of "the fuse mount was slow" (tens of ms) are both resolvable.
_BUCKETS: tuple[float, ...] = (
    0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
_INF = len(_BUCKETS)  # index of the +Inf bucket
HISTOGRAM_METRICS = (LOCK_WAIT_METRIC, COMMIT_METRIC, STMT_METRIC)
COUNTER_METRICS = (BUSY_METRIC,)
# Label order of every series: (db_label, journal_mode, op). Kept next to the metric names so the
# exposition and the snapshot cannot drift from the keys the record path builds.
_LABEL_NAMES = ("db_label", "journal_mode", "op")

_HELP = {
    LOCK_WAIT_METRIC: "Seconds spent waiting to acquire a SQLite lock, per db_label/journal_mode/op.",
    COMMIT_METRIC: "Seconds spent in SQLite COMMIT/ROLLBACK (the journal + fsync cost of that store).",
    STMT_METRIC: "Seconds per sqlite3 Connection.execute call (never labelled by SQL text).",
    BUSY_METRIC: "SQLite busy/locked errors raised after the busy handler gave up, per db_label/journal_mode/op.",
}
_TYPES = {LOCK_WAIT_METRIC: "histogram", COMMIT_METRIC: "histogram", STMT_METRIC: "histogram",
          BUSY_METRIC: "counter"}

_BUSY_MARKERS = ("database is locked", "database is busy", "database table is locked")
_ENV_FLAG = "HERMES_SQLITE_TELEMETRY"


# --------------------------------------------------------------------------------------------
# config gate
# --------------------------------------------------------------------------------------------

_resolved: bool | None = None


def enabled() -> bool:
    """Whether telemetry is on. Read once per process (``database.telemetry``, or ``HERMES_SQLITE_TELEMETRY``)."""
    global _resolved
    value = _resolved
    if value is None:
        value = _resolve_enabled()
        _resolved = value
    return value


def _resolve_enabled() -> bool:
    raw = os.environ.get(_ENV_FLAG, "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    try:  # local: sqlite_support imports this module, and config imports the world
        from hermes_cli.config import cfg_get, load_config_readonly

        value = cfg_get(load_config_readonly(), "database", "telemetry", default=False)
    except Exception:  # a broken/unreadable config must never break opening a database
        return False
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


# --------------------------------------------------------------------------------------------
# accumulators
# --------------------------------------------------------------------------------------------

class _ThreadBucket:
    """One thread's accumulators: plain dicts, updated by their owner without a lock.

    ``lock`` is taken by exactly two operations — the first observation of a key (the only write
    that resizes a dict) and :meth:`_Registry.merge`'s copy of these dicts. An update of a key that
    already exists never takes it.
    """

    __slots__ = ("counters", "histograms", "lock")

    def __init__(self) -> None:
        # ``key`` -> [bucket counts, sum of seconds, observation count], where a key is
        # ``(metric, db_label, journal_mode, op)`` — one dict lookup per observation.
        self.histograms: dict[tuple[str, str, str, str], list] = {}
        # ``key`` -> count
        self.counters: dict[tuple[str, str, str, str], int] = {}
        self.lock = threading.Lock()


def _observe(bucket: _ThreadBucket, key: tuple[str, str, str, str], seconds: float) -> None:
    entry = bucket.histograms.get(key)
    if entry is None:
        # First observation of this key: inserting it resizes the dict a scrape may be copying, so
        # this — and only this — is the record-path write that takes the bucket lock.
        with bucket.lock:
            entry = bucket.histograms.get(key)
            if entry is None:
                entry = bucket.histograms[key] = [[0] * (_INF + 1), 0.0, 0]
    entry[0][bisect.bisect_left(_BUCKETS, seconds)] += 1
    entry[1] += seconds
    entry[2] += 1


def _count(bucket: _ThreadBucket, key: tuple[str, str, str, str]) -> None:
    value = bucket.counters.get(key)
    if value is None:  # first count for this key: same lock as the histogram insert above
        with bucket.lock:
            value = bucket.counters.setdefault(key, 0)
    bucket.counters[key] = value + 1


class _Registry:
    """Per-thread accumulators + the one lock, which only thread registration and shared-bucket
    writes take. Snapshots copy each bucket under that bucket's own lock."""

    __slots__ = ("_buckets", "_local", "_lock", "_overflow")

    # Well above any realistic gateway thread count (asyncio loop, the to_thread executor, cron and
    # session workers), so the overflow bucket is a boundary, not a hot path.
    _MAX_THREAD_BUCKETS = 64

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._local = threading.local()
        self._buckets: list[_ThreadBucket] = []
        self._overflow = _ThreadBucket()  # shared by every thread past the cap; writes take _lock

    def bucket(self) -> tuple[_ThreadBucket, bool]:
        """This thread's bucket (registering it once) and whether writes to it need the lock."""
        bucket = getattr(self._local, "bucket", None)
        if bucket is not None:
            return bucket, bucket is self._overflow
        with self._lock:
            if len(self._buckets) < self._MAX_THREAD_BUCKETS:
                bucket = _ThreadBucket()
                self._buckets.append(bucket)
                shared = False
            else:
                bucket = self._overflow
                shared = True
        self._local.bucket = bucket
        return bucket, shared

    # -- record path -------------------------------------------------------------------------

    def observe(self, key: tuple[str, str, str, str], seconds: float) -> None:
        bucket, shared = self.bucket()
        if shared:
            with self._lock:
                _observe(bucket, key, seconds)
            return
        _observe(bucket, key, seconds)

    def observe_counter(self, key: tuple[str, str, str, str]) -> None:
        bucket, shared = self.bucket()
        if shared:
            with self._lock:
                _count(bucket, key)
            return
        _count(bucket, key)

    # -- snapshot path -----------------------------------------------------------------------

    def merge(self) -> tuple[dict[tuple[str, str, str, str], list], dict[tuple[str, str, str, str], int]]:
        """Merged ``key -> [counts, sum, count]`` histograms and ``key -> count`` counters.

        Only copies are iterated: each bucket's dicts are copied under that bucket's own lock, the
        same lock its owner takes when the first observation of a key resizes them. A scrape must
        never iterate a dict the record path grows — that raises ``RuntimeError: dictionary changed
        size during iteration`` and turns ``GET /metrics`` into a 500 on exactly the scrape after a
        new series appeared.
        """
        histograms: dict[tuple[str, str, str, str], list] = {}
        counters: dict[tuple[str, str, str, str], int] = {}
        with self._lock:  # the bucket list itself; released before any bucket lock is taken
            buckets = [*self._buckets, self._overflow]
        for bucket in buckets:
            with bucket.lock:
                bucket_histograms = bucket.histograms.copy()
                bucket_counters = bucket.counters.copy()
            for key, (counts, total, count) in bucket_histograms.items():
                merged = histograms.get(key)
                if merged is None:
                    histograms[key] = [list(counts), total, count]
                    continue
                for i, n in enumerate(counts):
                    merged[0][i] += n
                merged[1] += total
                merged[2] += count
            for key, value in bucket_counters.items():
                counters[key] = counters.get(key, 0) + value
        return histograms, counters


_registry = _Registry()


# --------------------------------------------------------------------------------------------
# record API (called from the sqlite funnel; each starts with the disabled fast path)
# --------------------------------------------------------------------------------------------

def now_ns() -> int:
    """Monotonic clock read for an instrumented statement (``perf_counter_ns``; never wall-clock)."""
    return time.perf_counter_ns()


def _labels(db_label: str, journal_mode: str, op: str) -> tuple[str, str, str, str]:
    return (db_label or "unknown", journal_mode or "unknown", op or "unknown")


def prepare_key(metric: str, db_label: str, journal_mode: str, op: str) -> tuple[str, str, str, str]:
    """Build a series key once (``(metric, db_label, journal_mode, op)``) for a hot call site."""
    return (metric, *_labels(db_label, journal_mode, op))


def record_prepared(key: tuple[str, str, str, str], seconds: float) -> None:
    """Record against a key from :func:`prepare_key` — the hot path: no label tuple, no config read.

    Callers check :func:`enabled` themselves (the instrumented connection does it once per statement).
    """
    _registry.observe(key, seconds)


def record_lock_wait(db_label: str, op: str, seconds: float, journal_mode: str = "unknown") -> None:
    """One observation of lock-acquisition time for ``op`` on ``db_label``."""
    if not enabled():
        return
    _registry.observe(prepare_key(LOCK_WAIT_METRIC, db_label, journal_mode, op), seconds)


def record_commit(db_label: str, kind: str, seconds: float, journal_mode: str = "unknown") -> None:
    """One ``COMMIT``/``ROLLBACK`` duration for ``db_label`` (``kind`` is ``commit`` or ``rollback``)."""
    if not enabled():
        return
    _registry.observe(prepare_key(COMMIT_METRIC, db_label, journal_mode, kind), seconds)


def record_stmt(db_label: str, seconds: float, journal_mode: str = "unknown") -> None:
    """One ``Connection.execute`` duration for ``db_label``."""
    if not enabled():
        return
    _registry.observe(prepare_key(STMT_METRIC, db_label, journal_mode, "execute"), seconds)


def record_busy(db_label: str, op: str, journal_mode: str = "unknown") -> None:
    """One busy/locked expiry (the busy handler gave up) for ``db_label``."""
    if not enabled():
        return
    _registry.observe_counter(prepare_key(BUSY_METRIC, db_label, journal_mode, op))


# --------------------------------------------------------------------------------------------
# classification helpers
# --------------------------------------------------------------------------------------------

def busy_error(exc: BaseException) -> bool:
    """Whether ``exc`` is SQLite's "I waited and the lock never came" error."""
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    text = str(exc).lower()
    return any(marker in text for marker in _BUSY_MARKERS)


_SQL_PREFIXES = (
    ("begin immediate", "begin_immediate"),
    ("begin exclusive", "begin_exclusive"),
    ("commit", "commit"),
    ("rollback", "rollback"),
    ("pragma journal_mode", "journal_mode"),
    ("pragma busy_timeout", "busy_timeout"),
)


def statement_op(sql: str) -> str:
    """Classify a statement for the ``op`` label, or ``"execute"`` when it is not a lock-taking one.

    Only ever called on the error path, so the linear scan costs nothing in steady state.
    """
    head = sql.lstrip()[:24].lower()
    for prefix, op in _SQL_PREFIXES:
        if head.startswith(prefix):
            return op
    return "execute"


# Ops whose lock wait is timed explicitly at the call site (``hermes_cli.sqlite_util`` and
# ``open_db``'s journal-mode stack). A busy failure there must not also be booked as a lock wait.
_LOCK_WAIT_OPS = frozenset({"begin_immediate", "begin_exclusive", "journal_mode", "commit", "rollback"})


# --------------------------------------------------------------------------------------------
# the instrumented connection
# --------------------------------------------------------------------------------------------

class TelemetryConnection(sqlite3.Connection):
    """``sqlite3.Connection`` that times ``execute`` and counts busy expiries for its ``db_label``.

    Passed as ``factory=`` by :func:`sqlite_support.open_db` **only** when telemetry is on, so a
    deployment that leaves ``database.telemetry`` unset gets a plain ``sqlite3.Connection`` and pays
    nothing. ``db_label``/``journal_mode`` are stamped on the instance by ``open_db``; the class
    defaults keep a connection that escaped that funnel honest instead of raising.

    Only ``execute`` is timed. ``executemany`` and ``cursor().execute`` are not: these stores issue
    single statements through the connection, and wrapping cursors would cost more than it shows.
    """

    db_label: str = "unknown"
    journal_mode: str = "unknown"
    # (metric, db_label, journal_mode, "execute"), prebuilt by ``stamp`` so no tuple is allocated
    # per statement; ``None`` only on a connection that never went through ``open_db``.
    _stmt_key: tuple[str, str, str, str] | None = None

    def execute(self, sql, parameters=(), /):  # type: ignore[override]
        if not enabled():  # one global read: a connection opened while telemetry was on, config later off
            return super().execute(sql, parameters)
        key = self._stmt_key
        if key is None:
            key = self._stmt_key = prepare_key(STMT_METRIC, self.db_label, self.journal_mode, "execute")
        journal_mode = self.journal_mode
        started = time.perf_counter_ns()
        try:
            return super().execute(sql, parameters)
        except sqlite3.OperationalError as exc:
            if busy_error(exc):
                elapsed = (time.perf_counter_ns() - started) / 1e9
                op = statement_op(sql)
                record_busy(self.db_label, op, journal_mode=journal_mode)
                if op not in _LOCK_WAIT_OPS:
                    # A reader (or a statement in a deferred transaction) that never got its lock:
                    # the whole statement time *was* the wait, and this is the only place a read
                    # lock is observable. The ops that own a dedicated timer are excluded so the
                    # same second is never counted in two histograms.
                    record_lock_wait(self.db_label, op, elapsed, journal_mode=journal_mode)
            raise
        finally:
            record_prepared(key, (time.perf_counter_ns() - started) / 1e9)


def connect_factory(conn: sqlite3.Connection) -> tuple[str, str]:
    """``(db_label, journal_mode)`` for an opened connection, tolerating a plain ``sqlite3.Connection``."""
    return (getattr(conn, "db_label", "unknown") or "unknown",
            getattr(conn, "journal_mode", "unknown") or "unknown")


def stamp(conn: sqlite3.Connection, db_label: str, journal_mode: str) -> None:
    """Put ``db_label``/``journal_mode`` on a connection opened through ``open_db``.

    Only ``TelemetryConnection`` has a ``__dict__`` to hold them, so a plain connection (telemetry
    off, or a caller that built its own) is left unstamped and reports ``"unknown"``.
    """
    with contextlib.suppress(AttributeError):
        conn.db_label = db_label  # type: ignore[attr-defined]
        conn.journal_mode = journal_mode  # type: ignore[attr-defined]
        conn._stmt_key = prepare_key(STMT_METRIC, db_label, journal_mode, "execute")  # type: ignore[attr-defined]


# --------------------------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------------------------

def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _label_text(labels: tuple[str, ...]) -> str:
    return ",".join(f'{name}="{_escape(str(value))}"' for name, value in zip(_LABEL_NAMES, labels))


def _by_metric(series: dict[tuple[str, ...], Any]) -> dict[str, dict[tuple[str, ...], Any]]:
    """Regroup ``key -> value`` by the metric name in ``key[0]``; the rest of the key stays labels."""
    grouped: dict[str, dict[tuple[str, ...], Any]] = {}
    for key, value in series.items():
        grouped.setdefault(key[0], {})[key[1:]] = value
    return grouped


def snapshot() -> dict[str, Any]:
    """JSON-able view of everything recorded so far in this process."""
    histograms, counters = _registry.merge()
    return {
        "pid": os.getpid(),
        "generated_at": time.time(),
        "buckets": list(_BUCKETS),
        "histograms": [
            {
                "name": metric,
                "labels": dict(zip(_LABEL_NAMES, labels)),
                "count": entry[2],
                "sum": entry[1],
                "buckets": [[bound, sum(entry[0][: i + 1])] for i, bound in enumerate(_BUCKETS)]
                + [[None, entry[2]]],
            }
            for metric, series in sorted(_by_metric(histograms).items())
            for labels, entry in sorted(series.items())
        ],
        "counters": [
            {"name": metric, "labels": dict(zip(_LABEL_NAMES, labels)), "value": value}
            for metric, series in sorted(_by_metric(counters).items())
            for labels, value in sorted(series.items())
        ],
    }


def render_prometheus() -> str:
    """Prometheus text exposition (0.0.4) of :func:`snapshot` — what ``GET /metrics`` serves."""
    histograms, counters = _registry.merge()
    by_metric = _by_metric(histograms)
    out: list[str] = []
    for metric in HISTOGRAM_METRICS:
        series = by_metric.get(metric)
        if not series:
            continue
        out.append(f"# HELP {metric} {_HELP[metric]}")
        out.append(f"# TYPE {metric} {_TYPES[metric]}")
        for labels, (counts, total, count) in sorted(series.items()):
            label_text = _label_text(labels)
            cumulative = 0
            for i, bound in enumerate(_BUCKETS):
                cumulative += counts[i]
                out.append(f"{metric}_bucket{{{label_text},le=\"{bound}\"}} {cumulative}")
            cumulative += counts[_INF]
            out.append(f"{metric}_bucket{{{label_text},le=\"+Inf\"}} {cumulative}")
            out.append(f"{metric}_sum{{{label_text}}} {total!r}")
            out.append(f"{metric}_count{{{label_text}}} {count}")
    counters_by_metric = _by_metric(counters)
    for metric in COUNTER_METRICS:
        series = counters_by_metric.get(metric)
        if not series:
            continue
        out.append(f"# HELP {metric} {_HELP[metric]}")
        out.append(f"# TYPE {metric} {_TYPES[metric]}")
        for labels, value in sorted(series.items()):
            out.append(f"{metric}{{{_label_text(labels)}}} {value}")
    return "\n".join(out) + ("\n" if out else "")


def reset() -> None:
    """Drop every accumulator and re-read the config gate (tests; also lets an operator re-check config)."""
    global _resolved, _registry
    _resolved = None
    _registry = _Registry()
