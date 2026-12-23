"""Delivery health: transient failures never strand a package, a wedged store loses nothing it can
fold and counts what it cannot, and health rows never become activity on their own."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import urllib.error
from datetime import UTC, datetime, timedelta

import pytest

from hermes_cli.observability.shared_metrics import store as sm
from hermes_cli.observability.shared_metrics_sender import (
    MAX_SEND_ATTEMPTS, SharedMetricsSender, _Response, reconcile_send_consent,
)
from hermes_cli.sqlite_util import write_txn

RESOURCE = {"hermes_version": "0.13.0", "os_family": "linux", "architecture": "x86_64", "install_method": "git"}
DELIVERY = "hermes.telemetry.delivery"


@pytest.fixture
def clock(monkeypatch):
    now = [datetime(2026, 12, 1, 12, tzinfo=UTC)]
    monkeypatch.setattr(sm, "_utc_now", lambda: now[0])
    return now


@pytest.fixture
def store(tmp_path):
    return sm.SharedMetricsStore(tmp_path / "metrics.sqlite3", tmp_path / "outbox")


def _consent(store, now):
    with store._connection() as connection, write_txn(connection):
        reconcile_send_consent(connection, True, now=now)


def _delivery(store):
    return {
        (r["period_start"], r["dimensions"]["event"]): r["value"]
        for r in store.counter_snapshot() if r["metric_name"] == DELIVERY
    }


def _queue_one_package(store, clock):
    _consent(store, clock[0])
    clock[0] = datetime(2026, 12, 2, 12, tzinfo=UTC)
    store.record_client_active(RESOURCE)
    clock[0] = datetime(2026, 12, 3, 12, tzinfo=UTC)
    store.create_and_export_package_if_due()
    _consent(store, clock[0])


def _pass(store, clock, post):
    return SharedMetricsSender(
        store, "https://x", post=post, sleep=lambda _s: None, now=lambda: clock[0], resource=RESOURCE,
    ).send_pending()


def test_a_long_outage_never_strands_a_package(store, clock):
    """Audit probe: 40 offline passes 16 min apart, then the network returns -> the package is sent."""
    _queue_one_package(store, clock)
    online = [False]

    def post(endpoint, body, timeout):
        if not online[0]:
            raise urllib.error.URLError("offline")
        return _Response(202, None, "")

    for _ in range(40):
        clock[0] += timedelta(minutes=16)
        _consent(store, clock[0])
        _pass(store, clock, post)
    online[0] = True
    clock[0] += timedelta(hours=1)
    _consent(store, clock[0])
    assert _pass(store, clock, post).sent == 1
    with store._connection() as connection:
        state = connection.execute("SELECT send_state, send_attempts FROM package_outbox").fetchone()
    assert tuple(state) == ("sent", 1)
    events: dict[str, int] = {}
    for (_day, event), value in _delivery(store).items():
        events[event] = events.get(event, 0) + value
    assert events["sent"] == 1 and 1 <= events["deferred"] <= 15, events  # backoff stretches


def test_an_unsettled_claim_budget_expires_visibly(store, clock, monkeypatch):
    """A row whose sends crash (never a definite answer) still stops, as ``expired``, counted once."""
    _queue_one_package(store, clock)
    monkeypatch.setattr(SharedMetricsSender, "_body", staticmethod(lambda *_a: 1 / 0))
    for _ in range(MAX_SEND_ATTEMPTS + 3):
        clock[0] += timedelta(minutes=6)
        _consent(store, clock[0])
        _pass(store, clock, lambda *a, **k: _Response(202, None, ""))
    with store._connection() as connection:
        row = connection.execute("SELECT send_state, last_error FROM package_outbox").fetchone()
    assert tuple(row) == ("expired", "claim budget exhausted")
    assert [v for (_d, e), v in _delivery(store).items() if e == "expired"] == [1]


def _hold_store(monkeypatch, store):
    """A second writer holds the store; the short busy wait shrinks to 1 ms so the test is fast."""
    for method in (sm.SharedMetricsStore._connection, sm.SharedMetricsStore._write):
        monkeypatch.setattr(method.__wrapped__, "__kwdefaults__", {"busy_timeout_ms": 1})
    holder = sqlite3.connect(store.database_path)
    holder.execute("BEGIN IMMEDIATE")
    return holder


def test_a_wedged_store_folds_counters_instead_of_dropping_them(store, clock, monkeypatch):
    """Audit probe: 1,100 increments behind a held lock used to land as 1,024."""
    holder = _hold_store(monkeypatch, store)
    for _ in range(1100):
        store.record_counter("hermes.client.active", {}, RESOURCE)
    assert len(store._deferred) <= sm._DEFERRED_WRITES_MAX
    holder.rollback()
    holder.close()
    store.drain_deferred()
    rows = store.counter_snapshot()
    assert [(r["metric_name"], r["value"]) for r in rows] == [("hermes.client.active", 1100)]


def test_unfoldable_overflow_is_counted_not_silent(store, clock, monkeypatch, caplog):
    """Stateful writes are never merged; the ones the bound drops are recorded as ``overflow``."""
    holder = _hold_store(monkeypatch, store)
    store.record_counter("hermes.client.active", {}, RESOURCE)  # gives the store a resource
    for i in range(1100):
        store.update_rollup_state(f"k{i}", lambda state: ({"n": 1}, []))
    holder.rollback()
    holder.close()
    store.drain_deferred()
    lost = 1101 - sm._DEFERRED_WRITES_MAX
    assert _delivery(store) == {("2026-12-01", "overflow"): lost}
    assert caplog.text.count("Shared-metrics store stayed busy; dropped") == lost


def test_delivery_rows_alone_never_open_a_package(store, clock):
    """No feedback loop: a day holding only delivery health packages nothing; with activity it rides along."""
    with store._write() as connection:
        store.record_delivery(connection, "sent", RESOURCE)
    clock[0] += timedelta(days=1)
    assert store.create_and_export_package() == []
    store.record_client_active(RESOURCE)
    with store._write() as connection:
        store.record_delivery(connection, "sent", RESOURCE)
    clock[0] += timedelta(days=1)
    [path] = store.create_and_export_package()
    names = sorted(m["name"] for m in json.loads(path.read_text())["metrics"])
    assert names == ["hermes.client.active", DELIVERY]
    # The held delivery-only day is pruned with local history, never packaged.
    clock[0] += timedelta(days=40)
    store.create_and_export_package_if_due()
    assert not [r for r in store.counter_snapshot() if r["period_start"] == "2026-12-01"]


def test_no_send_consent_records_no_delivery_health(store, clock):
    """Opt-in: a store without a send-consent window sends nothing and writes no health row,
    even when retention removes its never-sent package."""
    store.record_client_active(RESOURCE)
    clock[0] += timedelta(days=1)
    store.create_and_export_package_if_due()
    assert _pass(store, clock, lambda *a, **k: _Response(202, None, "")).sent == 0
    clock[0] += timedelta(days=40)
    store.record_client_active(RESOURCE)
    store.create_and_export_package_if_due()
    assert _delivery(store) == {}


def test_a_row_an_older_client_stranded_is_rescued_exactly_once(store, clock):
    """Pending at the old 25-claim cap after transient errors -> one fresh budget, then never again."""
    _queue_one_package(store, clock)
    with store._write() as connection:
        connection.execute(
            "UPDATE package_outbox SET send_attempts = ?, last_error = 'URLError: offline'", (MAX_SEND_ATTEMPTS,)
        )
    clock[0] += timedelta(minutes=1)
    _consent(store, clock[0])
    assert _pass(store, clock, lambda *a, **k: _Response(202, None, "")).sent == 1
    # A row rescued once (transient_failures > 0) that exhausts again expires instead of looping.
    with store._write() as connection:
        connection.execute(
            "INSERT INTO package_outbox(package_id, period_start, period_end, payload_json, created_at,"
            " exported_at, send_attempts, transient_failures, last_error) SELECT 'p2', period_start,"
            " period_end, payload_json, created_at, exported_at, ?, 1, 'URLError: offline' FROM package_outbox",
            (MAX_SEND_ATTEMPTS,),
        )
    _pass(store, clock, lambda *a, **k: _Response(202, None, ""))
    with store._connection() as connection:
        assert connection.execute("SELECT send_state FROM package_outbox WHERE package_id='p2'").fetchone()[0] == "expired"


def test_an_unusable_payload_is_counted_as_rejected(store, clock):
    _queue_one_package(store, clock)
    with store._write() as connection:
        connection.execute("UPDATE package_outbox SET payload_json = '[1]'")
    clock[0] += timedelta(minutes=1)
    _consent(store, clock[0])
    assert _pass(store, clock, lambda *a, **k: _Response(202, None, "")).rejected == 1
    assert [e for (_d, e) in _delivery(store)] == ["rejected"]


def test_exit_drain_waits_for_a_detached_batch_to_requeue(store, monkeypatch):
    from contextlib import contextmanager

    detached, resume = threading.Event(), threading.Event()
    original = store._write

    @contextmanager
    def contended(**kwargs):
        if threading.current_thread() is writer:
            detached.set()
            assert resume.wait(5)
            raise sqlite3.OperationalError("database is locked")
        with original(**kwargs) as connection:
            yield connection

    monkeypatch.setattr(store, "_write", contended)
    writer = threading.Thread(target=store.record_counter, args=("hermes.client.active", {}, RESOURCE))
    writer.start()
    try:
        assert detached.wait(5)
        # A very short deadline must still return even when the writer cannot progress.
        sm.drain_deferring_stores(time.monotonic() + 0.01)
        assert writer.is_alive()
        timer = threading.Timer(0.05, resume.set)
        timer.start()
        sm.drain_deferring_stores(time.monotonic() + 3)
        assert [row["value"] for row in store.counter_snapshot()] == [1]
    finally:
        resume.set()
        writer.join(5)


def _overflow_total(store):
    return sum(v for (_d, e), v in _delivery(store).items() if e == "overflow")


def test_concurrent_writers_record_an_overflow_batch_once(store, clock, monkeypatch):
    """PR-review P2: the loss balance was read in the transaction but subtracted after commit, so
    a second writer taking the lock in between recorded the same loss again. Thread A is held
    right after its commit while thread B writes; the batch must be counted exactly once."""
    import threading
    from contextlib import contextmanager

    store.record_counter("hermes.client.active", {}, RESOURCE)  # gives the store a resource
    store._overflow_lost = 7
    original = store._write
    committed, b_done = threading.Event(), threading.Event()
    holder = {}

    @contextmanager
    def paused_write(*args, **kwargs):
        with original(*args, **kwargs) as connection:
            yield connection
        if threading.current_thread() is holder.get("a"):
            committed.set()
            assert b_done.wait(10)

    monkeypatch.setattr(store, "_write", paused_write)
    a = threading.Thread(target=lambda: store.record_counter("hermes.client.active", {}, RESOURCE))
    holder["a"] = a
    a.start()
    try:
        assert committed.wait(10)
        b = threading.Thread(target=lambda: store.record_counter("hermes.client.active", {}, RESOURCE))
        b.start()
        b.join(10)
    finally:
        b_done.set()
        a.join(10)
    assert _overflow_total(store) == 7
    assert store._overflow_lost == 0


def test_a_rolled_back_write_returns_its_overflow_batch(store, clock):
    """A claimed batch whose transaction rolls back is neither recorded nor lost: the next write
    that commits records it exactly once."""
    store.record_counter("hermes.client.active", {}, RESOURCE)
    store._overflow_lost = 5

    def boom(_connection):
        raise ValueError("write failed")

    with pytest.raises(ValueError):
        store._write_or_defer(boom)
    assert _overflow_total(store) == 0
    assert store._overflow_lost == 5
    store.record_counter("hermes.client.active", {}, RESOURCE)
    assert _overflow_total(store) == 5
    assert store._overflow_lost == 0
    store.record_counter("hermes.client.active", {}, RESOURCE)
    assert _overflow_total(store) == 5


def test_malformed_dimensions_do_not_hide_later_activity(store, clock, caplog):
    store.record_client_active(RESOURCE)
    with store._write() as connection:
        connection.execute("UPDATE counter_aggregates SET dimensions_json = '{broken'")
    clock[0] += timedelta(days=2)
    store.record_client_active(RESOURCE)
    assert [r["period_start"] for r in store.counter_snapshot()] == ["2026-12-03"]
    [path] = store.create_and_export_package()
    assert json.loads(path.read_text())["period_start"].startswith("2026-12-03")
    assert store.create_and_export_package() == []
    assert "dimensions_json" in caplog.text
    assert "{broken" not in caplog.text


def test_malformed_package_does_not_block_pending_exports(store, clock, caplog):
    store.record_client_active(RESOURCE)
    first = store._create_package()
    with store._write() as connection:
        connection.execute("UPDATE package_outbox SET payload_json = '{broken'")
    clock[0] += timedelta(days=2)
    store.record_client_active(RESOURCE)
    [path] = store.create_and_export_package()
    assert json.loads(path.read_text())["period_start"].startswith("2026-12-03")
    with store._connection() as connection:
        row = connection.execute("SELECT exported_at FROM package_outbox WHERE package_id = ?", (first["package_id"],)).fetchone()
    assert row["exported_at"] is None
    assert "payload_json" in caplog.text
    assert "{broken" not in caplog.text
