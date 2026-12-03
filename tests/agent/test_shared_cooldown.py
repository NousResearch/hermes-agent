"""Cross-profile 429 cooldown store: later expiry wins, reads are case-insensitive, expired rows drop."""
import logging
import sqlite3
import threading
import time
from types import SimpleNamespace

import pytest

from agent import shared_cooldown


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "shared_cooldowns.db"
    monkeypatch.setattr(shared_cooldown, "_db_path", lambda: path)
    return path


def _breaker_row(path, provider):
    con = sqlite3.connect(path)
    try:
        return con.execute(
            "SELECT failures, open_until FROM provider_breaker WHERE provider = ?", (provider,)
        ).fetchone()
    finally:
        con.close()


def test_absent_provider_has_no_cooldown(store):
    assert shared_cooldown.remaining_cooldown("nvidia") == 0


def test_short_arm_does_not_shorten_a_longer_window(store):
    shared_cooldown.arm_cooldown("nvidia", 30)
    shared_cooldown.arm_cooldown("nvidia", 5)
    assert 25 <= shared_cooldown.remaining_cooldown("nvidia") <= 30


def test_provider_match_is_case_insensitive(store):
    shared_cooldown.arm_cooldown("NVIDIA", 30)
    assert shared_cooldown.remaining_cooldown("nvidia") > 0


def test_expired_cooldown_reads_as_zero(store, monkeypatch):
    shared_cooldown.arm_cooldown("nvidia", 1)
    real_time = shared_cooldown.time.time
    monkeypatch.setattr(shared_cooldown.time, "time", lambda: real_time() + 5)
    assert shared_cooldown.remaining_cooldown("nvidia") == 0


def test_apply_to_agent_raises_local_cooldown(store):
    shared_cooldown.arm_cooldown("nvidia", 30)
    agent = SimpleNamespace(_rate_limited_until=0)
    assert shared_cooldown.apply_to_agent(agent, "nvidia") > 0
    assert agent._rate_limited_until > 0


def test_unreadable_store_fails_open(tmp_path, monkeypatch):
    monkeypatch.setattr(shared_cooldown, "_db_path", lambda: tmp_path / "missing-dir" / "x.db")
    assert shared_cooldown.remaining_cooldown("nvidia") == 0
    assert shared_cooldown.arm_cooldown("nvidia", 30) is None
    assert shared_cooldown.breaker_remaining("nvidia") == 0
    assert shared_cooldown.record_failure("nvidia") is False
    assert shared_cooldown.arm_cooldown_and_record_failure("nvidia", 30) is False


def test_breaker_opens_after_threshold_failures(store):
    shared_cooldown.record_failure("nvidia")
    shared_cooldown.record_failure("nvidia")
    assert shared_cooldown.breaker_remaining("nvidia") == 0
    assert shared_cooldown.record_failure("nvidia") is True
    assert shared_cooldown.breaker_remaining("nvidia") > 0


def test_breaker_failures_expire_with_the_window(store, monkeypatch):
    real_time = shared_cooldown.time.time
    now = real_time()
    shared_cooldown.record_failure("nvidia")
    shared_cooldown.record_failure("nvidia")
    monkeypatch.setattr(shared_cooldown.time, "time", lambda: now + 3600)
    assert shared_cooldown.record_failure("nvidia") is False
    assert shared_cooldown.breaker_remaining("nvidia") == 0


def test_apply_to_agent_honours_an_open_breaker(store):
    for _ in range(3):
        shared_cooldown.record_failure("nvidia")
    agent = SimpleNamespace(_rate_limited_until=0)
    assert shared_cooldown.apply_to_agent(agent, "nvidia") > 0
    assert agent._rate_limited_until > 0


def test_concurrent_arms_keep_the_later_expiry(store):
    """Two profiles arming at the same moment must both write; MAX(expiry) survives."""
    barrier = threading.Barrier(2)
    results: list[float | None] = []
    lock = threading.Lock()

    def arm(seconds):
        barrier.wait()
        result = shared_cooldown.arm_cooldown("nvidia", seconds)
        with lock:
            results.append(result)

    threads = [threading.Thread(target=arm, args=(seconds,)) for seconds in (30, 90)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads)
    assert len(results) == 2
    assert all(result is not None for result in results)
    assert 85 <= shared_cooldown.remaining_cooldown("nvidia") <= 90


def test_locked_store_fails_open(store):
    """A concurrent BEGIN IMMEDIATE holder must not leak an exception or block the turn."""
    holder = sqlite3.connect(store)
    try:
        holder.execute("PRAGMA journal_mode=WAL")
        holder.execute("BEGIN IMMEDIATE")
        assert shared_cooldown.arm_cooldown_and_record_failure("nvidia", 30) is False
    finally:
        holder.rollback()
        holder.close()


def test_fourth_failure_starts_a_new_count_after_the_breaker_opens(store, monkeypatch):
    real_time = shared_cooldown.time.time
    t0 = real_time()
    monkeypatch.setattr(shared_cooldown.time, "time", lambda: t0)
    for _ in range(3):
        shared_cooldown.record_failure("nvidia", threshold=3, open_seconds=300)
    failures, open_until = _breaker_row(store, "nvidia")
    assert failures == 0  # the counter restarts when the breaker opens
    assert open_until > t0
    assert shared_cooldown.record_failure("nvidia", threshold=3, open_seconds=300) is True
    assert _breaker_row(store, "nvidia") == (1, open_until)  # 4th: same open window, count 1

    # Once that window expires, three fresh failures open it again (the reset did happen).
    monkeypatch.setattr(shared_cooldown.time, "time", lambda: open_until + 1)
    assert shared_cooldown.record_failure("nvidia", threshold=3, open_seconds=300) is False
    assert shared_cooldown.record_failure("nvidia", threshold=3, open_seconds=300) is True


def test_expired_cooldown_does_not_shrink_a_new_arm(store, monkeypatch):
    real_time = shared_cooldown.time.time
    now = real_time()
    shared_cooldown.arm_cooldown("nvidia", 1)
    monkeypatch.setattr(shared_cooldown.time, "time", lambda: now + 5)
    assert shared_cooldown.arm_cooldown("nvidia", 30) is not None
    assert 29 <= shared_cooldown.remaining_cooldown("nvidia") <= 30


def test_shared_cooldown_survives_an_early_local_quota_reopen(store):
    """HIGH-2: restore_primary_runtime zeroes _rate_limited_until on an early quota reopen,
    then re-applies the store. Another profile's 429 window must still bind this profile
    (same account, same window)."""
    shared_cooldown.arm_cooldown("nvidia", 30)
    agent = SimpleNamespace(_rate_limited_until=0)  # what the restore path sets before apply
    assert shared_cooldown.apply_to_agent(agent, "nvidia") >= 25
    assert agent._rate_limited_until > time.monotonic()


def test_combined_arm_writes_cooldown_and_breaker_in_one_call(store):
    assert shared_cooldown.arm_cooldown_and_record_failure("nvidia", 30, threshold=2) is False
    assert 25 <= shared_cooldown.remaining_cooldown("nvidia") <= 30
    assert _breaker_row(store, "nvidia")[0] == 1
    assert shared_cooldown.arm_cooldown_and_record_failure("nvidia", 5, threshold=2) is True
    assert shared_cooldown.breaker_remaining("nvidia") > 0
    assert 25 <= shared_cooldown.remaining_cooldown("nvidia") <= 30  # MAX kept the longer arm


class _StubConnection:
    """Records the SQL a connect runs; ``fail_on`` raises like a contended file."""

    def __init__(self, fail_on=None, mode=("wal",)):
        self.statements = []
        self.fail_on = fail_on
        self._mode = mode

    def execute(self, sql, *params):
        self.statements.append(sql)
        if self.fail_on is not None and self.fail_on in sql:
            raise sqlite3.OperationalError("database is locked")
        return self

    def fetchone(self):
        return self._mode

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


def test_busy_timeout_is_armed_before_the_wal_pragma(store, monkeypatch):
    """R1 regression: journal_mode=WAL must not run before the busy timeout exists."""
    stub = _StubConnection()
    monkeypatch.setattr(shared_cooldown, "_wal_ready", set())
    monkeypatch.setattr(shared_cooldown.sqlite3, "connect", lambda *a, **k: stub)

    shared_cooldown._connect(store).close()

    assert stub.statements[0].startswith("PRAGMA busy_timeout=")
    wal_at = next(i for i, sql in enumerate(stub.statements) if "journal_mode" in sql)
    assert wal_at > 0


def test_wal_switch_defers_instead_of_raising_when_the_file_is_locked(store, monkeypatch):
    """A contended WAL switch must not fail the connect that carries the caller's write."""
    stub = _StubConnection(fail_on="journal_mode=WAL", mode=("delete",))
    monkeypatch.setattr(shared_cooldown, "_wal_ready", set())

    shared_cooldown._ensure_wal(stub, store)  # must not raise

    assert str(store) not in shared_cooldown._wal_ready  # retried on the next connect


def test_locked_connect_is_retried_and_the_write_survives(store, monkeypatch):
    """R1 regression: one 'database is locked' must not turn into a dropped arm."""
    real_connect = shared_cooldown._connect
    attempts = []

    def flaky_connect(path):
        attempts.append(path)
        if len(attempts) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_connect(path)

    monkeypatch.setattr(shared_cooldown, "_connect", flaky_connect)

    assert shared_cooldown.arm_cooldown("nvidia", 30) is not None
    assert len(attempts) == 2
    assert 25 <= shared_cooldown.remaining_cooldown("nvidia") <= 30


def test_lock_that_survives_the_retries_is_logged_and_fails_open(store, monkeypatch, caplog):
    """Fail-open stays, but the surviving lock error is visible instead of swallowed."""
    attempts = []

    def always_locked(path):
        attempts.append(path)
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(shared_cooldown, "_connect", always_locked)

    with caplog.at_level(logging.WARNING, logger="agent.shared_cooldown"):
        assert shared_cooldown.arm_cooldown("nvidia", 30) is None

    assert len(attempts) == shared_cooldown._WRITE_ATTEMPTS
    assert any("database is locked" in record.getMessage() for record in caplog.records)


def test_concurrent_arms_never_drop_a_write(store):
    """Six profiles arming at once: every call reports a window, none is silently lost."""
    barrier = threading.Barrier(6)
    results: list[float | None] = []
    lock = threading.Lock()

    def arm(seconds):
        barrier.wait()
        result = shared_cooldown.arm_cooldown("nvidia", seconds)
        with lock:
            results.append(result)

    threads = [threading.Thread(target=arm, args=(10 + n,)) for n in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not any(thread.is_alive() for thread in threads)
    assert len(results) == 6
    assert all(result is not None for result in results)
    assert 13 <= shared_cooldown.remaining_cooldown("nvidia") <= 15  # the longest arm won
