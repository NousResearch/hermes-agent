"""Tests for rate-limited writer-lock fallback diagnostics in StoreHolder._read_ctx_gen."""
from __future__ import annotations

import logging
import threading

from persistence.sqlite._holder import StoreHolder


def test_read_pool_degrade_logs_reason_and_wait_ms(tmp_path, caplog):
    holder = StoreHolder(tmp_path / "state.db")
    held = []
    for _ in range(16):
        if holder._read_budget.acquire(holder):
            held.append(1)
        else:
            break

    locked = threading.Event()
    release = threading.Event()

    def locker():
        with holder._lock:
            locked.set()
            release.wait(1.0)

    t = threading.Thread(target=locker)
    t.start()
    locked.wait(2.0)
    threading.Timer(0.15, release.set).start()
    try:
        with caplog.at_level(logging.WARNING, logger="hermes_state"):
            with holder._read_ctx() as conn:
                conn.execute("SELECT 1").fetchone()
    finally:
        t.join(2.0)
        for _ in held:
            holder._read_budget.release()
        holder.close()

    degraded = [r.getMessage() for r in caplog.records if "state.db read degraded to writer lock" in r.getMessage()]
    assert degraded, f"expected diagnostic warning, got: {[r.getMessage() for r in caplog.records]}"
    assert "reason=pool_full" in degraded[0]
    assert "wait_ms=" in degraded[0]
