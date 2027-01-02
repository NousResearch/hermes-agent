"""A compression-failure cooldown whose durable write SQLite refuses stays a local cooldown.

A sibling connection holds the real store's write lock, so recording the cooldown fails with a real
``database is locked``. The store must report that failure instead of swallowing it: otherwise the compressor
believes the row was written, reads the still-empty row on its next refresh as "cooldown cleared" and
compresses again inside the thrash window it just opened.
"""

from __future__ import annotations

import sqlite3
import tempfile
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, HealthCheck, settings, strategies as st

from agent.compaction.context_compressor import ContextCompressor
from persistence.core.errors import PersistenceError
from persistence.sqlite import SQLiteBackend
from persistence_assembly import profile_scope
from tests.fixtures.storage_seed import seed_session

_SID = "cooldown-locked"


@contextmanager
def _bound_store() -> Iterator[tuple[ContextCompressor, Any]]:
    with tempfile.TemporaryDirectory(prefix="cooldown-locked-", ignore_cleanup_errors=True) as tmp:
        scope = profile_scope(home=Path(tmp))
        backend = SQLiteBackend({scope.hermes_home_key: Path(tmp) / "state.db"})
        store = backend.open(scope)
        store.ready()
        try:
            seed_session(store, _SID, "telegram")
            compressor = ContextCompressor(
                model="fake-model", threshold_percent=0.85, protect_first_n=2, protect_last_n=2, quiet_mode=True,
                config_context_length=100_000,
            )
            compressor.bind_session_state(store, _SID, persistence=store)
            yield compressor, store
        finally:
            backend.close()


@contextmanager
def _write_lock_held(store: Any) -> Iterator[None]:
    """A sibling writer holds the store's write lock; the store gives up at once instead of after 20 s."""
    holder = store.holder()
    holder._WRITE_PATIENCE_S = 0
    with closing(sqlite3.connect(holder.db_path, timeout=0, isolation_level=None)) as sibling:
        sibling.execute("BEGIN IMMEDIATE")
        try:
            yield
        finally:
            sibling.execute("ROLLBACK")


def test_a_locked_store_raises_from_cooldown_record_and_clear():
    with _bound_store() as (_compressor, store), _write_lock_held(store):
        with pytest.raises(PersistenceError) as recorded:
            store.messages.record_compression_cooldown(_SID, time.time() + 300, "rate limited")
        assert "locked" in str(recorded.value.__cause__)
        with pytest.raises(PersistenceError):
            store.messages.clear_compression_cooldown(_SID)


@settings(max_examples=6, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seconds=st.integers(min_value=60, max_value=900),
       error=st.sampled_from(["rate limited", "backoff:stalled:strategy=x: idle", None]))
def test_a_locked_cooldown_write_keeps_the_local_cooldown_across_refresh(seconds, error):
    with _bound_store() as (compressor, store):
        with _write_lock_held(store):
            compressor._record_compression_failure_cooldown(seconds, error)
        assert compressor._cooldown_persist_failed is True
        assert store.messages.read_compression_cooldown(_SID, time.time()) is None  # the write really failed

        # The empty row is not evidence of a clear: our own write never reached it.
        state = compressor.get_active_compression_failure_cooldown(refresh=True)
        assert state is not None and state["error"] == error
        assert 0 < state["remaining_seconds"] <= seconds
        assert compressor._cooldown_persist_failed is True
        assert compressor._summary_failure_cooldown_until > time.monotonic()
        assert compressor.should_compress(10**9) is False

        # A durable row another writer stores supersedes the local timer, and a durable clear then ends it.
        store.messages.record_compression_cooldown(_SID, time.time() + seconds, "other agent")
        assert compressor.get_active_compression_failure_cooldown(refresh=True) is not None
        assert compressor._cooldown_persist_failed is False
        store.messages.clear_compression_cooldown(_SID)
        assert compressor.get_active_compression_failure_cooldown(refresh=True) is None
        assert compressor._summary_failure_cooldown_until == 0.0
