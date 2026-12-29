"""The worker receipt transaction bumps the session revision only when rows changed."""

from __future__ import annotations

from typing import Any

from persistence.workers.executions import WorkerTurnLease
from tests.persistence_sqlite.workers._support import frozen, ident, revision, seed_store, store_path

__all__ = ["frozen"]


def test_the_revision_moves_only_when_the_operation_wrote(backend, scope_a, frozen):
    path = store_path(scope_a)
    store = backend.open(scope_a)
    epoch = seed_store(store)
    workers = store.worker_executions
    start = revision(path)
    sequence = iter(range(1, 100))

    def idn() -> dict[str, Any]:
        return ident(epoch, next(sequence))

    assert workers.compression_watermark(**idn()) == 0
    assert workers.compression_lock_holder(**idn()) is None
    assert workers.latest_conversation_role(**idn()) is None
    assert workers.renew_compression_lock(**idn(), lease=WorkerTurnLease(holder="nobody")) is False
    assert revision(path) == start
    workers.set_compression_fallback_streak(**idn(), streak=0)  # matches the row though the value stays 0
    assert revision(path) == start + 1
    workers.set_compression_fallback_streak(**idn(), streak=2)
    assert revision(path) == start + 2
    workers.finish(**idn())
    assert revision(path) == start + 3
