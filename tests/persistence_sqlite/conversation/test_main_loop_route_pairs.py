"""``UsageRepository.main_loop_route_pairs`` on SQLite never drains the accounting queue.

Retry provenance reads the routes a worker session actually ran on. A delta still queued, or a batch the writer is
applying, could change that answer, so the read reports it as unknown (``None``) and writes nothing.
"""

import threading

from persistence import SessionId
from persistence.conversation.sessions import NewSession
from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta
from persistence.sqlite import _holder
from persistence.sqlite.conversation.usage import _delta_kwargs
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder

SESSION = SessionId("worker-session")
DELTA = UsageDelta(
    tokens=TokenCounts(input_tokens=1), api_call_count=1, source="cli",
    route=BillingRoute(model="fallback-model", billing_provider="fallback-provider"),
)


def _store(tmp_path):
    handle = open_persistence(profile_scope(home=tmp_path))
    handle.sessions.create(NewSession(session_id=SESSION, source="cli", model="configured-primary"))
    return handle


def test_a_queued_delta_makes_the_routes_unknown_without_draining_it(tmp_path):
    handle = _store(tmp_path)
    holder = raw_holder(handle)
    try:
        with holder._token_queue_cond:  # queued with no writer started: it stays pending
            holder._token_queue.append((SESSION, _delta_kwargs(DELTA)))
        changes_before = holder._conn.total_changes

        assert handle.usage.main_loop_route_pairs(SESSION) is None
        assert holder._conn.total_changes == changes_before, "the read applied a queued delta"
        assert len(holder._token_queue) == 1
    finally:
        handle.close()


def test_a_batch_in_flight_makes_the_routes_unknown(tmp_path, monkeypatch):
    handle = _store(tmp_path)
    holder = raw_holder(handle)
    batch_started, release_batch = threading.Event(), threading.Event()
    apply = _holder._token_delta_applier

    def blocked_apply(store_holder, session_id, kwargs):
        batch_started.set()
        assert release_batch.wait(timeout=10)
        return apply(store_holder, session_id, kwargs)

    monkeypatch.setattr(_holder, "_token_delta_applier", blocked_apply)
    try:
        handle.usage.queue_usage(SESSION, DELTA)
        assert batch_started.wait(timeout=10)
        assert holder._token_writer_busy
        changes_before = holder._conn.total_changes

        assert handle.usage.main_loop_route_pairs(SESSION) is None
        assert holder._conn.total_changes == changes_before
    finally:
        release_batch.set()
        assert handle.usage.flush_usage() is True
    assert handle.usage.main_loop_route_pairs(SESSION) == (DELTA.route,)
    handle.close()
