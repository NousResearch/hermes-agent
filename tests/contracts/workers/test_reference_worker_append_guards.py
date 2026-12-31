"""A worker append leaves session activity to ``session.activity``."""

from persistence.workers.sessions import WorkerActivity
from tests.contracts.workers._support import SESSION, assistant, ident, worker


def test_worker_append_leaves_the_activity_stamp_to_session_activity(backend, scope_a):
    # The worker append writes no activity column; the worker stamps activity through ``session.activity``.
    store, epoch = worker(backend, scope_a)
    store.worker_executions.append_transcript(**ident(epoch), messages=[assistant("body")])
    assert store.sessions.get(SESSION).last_activity_at is None
    stamp = 1_790_000_000.5
    store.worker_executions.touch_session_activity(**ident(epoch, sequence=2), activity=WorkerActivity(ts=stamp, description="tool: x", provenance="tool"))
    assert store.sessions.get(SESSION).last_activity_at == stamp
