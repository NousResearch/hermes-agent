"""A worker sends ``turn_started_at`` with its heartbeat only to an owner that advertised it: an older owner refuses the
field, and the refused receipt would block every later write of the worker."""

import pytest

from agent.runtime_session_store import RuntimeSessionStore
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


@pytest.mark.parametrize("adopted, clock", [({"turn_clock": True}, 100.0), ({"compaction_prompt": True}, None), (None, None)])
def test_a_heartbeat_lands_on_either_owner_and_later_writes_continue(tmp_path, adopted, clock):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, "s", "cli")
        scope = dict(epoch=db.runtime.begin_epoch(instance_id="owner"), execution_id="worker", session_id="s", generation=0)
        db.worker_executions.register(**scope, kind="compute", adoption_secret="private")

        def owner(_method, *, _attachment=None, **params):
            if clock is None and "turn_started_at" in params["payload"]:
                raise AuthorityRefusal("invalid_params")  # the closed field set of an owner that predates it
            return db.worker_executions.persist_operation(**params)

        store = RuntimeSessionStore(owner, scope, tmp_path / "outbox", adopted)
        try:
            store.touch_session_activity("s", 160.0, description="tool", turn_started_at=100.0)
            row = db.sessions.get("s")
            assert (row.last_activity_at, row.turn_started_at) == (160.0, clock)
            store.clear_session_activity_labels("s")
            assert db.sessions.get("s").turn_started_at is None
            assert store.journal["pending"] == [] and store.failure is None
        finally:
            store._outbox_owner.close()
