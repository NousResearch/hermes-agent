"""A worker sends ``turn_started_at`` with its heartbeat only to an owner that advertised it: an older owner refuses the
field, and the refused receipt would block every later write of the worker."""

import json
import threading

import pytest

from agent.managed_worker_detach.channel import DetachedRPC
from agent.runtime_session_child import ChildSessionStore
from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session

TIMED, UNTIMED = ("session.activity", True), ("session.activity", False)
FINISH = ("execution.finish", False)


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


class Owner:
    """The real receipt transaction. ``legacy`` puts back the closed field set of an owner that predates the field,
    which its handler checks after the exact-replay lookup. ``lose`` names what the next call loses: its request
    (nothing commits) or its reply (it commits)."""

    def __init__(self, db, monkeypatch):
        from persistence.sqlite.workers import _lifecycle
        self.db, self.legacy, self.lose, self.sent = db, False, None, []
        current = _lifecycle.WORKER_LIFECYCLE_HANDLERS["session.activity"]

        def activity(holder, conn, sid, payload):
            if self.legacy and "turn_started_at" in payload:
                raise AuthorityRefusal("invalid_params")
            return current(holder, conn, sid, payload)
        monkeypatch.setitem(_lifecycle.WORKER_LIFECYCLE_HANDLERS, "session.activity", activity)

    def __call__(self, _method, *, _attachment=None, **params):
        self.sent.append((params["operation"], "turn_started_at" in params["payload"]))
        lose, self.lose = self.lose, None
        if lose == "request":
            raise TimeoutError("lost request")
        try:
            result = self.db.worker_executions.persist_operation(**params)
        except AuthorityRefusal as exc:  # what ``WorkerRPC`` raises for the owner's error frame
            raise WorkerPersistenceError(exc.reason) from None
        if lose == "reply":
            raise TimeoutError("lost reply")
        return result


@pytest.fixture
def worker(tmp_path, monkeypatch):
    """``(db, owner, store)`` of a worker whose owner takes the field; ``adopt()`` moves it to an older release."""
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "s", "cli")
    scope = dict(epoch=db.runtime.begin_epoch(instance_id="first"), execution_id="worker", session_id="s", generation=0)
    db.worker_executions.register(**scope, kind="compute", adoption_secret="private")
    owner = Owner(db, monkeypatch)
    store = RuntimeSessionStore(owner, scope, tmp_path / "outbox", {"turn_clock": True})
    yield db, owner, store
    store._outbox_owner.close()
    db.close()


def _older_owner(db, owner, scope):
    """A gateway rolled back to the earlier release takes the execution over; returns its epoch."""
    epoch = db.runtime.begin_epoch(instance_id="older")
    db.worker_executions.adopt(**dict(scope, epoch=epoch), adoption_secret="private")
    owner.legacy = True
    return epoch


def _heartbeat(store, at=160.0):
    store.touch_session_activity(store.scope["session_id"], at, description="tool", turn_started_at=100.0)


@pytest.mark.parametrize("lost, replay", [("request", [TIMED, UNTIMED]), ("reply", [TIMED])])
def test_a_pending_heartbeat_reaches_an_adopted_older_owner(worker, lost, replay):
    db, owner, store = worker
    owner.lose = lost
    with pytest.raises(TimeoutError):
        _heartbeat(store)
    pending = json.loads(json.dumps(store.journal["pending"]))
    store.adopt({"owner_epoch": _older_owner(db, owner, store.scope)})
    assert store.journal["pending"] == pending  # a receipt the first owner committed answers only this digest
    owner.sent.clear()
    store.retry_pending()
    assert owner.sent == replay
    row = db.sessions.get("s")
    assert (row.last_activity_at, row.turn_started_at) == (160.0, 100.0 if lost == "reply" else None)
    _heartbeat(store, 220.0)
    assert store.finish() == {"status": "terminal"}
    assert owner.sent == [*replay, UNTIMED, FINISH]
    assert store.journal["pending"] == [] and store.failure is None


def test_a_lost_reply_to_the_untimed_heartbeat_replays_that_entry(worker):
    db, owner, store = worker
    owner.lose = "request"
    with pytest.raises(TimeoutError):
        _heartbeat(store)
    store.adopt({"owner_epoch": _older_owner(db, owner, store.scope)})
    refused = store.rpc

    def lose_the_second_reply(method, **params):
        if "turn_started_at" not in params["payload"]:
            owner.lose = "reply"
        return refused(method, **params)
    store.rpc = lose_the_second_reply
    with pytest.raises(TimeoutError):
        store.retry_pending()
    [entry] = json.loads(store.path.read_text())["pending"]
    assert "turn_started_at" not in entry["payload"]  # what the owner committed is what a restart would resend
    store.rpc = owner
    store.retry_pending()
    store.finish()
    assert owner.sent[-3:] == [UNTIMED, UNTIMED, FINISH]


@pytest.mark.parametrize("writer", ["worker", "child"])
def test_a_heartbeat_built_before_a_detach_reaches_an_older_successor(worker, tmp_path, writer):
    db, owner, store = worker

    class Channel:
        lock, attachments, epoch, orphaned, reattached_at = threading.RLock(), 0, None, True, None

        def await_reattach(self, seen):
            if self.orphaned:
                self.epoch, self.attachments, self.orphaned = _older_owner(db, owner, scope), 1, False
            return self.attachments > seen

    store.rpc = DetachedRPC(owner, Channel())
    scope = store.scope
    if writer == "child":
        seed_session(db, "c", "subagent")
        scope = dict(scope, execution_id="child", session_id="c")
        db.worker_executions.register(**scope, kind="compute", adoption_secret="private")
        parent, store = store, ChildSessionStore(store.rpc, scope, tmp_path / "child")
        store.parent = parent
    try:
        assert store.owner_takes_turn_clock()
        _heartbeat(store)
        assert not store.owner_takes_turn_clock()
        _heartbeat(store, 220.0)
        store.finish()
        assert owner.sent == [TIMED, UNTIMED, UNTIMED, FINISH]
        assert db.sessions.get(scope["session_id"]).last_activity_at == 220.0
        assert store.journal["pending"] == [] and store.failure is None
    finally:
        if writer == "child":
            store._outbox_owner.close()


def test_an_owner_refusing_the_field_it_advertised_still_fails_the_write(worker):
    _db, owner, store = worker
    owner.legacy = True
    with pytest.raises(WorkerPersistenceError, match="invalid_params"):
        _heartbeat(store)
    assert owner.sent == [TIMED] and store.failure == "invalid_params"


@pytest.mark.parametrize("ts, sent", [("later", [UNTIMED]), (160.0, [TIMED])])
def test_other_refusals_of_an_older_owner_are_not_resent(worker, ts, sent):
    db, owner, store = worker
    epoch = _older_owner(db, owner, store.scope)
    store.adopt({"owner_epoch": epoch})
    if ts == 160.0:  # a different refusal of a timed entry
        store.journal["pending"] = [{"sequence": 1, "operation": "session.activity", "payload": {
            "ts": ts, "description": None, "provenance": None, "turn_started_at": 100.0}}]
        store.scope["generation"] = 7
        with pytest.raises(WorkerPersistenceError, match="stale_generation"):
            store.retry_pending()
    else:
        with pytest.raises(WorkerPersistenceError, match="invalid_params"):
            store.touch_session_activity("s", ts, turn_started_at=100.0)
    assert owner.sent == sent
