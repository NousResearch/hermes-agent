"""A worker sends ``turn_started_at`` with its heartbeat, and ``compression.count`` at all, only to an owner that
advertised it: an older owner refuses the field (or verb), and the refused receipt would block every later write."""

import json
import threading

import pytest

from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.conversation_compression import _persist_compression_count, _refresh_persisted_compression_guards
from agent.compaction.turn.admission import EngineAdmission
from agent.managed_worker_detach.channel import DetachedRPC
from agent.runtime_session_child import ChildSessionStore
from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError, WorkerRPCRefused
from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.workers import _compression
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session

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
    adopted = {"turn_clock": True, "compression_count": True, "compression_breaker": True}
    store = RuntimeSessionStore(owner, scope, tmp_path / "outbox", adopted)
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


def _compressor(store):
    compressor = ContextCompressor(model="test", quiet_mode=True, config_context_length=100_000)
    compressor.bind_session_state(store, "s")
    compressor.compression_count += 1
    return compressor


@pytest.mark.parametrize("lost", [None, "request", "reply"])
def test_count_does_not_strand_later_writes_on_an_older_owner(worker, monkeypatch, lost):
    db, owner, store = worker
    if lost:
        owner.lose = lost
        with pytest.raises(TimeoutError):
            store.set_compression_count("s", 1)
    store.adopt({"owner_epoch": _older_owner(db, owner, store.scope)})
    monkeypatch.delitem(_compression.WORKER_COMPRESSION_HANDLERS, "compression.count")
    owner.sent.clear()
    store.retry_pending()
    # The refused count went once more as the sequence probe; nothing else is resent.
    assert owner.sent == ([("compression.count", False), ("session.tail_role", False)] if lost else [])
    assert store.journal["pending"] == [] and store.failure is None
    _persist_compression_count(_compressor(store))  # this owner never advertised the verb: nothing is sent
    assert db.lineage.compression_count("s") == int(lost == "reply")  # only the first owner's commit stands
    assert store.finish() == {"status": "terminal"}  # its sequence follows the probe's: no gap, no reuse
    assert [op for op, _ in owner.sent].count("compression.count") == int(bool(lost))


def test_a_journaled_probe_resumes_after_a_restart(worker, monkeypatch, tmp_path):
    """A worker that died after journaling the probe replays it from its outbox, and an ``admission_conflict``
    there still means the count holds the sequence."""
    db, owner, store = worker
    owner.lose = "reply"
    with pytest.raises(TimeoutError):
        store.set_compression_count("s", 1)
    epoch = _older_owner(db, owner, store.scope)
    store.adopt({"owner_epoch": epoch})
    monkeypatch.delitem(_compression.WORKER_COMPRESSION_HANDLERS, "compression.count")
    real = store.rpc

    def lose_the_probe(method, **params):  # the refusal arrives; the probe after it is lost
        owner.lose = "request" if params["operation"] == "session.tail_role" else None
        return real(method, **params)
    store.rpc = lose_the_probe
    with pytest.raises(TimeoutError):
        store.retry_pending()
    [entry] = json.loads(store.path.read_text())["pending"]
    assert entry["operation"] == "session.tail_role" and entry["probe"] is True
    store._outbox_owner.close()
    store = RuntimeSessionStore(owner, store.scope, tmp_path / "outbox", {"owner_epoch": epoch, "execution_id": "worker",
                                "generation": 0, "session_id": "s", "status": "running"})
    try:
        assert store.journal["pending"] == [] and store.failure is None
        assert db.lineage.compression_count("s") == 1
        assert store.finish() == {"status": "terminal"}
    finally:
        store._outbox_owner.close()


def test_an_owner_without_the_capability_is_sent_no_count(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, "s", "cli")
        scope = dict(epoch=db.runtime.begin_epoch(instance_id="owner"), execution_id="worker", session_id="s", generation=0)
        db.worker_executions.register(**scope, kind="compute", adoption_secret="private")
        sent = []

        def owner(_method, *, _attachment=None, **params):
            sent.append(params["operation"])
            return db.worker_executions.persist_operation(**params)

        store = RuntimeSessionStore(owner, scope, tmp_path / "outbox", {"turn_clock": True})
        try:
            compressor = _compressor(store)
            _persist_compression_count(compressor)
            assert compressor.compression_count == 1  # memory stays authoritative
            assert db.lineage.compression_count("s") == 0
            assert store.journal["pending"] == [] and "compression.count" not in sent
            assert store.finish() == {"status": "terminal"} and sent[-1] == "execution.finish"
        finally:
            store._outbox_owner.close()


@pytest.mark.parametrize("advertised", [True, False])
def test_a_child_store_follows_its_parents_capability(worker, tmp_path, advertised):
    db, owner, parent = worker
    if not advertised:
        parent.adopt({"owner_epoch": parent.scope["epoch"], "turn_clock": True})
    seed_session(db, "c", "subagent")
    scope = dict(parent.scope, execution_id="child", session_id="c")
    db.worker_executions.register(**scope, kind="compute", adoption_secret="private")
    child = ChildSessionStore(owner, scope, tmp_path / "child")
    try:
        assert not child.owner_takes_compression_count()  # unparented: never adopts, so it has seen nothing
        child.parent = parent
        assert child.owner_takes_compression_count() is advertised
        assert child.owner_takes_compression_breaker() is advertised
        owner.sent.clear()
        if advertised:
            child.set_compression_count("c", 2)
        else:
            with pytest.raises(WorkerRPCRefused, match="compression_count_unsupported"):
                child.set_compression_count("c", 2)
        assert db.lineage.compression_count("c") == (2 if advertised else 0)
        assert owner.sent == ([("compression.count", False)] if advertised else [])
        assert child.finish() == {"status": "terminal"}
    finally:
        child._outbox_owner.close()


def test_managed_breaker_claim_and_verdict_are_fenced_receipts(worker):
    db, owner, store = worker
    compressor = _compressor(store)
    owner.sent.clear()
    compressor._record_ineffective_compression_verdict(2)
    assert owner.sent == [("compression.breaker.set", False)]
    assert EngineAdmission(compressor, 100_000, overflow=False)() == (False, "ineffective")
    armed = db.lineage.get_compression_breaker_state("s")
    assert armed["recovery_at"] > 0 and not armed["probe_token"]
    assert EngineAdmission(compressor, 100_000, overflow=True)() == (True, None)
    assert db.lineage.get_compression_breaker_state("s") == armed
    assert compressor.should_compress(100_000, ignore_cooldown=True)
    state = db.lineage.get_compression_breaker_state("s")
    assert state["probe_token"] and state["ineffective_count"] == 2
    sibling = _compressor(store)
    assert not sibling.should_compress(100_000, ignore_cooldown=True)
    assert compressor.release_anti_thrash_recovery_probe(probe_token=state["probe_token"])
    assert sibling.should_compress(100_000, ignore_cooldown=True)
    replacement = db.lineage.get_compression_breaker_state("s")
    assert replacement["probe_token"] and replacement["probe_token"] != state["probe_token"]
    assert not compressor.should_compress(100_000, ignore_cooldown=True)

    owner.sent.clear()
    sibling._record_ineffective_compression_verdict(2)
    assert owner.sent == [("compression.breaker.set", False)]
    settled = db.lineage.get_compression_breaker_state("s")
    assert settled["ineffective_count"] == 2 and settled["recovery_at"] > 0
    assert not settled["probe_token"] and not settled["probe_until"]


def test_worker_rotation_carries_the_owned_probe(worker):
    db, _, store = worker
    compressor = _compressor(store)
    compressor._record_ineffective_compression_verdict(2)
    assert compressor.should_compress(100_000, ignore_cooldown=True)
    parent = db.lineage.get_compression_breaker_state("s")
    assert parent["probe_token"]
    assert store.try_acquire_compression_lock("s", "holder")
    store.publish_compression_child(parent_session_id="s", child_session_id="child", source="cli",
        messages=[{"role": "assistant", "content": "summary"}], compression_lock_holder="holder")
    assert db.lineage.get_compression_breaker_state("child") == parent
    compressor.on_session_start("child", boundary_reason="compression", old_session_id="s", session_db=store)
    assert compressor.should_compress(100_000)
    compressor._record_ineffective_compression_verdict(0)
    assert not db.lineage.get_compression_breaker_state("child")["probe_token"]


@pytest.mark.parametrize("lost", ["request", "reply"])
def test_older_owner_never_splits_an_interrupted_breaker_write(worker, monkeypatch, lost):
    db, owner, store = worker
    seed_messages(db, "s", {"role": "user", "content": "hello"})
    owner.lose = lost
    with pytest.raises(TimeoutError):
        store.set_compression_breaker_state("s", ineffective_count=2, recovery_at=1200.0,
                                            fallback_streak=None, expected_probe_token="")
    store.adopt({"owner_epoch": _older_owner(db, owner, store.scope)})
    monkeypatch.delitem(_compression.WORKER_COMPRESSION_HANDLERS, "compression.breaker.set")
    assert store.retry_pending() == [{"value": None}]  # a tail role cannot authorize a breaker operation
    state = db.lineage.get_compression_breaker_state("s")
    assert (state["ineffective_count"], state["recovery_at"]) == ((2, 1200.0) if lost == "reply" else (0, 0.0))
    owner.sent.clear()
    compressor = _compressor(store)
    assert compressor._ineffective_compression_count == state["ineffective_count"]
    compressor._record_ineffective_compression_verdict(1)
    compressor.on_session_start("s", boundary_reason="compression", old_session_id="s", session_db=store)
    assert compressor._ineffective_compression_count == 1
    compressor._record_ineffective_compression_verdict(2)
    _refresh_persisted_compression_guards(compressor)
    assert not compressor.should_compress(100_000, ignore_cooldown=True)
    assert not any(op.startswith("compression.breaker.") or op in ("compression.ineffective", "compression.recovery")
                   for op, _ in owner.sent)
    assert store.finish() == {"status": "terminal"}
