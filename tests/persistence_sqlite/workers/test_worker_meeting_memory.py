"""A managed worker's automatic memory asks its OWNER whether the session is meeting-tagged (WORK-043).

The worker's ``RuntimeSessionStore`` holds no ``state_meta`` reader, so the tag lookup is the owner's receipt
transaction (``session.meeting_tagged``) over the real lineage and tag rows. Ordinary worker sessions keep every
memory hook, a tagged lineage blocks them, and a lookup the owner cannot answer blocks them too.
"""
from agent import meeting_recall
from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from agent.runtime_session_store import WorkerOwnerUnavailable
from tests.persistence_sqlite.workers._runtime_worker import worker_store


class _Provider(MemoryProvider):
    def __init__(self):
        self.calls = []

    @property
    def name(self):
        return "recording"

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        pass

    def get_tool_schemas(self):
        return []

    def prefetch(self, query, *, session_id=""):
        self.calls.append("prefetch")
        return "recalled"

    def sync_turn(self, user_content, assistant_content, *, session_id="", **kwargs):
        self.calls.append("sync_turn")


def _hooks_reached(store, session_id):
    provider = _Provider()
    mgr = MemoryManager()
    mgr.add_provider(provider)
    mgr.bind_session_store(store)
    mgr.initialize_all(session_id)
    recall = mgr.prefetch_all("q", session_id=session_id)
    mgr.sync_all("q", "a", session_id=session_id)
    mgr.flush_pending(timeout=5)
    return recall, provider.calls


def _worker_on_child(backend, scope_a, tmp_path, rpc_wrap=None):
    """A compute worker on ``child`` (parent ``parent``), RPC'd into the owner's receipt transaction."""
    from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
    from persistence.sqlite.conversation._store.sessions import create_session
    from persistence.sqlite.workers._executions import register_worker_execution

    persistence = backend.open(scope_a)
    holder = persistence.holder()
    create_session(holder, "parent", "cli")
    create_session(holder, "child", "cli", parent_session_id="parent")
    epoch = begin_runtime_epoch(holder, instance_id="fixture")
    scope = dict(epoch=epoch, execution_id="worker", session_id="child", generation=0)
    register_worker_execution(holder, **scope, kind="compute", adoption_secret="secret")
    store = worker_store(holder, scope, tmp_path / "outbox")
    if rpc_wrap is not None:
        store.rpc = rpc_wrap(store.rpc)
    return persistence, store


def _close(store):
    store.failure = None
    store.journal["pending"] = []
    store.close()


def test_worker_memory_stays_on_for_ordinary_sessions_and_off_once_the_owner_lineage_is_tagged(
        backend, scope_a, tmp_path):
    persistence, store = _worker_on_child(backend, scope_a, tmp_path)
    try:
        assert meeting_recall.is_meeting(store, "child") is False
        assert _hooks_reached(store, "child") == ("recalled", ["prefetch", "sync_turn"])
        # Tag the PARENT after the child exists (no carried copy): the owner walks the lineage itself.
        meeting_recall.mark_meeting(persistence, "parent", meeting_id="m1", workspace="w")
        assert meeting_recall.is_meeting(store, "child") is True
        assert _hooks_reached(store, "child") == ("", [])
    finally:
        _close(store)


def test_worker_meeting_lookup_the_owner_cannot_answer_blocks_memory(backend, scope_a, tmp_path):
    def unreachable(rpc):
        def call(method, **params):
            if params.get("operation") == "session.meeting_tagged":
                raise WorkerOwnerUnavailable("owner_unavailable")
            return rpc(method, **params)
        return call

    _persistence, store = _worker_on_child(backend, scope_a, tmp_path, unreachable)
    try:
        assert _hooks_reached(store, "child") == ("", [])
    finally:
        _close(store)


def test_worker_parent_inherits_its_delegated_childs_meeting_tag_through_the_owner(backend, scope_a, tmp_path):
    import pytest

    from persistence.sqlite.conversation._store.sessions import create_session

    persistence, store = _worker_on_child(backend, scope_a, tmp_path)
    try:
        holder = persistence.holder()
        create_session(holder, "plain-sub", "cli", parent_session_id="child")
        create_session(holder, "meet-sub", "cli", parent_session_id="child")
        meeting_recall.mark_meeting(persistence, "meet-sub", meeting_id="m1", workspace="w")
        assert meeting_recall.inherit_meeting(store, "child", from_session_id="plain-sub") is False
        assert meeting_recall.is_meeting(store, "child") is False  # ordinary delegation keeps memory on
        assert meeting_recall.inherit_meeting(store, "child", from_session_id="meet-sub") is True
        assert meeting_recall.is_meeting(persistence, "child") is True
        with pytest.raises(Exception):  # only a subagent this worker delegated may be carried from
            meeting_recall.inherit_meeting(store, "child", from_session_id="parent")
    finally:
        _close(store)


def _compressed_delegate(holder, first, tip, delegator):
    """A child *delegator* delegated (first segment *first*) that compressed into *tip*: the continuation copies
    the ``_delegate_from`` marker and points at its previous segment, not at the delegator."""
    from persistence.sqlite.conversation._store.sessions import create_session, end_session

    marker = {"_delegate_from": delegator}
    create_session(holder, first, "cli", parent_session_id=delegator, model_config=marker)
    end_session(holder, first, "compression")
    create_session(holder, tip, "cli", parent_session_id=first, model_config=marker)


def test_worker_parent_receives_its_compressed_childs_result_and_restriction_but_no_grandchilds(
        backend, scope_a, tmp_path):
    """A child that compressed before finishing hands its summary over by its NEW segment: an ordinary one is
    delivered, a meeting one carries its tag, while a compressed grandchild and an unrelated chain stay refused
    and a refusal does not stick in the worker's journal for the rest of the turn."""
    import pytest

    persistence, store = _worker_on_child(backend, scope_a, tmp_path)
    try:
        holder = persistence.holder()
        _compressed_delegate(holder, "plain-1", "plain-2", "child")
        _compressed_delegate(holder, "meet-1", "meet-2", "child")
        _compressed_delegate(holder, "grand-1", "grand-2", "plain-2")
        _compressed_delegate(holder, "other-1", "other-2", "parent")
        meeting_recall.mark_meeting(persistence, "meet-1", meeting_id="m1", workspace="w")
        meeting_recall.mark_meeting(persistence, "grand-1", meeting_id="m2", workspace="w")
        assert meeting_recall.delegation_cleared(store, "child", "plain-2") is True  # summary delivered
        assert meeting_recall.is_meeting(store, "child") is False
        for foreign in ("grand-2", "other-2", "parent"):
            assert meeting_recall.delegation_cleared(store, "child", foreign) is False
            assert (store.failure, store.journal["pending"]) == (None, [])  # the refusal did not stick
        assert meeting_recall.is_meeting(store, "child") is False  # no grandchild or stranger tag leaked
        assert meeting_recall.delegation_cleared(store, "child", "meet-2") is True
        assert meeting_recall.is_meeting(persistence, "child") is True
        with pytest.raises(Exception):  # a store-side refusal outside the meeting gate still sticks
            store._apply("session.tail_role", {"x": 1})
        assert store.failure
    finally:
        _close(store)


def test_worker_meeting_skill_view_marks_through_the_owner_without_opening_the_store(
        backend, scope_a, tmp_path, monkeypatch):
    """A managed worker loading the meeting skill marks its session via the owner's receipt transaction (the
    session-scoped tag ``mark_meeting`` writes), never by opening the profile's SQLite store itself."""
    import os
    import sqlite3

    import pytest

    from agent import runtime_session_store
    from agent.subagents import worker_ledger
    from tools.meeting_ingest import meeting_mark_refusal

    persistence, store = _worker_on_child(backend, scope_a, tmp_path)
    try:
        monkeypatch.setattr(runtime_session_store, "_worker_process", True)
        monkeypatch.setattr(worker_ledger, "_store", None)
        store.scope["pid"] = os.getpid()  # a registered worker's scope names its process; the owner's RPC drops it
        # The owner's production entry (``gateway.session_worker``): the scoped repository, not the bare holder.
        store.rpc = lambda method, pid=None, **params: persistence.worker_executions.persist_operation(**params)
        worker_ledger.bind_worker_delegation_store(store)
        assert meeting_recall.is_meeting(persistence, "parent") is False  # the owner's connection is open
        real_connect = sqlite3.connect
        monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: pytest.fail("worker opened canonical SQLite"))
        assert meeting_mark_refusal("skill_view", {"name": "meeting-action-items"}, "child") is None
        assert meeting_mark_refusal("skill_view", {"name": "meeting-action-items"}, "child") is None  # kept
        monkeypatch.setattr(sqlite3, "connect", real_connect)
        assert meeting_recall.is_meeting(persistence, "child") is True
        assert meeting_recall.is_meeting(persistence, "parent") is False
        own = persistence.state_meta.list_prefix(meeting_recall._session_prefix("child"))
        assert len(own) == 1  # same row an in-process mark writes: same meeting, workspace and profile
        meeting_recall.mark_meeting(persistence, "child", meeting_id="child", workspace="session")
        assert len(persistence.state_meta.list_prefix(meeting_recall._session_prefix("child"))) == 1
        with pytest.raises(Exception):  # the owner refuses a payload: the worker names no meeting identity
            store._apply("session.mark_meeting", {"meeting_id": "other"})
    finally:
        _close(store)
