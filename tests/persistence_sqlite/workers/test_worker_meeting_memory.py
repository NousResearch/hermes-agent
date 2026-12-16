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
