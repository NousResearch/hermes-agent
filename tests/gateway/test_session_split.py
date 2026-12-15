"""#154994: a turn moves its route only onto a compression continuation of its own session.

An async subagent's session came back as the agent's session id after a gateway turn. Both split
syncs treated the change as compression and saved the route onto the subagent, and the peer record
then refused ``admission_conflict`` with the route already saved: every later lookup, resume and
delivery for the conversation was refused. These tests run the check against a real store (through
the storage interface) and the agent-result sync in ``_hmwa_shape_agent_response``.
"""
import time
from types import SimpleNamespace

import pytest

from gateway.run_turn import GatewayTurnMixin
from gateway.session_split import is_compression_continuation
from persistence.conversation.sessions import NewSession, SessionLineageKind
from persistence.core.errors import AuthorityRefusal
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

KEY = "agent:main:telegram:dm:12345"


def _create(db, session_id, source, parent=None, *, delegate=False):
    db.sessions.create(NewSession(
        session_id=session_id, source=source, parent_session_id=parent,
        lineage_kind=SessionLineageKind.DELEGATE if delegate else SessionLineageKind.NONE))


@pytest.fixture
def db(tmp_path):
    db = storage_handle(tmp_path)
    base = int(time.time()) - 10_000
    _create(db, "root", "telegram")
    seed_messages(db, "root", {"role": "user", "content": "before compression"})
    db.sessions.end("root", "compression")
    _create(db, "cont", "telegram", "root")
    seed_messages(db, "cont", {"role": "assistant", "content": "after compression"})
    # Async batch children as #154994 found them: a subagent row without the _delegate_from marker.
    _create(db, "subagent", "subagent", "root")
    seed_messages(db, "subagent", {"role": "assistant", "content": "subagent report"})
    _create(db, "delegate", "subagent", "root", delegate=True)

    def backdate(conn):
        # Subagents hanging off a compressed parent were spawned before the compression ended it.
        conn.execute("UPDATE sessions SET started_at = ?, ended_at = ? WHERE id = 'root'", (base, base + 50))
        for started, sid in ((base + 10, "subagent"), (base + 20, "delegate"), (base + 100, "cont")):
            conn.execute("UPDATE sessions SET started_at = ? WHERE id = ?", (started, sid))
    raw_holder(db)._execute_write(backdate)
    return db


class _Store:
    """The route index the agent-result sync writes: the entry, the save and the CAS repoint."""

    def __init__(self, db=None, session_id="root"):
        self.db = db
        self.entry = SimpleNamespace(session_key=KEY, session_id=session_id)
        self.saved = []

    def _persistence_for_key(self, session_key):
        assert session_key == KEY
        return self.db

    def _save(self):
        self.saved.append(self.entry.session_id)

    def adopt_compression_child(self, session_key, parent_session_id, child_session_id):
        if session_key != KEY or self.entry.session_id != parent_session_id:
            return False
        self.entry.session_id = child_session_id
        self._save()
        return True


def test_only_the_compression_child_continues_the_session(db):
    store = _Store(db)
    assert is_compression_continuation(store, KEY, "root", "cont") is True
    assert is_compression_continuation(store, KEY, "root", "subagent") is False
    assert is_compression_continuation(store, KEY, "root", "delegate") is False


def test_a_tool_sourced_runs_compression_child_continues_it(db):
    # The chain step skips ``tool`` children, but a tool-sourced run's continuation copies its source.
    _create(db, "tool-run", "tool")
    db.sessions.end("tool-run", "compression")
    _create(db, "tool-run-next", "tool", "tool-run")
    _create(db, "tool-other", "tool")
    db.sessions.end("tool-run-next", "compression")
    _create(db, "tool-run-last", "tool", "tool-run-next")
    store = _Store(db)
    assert is_compression_continuation(store, KEY, "tool-run", "tool-run-next") is True
    assert is_compression_continuation(store, KEY, "tool-run", "tool-run-last") is True
    assert is_compression_continuation(store, KEY, "tool-run-last", "tool-run-next") is False  # an ancestor
    assert is_compression_continuation(store, KEY, "tool-run", "tool-other") is False


def test_an_unverifiable_split_keeps_the_previous_behaviour(db):
    assert is_compression_continuation(_Store(db), KEY, "root", "no-row-yet") is True
    assert is_compression_continuation(_Store(None), KEY, "root", "subagent") is True


class _Runner(GatewayTurnMixin):
    def __init__(self, store, *, refuse_peer=False):
        self.session_store = store
        self.refuse_peer = refuse_peer
        self.lease_rebinds = []
        self.async_session_store = SimpleNamespace(
            clear_resume_pending=self._noop, _save=self._save, _record_gateway_session_peer=self._record,
            adopt_compression_child=self._adopt)
        self._sync_telegram_topic_binding = lambda *_a, **_k: None

    async def _noop(self, *_a, **_k):
        return None

    async def _save(self):
        self.session_store._save()

    async def _adopt(self, *args):
        return self.session_store.adopt_compression_child(*args)

    async def _record(self, session_id, session_key, source):
        if self.refuse_peer:
            raise AuthorityRefusal("admission_conflict")

    async def _clear_restart_failure_count(self, *_a, **_k):
        return None

    def _rebind_turn_lease(self, _key, _generation, session_id):
        self.lease_rebinds.append(session_id)


async def _shape(runner, new_session_id):
    agent_result = {"final_response": "done", "messages": [], "api_calls": 1, "session_id": new_session_id}
    source = SimpleNamespace(chat_id="12345", platform=SimpleNamespace(value="telegram"))
    return await runner._hmwa_shape_agent_response(
        agent_result, source, history=[], session_entry=runner.session_store.entry, session_key=KEY,
        _quick_key=KEY, run_generation=0, _run_start_session_id="root", _platform_name="telegram",
        _msg_start_time=0.0,
    )


@pytest.mark.asyncio
async def test_agent_result_sync_keeps_the_route_off_another_conversation(db):
    runner = _Runner(_Store(db))
    await _shape(runner, "subagent")
    assert runner.session_store.entry.session_id == "root"
    assert runner.session_store.saved == []
    assert runner.lease_rebinds == []


@pytest.mark.asyncio
async def test_agent_result_sync_still_follows_a_compression_child(db):
    runner = _Runner(_Store(db))
    await _shape(runner, "cont")
    assert runner.session_store.entry.session_id == "cont"
    assert runner.session_store.saved == ["cont"]
    assert runner.lease_rebinds == ["cont"]


@pytest.mark.asyncio
async def test_agent_result_sync_rolls_back_a_refused_publication(db):
    runner = _Runner(_Store(db), refuse_peer=True)
    with pytest.raises(AuthorityRefusal, match="admission_conflict"):
        await _shape(runner, "cont")
    assert runner.session_store.entry.session_id == "root"
    assert runner.session_store.saved == ["cont", "root"]
    assert runner.lease_rebinds == ["cont", "root"]


@pytest.mark.asyncio
async def test_agent_result_rollback_never_overwrites_a_concurrent_route_change(db):
    store = _Store(db)
    runner = _Runner(store)
    turn_entry = store.entry

    async def refuse_after_new(*_a):
        # A /new replaced the key's entry while the peer record ran.
        store.entry = SimpleNamespace(session_key=KEY, session_id="after-new")
        raise AuthorityRefusal("admission_conflict")
    runner.async_session_store._record_gateway_session_peer = refuse_after_new

    with pytest.raises(AuthorityRefusal):
        await _shape(runner, "cont")
    assert store.entry.session_id == "after-new"
    assert store.saved == ["cont"]
    # The turn's own entry, which its error reply writes to, is back on the route's session.
    assert turn_entry.session_id == "root"
    assert runner.lease_rebinds == ["cont", "root"]


@pytest.mark.asyncio
async def test_a_failing_rollback_keeps_the_publications_error(db):
    store = _Store(db)
    runner = _Runner(store, refuse_peer=True)

    async def failing_undo(*_a):
        raise OSError("disk full")
    runner.async_session_store.adopt_compression_child = failing_undo

    with pytest.raises(AuthorityRefusal, match="admission_conflict"):
        await _shape(runner, "cont")
    assert store.entry.session_id == "root"
    assert runner.lease_rebinds == ["cont", "root"]
