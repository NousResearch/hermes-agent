"""Hypothesis property tests for the compression session-rotation module (zero mocks)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st

import agent.conversation_compression as facade
from agent.compaction import conversation_compression_rotation as rotation
from agent.compaction.conversation_compression_rotation import (
    _adopt_grown_durable_parent,
    _adopt_if_parent_rotated,
    _compression_child_source,
    _queue_context_engine_compression_notification,
    close_context_engine_session_db,
    context_engine_persistence,
    finalize_context_engine_compression_notification,
    recover_rotated_compression_session,
)
from agent.compaction.conversation_compression_lease import _CompressionLease
from agent.context_engine.host import PENDING_CONTEXT_ENGINE_NOTIFICATION, CompactionLifecycle

_SESSION_IDS = st.text(alphabet="abcdef0123456789-", min_size=1, max_size=16)


class _ClosableDb:
    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


class _SourceDb:
    """A legacy session store exposing only ``get_session``."""

    def __init__(self, rows: dict) -> None:
        self.rows = rows

    def get_session(self, session_id: str):
        return self.rows.get(session_id)


def test_facade_reexports_the_moved_names():
    for name in (
        "finalize_context_engine_compression_notification", "_queue_context_engine_compression_notification",
        "_notify_context_engine_compression_complete", "recover_rotated_compression_session",
        "_adopt_live_compression_child", "_adopt_if_parent_rotated", "_adopt_grown_durable_parent",
        "_carry_session_state_to_child", "_compression_child_source", "_hand_off_session_segment",
        "_rebind_session_context", "context_engine_persistence", "context_engine_session_db",
        "close_context_engine_session_db",
    ):
        assert getattr(facade, name) is getattr(rotation, name)


@given(persistence=st.one_of(st.none(), st.integers(), st.text(max_size=8)), accepts=st.booleans(), var_kw=st.booleans())
def test_engine_persistence_is_passed_only_to_hooks_that_take_it(persistence, accepts, var_kw):
    if var_kw:
        def hook(session_id, **kwargs):
            return None
    elif accepts:
        def hook(session_id, *, persistence=None):
            return None
    else:
        def hook(session_id, *, session_db=None):
            return None
    expected = {"persistence": persistence} if (accepts or var_kw) else {}
    assert context_engine_persistence(hook, persistence) == expected


@given(closes=st.integers(min_value=1, max_value=5), opened=st.booleans())
def test_engine_session_db_closes_at_most_once(closes, opened):
    db = _ClosableDb()
    agent = SimpleNamespace(_context_engine_session_db=db if opened else None)
    for _ in range(closes):
        close_context_engine_session_db(agent)
    assert db.closed == (1 if opened else 0)
    assert agent._context_engine_session_db is None


@given(old=_SESSION_IDS, new=_SESSION_IDS, finalizes=st.integers(min_value=1, max_value=4))
def test_discarded_notification_never_fires_and_settles_once(old, new, finalizes):
    calls: list[tuple] = []
    compressor = SimpleNamespace(on_session_start=lambda *a, **k: calls.append((a, k)))
    agent = SimpleNamespace(context_compressor=compressor, session_id=new)
    _queue_context_engine_compression_notification(agent, new_session_id=new, old_session_id=old)
    with pytest.raises(RuntimeError):
        _queue_context_engine_compression_notification(agent, new_session_id=new, old_session_id=old)
    results = [finalize_context_engine_compression_notification(agent, committed=False) for _ in range(finalizes)]
    assert results == [False] * finalizes
    assert calls == []
    assert getattr(agent, PENDING_CONTEXT_ENGINE_NOTIFICATION) is None
    # Settled: a fresh notification can be staged again.
    _queue_context_engine_compression_notification(agent, new_session_id=new, old_session_id=old)
    assert finalize_context_engine_compression_notification(agent, committed=False) is False


@given(finalizes=st.integers(min_value=1, max_value=4), committed=st.booleans())
def test_finalize_without_a_pending_notification_is_a_no_op(finalizes, committed):
    agent = SimpleNamespace()
    assert all(
        finalize_context_engine_compression_notification(agent, committed=committed) is False for _ in range(finalizes)
    )


@given(parent=_SESSION_IDS, source=st.text(alphabet="abcdefghij-_", min_size=1, max_size=12))
def test_compression_child_keeps_the_parent_rows_source(parent, source):
    agent = SimpleNamespace(persistence=None, _session_db=_SourceDb({parent: {"source": source}}), platform="cli")
    assert _compression_child_source(agent, parent) == source


@given(parent=_SESSION_IDS, row=st.sampled_from([None, {}, {"source": ""}, {"source": None}]))
def test_compression_child_without_a_parent_source_falls_back_to_the_platform(parent, row):
    from agent.session_source import session_source_for

    rows = {} if row is None else {parent: row}
    agent = SimpleNamespace(persistence=None, _session_db=_SourceDb(rows), platform="cli")
    assert _compression_child_source(agent, parent) == session_source_for("cli")


@given(session_id=st.sampled_from(["", None]), has_db=st.booleans())
def test_recovery_needs_both_a_store_and_a_session(session_id, has_db):
    agent = SimpleNamespace(_session_db=object() if has_db else None, session_id=session_id)
    assert recover_rotated_compression_session(agent) is None


def test_recovery_without_a_store_is_a_no_op_for_any_session():
    agent = SimpleNamespace(_session_db=None, session_id="s1")
    assert recover_rotated_compression_session(agent) is None


@given(sid=st.sampled_from(["", None]), messages=st.lists(st.just({"role": "user", "content": "x"}), max_size=5))
def test_adoption_skips_a_lease_without_a_session(sid, messages):
    agent = SimpleNamespace()
    lifecycle = CompactionLifecycle(agent, False, deferred=False, emit_done=lambda: None)
    lease = _CompressionLease(
        agent, db=None if sid is None else object(), sid=sid or "", ttl=300.0, refresh_interval=None,
        commit_fence=None, lifecycle=lifecycle,
    )
    attempt = facade._Attempt(snapshot={}, generation=0, started_at=0.0, seed={})
    assert _adopt_grown_durable_parent(agent, lease, messages) is None
    assert _adopt_if_parent_rotated(agent, lease, messages, "system", attempt=attempt, approx_tokens=None) is None
