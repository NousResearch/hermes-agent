"""Hypothesis property tests for the compression context-engine module (zero mocks)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st

import agent.conversation_compression as facade
from agent.compaction import conversation_compression_context_engine as engine_module
from agent.compaction.conversation_compression_context_engine import (
    _notify_context_engine_compression_complete,
    _queue_context_engine_compression_notification,
    close_context_engine_session_db,
    context_engine_persistence,
    finalize_context_engine_compression_notification,
)
from agent.context_engine.host import PENDING_CONTEXT_ENGINE_NOTIFICATION

_SESSION_IDS = st.text(alphabet="abcdef0123456789-", min_size=1, max_size=16)


class _ClosableDb:
    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


def test_facade_reexports_the_moved_names():
    for name in (
        "finalize_context_engine_compression_notification", "_queue_context_engine_compression_notification",
        "_notify_context_engine_compression_complete", "context_engine_persistence", "context_engine_session_db",
        "close_context_engine_session_db",
    ):
        assert getattr(facade, name) is getattr(engine_module, name)


def test_rotation_writers_are_gone_from_the_facade():
    for name in (
        "_publish_rotated_compaction", "_adopt_grown_durable_parent", "_carry_session_state_to_child",
        "_compression_child_source",
    ):
        assert not hasattr(facade, name)


def test_read_side_recovery_stays_on_the_facade():
    from agent.compaction import conversation_compression_recovery as recovery

    for name in (
        "recover_rotated_compression_session", "_adopt_live_compression_child", "_adopt_if_parent_rotated",
        "_session_was_rotated_by_compression", "_reopen_orphaned_parent", "_hand_off_session_segment",
    ):
        assert getattr(facade, name) is getattr(recovery, name)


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


@given(sid=_SESSION_IDS, finalizes=st.integers(min_value=1, max_value=4))
def test_discarded_notification_never_fires_and_settles_once(sid, finalizes):
    calls: list[tuple] = []
    compressor = SimpleNamespace(on_session_start=lambda *a, **k: calls.append((a, k)))
    agent = SimpleNamespace(context_compressor=compressor, session_id=sid)
    _queue_context_engine_compression_notification(agent, new_session_id=sid, old_session_id=sid)
    with pytest.raises(RuntimeError):
        _queue_context_engine_compression_notification(agent, new_session_id=sid, old_session_id=sid)
    results = [finalize_context_engine_compression_notification(agent, committed=False) for _ in range(finalizes)]
    assert results == [False] * finalizes
    assert calls == []
    assert getattr(agent, PENDING_CONTEXT_ENGINE_NOTIFICATION) is None
    # Settled: a fresh notification can be staged again.
    _queue_context_engine_compression_notification(agent, new_session_id=sid, old_session_id=sid)
    assert finalize_context_engine_compression_notification(agent, committed=False) is False


@given(sid=_SESSION_IDS, platform=st.sampled_from([None, "cli", "telegram"]))
def test_in_place_boundary_names_the_same_session_as_old_and_new(sid, platform):
    calls: list[tuple] = []
    compressor = SimpleNamespace(on_session_start=lambda *a, **k: calls.append((a, k)))
    agent = SimpleNamespace(context_compressor=compressor, session_id=sid, platform=platform)
    assert _notify_context_engine_compression_complete(agent, new_session_id=sid, old_session_id=sid) is True
    ((args, kwargs),) = calls
    assert args == (sid,)
    assert kwargs["boundary_reason"] == "compression"
    assert kwargs["old_session_id"] == sid
    assert kwargs["platform"] == (platform or "cli")


@given(finalizes=st.integers(min_value=1, max_value=4), committed=st.booleans())
def test_finalize_without_a_pending_notification_is_a_no_op(finalizes, committed):
    agent = SimpleNamespace()
    assert all(
        finalize_context_engine_compression_notification(agent, committed=committed) is False for _ in range(finalizes)
    )
