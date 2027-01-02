"""Regression tests for AIAgent.commit_memory_session.

Issue #22394: commit_memory_session was calling MemoryManager.on_session_end
but never ContextEngine.on_session_end. Context engines that accumulate
per-session state (LCM-style DAGs, summary stores) leaked that state from a
rotated-out session into whatever continued under the same compressor
instance.
"""

from __future__ import annotations

import logging
import threading
from io import StringIO
from unittest.mock import MagicMock, Mock, call, patch

import pytest

from agent import context_engine
from run_agent import AIAgent
from tests.fixtures.context_engine_doubles import HookEngine


def _make_minimal_agent(memory_manager, context_compressor, session_id="abc"):
    agent = AIAgent.__new__(AIAgent)
    agent._memory_manager = memory_manager
    agent.context_compressor = context_compressor
    agent.session_id = session_id
    agent._active_children = []
    agent._active_children_lock = threading.Lock()
    agent._context_engine_shutdown_lock = threading.Lock()
    return agent


def test_commit_memory_session_notifies_context_engine():
    """Both the memory manager AND the context engine receive on_session_end."""
    mm = MagicMock()
    ctx = MagicMock()
    agent = _make_minimal_agent(mm, ctx, session_id="sess-42")

    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    agent.commit_memory_session(msgs)

    mm.on_session_end.assert_called_once_with(msgs)
    ctx.on_session_end.assert_called_once_with("sess-42", msgs)
    ctx.shutdown.assert_not_called()


@pytest.mark.parametrize("cleanup", ["close", "gateway", "cli"])
def test_context_engine_shutdown_once(cleanup):
    engine = Mock()
    agent = _make_minimal_agent(None, engine)
    agent.commit_memory_session([])
    engine.shutdown.assert_not_called()
    engine.reset_mock()

    if cleanup == "close":
        agent.close()
    else:
        agent.shutdown_memory_provider([])
    if cleanup == "cli":
        agent.shutdown_memory_provider([])
    else:
        agent.close()

    assert engine.method_calls == [call.on_session_end("abc", []), call.shutdown()]


def test_context_engine_shutdown_survives_earlier_teardown_error():
    engine = Mock()
    agent = _make_minimal_agent(None, engine)
    with patch("run_agent._notify_context_engine_session_end", side_effect=RuntimeError("session end failed")):
        with pytest.raises(RuntimeError, match="session end failed"):
            agent.shutdown_memory_provider([])
    agent.close()
    engine.shutdown.assert_called_once_with()


def test_context_engine_shutdown_error_does_not_break_close(caplog):
    engine = Mock()
    engine.shutdown.side_effect = RuntimeError("engine cleanup failed")
    agent = _make_minimal_agent(None, engine)
    agent._session_db = db = Mock()
    agent._owns_session_db = True
    with caplog.at_level(logging.DEBUG):
        agent.close()
        agent.close()
    engine.shutdown.assert_called_once_with()
    db.close.assert_called_once_with()
    assert any(r.levelno == logging.DEBUG and "Context engine shutdown failed" in r.message
               for r in caplog.records)


def test_helper_borrowing_a_live_session_still_shuts_down_its_engine():
    engine = Mock()
    helper = _make_minimal_agent(None, engine)
    helper._borrows_session = True
    helper.close()
    engine.shutdown.assert_called_once_with()


def test_shared_engine_receives_shutdown_once_per_agent():
    class SharedEngine(HookEngine):
        def __init__(self, backend):
            super().__init__()
            self.backend = backend
            self.owned = StringIO()
            self.shutdowns = 0

        def shutdown(self):
            self.shutdowns += 1
            self.owned.close()

    engine = SharedEngine(StringIO())
    first = _make_minimal_agent(None, engine, "first")
    second = _make_minimal_agent(None, engine, "second")
    first.close()
    assert engine.owned.closed
    context_engine.shutdown_context_engine(first)
    assert engine.shutdowns == 1
    second.context_compressor.backend.write("still live")
    second.close()
    assert engine.shutdowns == 2
    assert engine.backend.getvalue() == "still live"
