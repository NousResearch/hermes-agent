"""Sequential tool execution must abandon the wait when the user interrupts.

Regression tests for the "interrupt doesn't end a running tool" class:
the sequential executor path previously ran the tool inline (when the
deadline was disabled) or waited in 5s slices without checking
``agent._interrupt_requested`` — a non-cooperative tool (e.g. a blocking
FAL ``handler.get()``) held the whole turn hostage until it returned.

Now the wait loop polls the interrupt flag every
``_SEQUENTIAL_INTERRUPT_POLL_SECONDS`` and, after a 3s cooperative grace,
synthesizes a cancelled tool result and abandons the worker.
"""

import contextlib
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import tool_executor
from agent.tool_executor import (
    _ManagedToolResult,
    _ToolCancelledResult,
    _run_sequential_tool_execution_middleware,
)

class _FakeAgent:
    def __init__(self):
        self._tool_worker_threads = set()
        self._tool_worker_threads_lock = threading.Lock()
        self._interrupt_requested = False
        self.activity = []

    def _touch_activity(self, msg):
        self.activity.append(msg)

@pytest.fixture()
def fake_agent():
    return _FakeAgent()

@pytest.fixture(autouse=True)
def _fast_polls(monkeypatch):
    # Keep the test fast: short poll slice, no config lookups.
    monkeypatch.setattr(tool_executor, "_SEQUENTIAL_INTERRUPT_POLL_SECONDS", 0.05)
    emitted = []
    monkeypatch.setattr(
        tool_executor,
        "_emit_terminal_post_tool_call",
        lambda agent, **kw: emitted.append(kw),
    )
    yield emitted

def test_interrupt_abandons_noncooperative_tool(monkeypatch, fake_agent, _fast_polls):
    """A blocking tool is abandoned within ~poll+grace once interrupted."""

    started = threading.Event()

    def _fake_middleware(agent_arg, **kwargs):
        started.set()
        time.sleep(30)  # non-cooperative: never checks is_interrupted()
        return _ManagedToolResult(
            result="late result", args={}, middleware_trace=[],
            blocked=False, dispatched=True,
        )

    monkeypatch.setattr(
        tool_executor, "_run_agent_tool_execution_middleware", _fake_middleware
    )
    monkeypatch.setattr(
        tool_executor, "_resolve_sequential_tool_timeout", lambda: None
    )

    def _interrupt_soon():
        started.wait(5)
        time.sleep(0.1)
        fake_agent._interrupt_requested = True

    threading.Thread(target=_interrupt_soon, daemon=True).start()

    t0 = time.monotonic()
    managed = _run_sequential_tool_execution_middleware(
        fake_agent,
        function_name="image_generate",
        function_args={"prompt": "x"},
        effective_task_id="t",
        tool_call_id="call_1",
        execute=lambda a: "unused",
    )
    elapsed = time.monotonic() - t0

    assert isinstance(managed.result, _ToolCancelledResult)
    assert "cancelled" in str(managed.result)
    # poll (0.05s) + interrupt delay (0.1s) + grace (3s) + slack — nowhere
    # near the 30s tool runtime.
    assert elapsed < 10.0
    # The executor emitted the terminal post_tool_call itself.
    assert any(kw.get("status") == "cancelled" for kw in _fast_polls)

def test_interrupt_prefers_real_result_from_cooperative_tool(
    monkeypatch, fake_agent, _fast_polls
):
    """A tool that finishes within the grace window returns its real result."""

    def _fake_middleware(agent_arg, **kwargs):
        # Cooperative-ish: returns quickly once running (well inside grace).
        time.sleep(0.3)
        return _ManagedToolResult(
            result="real result", args={}, middleware_trace=[],
            blocked=False, dispatched=True,
        )

    monkeypatch.setattr(
        tool_executor, "_run_agent_tool_execution_middleware", _fake_middleware
    )
    monkeypatch.setattr(
        tool_executor, "_resolve_sequential_tool_timeout", lambda: None
    )
    fake_agent._interrupt_requested = True  # interrupted before first poll

    managed = _run_sequential_tool_execution_middleware(
        fake_agent,
        function_name="web_search",
        function_args={},
        effective_task_id="t",
        tool_call_id="call_2",
        execute=lambda a: "unused",
    )

    assert managed.result == "real result"
    assert not isinstance(managed.result, _ToolCancelledResult)

# ── A stop BETWEEN two sequential calls reports the skipped siblings too (#181602) ──
#
# The unstarted calls already got a synthetic result and a ``not_started`` transcript
# row either way, but the plugin surface only heard about them when the stop arrived
# before the batch started (hooks [a, b, c]); a stop landing after call ``a`` returned
# reported call ``a`` alone. Same batch, same stop → one terminal event per call.

def _prepare_sequential_calls(tmp_path, session_id, call_ids):
    """A real agent + session DB with the assistant row that already holds the calls."""
    from tests.agent.test_tool_call_incremental_persistence import (
        _attach_real_session_db,
        _make_agent,
        _mock_tool_call,
    )

    agent = _make_agent()
    db = _attach_real_session_db(agent, tmp_path / "state.db", session_id)
    calls = [_mock_tool_call(call_id=call_id) for call_id in call_ids]
    messages = [
        {"role": "user", "content": "write the three markers"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": call.id, "type": "function", "function": {"name": "web_search", "arguments": "{}"}}
            for call in calls
        ]},
    ]
    agent._flush_messages_to_session_db(messages)
    return agent, db, calls, messages

def test_interrupt_after_a_sequential_call_reports_the_skipped_ones(tmp_path, _fast_polls):
    """Mid-batch stop: one terminal hook each for the call that ran and the ones it skipped."""
    agent, db, calls, messages = _prepare_sequential_calls(tmp_path, "seq-stop-midway", ("c1", "c2", "c3"))
    dispatched: list = []

    def _dispatch(function_name, function_args, effective_task_id, **kwargs):
        dispatched.append(kwargs.get("tool_call_id"))
        # The user's stop lands once a's work is done, before b and c are dispatched.
        agent.interrupt("stop")
        return "marker written"

    try:
        with patch("tools.calls.handle_function_call", side_effect=_dispatch):
            agent._execute_tool_calls_sequential(
                SimpleNamespace(content="", tool_calls=calls), messages, "task-1",
            )
    finally:
        db.close()

    assert dispatched == ["c1"], "b and c must never reach their executor"
    assert [row["tool_call_id"] for row in messages if row["role"] == "tool"] == ["c1", "c2", "c3"]

    ran, *skipped = _fast_polls
    assert ran["tool_call_id"] == "c1" and ran.get("status") is None and ran["result"] == "marker written"
    assert [hook["tool_call_id"] for hook in skipped] == ["c2", "c3"]
    for hook in skipped:
        assert hook["status"] == "cancelled"
        assert hook["error_type"] == "user_interrupt"
        assert hook["cancellation"] == {"issuer": "user", "phase": "not_started"}
        assert "was not started" in hook["result"]

def test_a_stop_between_calls_matches_a_stop_before_the_batch(_fast_polls):
    """Wherever the stop lands, the unstarted calls get the same terminal report."""
    from tests.agent.test_tool_call_incremental_persistence import _make_agent, _mock_tool_call

    def _run(stop_before_batch: bool) -> list[tuple]:
        agent = _make_agent()
        agent._flush_messages_to_session_db = MagicMock()
        calls = [_mock_tool_call(call_id=call_id) for call_id in ("c1", "c2", "c3")]
        if stop_before_batch:
            agent.interrupt("stop")

        def _dispatch(function_name, function_args, effective_task_id, **kwargs):
            agent.interrupt("stop")  # the stop lands once the first call's work is done
            return "marker written"

        stop_tool = (contextlib.nullcontext() if stop_before_batch
                     else patch("tools.calls.handle_function_call", side_effect=_dispatch))
        mark = len(_fast_polls)
        with stop_tool:
            agent._execute_tool_calls_sequential(
                SimpleNamespace(content="", tool_calls=calls), [], "task-1",
            )
        return [(hook["tool_call_id"], hook.get("status"), hook.get("cancellation")) for hook in _fast_polls[mark:]]

    before_batch = _run(True)
    between_calls = _run(False)

    assert [call_id for call_id, _status, _cancellation in before_batch] == ["c1", "c2", "c3"]
    assert [hook for hook in between_calls[1:]] == [hook for hook in before_batch[1:]]

# ── A skipped call reports under the id its result row carries ──
#
# A provider id arrives as a bridge pair (``call_2|fc_2``), as a separate ``call_id``/``id``
# pair, or with an empty ``id``. Rows and hooks agree on ``_pairing_tool_call_id``; naming the
# hook after the raw ``id`` gives plugin listeners an id the transcript never contains.

_SKIPPED_ID_SHAPES = {
    "bridge-pair": lambda n: {"id": f"call_{n}|fc_{n}"},
    "differing-ids": lambda n: {"id": f"fc_{n}", "call_id": f"call_{n}"},
    "empty-id": lambda n: {"id": "", "call_id": f"call_{n}"},
}

def _shaped_tool_call(shape, index):
    from tests.agent.test_tool_call_incremental_persistence import _mock_tool_call

    tool_call = _mock_tool_call(call_id=f"call_{index}")
    for attr, value in _SKIPPED_ID_SHAPES[shape](index).items():
        setattr(tool_call, attr, value)
    return tool_call

@pytest.mark.parametrize("shape", list(_SKIPPED_ID_SHAPES))
@pytest.mark.parametrize("stop_before_batch", [True, False], ids=["before-batch", "between-calls"])
def test_a_skipped_call_hooks_on_the_id_its_tool_row_carries(shape, stop_before_batch, _fast_polls):
    """One terminal hook per call, named the same id its result row pairs on."""
    from tests.agent.test_tool_call_incremental_persistence import _make_agent, _mock_tool_call

    agent = _make_agent()
    agent._flush_messages_to_session_db = MagicMock()
    calls = [
        _mock_tool_call(call_id="call_1"),
        _shaped_tool_call(shape, 2),
        _shaped_tool_call(shape, 3),
    ]
    if stop_before_batch:
        agent.interrupt("stop")

    def _dispatch(function_name, function_args, effective_task_id, **kwargs):
        # The stop lands once call 1's work is done, before calls 2 and 3 start.
        agent.interrupt("stop")
        return "marker written"

    stop_tool = (contextlib.nullcontext() if stop_before_batch
                 else patch("tools.calls.handle_function_call", side_effect=_dispatch))
    messages = []
    with stop_tool:
        agent._execute_tool_calls_sequential(
            SimpleNamespace(content="", tool_calls=calls), messages, "task-1",
        )

    row_ids = [row["tool_call_id"] for row in messages if row["role"] == "tool"]
    assert row_ids == ["call_1", "call_2", "call_3"]
    assert [hook["tool_call_id"] for hook in _fast_polls] == row_ids
    assert [hook.get("status") for hook in _fast_polls] == (
        ["cancelled"] * 3 if stop_before_batch else [None, "cancelled", "cancelled"]
    )
