"""A steer stops the tool-call turn at the next tool boundary (#28172).

Once the user steers, no further call of the batch starts, whichever dispatch path would have run it: the next
sequential call, a later segment, a later terminal approval run, or a call queued behind a concurrent worker.
Each skipped call gets one result that reads as never run, and the steer row follows every result.

The real executors run against a real ``AIAgent``; only the tool handler (``tools.calls.handle_function_call``)
is faked, and it steers from inside a running call.
"""

import json
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import tool_executor as te
from agent.compaction.stubs import unfinished_outcome
from agent.prompt_builder import STEER_MARKER_OPEN
from run_agent import AIAgent
from tests.waiting import wait_until

TOOLS = ("web_search", "terminal", "barrier")


@pytest.fixture()
def agent():
    defs = [{"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object", "properties": {}}}}
            for n in TOOLS]
    with (patch("tools.schemas.get_tool_definitions", return_value=defs),
          patch("tools.schemas.check_toolset_requirements", return_value={}),
          patch("agent.process_bootstrap.OpenAI")):
        built = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                        skip_context_files=True, skip_memory=True)
    built.client = MagicMock()
    return built


def _calls(ids):
    """``s*`` are parallel-safe searches, ``t*`` terminals, ``b*`` a nonterminal sequential barrier."""
    names = {"s": "web_search", "t": "terminal", "b": "barrier"}
    return [SimpleNamespace(id=i, type="function", function=SimpleNamespace(
        name=names[i[0]], arguments=json.dumps({"q": i}))) for i in ids.split()]


def _run(agent, ids, during=None):
    """Execute ``ids`` as one batch; ``during`` maps a call id to what happens while it runs."""
    messages, executed = [], []

    def handle(_name, _args, _task_id, **kwargs):
        executed.append(kwargs["tool_call_id"])
        (during or {}).get(kwargs["tool_call_id"], lambda: None)()
        return json.dumps({"ok": True})

    with patch("tools.calls.handle_function_call", side_effect=handle):
        agent._execute_tool_calls(SimpleNamespace(content="", tool_calls=_calls(ids)), messages, "task-1")
    return messages, executed


def _assert_skipped_from(messages, ids, executed):
    """One result per call in call order, the unexecuted ones read as never run, then the one steer row."""
    rows = [m for m in messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in rows] == ids.split()
    for row in rows:
        ran = row["tool_call_id"] in executed
        outcome = unfinished_outcome(row["name"], row["content"], row.get("effect_disposition"))
        assert outcome == (None if ran else "CANCELLED, not run"), row
        assert ran or row["effect_disposition"] == "none"
    assert [m for m in messages if STEER_MARKER_OPEN in m["content"]] == [messages[-1]]
    assert messages[-1]["role"] == "user" and "change course" in messages[-1]["content"]


@pytest.mark.parametrize(("ids", "steer_in", "ran"), [
    ("t1 t2 t3", "t1", ["t1"]),
    ("s1 s2 t1 s3 s4", "s2", ["s1", "s2"]),
    ("s1 s2 t1 s3 s4", "t1", ["s1", "s2", "t1"]),
    ("t1 b1 t2 t3", "t1", ["t1"]),
    ("t1 b1 t2 t3", "b1", ["t1", "b1"]),
], ids=["sequential", "later-segments", "after-barrier", "later-approval-runs", "terminal-run-after-barrier"])
def test_no_call_starts_after_a_steer(agent, monkeypatch, ids, steer_in, ran):
    prepared, hooks = [], []
    from agent import terminal_approval_batch as approvals
    real_batch = approvals.terminal_approval_batch

    @contextmanager
    def recording_batch(agent, calls, *args):
        prepared.extend(c.id for c in calls)
        with real_batch(agent, calls, *args):
            yield

    monkeypatch.setattr(approvals, "terminal_approval_batch", recording_batch)
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda name, **kw: hooks.append((name, kw)) or [])
    monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda name: True)
    both_running = threading.Barrier(2)

    def steer():
        if steer_in == "s2":
            both_running.wait(10)
        agent.steer("change course")

    during = {steer_in: steer}
    if steer_in == "s2":
        during["s1"] = lambda: both_running.wait(10)
    messages, executed = _run(agent, ids, during)

    assert sorted(executed) == sorted(ran)
    _assert_skipped_from(messages, ids, executed)
    skipped_posts = {kw["tool_call_id"]: kw for name, kw in hooks if name == "post_tool_call" and kw["status"] == "cancelled"}
    assert set(skipped_posts) == set(ids.split()) - set(ran)
    assert all(kw["error_type"] == "user_steer" and kw["cancellation"] == {"issuer": "user", "phase": "not_started"}
               for kw in skipped_posts.values())
    if ids.startswith("t1 b1"):  # no approval is asked for a run that will be skipped
        assert "t2" not in prepared and "t3" not in prepared


def test_a_steer_typed_before_the_batch_lands_after_its_first_call(agent):
    for ids, ran in (("t1 t2", ["t1"]), ("s1 s2 s3", ["s1"]), ("t1", ["t1"])):
        agent.steer("change course")
        messages, executed = _run(agent, ids)
        assert executed == ran
        _assert_skipped_from(messages, ids, executed)


def test_a_freed_worker_does_not_start_the_next_queued_call(agent, monkeypatch):
    """One worker, three calls. The turn thread is held in s1's completion callback until the worker has gone
    through the whole queue, so only a check in the worker itself can keep s2 and s3 from starting. They get
    no pre-hook either: that is where a plugin asks for approval."""
    monkeypatch.setattr(te, "_MAX_TOOL_WORKERS", 1)
    hooked = []
    monkeypatch.setattr("hermes_cli.plugins._dispatch_pre_tool_call_hooks",
                        lambda _name, args, **kw: hooked.append(kw["tool_call_id"]) or (None, args))
    returned, run_worker = [], te._ConcurrentBatch.run_worker

    def counted(self, index, order):
        try:
            run_worker(self, index, order)
        finally:
            returned.append(index)

    monkeypatch.setattr(te._ConcurrentBatch, "run_worker", counted)
    agent.tool_complete_callback = lambda *_a: wait_until(lambda: len(returned) == 3, what="the queue to drain")
    messages, executed = _run(agent, "s1 s2 s3", {"s1": lambda: agent.steer("change course")})
    assert executed == hooked == ["s1"]
    _assert_skipped_from(messages, "s1 s2 s3", executed)


def test_a_sequential_call_being_admitted_when_the_steer_lands_does_not_start(agent):
    """The steer arrives while t2 waits in its pre-hook, as on a plugin's approval prompt."""
    def pre_hook(_name, args, **kwargs):
        if kwargs["tool_call_id"] == "t2":
            agent.steer("change course")
        return None, args

    with patch("hermes_cli.plugins._dispatch_pre_tool_call_hooks", side_effect=pre_hook):
        messages, executed = _run(agent, "t1 t2 t3")
    assert executed == ["t1"]
    _assert_skipped_from(messages, "t1 t2 t3", executed)


def test_a_call_being_admitted_when_the_steer_lands_does_not_start(agent):
    """s2 is past the check a queued call gets, in its guardrail check, when s1 takes the steer."""
    admitting, steered = threading.Event(), threading.Event()
    before_call = agent._tool_guardrails.before_call

    def admit(name, args):
        if args["q"] == "s2":
            admitting.set()
            assert steered.wait(10)
        return before_call(name, args)

    def steer():
        assert admitting.wait(10)
        agent.steer("change course")
        steered.set()

    with patch.object(agent._tool_guardrails, "before_call", side_effect=admit):
        messages, executed = _run(agent, "s1 s2", {"s1": steer})
    assert executed == ["s1"]
    _assert_skipped_from(messages, "s1 s2", executed)


def test_a_withdrawn_steer_does_not_resume_the_batch_past_a_skipped_call(agent):
    """s3 and s4 were planned to run after t1; t1 is already skipped when the steer is taken back."""
    def flush(rows, **_kwargs):
        if rows and rows[-1].get("tool_call_id") == "t1":
            agent.withdraw_steer("ticket")
        return True

    agent._flush_messages_to_session_db = flush
    messages, executed = _run(agent, "s1 s2 t1 s3 s4", {"s2": lambda: agent.steer("change course", ticket="ticket")})
    assert not {"t1", "s3", "s4"} & set(executed)
    assert [m["tool_call_id"] for m in messages] == ["s1", "s2", "t1", "s3", "s4"]


@pytest.mark.parametrize("ids", ["t1 t2", "t1 s1 s2"])
def test_an_interrupt_outranks_the_steer(agent, ids):
    def both():
        agent.steer("change course")
        agent.interrupt("stop")

    messages, executed = _run(agent, ids, {"t1": both})
    assert executed == ["t1"]
    _assert_interrupted_after_first(messages)


def test_an_interrupt_outranks_a_steer_that_landed_during_the_same_admission(agent):
    def pre_hook(_name, args, **kwargs):
        if kwargs["tool_call_id"] == "t2":
            agent.steer("change course")
            agent.interrupt("stop")
        return None, args

    with patch("hermes_cli.plugins._dispatch_pre_tool_call_hooks", side_effect=pre_hook):
        messages, executed = _run(agent, "t1 t2 t3")
    assert executed == ["t1"]
    _assert_interrupted_after_first(messages)


def _assert_interrupted_after_first(messages):
    skipped = [m["content"] for m in messages if m["role"] == "tool"][1:]
    assert skipped and all("User sent a new message" in text for text in skipped), skipped
