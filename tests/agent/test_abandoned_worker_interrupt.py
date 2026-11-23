"""An abandoned call's interrupt lands only on a worker that is still on that call.

The interrupt bit is process-wide and keyed by thread ident. Abandoning a call withdraws its nested prompt, which
wakes the worker at once: it can clear its bit and leave before the executor raises it. Nothing clears a bit raised
after that, so a later thread that gets the same ident would start interrupted.
"""
import threading
import time
from types import SimpleNamespace

import pytest

from agent import interrupt_control
from agent import tool_executor as te
from approval import clarify_gateway as cm
from tests.agent.test_sequential_tool_timeout import _make_agent
from tools.clarify_tool import clarify_tool
from tools.context import is_thread_interrupted
from tools.registry import registry


class LeavingWorker:
    """Order the race on purpose: the worker leaves its call exactly while its interrupt bit is being raised."""

    def __init__(self, monkeypatch):
        self.tid, self.signalled, self.left = None, threading.Event(), threading.Event()
        real = interrupt_control._set_interrupt

        def set_interrupt(active, tid=None, **kwargs):
            prompt_worker = self.tid is not None and tid == self.tid
            if prompt_worker and active:
                self.signalled.set()
                self.left.wait(1)  # gone by now, unless leaving has to wait for this signal
            real(active, tid, **kwargs)
            if prompt_worker and not active:
                self.left.set()
        for owner in (te, interrupt_control):
            monkeypatch.setattr(owner, "_set_interrupt", set_interrupt)

    def enter(self):
        self.tid = threading.get_ident()

    def stay_until_signalled(self):
        assert self.signalled.wait(10)

    def assert_left_without_bit(self):
        assert self.signalled.is_set(), "a worker still on its call must be interrupted"
        assert self.left.wait(10)
        try:
            assert not is_thread_interrupted(self.tid), "the interrupt bit outlived its worker"
        finally:
            interrupt_control._set_interrupt(False, self.tid)


@pytest.mark.parametrize("signal", ["executor", "agent"])
def test_worker_leaving_while_it_is_interrupted_keeps_no_bit(tmp_path, monkeypatch, signal):
    agent, worker, entered = _make_agent(tmp_path), LeavingWorker(monkeypatch), threading.Event()

    def work():
        with te._registered_tool_worker(agent):
            worker.enter()
            entered.set()
            worker.stay_until_signalled()

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    assert entered.wait(10)
    if signal == "executor":
        te._interrupt_worker_tids(agent, [thread.ident])
    else:
        agent.interrupt(tool_reason="terminal batch timeout")
    thread.join(10)
    worker.assert_left_without_bit()


@pytest.mark.parametrize("executor_kind", ["sequential", "concurrent"])
def test_timed_out_nested_prompt_leaves_no_bit(tmp_path, monkeypatch, executor_kind):
    agent, worker, entered = _make_agent(tmp_path), LeavingWorker(monkeypatch), threading.Event()
    clock = SimpleNamespace(value=0.0)
    monkeypatch.setattr(te, "time", SimpleNamespace(monotonic=lambda: clock.value, time=time.time))
    monkeypatch.setattr(te, "_resolve_sequential_tool_timeout", lambda: 420.0)
    monkeypatch.setattr(te, "_resolve_concurrent_tool_timeout", lambda: 420.0)

    def past_deadline(real):  # the deadline passes with the prompt open
        def wait(*args, **kwargs):
            assert entered.wait(10)
            clock.value = 421.0
            return real(*args, **kwargs)
        return wait
    monkeypatch.setattr(te, "_poll_sequential_future", past_deadline(te._poll_sequential_future))
    monkeypatch.setattr(te._ConcurrentBatch, "await_completion", past_deadline(te._ConcurrentBatch.await_completion))

    def callback(_questions):
        worker.enter()
        cm.register("leaving", "leaving-session", "Continue?", None)
        entered.set()
        cm.wait_for_response("leaving", timeout=0)
        worker.stay_until_signalled()
        return {"answers": {}, "outcome": "cancelled"}

    name = "leaving_worker_probe"
    registry.register(name=name, toolset=name, schema={"name": name, "parameters": {"type": "object"}},
                      handler=lambda args, **kw: clarify_tool([{"question": "Continue?"}], callback=callback))
    agent.valid_tool_names = {name}
    call = SimpleNamespace(id="leaving-1", type="function", function=SimpleNamespace(name=name, arguments="{}"))
    run = te.execute_tool_calls_sequential if executor_kind == "sequential" else te.execute_tool_calls_concurrent
    messages = []
    try:
        run(agent, SimpleNamespace(tool_calls=[call]), messages, "leaving-task")
        assert "timed out after 420.0s" in messages[0]["content"]
        worker.assert_left_without_bit()
    finally:
        cm.clear_session("leaving-session")
        registry.deregister(name)
