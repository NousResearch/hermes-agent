"""Regression test for #158644: ManagedWorker.interrupt() must accept request_hard_interrupt args."""

from agent.interrupt_compat import request_hard_interrupt
from gateway.session_managed_worker import ManagedWorker


def test_managed_worker_interrupt_accepts_reason_and_tool_reason():
    sent = []
    worker = ManagedWorker.__new__(ManagedWorker)
    worker.control = sent.append

    assert request_hard_interrupt(worker, "Gateway shutting down", tool_reason="shutdown") is True
    assert sent == [{"type": "stop"}]
