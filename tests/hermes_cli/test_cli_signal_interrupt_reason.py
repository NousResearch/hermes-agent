"""Shutdown signals must carry the right interrupt attribution.

SIGTERM/SIGHUP are process shutdown: a system stop. SIGINT (Ctrl+C) stays a user
interrupt and must not be labelled as a system producer.
"""

import signal

from hermes_cli import cli_single_query


class _RecordingAgent:
    def __init__(self):
        self.calls = []

    def hard_interrupt(self, message=None, *, tool_reason=None):
        self.calls.append((message, tool_reason))


def _run(monkeypatch, signum):
    monkeypatch.setenv("HERMES_SIGTERM_GRACE", "0")
    agent = _RecordingAgent()
    cli_single_query._interrupt_agent_for_signal(agent, signum)
    return agent


def test_sigterm_is_process_teardown(monkeypatch):
    agent = _run(monkeypatch, signal.SIGTERM)
    assert agent.calls == [("received signal 15", "process shutdown")]


def test_sighup_is_process_teardown(monkeypatch):
    agent = _run(monkeypatch, signal.SIGHUP)
    assert agent.calls == [("received signal 1", "process shutdown")]


def test_sigint_stays_a_user_interrupt(monkeypatch):
    agent = _run(monkeypatch, signal.SIGINT)
    assert agent.calls == [("received signal 2", None)]
