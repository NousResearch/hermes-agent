"""Tests for the reaper's SIGTERM→SIGKILL grace: the 2 s constant was too short to schedule a
victim's Python SIGTERM handler under a 1-CPU cgroup quota, so a healthy gateway was SIGKILLed and
the death carried no cause. The grace is now configurable (default 5 s) and the escalation names
itself before the KILL.
"""

from __future__ import annotations

import logging
import sys
import types
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli import process_identity as pi


class _FakeTimeoutExpired(Exception):
    pass


def _fake_psutil(proc, *, wait_raises: bool):
    """psutil stand-in whose ``Process`` always yields ``proc`` (a MagicMock)."""
    def _process(pid: int):
        proc.pid = pid
        if wait_raises:
            proc.wait.side_effect = _FakeTimeoutExpired()
        return proc

    return types.SimpleNamespace(Process=_process, NoSuchProcess=RuntimeError,
                                 TimeoutExpired=_FakeTimeoutExpired)


class _Collect(logging.Handler):
    def __init__(self, sink):
        super().__init__(level=logging.DEBUG)
        self.sink = sink

    def emit(self, record):
        self.sink.append(("log", record.getMessage()))


def test_the_default_grace_is_at_least_five_seconds():
    # 2 s could not fit a signal handler between TERM and KILL at loadavg 12 on one CPU.
    assert pi.DEFAULT_TERMINATE_GRACE_S >= 5.0


def test_the_grace_defaults_to_five_seconds_when_unset(monkeypatch):
    monkeypatch.delenv(pi.TERMINATE_GRACE_ENV, raising=False)
    assert pi._terminate_grace_s() == 5.0


@pytest.mark.parametrize("raw, expected", [("9", 9.0), ("0", 0.0), ("", 5.0), ("2 s", 5.0), ("-1", 5.0)])
def test_the_grace_reads_its_env_override_and_falls_back_on_garbage(monkeypatch, raw, expected):
    monkeypatch.setenv(pi.TERMINATE_GRACE_ENV, raw)
    assert pi._terminate_grace_s() == expected


def test_terminate_then_kill_waits_the_configured_grace(monkeypatch):
    """The wait must take the configured value, not a hard-coded 2 s — this is the whole fix."""
    monkeypatch.setenv(pi.TERMINATE_GRACE_ENV, "7")
    proc = MagicMock()
    proc.create_time.return_value = 100.0
    with patch.dict(sys.modules, {"psutil": _fake_psutil(proc, wait_raises=False)}):
        assert pi._terminate_then_kill(4242, 100.0) is True
    assert proc.wait.call_args.kwargs["timeout"] == 7.0
    assert proc.terminate.called
    assert not proc.kill.called


def test_terminate_escalation_names_itself_before_the_sigkill(monkeypatch):
    """A victim records nothing on a signal death: the killer's WARNING is the only cause line."""
    monkeypatch.setenv(pi.TERMINATE_GRACE_ENV, "0.01")
    proc = MagicMock()
    proc.create_time.return_value = 100.0
    events: list[tuple[str, str]] = []
    collector = _Collect(events)
    pi.logger.addHandler(collector)
    proc.kill.side_effect = lambda: events.append(("kill", ""))
    try:
        with patch.dict(sys.modules, {"psutil": _fake_psutil(proc, wait_raises=True)}):
            assert pi._terminate_then_kill(4242, 100.0) is True
    finally:
        pi.logger.removeHandler(collector)

    assert [kind for kind, _ in events] == ["log", "kill"], (
        f"the escalation must be logged before the SIGKILL, got {events}")
    message = events[0][1]
    assert message.startswith("terminate_escalated pid=4242 after_ms="), message
    assert "grace_s=0.0" in message, message


def test_terminate_escalation_also_reaches_the_container_stream(monkeypatch):
    """The WARNING alone lands in errors.log/agent.log — no stderr handler exists without ``-v``.

    In the container stream (kubelet → Loki, the surface a crash is triaged on) a reaper SIGKILL and
    an OOM SIGKILL are otherwise the same ``gateway finish: code=256 signal=9``. So the escalation is
    echoed to stderr, and echoed *before* the KILL so the cause precedes the death.
    """
    import io

    import hermes_logging

    monkeypatch.setenv(pi.TERMINATE_GRACE_ENV, "0.01")
    stream = io.StringIO()
    monkeypatch.setattr(hermes_logging, "_safe_stderr", lambda: stream)
    echoed_at_kill: list[str] = []
    proc = MagicMock()
    proc.create_time.return_value = 100.0
    proc.kill.side_effect = lambda: echoed_at_kill.append(stream.getvalue())
    with patch.dict(sys.modules, {"psutil": _fake_psutil(proc, wait_raises=True)}):
        assert pi._terminate_then_kill(4242, 100.0) is True

    echoed = stream.getvalue()
    assert echoed.startswith("terminate_escalated pid=4242 after_ms="), echoed
    assert "reason=still_alive_after_sigterm" in echoed, echoed
    assert echoed_at_kill == [echoed], f"the echo must precede the SIGKILL, got {echoed_at_kill!r}"
