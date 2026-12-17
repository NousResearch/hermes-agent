"""A PTY background process stopped at a prompt wakes its agent once per quiet stretch.

Invariants: a notify_on_complete PTY session that stops at ``[y/N]`` queues exactly one
``input_wait`` notice (no repeat while it stays quiet), answering it lets the process finish with
its normal completion, and a pipe session (stdin is /dev/null, it cannot be asking) never does.
"""
import queue
import time

import pytest

import terminal_backends.process_registry as pr
import terminal_backends.process_registry_input_wait as iw
from terminal_backends.process_registry import ProcessRegistry


def _drain(q: queue.Queue) -> list:
    out = []
    while True:
        try:
            out.append(q.get_nowait())
        except queue.Empty:
            return out


def _wait_until(pred, timeout: float, interval: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return pred()


def _input_waits(events):
    return [e for e in events if e.get("type") == "watch_match" and e.get("input_wait")]


@pytest.mark.platforms("posix")
def test_pty_prompt_wakes_once_and_answer_completes(tmp_path, monkeypatch):
    pytest.importorskip("ptyprocess")
    monkeypatch.setattr(pr, "HEARTBEAT_TICK_SECONDS", 0.1)
    monkeypatch.setattr(iw, "PROMPT_QUIET_SECONDS", 1)
    registry = ProcessRegistry()
    session = registry.spawn_local("printf 'Overwrite config.yaml? [y/N] '; read a; echo got:$a",
                                   cwd=str(tmp_path), use_pty=True)
    assert session._pty is not None, session.pty_fallback
    session.notify_on_complete = True

    assert _wait_until(lambda: _input_waits(list(registry.completion_queue.queue)), timeout=10)
    time.sleep(2.5)  # health: allow HX013 -- the quiet ticks ARE the behaviour: still one notice after them
    events = _input_waits(_drain(registry.completion_queue))
    assert len(events) == 1, events
    assert events[0]["session_id"] == session.id
    assert events[0]["prompt"] == "Overwrite config.yaml? [y/N]"
    text = pr.format_process_notification(events[0])
    assert "may be waiting for input" in text and "process_manage" in text

    registry.submit_stdin(session.id, "y")
    assert _wait_until(lambda: any(e.get("type") == "completion" for e in list(registry.completion_queue.queue)),
                       timeout=10)
    completion = [e for e in _drain(registry.completion_queue) if e.get("type") == "completion"]
    assert "got:y" in completion[0]["output"]


@pytest.mark.platforms("posix")
def test_pipe_session_never_gets_an_input_wait(tmp_path, monkeypatch):
    monkeypatch.setattr(pr, "HEARTBEAT_TICK_SECONDS", 0.1)
    monkeypatch.setattr(iw, "PROMPT_QUIET_SECONDS", 0)
    monkeypatch.setattr(iw, "QUIET_SECONDS", 0)
    registry = ProcessRegistry()
    session = registry.spawn_local("printf 'Continue? [y/N] '; sleep 3", cwd=str(tmp_path))
    session.notify_on_complete = True
    registry._ensure_heartbeat_thread()
    assert _wait_until(lambda: registry.poll(session.id)["status"] != "running", timeout=15)
    assert not _input_waits(_drain(registry.completion_queue))
