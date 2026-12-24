"""A PTY background process stopped at a prompt wakes its agent once per quiet stretch.

Invariants: a notify_on_complete PTY session that stops at ``[y/N]`` queues exactly one
``input_wait`` notice (no repeat while it stays quiet), answering it lets the process finish with
its normal completion, and a pipe session (stdin is /dev/null, it cannot be asking) never does. A job that
keeps printing slowly gets a bounded number, and no notice carries part of a secret.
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


def _waiting(registry, sid, output, **fields):
    """A running PTY session of *registry* that printed *output* at time 0; the test moves the clock."""
    session = pr.ProcessSession(id=sid, command="job", notify_on_complete=True, **fields)
    session._pty = object()
    registry._running[sid] = session
    session.append_output(output)
    session._last_output_at = 1.0
    return session


def test_quiet_wakes_are_bounded_per_process():
    registry = ProcessRegistry()
    busy = _waiting(registry, "busy", "")
    _waiting(registry, "unwatched", "step", watch_patterns=["x"])._watch_disabled = True
    sent, now = [], 1.0
    for _ in range(50):
        busy.append_output("step done\n")
        busy._last_output_at = now
        now += iw.QUIET_SECONDS / 2 + 1
        registry._scan_input_waits(now)  # not quiet for long enough yet
        now += iw.QUIET_SECONDS / 2
        registry._scan_input_waits(now)
        sent += _input_waits(_drain(registry.completion_queue))
    assert [e["session_id"] for e in sent] == ["busy"] * 8  # iw.MAX_NOTICES
    assert [e["last_notice"] for e in sent] == [False] * 7 + [True]

    # A second question inside the cooldown is told late, not lost; many at once are all told.
    asks = [_waiting(registry, f"ask{i}", "First? [y/N] ") for i in range(20)]
    registry._scan_input_waits(100.0)
    assert len(_drain(registry.completion_queue)) == len(asks)
    asks[0].append_output("y\nSecond? [y/N] ")
    asks[0]._last_output_at = 101.0
    registry._scan_input_waits(100.0 + iw.COOLDOWN_SECONDS - 1)
    assert not _drain(registry.completion_queue)
    registry._scan_input_waits(100.0 + iw.COOLDOWN_SECONDS)
    assert [e["prompt"] for e in _drain(registry.completion_queue)] == ["Second? [y/N]"]

    questions = ("Go? [y/N]", "Go (yes/no)", "password:", "Really?", "Go [Y/n/q]")
    assert all(map(iw.prompt_line, questions))
    assert not any(map(iw.prompt_line, ("[=====>    ]", " 40%|##  | 4/10 [04:00<06:00, 61.0s/it]")))


@pytest.mark.parametrize("secret", [
    "sk-proj-" + "a1B2c3D4" * 6, "ghp_" + "a1B2c3D4e5" * 4, "Authorization: Bearer " + "a1B2c3D4e5" * 5])
def test_notice_never_carries_part_of_a_secret(secret):
    registry = ProcessRegistry()
    ask, kept = "\nContinue? [y/N]", 20  # the 1500-character cut falls 20 characters before the token's end
    _waiting(registry, "p", f"{secret}\n{'.' * (iw._TAIL_CHARS - kept - 1 - len(ask))}{ask}")
    registry._scan_input_waits(100.0)
    [event] = _drain(registry.completion_queue)
    assert secret[-8:] not in event["output"]
    assert event["prompt"] == "Continue? [y/N]" and len(event["output"]) <= iw._TAIL_CHARS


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
