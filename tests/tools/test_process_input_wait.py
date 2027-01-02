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


def _pty_registry(monkeypatch):
    pytest.importorskip("ptyprocess")
    monkeypatch.setattr(pr, "HEARTBEAT_TICK_SECONDS", 0.1)
    monkeypatch.setattr(iw, "PROMPT_QUIET_SECONDS", 1)
    registry = ProcessRegistry()
    # Delivery asks the live registry whether a notice still holds (should_surface_notification).
    monkeypatch.setattr(pr, "process_registry", registry)
    return registry


def _finished(registry, session, timeout=10) -> bool:
    return _wait_until(lambda: session.id in registry._finished and session._completion_event.is_set(), timeout)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("mode", ["notify", "watch"])
def test_pty_prompt_wakes_once_and_answer_completes(tmp_path, monkeypatch, mode):
    """One notice per quiet stretch, then exactly the exit notices the job is owed: one completion for a
    ``notify_on_complete`` job, none for a ``watch_patterns``-only job, whose notice therefore must not
    promise one and points at ``process_manage wait`` instead."""
    registry = _pty_registry(monkeypatch)
    session = registry.spawn_local("printf 'Overwrite config.yaml? [y/N] '; read a; echo got:$a",
                                   cwd=str(tmp_path), use_pty=True)
    assert session._pty is not None, session.pty_fallback
    if mode == "notify":
        session.notify_on_complete = True
    else:
        session.watch_patterns = ["NEVER_MATCHES_ZZZ"]

    assert _wait_until(lambda: _input_waits(list(registry.completion_queue.queue)), timeout=10)
    time.sleep(2.5)  # health: allow HX013 -- the quiet ticks ARE the behaviour: still one notice after them
    events = _input_waits(_drain(registry.completion_queue))
    assert len(events) == 1, events
    assert events[0]["session_id"] == session.id
    assert events[0]["prompt"] == "Overwrite config.yaml? [y/N]"
    text = pr.format_process_notification(events[0])
    assert text is not None
    assert "may be waiting for input" in text and "process_manage" in text
    assert ("you will still be told when it exits" in text) is (mode == "notify"), text
    if mode == "watch":
        assert "not be told when it exits" in text and 'process_manage(action="wait"' in text, text

    registry.submit_stdin(session.id, "y")
    assert _finished(registry, session)
    after = _drain(registry.completion_queue)
    assert not _input_waits(after), after
    completions = [e for e in after if e.get("type") == "completion"]
    assert len(completions) == (1 if mode == "notify" else 0), after
    assert "got:y" in (completions[0]["output"] if completions else registry.poll(session.id)["output_preview"])


@pytest.mark.platforms("posix")
def test_answered_or_finished_notice_is_not_delivered(tmp_path, monkeypatch):
    """A notice still queued when its prompt was answered (even silently) or its process exited is
    no longer true: no surface delivers it, while the exit notice still arrives exactly once."""
    from agent.completion_notices.rendering import should_surface_notification

    registry = _pty_registry(monkeypatch)
    silent = registry.spawn_local("printf 'Password: '; stty -echo; read a; stty echo; sleep 1; echo done",
                                  cwd=str(tmp_path), use_pty=True)
    silent.notify_on_complete = True
    assert _wait_until(lambda: _input_waits(list(registry.completion_queue.queue)), timeout=10)
    [queued] = _input_waits(list(registry.completion_queue.queue))
    assert should_surface_notification(queued)  # still waiting: deliverable
    total = silent.total_output_chars
    assert registry.submit_stdin(silent.id, "hunter2")["status"] == "ok"
    assert silent.total_output_chars == total  # the answer printed nothing
    assert not should_surface_notification(queued)
    assert not _input_waits([e for e, _t in registry.drain_notifications()])
    assert _finished(registry, silent)
    delivered = [e for e, _t in registry.drain_notifications()]
    assert [e["type"] for e in delivered] == ["completion"], delivered

    # Exit without a word after the notice was queued: the completion alone is delivered.
    quits = registry.spawn_local("printf 'Go on? [y/N] '; sleep 2.5", cwd=str(tmp_path), use_pty=True)
    quits.notify_on_complete = True
    assert _wait_until(lambda: _input_waits(list(registry.completion_queue.queue)), timeout=10)
    assert _finished(registry, quits)
    delivered = [e for e, _t in registry.drain_notifications()]
    assert [e["type"] for e in delivered] == ["completion"], delivered


@pytest.mark.platforms("posix")
def test_refused_answer_leaves_the_notice_standing(tmp_path, monkeypatch):
    """Text the stdin command check refuses never reaches the process, so the prompt is still
    unanswered: the queued notice stays deliverable until an answer actually gets through."""
    from agent.completion_notices.rendering import should_surface_notification

    registry = _pty_registry(monkeypatch)
    session = registry.spawn_local("printf 'Continue? [y/N] '; read a; echo got:$a",
                                   cwd=str(tmp_path), use_pty=True)
    session.notify_on_complete = True
    assert _wait_until(lambda: _input_waits(list(registry.completion_queue.queue)), timeout=10)
    [queued] = _input_waits(list(registry.completion_queue.queue))
    refused = registry.submit_stdin(session.id, "rm -rf /")  # refused whatever the approval settings
    assert refused["status"] == "blocked", refused
    assert should_surface_notification(queued)  # nothing was typed: still waiting
    assert registry.submit_stdin(session.id, "y")["status"] == "ok"
    assert not should_surface_notification(queued)
    assert _finished(registry, session)
    delivered = [e for e, _t in registry.drain_notifications()]
    assert [e["type"] for e in delivered] == ["completion"], delivered
    assert "got:y" in delivered[0]["output"]


@pytest.mark.platforms("posix")
def test_timer_start_failure_never_runs_the_command_twice(tmp_path, monkeypatch):
    """The shared timer is started before the PTY command: if no thread can start, the pipe fallback
    is the only copy that runs."""
    pytest.importorskip("ptyprocess")

    def _no_thread(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(ProcessRegistry, "_ensure_heartbeat_thread", _no_thread)
    registry = ProcessRegistry()
    runs = tmp_path / "runs"
    session = registry.spawn_local(f"echo run >> {runs}", cwd=str(tmp_path), use_pty=True)
    assert session._pty is None and "can't start new thread" in session.pty_fallback
    assert _finished(registry, session)
    assert not _wait_until(lambda: runs.read_text().count("run") > 1, timeout=2)
    assert runs.read_text() == "run\n"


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
    # A trailing carriage return moves the cursor but leaves the question on screen.
    assert iw.prompt_line("Continue? [y/N] \r") == iw.prompt_line("Continue? [y/N] \x1b[?25h") == "Continue? [y/N]"
    assert not any(map(iw.prompt_line, ("Continue? [y/N]\r\n", "Continue? [y/N]\rDownloading 5%")))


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
