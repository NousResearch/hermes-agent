"""A background process's output past the rolling buffer is gone; every view must say so.

``output_buffer`` keeps the last ``max_output_chars``. ``process_manage(action="log")`` used to serve that
tail as the whole log, the completion notice promised the log "has the full output", and ``output_cut``
counted only the kept buffer.
"""
import re
import time
from pathlib import Path

import pytest

from agent.completion_notices.rendering import format_process_notification
from terminal_backends.process_registry import ProcessRegistry, ProcessSession

PRINTED = "".join(f"line {i}\n" for i in range(40))


def _registry(keep: int, **fields) -> tuple[ProcessRegistry, ProcessSession]:
    """A registry holding one exited process that printed PRINTED through a ``keep``-character buffer."""
    session = ProcessSession(id="proc_overflow", command="cmd", task_id="task", started_at=time.time(),
                             max_output_chars=keep, completion_output_chars=20, notify_on_complete=True, **fields)
    for line in PRINTED.splitlines(keepends=True):
        session.append_output(line)
    session.exited, session.exit_code = True, 0
    registry = ProcessRegistry()
    registry._running[session.id] = session
    return registry, session


def _finish(registry: ProcessRegistry, session: ProcessSession) -> tuple[dict, str]:
    registry._move_to_finished(session)
    event = registry.completion_queue.get_nowait()
    return event, format_process_notification(event)


def test_every_view_counts_the_output_that_was_not_kept():
    registry, session = _registry(keep=100)
    gone = len(PRINTED) - 100

    log = registry.read_log(session.id, offset=0, limit=1000)
    event, notice = _finish(registry, session)
    waited = registry.wait(session.id, timeout=5)

    assert log["truncated"] is True and log["output"] == "\n".join(PRINTED[-100:].splitlines())
    for view in (log, event, waited):
        assert view["output_dropped"] == gone
        assert f"first {gone} characters" in view["output_dropped_note"] and "to a file" in view["output_dropped_note"]
    assert event["output_cut"] == waited["output_cut"] == len(PRINTED) - 20
    assert "has the full output" not in notice and event["output_dropped_note"] in notice


def test_output_that_fits_the_buffer_is_reported_as_before():
    registry, session = _registry(keep=len(PRINTED))

    log = registry.read_log(session.id, offset=0, limit=1000)
    event, notice = _finish(registry, session)

    assert log == {"session_id": session.id, "command": "cmd", "status": "exited", "output": PRINTED.rstrip("\n"),
                   "total_lines": 40, "showing": "40 lines"}
    assert registry.wait(session.id, timeout=5) == {
        "status": "exited", "command": "cmd", "exit_code": 0, "completion_reason": "exited", "termination_source": "",
        "output": PRINTED[-20:], "output_cut": len(PRINTED) - 20}
    assert not any(key.startswith("output_dropped") for key in event) and "has the full output" in notice


def test_a_resumed_conversation_still_learns_what_was_dropped_and_where_to_look(tmp_path, monkeypatch):
    """The receipt outlives the process that counted the output; an isolated worker's log file does too."""
    monkeypatch.setenv("HERMES_SESSION_ID", "owner-session")
    log = tmp_path / "proc_overflow.log"
    log.write_text(PRINTED)
    registry, session = _registry(keep=100, parent_session_id="owner-session", output_log=str(log))
    _finish(registry, session)

    resumed = ProcessRegistry().read_log(session.id)
    assert resumed["output_dropped"] == len(PRINTED) - 100
    assert str(log) in resumed["output_dropped_note"]

    log.unlink()
    assert str(log) not in ProcessRegistry().read_log(session.id)["output_dropped_note"]


@pytest.mark.platforms("posix")
def test_a_sandbox_job_points_at_its_capture_file(tmp_path):
    from terminal_backends.local import LocalEnvironment
    registry = ProcessRegistry()
    session = registry.spawn_via_env(LocalEnvironment(cwd=str(tmp_path)), "echo FIRST_ERROR; seq 1 60000")
    result = registry.wait(session.id, timeout=60)

    path = re.search(r"may still be in (\S+)", result["output_dropped_note"]).group(1)
    everything = Path(path).read_text()
    assert everything.startswith("FIRST_ERROR\n") and everything.endswith("\n60000\n")
    assert result["output_dropped"] == len(everything) - len(session.output_buffer)


def test_a_capture_file_is_never_promised_to_be_complete_or_still_there(tmp_path):
    """The command can truncate its own capture file (``> /dev/stderr``), and a sandbox takes its file along."""
    log = tmp_path / "proc_overflow.log"
    log.write_text(PRINTED[-10:])
    for fields, condition in (({"output_log": str(log)}, "unless the command truncated"),
                              ({"sandbox_log": "/tmp/gone.log"}, "if that sandbox still exists")):
        note = _registry(keep=100, **fields)[0].read_log("proc_overflow")["output_dropped_note"]
        assert "complete" not in note and "may still be in" in note and condition in note
        assert "redirect" in note  # the only way to be sure of all of it


def test_a_batched_gateway_notice_keeps_each_jobs_note():
    from gateway.run_notifications import GatewayNotificationsMixin
    _, noisy = _registry(keep=100)
    _, quiet = _registry(keep=len(PRINTED))
    events = [GatewayNotificationsMixin._build_process_completion_event({}, s, s.id) for s in (noisy, quiet)]
    noisy_event = {**events[0], "output": "x" * 5000}  # past the batch's own per-job cut
    text = GatewayNotificationsMixin._format_coalesced_process_completions(
        [("", noisy_event, None), ("", events[1], None)])
    assert text.count("characters of output were not kept") == 1 and events[0]["output_dropped_note"] in text


def test_the_gateway_watchers_notice_says_so_too():
    from gateway.run_notifications import GatewayNotificationsMixin
    _, session = _registry(keep=100)
    event = GatewayNotificationsMixin._build_process_completion_event({}, session, session.id)
    assert f"The first {len(PRINTED) - 100} characters of output were not kept" in format_process_notification(event)


def test_the_log_of_a_job_recovered_after_a_restart_does_not_read_as_silent():
    """Its pipe died with the old gateway: an empty log is lost history, not a job that printed nothing."""
    registry, session = _registry(keep=100)
    session.exited, session.detached, session.pid, session.output_buffer = False, True, None, ""
    session.total_output_chars = 0
    session.pid_scope = "sandbox"  # no host PID to probe here
    assert "output history unavailable" in registry.read_log(session.id)["note"]
