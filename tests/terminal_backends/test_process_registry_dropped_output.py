"""A background process's output past the rolling buffer is gone; every view must say so.

``output_buffer`` keeps the last ``max_output_chars``. ``process_manage(action="log")`` used to serve that
tail as the whole log, the completion notice promised the log "has the full output", and ``output_cut``
counted only the kept buffer.
"""
import time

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
