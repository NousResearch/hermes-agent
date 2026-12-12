"""``task_box_hidden``: a long-lived agent-spawned process can stay out of the
composer's background-task box while KEEPING its terminal-pane tab and live
stream.

Behaviour contract: ``spawn_local(task_box_hidden=True)`` marks the session; the
flag survives crash recovery (checkpoint fields); ``list_sessions`` carries it so
the renderer can suppress the task-box row without dropping the process from the
store (the tab reads the store directly).
"""

import contextlib
import sys
import time

from terminal_backends.process_registry import (
    ProcessRegistry,
    ProcessSession,
    _CHECKPOINT_DEFAULTS,
    _CHECKPOINT_FIELDS,
)


def _sleep_command(seconds: int) -> str:
    """A command that keeps a spawned process alive briefly on any platform."""
    return f'"{sys.executable}" -c "import time; time.sleep({seconds})"'


def test_default_is_visible() -> None:
    s = ProcessSession(id="proc_tbh0", command="echo x", started_at=time.time())
    assert s.task_box_hidden is False


def test_flag_survives_crash_recovery() -> None:
    assert "task_box_hidden" in _CHECKPOINT_FIELDS
    assert _CHECKPOINT_DEFAULTS["task_box_hidden"] is False


def test_spawn_marks_session_and_list_carries_flag(tmp_path) -> None:
    registry = ProcessRegistry()
    flagged = registry.spawn_local(
        _sleep_command(8), cwd=str(tmp_path), task_id="tbh-flag",
        session_key="***", task_box_hidden=True,
    )
    plain = registry.spawn_local(
        _sleep_command(8), cwd=str(tmp_path), task_id="tbh-plain",
        session_key="***",
    )
    try:
        assert flagged.task_box_hidden is True
        assert plain.task_box_hidden is False
        entries = {e["session_id"]: e for e in registry.list_sessions(session_key="***")}
        assert entries[flagged.id].get("task_box_hidden") is True
        assert "task_box_hidden" not in entries[plain.id]
    finally:
        for s in (flagged, plain):
            with contextlib.suppress(Exception):
                registry.kill_process(s.id)
