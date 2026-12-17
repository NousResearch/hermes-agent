"""A local background launch never moves a workdir the model named (or a project-pinned one) to a
parent; only the session's inherited cwd may fall back. Real host processes, pipe and PTY."""

import json
import time
from types import SimpleNamespace

import pytest

from terminal_backends.process_registry import process_registry
from tools.terminal_tool_background import spawn_background_process


def _launch(tmp_path, *, workdir, cwd, pty):
    marker = tmp_path / "ran"
    result = json.loads(spawn_background_process(
        command=f"pwd > {marker}", env=SimpleNamespace(env={}, host_cwd=None), env_type="local",
        effective_task_id="bg-cwd", task_id="bg-cwd", session_key="", workdir=workdir, cwd=cwd,
        effective_pty=pty, notify_on_complete=False, watch_patterns=None, approval_note=None,
        pty_disabled_reason=None,
    ))
    return result, marker


@pytest.mark.parametrize("pty", [False, True])
def test_missing_named_workdir_is_refused_not_run_in_parent(tmp_path, pty):
    before = set(process_registry._running) | set(process_registry._finished)

    result, marker = _launch(tmp_path, workdir=str(tmp_path / "typo"), cwd=str(tmp_path), pty=pty)

    assert result["exit_code"] == -1 and "session_id" not in result
    assert "does not exist" in result["error"]
    # Refused before any spawn: no session was registered, so nothing can still write the marker.
    assert set(process_registry._running) | set(process_registry._finished) == before
    assert not marker.exists()


@pytest.mark.parametrize("pty", [False, True])
def test_missing_inherited_cwd_still_falls_back_and_says_so(tmp_path, pty):
    result, marker = _launch(tmp_path, workdir=None, cwd=str(tmp_path / "gone"), pty=pty)

    assert result["output"] == "Background process started", result
    assert result["cwd_fallback"]
    deadline = time.monotonic() + 10
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert marker.read_text().strip() == str(tmp_path)
    process_registry.kill_process(result["session_id"])
