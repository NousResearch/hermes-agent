"""A background launch that never started must be reported as an error, not a session."""

import json
import os

import pytest

from terminal_backends.process_registry import process_registry
from tools.terminal_tool_background import spawn_background_process


class _SandboxEnv:
    """Environment-backed (non-local) backend whose launch wrapper cannot run."""

    cwd = "/root"

    def __init__(self, outcome):
        self._outcome = outcome

    def get_temp_dir(self):
        return "/tmp"

    def execute(self, command, **kwargs):
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


@pytest.mark.parametrize("outcome, reason", [
    ({"output": 'exec: "bash": executable file not found in $PATH', "returncode": 127},
     'exec: "bash": executable file not found'),
    (RuntimeError("container 808ea027557c is not running"), "container 808ea027557c is not running"),
])
def test_failed_sandbox_launch_returns_error_not_started_session(outcome, reason):
    before = set(process_registry._running) | set(process_registry._finished)

    result = json.loads(spawn_background_process(
        command="sleep 30", env=_SandboxEnv(outcome), env_type="docker",
        effective_task_id="bg-fail", task_id="bg-fail", session_key="", workdir=None, cwd="/root",
        effective_pty=False, notify_on_complete=True, watch_patterns=None, approval_note=None,
        pty_disabled_reason=None,
    ))

    assert result["exit_code"] == -1
    assert "session_id" not in result
    assert result["output"] != "Background process started"
    assert reason in result["error"]
    assert set(process_registry._running) | set(process_registry._finished) == before


class _LocalEnv:
    env: dict = {}


def _queued(session_id: str) -> list[dict]:
    return [evt for evt in list(process_registry.completion_queue.queue) if evt.get("session_id") == session_id]


def test_a_silent_start_that_fails_is_noticed_once_and_masked(monkeypatch):
    """Nobody asked for a notice, and the start call has answered "started" before the command fails."""
    secret = "opaque" + "Value1234567890"
    monkeypatch.setattr(_LocalEnv, "env", {"MY_API_TOKEN": secret})

    def spawn(command: str) -> dict:
        return json.loads(spawn_background_process(
            command=command, env=_LocalEnv(), env_type="local", effective_task_id="bg-quick", task_id="bg-quick",
            session_key="", workdir=None, cwd=os.getcwd(), effective_pty=False, notify_on_complete=False,
            watch_patterns=None, approval_note=None, pty_disabled_reason=None))

    killed = spawn("sleep 30")
    process_registry.kill_process(killed["session_id"], source="agent_close", consume_output=False)
    clean, failing = spawn("sleep 0.3"), spawn("sleep 0.3; env | grep '^MY_API_TOKEN='; exit 3")
    assert clean["output"] == failing["output"] == "Background process started"
    for result in (clean, failing):
        process_registry.get(result["session_id"])._completion_event.wait(20)
    assert _queued(clean["session_id"]) == _queued(killed["session_id"]) == []
    (notice,) = _queued(failing["session_id"])
    assert notice["exit_code"] == 3 and "MY_API_TOKEN=" in notice["output"] and secret not in json.dumps(notice)
