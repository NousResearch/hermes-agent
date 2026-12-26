"""A background launch that never started must be reported as an error, not a session."""

import json
import os
import queue
import shlex
import sys

import pytest

from terminal_backends.process_registry import process_registry
from tools import terminal_tool_background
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


@pytest.fixture
def roomy_window(monkeypatch):
    """The wait ends at the exit, so a wide window only absorbs a slow interpreter start."""
    monkeypatch.setattr(terminal_tool_background, "START_FAILURE_WINDOW_SECONDS", 10.0, raising=False)


def _spawn_local(code: str, *, notify: bool = True, watch: list[str] | None = None,
                 output_chars: int = 0) -> dict:
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"
    return json.loads(spawn_background_process(
        command=command, env=_LocalEnv(), env_type="local", effective_task_id="bg-quick",
        task_id="bg-quick", session_key="", workdir=None, cwd=os.getcwd(), effective_pty=False,
        notify_on_complete=notify, watch_patterns=watch, approval_note=None, pty_disabled_reason=None,
        completion_output_chars=output_chars,
    ))


def test_local_command_failing_at_start_returns_its_failure_once(roomy_window):
    result = _spawn_local("import sys; print('port in use', file=sys.stderr); sys.exit(3)")

    assert (result["status"], result["exit_code"]) == ("exited", 3)
    assert "port in use" in result["output"] and result["error"]
    # Its failure is the answer: no completion notice repeats it after the turn.
    with pytest.raises(queue.Empty):
        while True:
            assert process_registry.completion_queue.get(timeout=2)["session_id"] != result["session_id"]


def test_local_command_exiting_cleanly_at_start_keeps_the_started_contract(roomy_window):
    """A launcher that daemonizes exits 0 while its server lives on."""
    result = _spawn_local("print('detached')")

    assert result["output"] == "Background process started" and result["exit_code"] == 0
    process_registry.wait(result["session_id"], timeout=10)


def test_env_dump_failing_at_start_is_masked_like_its_completion_notice(roomy_window, monkeypatch):
    """The inline failure is the only copy of the output the agent gets, so it is redacted with its command."""
    secret = "opaque" + "Value1234567890"
    monkeypatch.setattr(_LocalEnv, "env", {"MY_API_TOKEN": secret})
    result = json.loads(spawn_background_process(
        command="env | grep '^MY_API_TOKEN='; exit 3", env=_LocalEnv(), env_type="local",
        effective_task_id="bg-quick", task_id="bg-quick", session_key="", workdir=None, cwd=os.getcwd(),
        effective_pty=False, notify_on_complete=True, watch_patterns=None, approval_note=None,
        pty_disabled_reason=None,
    ))

    assert result["exit_code"] == 3 and "MY_API_TOKEN=" in result["output"]
    assert secret not in json.dumps(result)


def test_line_printed_inside_the_start_window_still_fires_its_watch_pattern():
    result = _spawn_local("import time; print('server ready', flush=True); time.sleep(60)",
                          notify=False, watch=["server ready"])
    try:
        assert result["output"] == "Background process started"
        while True:
            event = process_registry.completion_queue.get(timeout=20)
            if event["session_id"] == result["session_id"]:
                break
        assert event["type"] == "watch_match" and "server ready" in event["output"]
    finally:
        process_registry.kill_process(result["session_id"])


def test_runner_whose_output_is_its_answer_reports_a_quick_refusal_through_the_notice(roomy_window):
    """A bot message runner exits 1 with the refusal on stdout: the sender must get that text, uncut."""
    refusal = "runtime_offline: target disconnected " + "x" * 9000
    result = _spawn_local(f"import sys; print({refusal!r}); sys.exit(1)", output_chars=20000)

    assert result["output"] == "Background process started" and not result["error"]
    while True:
        event = process_registry.completion_queue.get(timeout=20)
        if event["session_id"] == result["session_id"]:
            break
    assert event["exit_code"] == 1 and refusal in event["output"]
