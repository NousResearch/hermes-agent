"""Once the host kernel has faulted, Hermes must stop piling work onto the machine: every local
terminal result warns the agent, delegate_task starts no new subagents and /api/status reports
it. The host fact (the kernel taint mask) is the only thing faked here."""

import json

import pytest

import agent.host_fault_guard as guard
from agent.subagents.spawn import delegate_task
from terminal_backends.process_registry import process_registry
from tools.terminal_tool import terminal_tool


class _Parent:
    """A parent agent that has never delegated."""


@pytest.fixture
def faulted_home(tmp_path, monkeypatch):
    """A Hermes home on a machine whose kernel reports a fault since boot."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(guard, "kernel_fault_since_boot", lambda: True)
    return home


def _run_foreground_and_background(task_id: str) -> tuple[dict, dict]:
    foreground = json.loads(terminal_tool("echo hello", task_id=task_id))
    background = json.loads(terminal_tool("sleep 30", background=True, task_id=task_id))
    process_registry.kill_process(background["session_id"])
    return foreground, background


@pytest.mark.platforms("linux")
def test_local_terminal_results_warn_while_the_kernel_is_faulted(faulted_home):
    foreground, background = _run_foreground_and_background("kfault-on")
    assert foreground["output"] == "hello" and foreground["exit_code"] == 0
    assert background["output"] == "Background process started"
    assert foreground["host_warning"] == background["host_warning"] == guard.HOST_WARNING


def test_delegate_task_starts_no_subagent_while_the_kernel_is_faulted(faulted_home):
    refused = json.loads(delegate_task(goal="inspect the repo", parent_agent=_Parent()))
    assert refused == {"error": guard.SPAWN_REFUSAL}
    # Running subagents are left alone: the control actions still answer.
    assert json.loads(delegate_task(action="list", parent_agent=_Parent()))["action"] == "list"


@pytest.mark.platforms("linux")
def test_kernel_fault_guard_false_turns_the_reaction_off(faulted_home):
    (faulted_home / "config.yaml").write_text("terminal:\n  kernel_fault_guard: false\n", encoding="utf-8")
    foreground, background = _run_foreground_and_background("kfault-off")
    assert "host_warning" not in foreground and "host_warning" not in background
    assert guard.spawn_refusal() is None


def test_status_reports_the_kernel_fault(faulted_home):
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    assert client.get("/api/status").json()["kernel"] == {"fault": True}
