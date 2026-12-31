"""``approvals.batch_mode``: a ``batch_runner.py`` prompt refuses flagged actions unless the operator allows them (#144553)."""

import os

import pytest

import batch_runner
import hermes_yaml as yaml
from approval import context as approval_context
from approval import gate
from gateway.session_context import clear_session_vars, reset_session_vars, set_session_vars
from hermes_constants import get_hermes_home
from tools.builtin.files.guards import _check_approval_required_write

FLAGGED = "rm -rf build/"


@pytest.fixture(autouse=True)
def _batch_process(monkeypatch):
    """What a batch worker sees; the ask flags are the ones a gateway's terminal hands to a run started there."""
    for name in ("HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION", "HERMES_SESSION_PLATFORM", "HERMES_INTERACTIVE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(gate, "_human_decision", lambda *a, **k: pytest.fail("a batch run asked a person"))
    gate._permanent_approved.clear()
    reset_session_vars()


def _in_batch(monkeypatch, check, approvals=None):
    """The result of *check* where the agent's tools run: inside the pool worker's prompt."""
    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump({"approvals": approvals or {}}), encoding="utf-8")
    seen = []

    class Agent:
        def __init__(self, **_kwargs):
            pass

        def run_conversation(self, _prompt, task_id):
            seen.append(check())
            return {"messages": [], "completed": True, "api_calls": 1}

        def _convert_to_trajectory_format(self, *_args):
            return []

        def close(self):
            pass

    monkeypatch.setattr(batch_runner, "AIAgent", Agent)
    monkeypatch.setattr(batch_runner, "sample_toolsets_from_distribution", lambda _name: ["terminal"])
    result = batch_runner._process_single_prompt(0, {"prompt": "x"}, 0, {
        "distribution": "default", "model": "m", "max_iterations": 1})
    assert result["success"], result
    return seen[0]


CHECKS = {
    "command": lambda: gate.check_all_command_guards(FLAGGED, "local"),
    "script": lambda: gate.check_execute_code_guard("import os", "local"),
    "remote write": lambda: gate.check_all_command_guards("git push origin main", "ssh"),
}


@pytest.mark.parametrize("check", CHECKS)
def test_a_batch_run_refuses_by_default_and_names_the_setting(monkeypatch, check):
    result = _in_batch(monkeypatch, CHECKS[check])
    assert result["approved"] is False
    assert "approvals.batch_mode" in result["message"]


@pytest.mark.parametrize("check", CHECKS)
def test_batch_mode_approve_runs_them(monkeypatch, check):
    assert _in_batch(monkeypatch, CHECKS[check], {"batch_mode": "approve"})["approved"] is True


def test_ordinary_commands_and_isolated_backends_are_unchanged(monkeypatch):
    assert _in_batch(monkeypatch, lambda: gate.check_all_command_guards("ls -la", "local"))["approved"] is True
    assert _in_batch(monkeypatch, lambda: gate.check_all_command_guards(FLAGGED, "docker"))["approved"] is True


@pytest.mark.parametrize(("backend", "cron", "runs"), [
    ("local", "", False), ("ssh", "", False), ("docker", "", True), ("docker", "1", False)])
def test_a_container_run_keeps_its_browser(monkeypatch, backend, cron, runs):
    """browser_exec runs on this host whatever the backend; batch_mode is about runs whose commands do too."""
    monkeypatch.setenv("TERMINAL_ENV", backend)
    tokens = set_session_vars(cron_session=cron)
    try:
        result = _in_batch(monkeypatch, lambda: gate.check_execute_code_guard("page_info()", "local", tool="browser_exec"))
    finally:
        clear_session_vars(tokens)
    assert result["approved"] is runs


def test_plugin_and_file_refusals_name_the_batch_run(monkeypatch):
    plugin = _in_batch(monkeypatch, lambda: gate.request_tool_approval("memory", "write a note"))
    assert plugin["approved"] is False
    # A plugin's refusal names the context, never the switch the agent could flip (#132507).
    assert "batch runs" in plugin["message"] and "batch_mode" not in plugin["message"]
    write = _in_batch(monkeypatch, lambda: _check_approval_required_write([os.path.expanduser("~/.ssh/config")]))
    assert "approvals.batch_mode" in str(write)


def test_an_approving_batch_mode_does_not_waive_the_cron_job_that_started_it(monkeypatch):
    tokens = set_session_vars(cron_session="1")
    try:
        result = _in_batch(monkeypatch, CHECKS["command"], {"batch_mode": "approve"})
    finally:
        clear_session_vars(tokens)
    assert result["approved"] is False and "approvals.cron_mode" in result["message"]


def test_the_mark_ends_with_the_prompt_and_covers_other_prompts(monkeypatch):
    assert _in_batch(monkeypatch, approval_context._no_user_can_answer) is True
    assert approval_context._no_user_can_answer() is False
