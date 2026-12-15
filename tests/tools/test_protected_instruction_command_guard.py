from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import tools.code_execution_tool as code_module
import tools.file_tools_write_guards as guards
import tools.terminal_tool as terminal_module
from tools import file_tools


def _enable_gate(monkeypatch):
    monkeypatch.setattr(
        guards,
        "_protected_instruction_config",
        lambda: (True, []),
    )
    monkeypatch.setattr(
        guards,
        "_request_protected_instruction_approval",
        lambda reasons, task_id="default": "BLOCKED:" + ",".join(reasons),
    )


def test_blocks_python_open_write_bypass(monkeypatch):
    _enable_gate(monkeypatch)
    command = (
        "python3 -c \"p='.claude/CLAUDE.md'; "
        "data=open(p).read(); open(p, 'w').write(data)\""
    )
    result = guards._check_protected_instruction_command(command)
    assert result is not None
    assert "claude.md" in result.casefold()


def test_blocks_pathlib_write_from_execute_code(monkeypatch):
    _enable_gate(monkeypatch)
    code = "from pathlib import Path\nPath('AGENTS.md').write_text('replace')"
    result = guards._check_protected_instruction_command(code)
    assert result is not None
    assert "agents.md" in result.casefold()


def test_blocks_shell_redirection_to_instruction_file(monkeypatch):
    _enable_gate(monkeypatch)
    result = guards._check_protected_instruction_command(
        "printf x > ~/.config/opencode/AGENTS.md"
    )
    assert result is not None
    assert "agents.md" in result.casefold()


def test_allows_read_only_reference(monkeypatch):
    _enable_gate(monkeypatch)
    assert guards._check_protected_instruction_command(
        "shasum -a 256 ~/.claude/CLAUDE.md"
    ) is None


def test_allows_unrelated_file_write(monkeypatch):
    _enable_gate(monkeypatch)
    assert guards._check_protected_instruction_command(
        "Path('report.md').write_text('ok')"
    ) is None


def test_disabled_config_lets_the_command_through(monkeypatch):
    monkeypatch.setattr(guards, "_protected_instruction_config", lambda: (False, []))
    assert guards._check_protected_instruction_command("printf x > AGENTS.md") is None


def test_extra_patterns_extend_the_protected_names(monkeypatch):
    monkeypatch.setattr(guards, "_protected_instruction_config", lambda: (True, ["team-rules.*"]))
    monkeypatch.setattr(
        guards,
        "_request_protected_instruction_approval",
        lambda reasons, task_id="default": "BLOCKED:" + ",".join(reasons),
    )
    assert guards._check_protected_instruction_command("echo hi > docs/team-rules.txt") == "BLOCKED:team-rules.txt"
    assert guards._check_protected_instruction_command("cat docs/team-rules.txt") is None


def test_file_tools_still_exposes_the_command_gate():
    assert file_tools._check_protected_instruction_command is guards._check_protected_instruction_command


# --- wiring: the gate must run inside terminal() and execute_code() ahead of the approval ladder ---------


@pytest.fixture
def stubbed_terminal(monkeypatch):
    """Stub planning, env, guards and execution; returns the list of stages that ran."""
    ran: list[str] = []
    monkeypatch.setattr(terminal_module, "_PRE_EXEC_GUARD_MIN_TIMEOUT_S", 0)
    monkeypatch.setattr(
        terminal_module,
        "_plan_execution",
        lambda *_a, **_k: SimpleNamespace(
            config={},
            env_type="local",
            effective_task_id="instruction-gate-test",
            cwd="/tmp",
            effective_timeout=5,
            promoted_from_foreground_timeout=None,
        ),
    )
    monkeypatch.setattr(terminal_module, "_acquire_env", lambda *_a, **_k: object())
    monkeypatch.setattr(terminal_module, "_pre_exec_block", lambda *_a, **_k: None)
    monkeypatch.setattr(
        terminal_module,
        "_run_approval_guards",
        lambda *_a, **_k: ran.append("approval-ladder") or terminal_module._ApprovalVerdict(),
    )
    monkeypatch.setattr(
        terminal_module, "_run_foreground", lambda *_a, **_k: ran.append("foreground") or "foreground-ran",
    )
    return ran


def test_terminal_blocks_instruction_rewrite_even_with_force(monkeypatch, stubbed_terminal):
    _enable_gate(monkeypatch)

    result = json.loads(terminal_module.terminal_tool("printf x > AGENTS.md", force=True))

    assert result["status"] == "blocked"
    assert result["error"] == "BLOCKED:agents.md"
    assert result["exit_code"] == -1
    assert stubbed_terminal == [], "a blocked command must not reach the approval ladder or run"


def test_terminal_lets_other_commands_reach_the_approval_ladder(monkeypatch, stubbed_terminal):
    _enable_gate(monkeypatch)

    assert terminal_module.terminal_tool("echo ok") == "foreground-ran"
    assert terminal_module.terminal_tool("shasum -a 256 AGENTS.md") == "foreground-ran"
    assert stubbed_terminal == ["approval-ladder", "foreground", "approval-ladder", "foreground"]


@pytest.fixture
def execute_code_probes(monkeypatch):
    """Quiet the lifecycle probe and record how far execute_code() got past the instruction gate."""
    reached: list[str] = []
    monkeypatch.setattr("tools.process_registry._is_supervised_gateway_process", lambda *_a, **_k: False)

    def _ladder(code, env_type, **_k):
        reached.append("approval-ladder")
        return {"approved": False, "message": "ladder reached"}

    monkeypatch.setattr("tools.approval.check_execute_code_guard", _ladder)
    return reached


def test_execute_code_blocks_instruction_rewrite_before_the_approval_ladder(monkeypatch, execute_code_probes):
    _enable_gate(monkeypatch)

    result = json.loads(code_module.execute_code("from pathlib import Path\nPath('AGENTS.md').write_text('x')"))

    assert result["status"] == "error"
    assert result["error"] == "BLOCKED:agents.md"
    assert result["tool_calls_made"] == 0
    assert result["duration_seconds"] == 0
    assert execute_code_probes == [], "the gate must run before the execute_code approval ladder"


def test_execute_code_lets_other_code_reach_the_approval_ladder(monkeypatch, execute_code_probes):
    _enable_gate(monkeypatch)

    result = json.loads(code_module.execute_code("print(open('AGENTS.md').read())"))

    assert result["error"] == "ladder reached"
    assert execute_code_probes == ["approval-ladder"]
