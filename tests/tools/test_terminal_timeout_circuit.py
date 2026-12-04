"""In-session exact-retry refusal for terminal commands that hit Hermes' deadline."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import tools.terminal_timeout_circuit as circuit
from tools.terminal_timeout_circuit import scope_key
from tools.terminal_tool import _ExecPlan, _run_foreground, terminal_tool


@pytest.fixture(autouse=True)
def _clean_circuit():
    circuit.reset_for_tests()
    yield
    circuit.reset_for_tests()


def _plan(timeout: int = 3) -> _ExecPlan:
    return _ExecPlan(
        config={},
        env_type="local",
        effective_task_id="task",
        image="",
        cwd="/tmp",
        host_cwd=None,
        effective_timeout=timeout,
        backends=frozenset({"local"}),
    )


def _foreground(env, monkeypatch, *, command="sleep 9", session="session-a", metered=True):
    monkeypatch.setattr(
        "hermes_cli.observability.shared_metrics_harness.record_terminal_outcome",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr("tools.terminal_tool._resolve_command_cwd", lambda **_k: "/tmp")
    monkeypatch.setattr("tools.terminal_tool._yield_kwargs", lambda *_a, **_k: {})
    return json.loads(
        _run_foreground(
            command,
            env,
            _plan(),
            task_id="task",
            session_id=session,
            session_key=session,
            cwd_key=session,
            workdir=None,
            approval_note=None,
            clear_interrupt=False,
            metered=metered,
        )
    )


def test_exact_retry_is_scoped_to_session_and_operation() -> None:
    key = scope_key("session-a", "task")
    circuit.record_timeout(key, env_type="local", command="sleep 9", timeout=3)

    assert circuit.is_blocked(key, env_type="local", command="sleep 9", timeout=3)
    assert not circuit.is_blocked(scope_key("session-b", "task"), env_type="local", command="sleep 9", timeout=3)
    assert not circuit.is_blocked(key, env_type="local", command="sleep 10", timeout=3)
    assert not circuit.is_blocked(key, env_type="docker", command="sleep 9", timeout=3)
    assert not circuit.is_blocked(key, env_type="local", command="sleep 9", workdir="/tmp", timeout=3)
    assert not circuit.is_blocked(key, env_type="local", command="sleep 9", pty=True, timeout=3)
    assert not circuit.is_blocked("", env_type="local", command="sleep 9", timeout=3)


def test_larger_timeout_retry_is_allowed_and_raises_the_remembered_limit() -> None:
    key = scope_key("session-a", "task")
    circuit.record_timeout(key, env_type="local", command="sleep 9", timeout=1)

    # A deliberate deadline increase is a different, bounded attempt, not a blind replay.
    assert not circuit.is_blocked(key, env_type="local", command="sleep 9", timeout=30)
    assert circuit.is_blocked(key, env_type="local", command="sleep 9", timeout=1)
    assert circuit.is_blocked(key, env_type="local", command="sleep 9", timeout=0.5)

    # If the longer attempt also times out, the larger timeout becomes the new limit.
    circuit.record_timeout(key, env_type="local", command="sleep 9", timeout=30)
    circuit.record_timeout(key, env_type="local", command="sleep 9", timeout=5)  # never lowers it
    assert circuit.is_blocked(key, env_type="local", command="sleep 9", timeout=30)
    assert not circuit.is_blocked(key, env_type="local", command="sleep 9", timeout=31)


def test_scope_key_keeps_task_and_session_namespaces_separate() -> None:
    assert scope_key("same", None) == "session:same"
    assert scope_key(None, "same") == "task:same"
    assert scope_key("same", None) != scope_key(None, "same")
    assert scope_key(None, None) == ""

    circuit.record_timeout(scope_key(None, "same"), env_type="local", command="sleep 9", timeout=3)
    assert circuit.is_blocked(scope_key(None, "same"), env_type="local", command="sleep 9", timeout=3)
    assert not circuit.is_blocked(scope_key("same", None), env_type="local", command="sleep 9", timeout=3)


def test_surrogate_filenames_do_not_break_fingerprinting() -> None:
    """POSIX surrogateescape can produce lone surrogates in commands/workdirs."""
    key = scope_key("session-a", None)
    command = "cat \udcff"
    workdir = "/tmp/\udcff"

    assert not circuit.is_blocked(key, env_type="local", command=command, workdir=workdir, timeout=3)
    circuit.record_timeout(key, env_type="local", command=command, workdir=workdir, timeout=3)
    assert circuit.is_blocked(key, env_type="local", command=command, workdir=workdir, timeout=3)


def test_hermes_timeout_is_marked_and_recorded(monkeypatch) -> None:
    env = SimpleNamespace(
        execute=lambda *_a, **_k: {"output": "partial output", "returncode": 124, "hermes_timed_out": True}
    )

    result = _foreground(env, monkeypatch)

    assert result["status"] == "timeout"
    assert result["error_type"] == "terminal_timeout"
    assert circuit.is_blocked(scope_key("session-a", "task"), env_type="local", command="sleep 9", timeout=3)


def test_backend_exception_mentioning_timeout_is_not_recorded(monkeypatch) -> None:
    def _raise(*_a, **_k):
        raise RuntimeError("connection timeout negotiating TLS")

    monkeypatch.setattr("tools.terminal_tool.time.sleep", lambda _seconds: None)
    env = SimpleNamespace(execute=_raise)

    result = _foreground(env, monkeypatch, command="printf safe")

    assert result["exit_code"] == 124
    assert result.get("status") != "timeout"
    assert result.get("error_type") != "terminal_timeout"
    assert not circuit.is_blocked(scope_key("session-a", "task"), env_type="local", command="printf safe", timeout=3)


def test_command_own_exit_124_is_not_recorded(monkeypatch) -> None:
    """A command that exits 124 itself did not hit Hermes' deadline."""
    env = SimpleNamespace(execute=lambda *_a, **_k: {"output": "own 124", "returncode": 124})

    result = _foreground(env, monkeypatch, command="exit 124")

    assert result["exit_code"] == 124
    assert "status" not in result
    assert "error_type" not in result
    assert not circuit.is_blocked(scope_key("session-a", "task"), env_type="local", command="exit 124", timeout=3)


def test_record_failure_does_not_retry_finished_execution(monkeypatch) -> None:
    """Bookkeeping errors must not re-run a command that already finished."""
    calls = []

    def _execute(*_a, **_k):
        calls.append("executed")
        return {"output": "partial", "returncode": 124, "hermes_timed_out": True}

    def _record(*_a, **_k):
        raise RuntimeError("bookkeeping failure")

    monkeypatch.setattr("tools.terminal_timeout_circuit.record_timeout", _record)
    result = _foreground(SimpleNamespace(execute=_execute), monkeypatch)

    assert calls == ["executed"]
    assert result["status"] == "timeout"
    assert result["error_type"] == "terminal_timeout"


def test_terminal_tool_refuses_exact_retry_before_environment_creation(monkeypatch) -> None:
    circuit.record_timeout(scope_key("session-a", None), env_type="local", command="echo hi", timeout=3)
    monkeypatch.setattr("tools.terminal_tool._plan_execution", lambda *_a, **_k: _plan())
    monkeypatch.setattr(
        "tools.terminal_tool._acquire_env",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("environment must not be created")),
    )

    result = json.loads(terminal_tool("echo hi", session_id="session-a"))

    assert result["status"] == "blocked"
    assert result["error_type"] == "tool_timeout_retry_circuit"
    assert "Inspect the external state" in result["error"]


def test_terminal_tool_allows_other_session_or_operation(monkeypatch) -> None:
    circuit.record_timeout(scope_key("session-a", None), env_type="local", command="echo hi", timeout=3)
    monkeypatch.setattr("tools.terminal_tool._plan_execution", lambda *_a, **_k: _plan())
    monkeypatch.setattr("tools.terminal_tool._acquire_env", lambda *_a, **_k: object())
    monkeypatch.setattr("tools.terminal_tool._pre_exec_block", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "tools.terminal_tool._run_approval_guards",
        lambda *_a, **_k: SimpleNamespace(note=None, approved_run=False),
    )
    monkeypatch.setattr("tools.terminal_tool._run_foreground", lambda *_a, **_k: "ran")

    assert terminal_tool("echo hi", session_id="session-b") == "ran"
    assert terminal_tool("echo different", session_id="session-a") == "ran"


def test_real_local_timeout_then_exact_retry_is_blocked(tmp_path, monkeypatch) -> None:
    """The real local backend marks, records, and refuses an exact retry."""
    from unittest.mock import patch

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    marker = tmp_path / "ran"
    command = f"sleep 2; echo ran >> {marker}"
    config = {
        "env_type": "local",
        "timeout": 180,
        "cwd": str(tmp_path),
        "host_cwd": None,
        "modal_mode": "auto",
        "docker_image": "",
        "modal_image": "",
        "daytona_image": "",
    }

    with patch("tools.terminal_tool._get_env_config", return_value=config), \
            patch("tools.terminal_tool._start_cleanup_thread"), \
            patch("tools.terminal_tool._check_all_guards", return_value={"approved": True}):
        first = json.loads(terminal_tool(command=command, timeout=1, session_id="circuit-e2e"))
        second = json.loads(terminal_tool(command=command, timeout=1, session_id="circuit-e2e"))
        assert not marker.exists()  # the refused retry never ran
        third = json.loads(terminal_tool(command=command, timeout=3, session_id="circuit-e2e"))

    assert first["status"] == "timeout"
    assert first["error_type"] == "terminal_timeout"
    assert second["status"] == "blocked"
    assert second["error_type"] == "tool_timeout_retry_circuit"
    # A deliberately larger timeout is allowed through and completes normally.
    assert third["exit_code"] == 0
    assert third.get("status") != "blocked"
    assert marker.exists()
