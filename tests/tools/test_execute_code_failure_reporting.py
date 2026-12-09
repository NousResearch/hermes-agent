"""Tests for execute_code failure reporting (issue #166365).

Covers:
1. Remote interpreter gate rejecting broken python3 shims (even those exiting 0).
2. Local session kernel bootstrap failures surfacing sanitized launcher output
   instead of bare ``Broken pipe`` / silent EOF.
3. Bridged tool failures turning total-failure cells into ``status: "error"``
   across local kernel, remote kernel, and remote per-call routes — while
   excluding approval refusals (``blocked`` / ``pending_approval`` /
   ``approval_pending: true``) from the failure count.
"""

from __future__ import annotations

import json
import os
import stat
import sys
import time
from unittest.mock import patch

import pytest

from tests.tools._child_env_fixtures import RunToCompletionEnv
from tools.code_execution_rpc import _log_tool_call, tool_errors_since, tool_failures_since
from tools.code_execution_tool import _apply_tool_failure_status, _execute_remote, execute_code
from tools.code_kernel import execute_in_session_kernel, shutdown_all_kernels
from tools.code_kernel_remote import shutdown_all_remote_kernels


@pytest.fixture(autouse=True)
def _cleanup_kernels():
    shutdown_all_kernels()
    shutdown_all_remote_kernels()
    yield
    shutdown_all_kernels()
    shutdown_all_remote_kernels()


def _local_config():
    return patch("tools.code_execution_tool._load_config", return_value={"timeout": 30, "max_tool_calls": 50})


def _bypass_guards():
    from contextlib import ExitStack
    stack = ExitStack()
    stack.enter_context(patch("gateway.systemd_scope._is_supervised_gateway_process", return_value=False))
    stack.enter_context(patch("approval.gate.check_execute_code_guard", return_value={"approved": True}))
    return stack


# ---------------------------------------------------------------------------
# 1. Remote interpreter gate
# ---------------------------------------------------------------------------


class TestRemoteInterpreterGate:
    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell shim test")
    def test_broken_shim_exiting_zero_is_rejected_with_reason(self, tmp_path):
        """A python3 shim whose target venv is gone can pass ``command -v python3``
        and even exit 0 after printing its error; _execute_remote must fail with
        the shim's message instead of reporting status: success."""
        fake_bin = tmp_path / "bin"
        fake_bin.mkdir()
        shim = fake_bin / "python3"
        shim.write_text(
            "#!/bin/sh\n"
            "echo '/deleted/venv/bin/python3: bad interpreter: No such file or directory' >&2\n"
            "exit 0\n",
            encoding="utf-8",
        )
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        env = RunToCompletionEnv(tmp_path)
        env.env["PATH"] = f"{fake_bin}{os.pathsep}{env.env['PATH']}"

        with patch("tools.code_execution_tool._load_config", return_value={"timeout": 30, "max_tool_calls": 5}), \
             patch("tools.code_execution_tool._get_or_create_env", return_value=(env, "ssh")):
            result = json.loads(_execute_remote("print(1)", "task-shim", ["read_file"]))

        assert result["status"] == "error", result
        assert "not usable" in result["error"]
        assert "bad interpreter" in result["error"]

    def test_missing_python3_reports_error(self):
        class MissingPyEnv:
            def execute(self, command, cwd=None, timeout=None):
                return {"output": "", "returncode": 127}

        with patch("tools.code_execution_tool._load_config", return_value={"timeout": 30, "max_tool_calls": 5}), \
             patch("tools.code_execution_tool._get_or_create_env", return_value=(MissingPyEnv(), "docker")):
            result = json.loads(_execute_remote("print(1)", "task-missing", ["read_file"]))

        assert result["status"] == "error", result
        assert "not usable" in result["error"]
        assert "no output" in result["error"]

    def test_echoed_probe_command_in_error_does_not_false_pass(self):
        """A failing wrapper that echoes the probe command text must not match
        the marker string."""
        class EchoErrorEnv:
            def execute(self, command, cwd=None, timeout=None):
                return {"output": f"exec failed: {command}\n", "returncode": 127}

        with patch("tools.code_execution_tool._load_config", return_value={"timeout": 30, "max_tool_calls": 5}), \
             patch("tools.code_execution_tool._get_or_create_env", return_value=(EchoErrorEnv(), "ssh")):
            result = json.loads(_execute_remote("print(1)", "task-echo", ["read_file"]))

        assert result["status"] == "error", result
        assert "not usable" in result["error"]

    def test_probe_error_output_is_redacted(self):
        secret = "ghp_" + "0123456789abcdefABCDEF0123456789"

        class SecretErrorEnv:
            def execute(self, command, cwd=None, timeout=None):
                return {"output": f"shim error token={secret}\n", "returncode": 1}

        with patch("tools.code_execution_tool._load_config", return_value={"timeout": 30, "max_tool_calls": 5}), \
             patch("tools.code_execution_tool._get_or_create_env", return_value=(SecretErrorEnv(), "ssh")):
            result = json.loads(_execute_remote("print(1)", "task-secret", ["read_file"]))

        assert result["status"] == "error", result
        assert secret not in result["error"]


# ---------------------------------------------------------------------------
# 2. Local session kernel bootstrap failures
# ---------------------------------------------------------------------------


class TestLocalKernelBootstrapFailure:
    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell shim test")
    def test_broken_interpreter_shim_surfaces_launcher_stderr(self, tmp_path):
        """When the kernel process dies before replying (whether via BrokenPipeError
        on stdin.write or kernel-eof), the launcher's stderr is preserved and
        reported in the error message."""
        shim = tmp_path / "broken_python.sh"
        shim.write_text(
            "#!/bin/sh\n"
            "echo 'launcher error: deleted venv python3 missing' >&2\n"
            "exit 127\n",
            encoding="utf-8",
        )
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR)

        raw = execute_in_session_kernel(
            "print(1)",
            task_id="bootstrap-stderr",
            mode="project",
            child_python=str(shim),
            child_cwd=str(tmp_path),
            sandbox_tools=frozenset(),
            timeout=15,
            max_tool_calls=5,
            reset=True,
            is_interrupted=lambda: False,
        )
        result = json.loads(raw)

        assert result["status"] == "error", result
        assert "deleted venv python3 missing" in result["error"], result

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell shim test")
    def test_broken_pipe_after_exit_includes_sanitized_bootstrap_output(self, tmp_path):
        """Force the BrokenPipeError path deterministically (child already exited
        before stdin.write) and confirm reader drain + secret redaction."""
        secret = "ghp_" + "0123456789abcdefABCDEF0123456789"
        shim = tmp_path / "fast_die.sh"
        shim.write_text(
            "#!/bin/sh\n"
            f"echo 'bootstrap boom token={secret}' >&2\n"
            "echo 'raw stdout clue'\n"
            "exit 2\n",
            encoding="utf-8",
        )
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR)

        from tools import code_kernel as ck
        real_spawn = ck._spawn

        def _spawn_and_wait(kernel, **kwargs):
            real_spawn(kernel, **kwargs)
            assert kernel.proc is not None
            kernel.proc.wait(timeout=5)  # guarantee BrokenPipeError on stdin.write

        with patch.object(ck, "_spawn", side_effect=_spawn_and_wait):
            raw = execute_in_session_kernel(
                "print(1)",
                task_id="bootstrap-broken-pipe",
                mode="project",
                child_python=str(shim),
                child_cwd=str(tmp_path),
                sandbox_tools=frozenset(),
                timeout=15,
                max_tool_calls=5,
                reset=True,
                is_interrupted=lambda: False,
            )
        result = json.loads(raw)

        assert result["status"] == "error", result
        assert "BrokenPipeError" in result["error"], result
        assert "bootstrap boom" in result["error"], result
        assert "raw stdout clue" in result["error"], result
        assert secret not in result["error"], result

    def test_nonexistent_interpreter_fails_fast_without_waiting_for_readers(self, tmp_path):
        """If spawn_owned raises before reader threads start, wait_for_readers
        must return immediately rather than sleeping for its 5s timeout."""
        start = time.monotonic()
        raw = execute_in_session_kernel(
            "print(1)",
            task_id="bootstrap-enoent",
            mode="project",
            child_python=str(tmp_path / "does-not-exist-python3"),
            child_cwd=str(tmp_path),
            sandbox_tools=frozenset(),
            timeout=15,
            max_tool_calls=5,
            reset=True,
            is_interrupted=lambda: False,
        )
        elapsed = time.monotonic() - start
        result = json.loads(raw)

        assert result["status"] == "error", result
        assert "FileNotFoundError" in result["error"], result
        assert elapsed < 3.0, f"wait_for_readers stalled for {elapsed:.2f}s"


# ---------------------------------------------------------------------------
# 3. Bridged tool failure accounting & status escalation
# ---------------------------------------------------------------------------


class TestToolFailureAccounting:
    def test_untruncated_counts_and_refusal_exclusion(self):
        log: list[dict] = []
        for i in range(8):
            _log_tool_call(log, "terminal", {"command": f"cmd {i}"}, 0.0, json.dumps({"error": f"fail {i}"}))
        assert len(tool_errors_since(log)) == 5
        assert tool_failures_since(log) == (8, 8)

        # Adding a blocked refusal and a pending approval: both are refused,
        # excluded from failure count, yet any error message stays in tool_errors.
        refusal_start = len(log)
        _log_tool_call(
            log, "terminal", {"command": "rm -rf /tmp/x"}, 0.0,
            json.dumps({"status": "blocked", "error": "BLOCKED: denied by user"}),
        )
        _log_tool_call(
            log, "terminal", {"command": "rm -rf /tmp/y"}, 0.0,
            json.dumps({"status": "pending_approval", "approval_pending": True, "error": ""}),
        )
        _log_tool_call(
            log, "terminal", {"command": "rm -rf /tmp/z"}, 0.0,
            json.dumps({"approval_pending": True, "error": "Waiting for user approval"}),
        )

        assert tool_failures_since(log, refusal_start) == (3, 0)
        assert [e["error"] for e in tool_errors_since(log, refusal_start)] == [
            "BLOCKED: denied by user",
            "Waiting for user approval",
        ]
        assert all(entry.get("refused") is True for entry in log[refusal_start:])

    def test_apply_tool_failure_status_transitions(self):
        # All failed on a success result -> flips to error + appends notice
        res = {"status": "success", "output": "sweep done", "tool_errors": [{"tool": "terminal", "error": "down"}]}
        _apply_tool_failure_status(res, tool_calls=50, tool_failures=50)
        assert res["status"] == "error"
        assert "all 50 execute_code tool call(s) failed" in res["error"]
        assert "terminal: down" in res["error"]
        assert "sweep done" in res["output"]
        assert "⚠️ all 50 execute_code tool call(s) failed" in res["output"]

        # Partial failure (recovered) -> remains success
        recovered = {"status": "success", "output": "ok", "tool_errors": [{"tool": "terminal", "error": "blip"}]}
        _apply_tool_failure_status(recovered, tool_calls=50, tool_failures=49)
        assert recovered["status"] == "success"
        assert "error" not in recovered
        assert recovered["output"] == "ok"

        # Already errored (e.g. KeyError: 'output') -> enriches error and output
        errored = {
            "status": "error",
            "error": "KeyError: 'output'",
            "output": "KeyError: 'output'",
            "tool_errors": [{"tool": "terminal", "error": "mailbox offline"}],
        }
        _apply_tool_failure_status(errored, tool_calls=1, tool_failures=1)
        assert errored["status"] == "error"
        assert "KeyError: 'output'" in errored["error"]
        assert "mailbox offline" in errored["error"]
        assert "⚠️" in errored["output"]

        # Timeout/interrupted -> untouched
        timed_out = {"status": "timeout", "output": "⏰ timed out", "tool_errors": [{"tool": "terminal", "error": "x"}]}
        _apply_tool_failure_status(timed_out, tool_calls=1, tool_failures=1)
        assert timed_out["status"] == "timeout"
        assert "⚠️" not in timed_out["output"]


class TestLocalKernelBridgedToolFailures:
    def test_all_tool_calls_failed_flips_status_to_error(self):
        def _always_fail(tool_name, tool_args, task_id=None, **_identity):
            return json.dumps({"error": "mailbox backend unreachable"})

        code = (
            "import hermes_tools\n"
            "for i in range(7):\n"
            "    hermes_tools.terminal(command=f'echo {i}')\n"
            "print('sweep finished cleanly')\n"
        )
        with _local_config(), _bypass_guards(), patch("tools.calls.handle_function_call", new=_always_fail):
            result = json.loads(execute_code(code=code, task_id="all-fail-local", enabled_tools=["terminal"], reset=True))

        assert result["status"] == "error", result
        assert result["tool_calls_made"] == 7
        assert len(result["tool_errors"]) == 5
        assert "all 7 execute_code tool call(s) failed" in result["error"]
        assert "mailbox backend unreachable" in result["error"]
        assert "sweep finished cleanly" in result["output"]
        assert "⚠️ all 7 execute_code tool call(s) failed" in result["output"]

    def test_keyerror_after_all_tool_calls_failed_surfaces_tool_error(self):
        def _always_fail(tool_name, tool_args, task_id=None, **_identity):
            return json.dumps({"error": "daemon not running"})

        code = "import hermes_tools\nr = hermes_tools.terminal(command='ls')\nprint(r['output'])\n"
        with _local_config(), _bypass_guards(), patch("tools.calls.handle_function_call", new=_always_fail):
            result = json.loads(execute_code(code=code, task_id="keyerror-local", enabled_tools=["terminal"], reset=True))

        assert result["status"] == "error", result
        assert "KeyError" in result["error"]
        assert "daemon not running" in result["error"]
        assert "⚠️ all 1 execute_code tool call(s) failed" in result["output"]

    def test_recovered_cell_with_one_success_stays_success(self):
        calls = [0]

        def _flaky(tool_name, tool_args, task_id=None, **_identity):
            calls[0] += 1
            if calls[0] < 3:
                return json.dumps({"error": "transient error"})
            return json.dumps({"output": "ok", "exit_code": 0})

        code = (
            "import hermes_tools\n"
            "for _ in range(3):\n"
            "    r = hermes_tools.terminal(command='ls')\n"
            "print(r.get('output'))\n"
        )
        with _local_config(), _bypass_guards(), patch("tools.calls.handle_function_call", new=_flaky):
            result = json.loads(execute_code(code=code, task_id="recovered-local", enabled_tools=["terminal"], reset=True))

        assert result["status"] == "success", result
        assert result["tool_calls_made"] == 3
        assert len(result["tool_errors"]) == 2
        assert "ok" in result["output"]
        assert "⚠️" not in result["output"]

    def test_approval_refusals_keep_status_success_with_tool_errors(self):
        """Approval refusals (blocked / pending_approval) must stay status: success
        while still recording their error text in tool_errors."""
        responses = iter([
            json.dumps({"status": "blocked", "error": "BLOCKED: dangerous command denied"}),
            json.dumps({"status": "pending_approval", "approval_pending": True, "error": ""}),
        ])

        def _refuse(tool_name, tool_args, task_id=None, **_identity):
            return next(responses)

        code = (
            "import hermes_tools\n"
            "r1 = hermes_tools.terminal(command='rm -rf /tmp/a')\n"
            "r2 = hermes_tools.terminal(command='rm -rf /tmp/b')\n"
            "print(r1.get('status'), r2.get('status'))\n"
        )
        with _local_config(), _bypass_guards(), patch("tools.calls.handle_function_call", new=_refuse):
            result = json.loads(execute_code(code=code, task_id="refusal-local", enabled_tools=["terminal"], reset=True))

        assert result["status"] == "success", result
        assert result["tool_calls_made"] == 2
        assert result["tool_errors"] == [{"tool": "terminal", "error": "BLOCKED: dangerous command denied"}]
        assert "blocked pending_approval" in result["output"]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file-RPC transport test")
class TestRemoteBridgedToolFailures:
    @pytest.mark.parametrize("route", ["per_call", "kernel"])
    def test_remote_all_tool_calls_failed_flips_status_to_error(self, tmp_path, route):
        env = RunToCompletionEnv(tmp_path)

        def _always_fail(tool_name, tool_args, task_id=None, **_identity):
            return json.dumps({"error": "remote rpc target unavailable"})

        code = (
            "import hermes_tools\n"
            "hermes_tools.terminal(command='cmd1')\n"
            "hermes_tools.terminal(command='cmd2')\n"
            "print('remote sweep done')\n"
        )
        with patch("tools.code_execution_tool._load_config", return_value={"timeout": 30, "max_tool_calls": 10}), \
             patch("tools.code_execution_tool._get_or_create_env", return_value=(env, "ssh")), \
             patch("tools.calls.handle_function_call", new=_always_fail):
            if route == "per_call":
                with patch("tools.code_kernel_remote.execute_in_remote_kernel", return_value=None):
                    result = json.loads(_execute_remote(code, f"remote-fail-{route}", ["terminal"]))
            else:
                result = json.loads(_execute_remote(code, f"remote-fail-{route}", ["terminal"]))

        assert result["status"] == "error", result
        assert result["tool_calls_made"] == 2
        assert "all 2 execute_code tool call(s) failed" in result["error"]
        assert "remote rpc target unavailable" in result["error"]
        assert "remote sweep done" in result["output"]
        assert "⚠️ all 2 execute_code tool call(s) failed" in result["output"]

    @pytest.mark.parametrize("route", ["per_call", "kernel"])
    def test_remote_approval_refusal_stays_success(self, tmp_path, route):
        env = RunToCompletionEnv(tmp_path)

        def _refuse(tool_name, tool_args, task_id=None, **_identity):
            return json.dumps({"status": "blocked", "error": "BLOCKED: user denied command"})

        code = (
            "import hermes_tools\n"
            "r = hermes_tools.terminal(command='rm -rf /tmp/x')\n"
            "print(r.get('status'))\n"
        )
        with patch("tools.code_execution_tool._load_config", return_value={"timeout": 30, "max_tool_calls": 10}), \
             patch("tools.code_execution_tool._get_or_create_env", return_value=(env, "ssh")), \
             patch("tools.calls.handle_function_call", new=_refuse):
            if route == "per_call":
                with patch("tools.code_kernel_remote.execute_in_remote_kernel", return_value=None):
                    result = json.loads(_execute_remote(code, f"remote-refuse-{route}", ["terminal"]))
            else:
                result = json.loads(_execute_remote(code, f"remote-refuse-{route}", ["terminal"]))

        assert result["status"] == "success", result
        assert result["tool_errors"] == [{"tool": "terminal", "error": "BLOCKED: user denied command"}]
        assert "blocked" in result["output"]
