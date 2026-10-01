"""Regression tests for the terminal tool (sudo handling, workdir validation, and timeout classification)."""

import json
import subprocess

import pytest

from tools import terminal_tool
from terminal_backends import sudo as terminal_tool_sudo


def setup_function():
    terminal_tool_sudo._reset_cached_sudo_passwords()


def teardown_function():
    terminal_tool_sudo._reset_cached_sudo_passwords()


def test_searching_for_sudo_does_not_trigger_rewrite(monkeypatch):
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)

    command = "rg --line-number --no-heading --with-filename 'sudo' . | head -n 20"
    transformed, sudo_stdin = terminal_tool_sudo._transform_sudo_command(command)

    assert transformed == command
    assert sudo_stdin is None








def test_actual_sudo_command_uses_configured_password(monkeypatch):
    monkeypatch.setenv("SUDO_PASSWORD", "testpass")
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)

    transformed, sudo_stdin = terminal_tool_sudo._transform_sudo_command("sudo apt install -y ripgrep")

    assert transformed == "sudo -S -p '' apt install -y ripgrep"
    assert sudo_stdin == "testpass\n"


def test_explicit_empty_sudo_password_tries_empty_without_prompt(monkeypatch):
    monkeypatch.setenv("SUDO_PASSWORD", "")
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def _fail_prompt(*_args, **_kwargs):
        raise AssertionError("interactive sudo prompt should not run for explicit empty password")

    monkeypatch.setattr(terminal_tool_sudo, "_prompt_for_sudo_password", _fail_prompt)

    transformed, sudo_stdin = terminal_tool_sudo._transform_sudo_command("sudo true")

    assert transformed == "sudo -S -p '' true"
    assert sudo_stdin == "\n"


def test_headless_sudo_never_runs_backend_nopasswd_probe(monkeypatch):
    """No prompt can fire without a UI, so the backend round trip must not be paid."""
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    terminal_tool.set_sudo_password_callback(None)

    def _fail_probe():
        raise AssertionError("headless sudo must not probe the backend")

    assert terminal_tool_sudo._transform_sudo_command("sudo true", sudo_nopasswd_check=_fail_probe) == (
        "sudo true", None)


def test_validate_workdir_blocks_shell_metacharacters_in_windows_paths():
    assert terminal_tool._validate_workdir(r"C:\Users\Alice\project; rm -rf /")
    assert terminal_tool._validate_workdir(r"C:\Users\Alice\project$(whoami)")
    assert terminal_tool._validate_workdir("C:\\Users\\Alice\\project\nwhoami")


def test_validate_workdir_allows_unicode_filesystem_paths():
    assert terminal_tool._validate_workdir(
        "/Users/alice/Documents/Obs_Hermes_Data/项目-projects/客户拜访"
    ) is None
    assert terminal_tool._validate_workdir("/tmp/テスト") is None
    assert terminal_tool._validate_workdir("/home/jürgen/über projekt") is None


def test_validate_workdir_still_blocks_metachars_in_unicode_paths():
    # Widening to Unicode letters must not open the injection boundary:
    # shell metacharacters and control chars stay rejected even when mixed
    # with non-ASCII path segments.
    assert terminal_tool._validate_workdir("/tmp/テスト; rm -rf /")
    assert terminal_tool._validate_workdir("/tmp/项目$(whoami)")
    assert terminal_tool._validate_workdir("/tmp/über`id`")
    assert terminal_tool._validate_workdir("/tmp/テスト\nwhoami")
    assert terminal_tool._validate_workdir("/tmp/项目|cat /etc/passwd")
    assert terminal_tool._validate_workdir("/tmp/ü\x00ber")


def test_literal_sudo_executables_receive_password_stdin(monkeypatch):
    monkeypatch.setenv("SUDO_PASSWORD", "testpass")
    for prefix in ("", "VAR='a b' ", "env ", "'/usr/bin/env' -i -u UNUSED X=1 ",
                   "env --unset=UNUSED --chdir /tmp -- X=1 ", "env -uUNUSED -C/tmp "):
        for executable in ("sudo", "/usr/bin/sudo", "'/opt/my tools/sudo'", '"/usr/bin/sudo"'):
            command = prefix + executable + " -u root true"
            rewritten, stdin = terminal_tool_sudo._transform_sudo_command(command)
            assert rewritten == prefix + executable + " -S -p '' -u root true"
            assert stdin == "testpass\n"


def test_sudo_rewrite_preserves_env_operands_and_prose(monkeypatch):
    monkeypatch.setenv("SUDO_PASSWORD", "testpass")
    commands = (
        "echo '/usr/bin/sudo true'", "env echo sudo true", "env -u sudo echo ok",
        "env --chdir sudo echo ok", "env --unset=sudo echo ok", "env -- sudo=1 echo ok",
        ">/tmp/sudo echo ok", "env 2>/tmp/sudo echo ok", "env > /tmp/sudo echo ok",
        "/tmp/{a,b}/sudo true", "env X=1 -u UNUSED sudo", "env - -u UNUSED sudo", "env echo /usr/bin/sudo", "/tmp/*/sudo true",
        "env -S 'sudo true'", "env --unknown sudo true", "env --help sudo",
        "bash -c 'sudo true'", "echo ok # prose; /usr/bin/sudo true",
        '"/usr/bin/sudo', "env -u sudo", "env X=sudo", '"X=1" /usr/bin/sudo true',
    )
    for command in commands:
        assert terminal_tool_sudo._transform_sudo_command(command) == (command, None)


def test_count_real_sudo_invocations_ignores_mentions(monkeypatch):
    assert terminal_tool_sudo._count_real_sudo_invocations("grep sudo README.md") == 0
    assert terminal_tool_sudo._count_real_sudo_invocations("sudo a; sudo b") == 2


def test_sudo_1_9_counted_wrong_password_clears_cached_password(monkeypatch):
    """sudo >= 1.9 counts the attempts ("sudo: 1 incorrect password attempt"); the bare-form
    substring only matched after three tries, so a rejected password stayed cached and the
    user was never re-prompted (with `sudo -S` the retry reads EOF, so the count is 1)."""
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    output = "Sorry, try again.\n\nsudo: no password was provided\nsudo: 1 incorrect password attempt\n"
    assert terminal_tool_sudo._sudo_wrong_password_failure(output)
    terminal_tool_sudo._set_cached_sudo_password("stale")
    assert terminal_tool_sudo._invalidate_cached_sudo_on_auth_failure("sudo true", output)
    assert terminal_tool_sudo._get_cached_sudo_password() == ""


def test_sudo_wrong_password_failure_matches_all_rejection_forms():
    for output in (
        "sudo: authentication failed",
        "sudo: incorrect password attempt",
        "sudo: 1 incorrect password attempt",
        "sudo: 3 incorrect password attempts",
        "sudo: maximum 3 incorrect authentication attempts",
        "Sorry, try again.",
        "sudo-rs: Authentication failed, try again.",
        "sudo-rs: Incorrect authentication attempt",
        "sudo-rs: Maximum 3 incorrect authentication attempts",
        "[sudo] password for alice: Sorry, try again.",  # sudo's own prompt, no newline after it
        "[sudo: authenticate] Password: sudo-rs: Authentication failed, try again.",
    ):
        assert terminal_tool_sudo._sudo_wrong_password_failure(output), output
    for output in (
        "sudo: no password was provided",
        "sudo: a password is required",
        "sudo: no tty present",
        "apt-get install -y ripgrep",
        "Oct 26 10:00:01 host sudo: alice : 1 incorrect password attempt ; TTY=pts/0",
    ):
        assert not terminal_tool_sudo._sudo_wrong_password_failure(output), output


def test_is_timeout_error_recognizes_builtin_timeout():
    assert terminal_tool._is_timeout_error(TimeoutError()) is True


def test_is_timeout_error_recognizes_subprocess_timeout_expired():
    exc = subprocess.TimeoutExpired("sleep 10", timeout=5)
    assert terminal_tool._is_timeout_error(exc) is True


def test_is_timeout_error_recognizes_timeout_messages():
    assert terminal_tool._is_timeout_error(RuntimeError("connection timeout")) is True
    assert terminal_tool._is_timeout_error(RuntimeError("request timed out")) is True
    assert terminal_tool._is_timeout_error(RuntimeError("timeout: 5 seconds")) is True


def test_is_timeout_error_does_not_flag_unrelated_errors():
    assert terminal_tool._is_timeout_error(RuntimeError("something went wrong")) is False
    assert terminal_tool._is_timeout_error(RuntimeError("timeout must be positive")) is False


class _FakeTimeoutEnv:
    def __init__(self, exc):
        self.exc = exc
        self.cwd = None
        self.calls = 0

    def execute(self, *args, **kwargs):
        self.calls += 1
        raise self.exc


def _run_terminal_with_timeout_exc(monkeypatch, tmp_path, exc):
    fake_env = _FakeTimeoutEnv(exc)
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setattr(terminal_tool.time, "sleep", lambda _x: None)
    monkeypatch.setattr(
        terminal_tool,
        "_acquire_env",
        lambda plan, task_id: fake_env,
    )
    raw = terminal_tool.registry.dispatch("terminal", {"command": "sleep 10", "timeout": 5})
    assert isinstance(raw, str)
    return json.loads(raw), fake_env.calls


def test_terminal_tool_timeout_error_returns_124_without_retry(monkeypatch, tmp_path):
    result, calls = _run_terminal_with_timeout_exc(monkeypatch, tmp_path, TimeoutError())
    assert result["exit_code"] == 124
    assert "timed out after 5 seconds" in result["error"].lower()
    assert calls == 1


def test_terminal_tool_subprocess_timeout_expired_returns_124_without_retry(monkeypatch, tmp_path):
    exc = subprocess.TimeoutExpired("sleep 10", timeout=5)
    result, calls = _run_terminal_with_timeout_exc(monkeypatch, tmp_path, exc)
    assert result["exit_code"] == 124
    assert "timed out after 5 seconds" in result["error"].lower()
    assert calls == 1


@pytest.mark.parametrize("message", ["connection timeout", "request timed out", "timeout: 5 seconds"])
def test_terminal_tool_backend_timeout_returns_124_without_retry(monkeypatch, tmp_path, message):
    result, calls = _run_terminal_with_timeout_exc(monkeypatch, tmp_path, RuntimeError(message))
    assert result["exit_code"] == 124
    assert calls == 1


def test_terminal_tool_non_timeout_error_exhausts_existing_retries(monkeypatch, tmp_path):
    result, calls = _run_terminal_with_timeout_exc(monkeypatch, tmp_path, ValueError("timeout must be positive"))
    assert result["exit_code"] == -1
    assert "ValueError: timeout must be positive" in result["error"]
    assert calls == 4


class _FakeTransientEnv:
    def __init__(self):
        self.calls = 0
        self.cwd = None

    def execute(self, *args, **kwargs):
        self.calls += 1
        if self.calls <= 3:
            raise RuntimeError("connection reset")
        return {"output": "ok", "returncode": 0}


def test_terminal_tool_retries_non_timeout_transient_error(monkeypatch, tmp_path):
    fake_env = _FakeTransientEnv()
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setattr(terminal_tool.time, "sleep", lambda _x: None)
    monkeypatch.setattr(
        terminal_tool,
        "_acquire_env",
        lambda plan, task_id: fake_env,
    )

    raw = terminal_tool.registry.dispatch("terminal", {"command": "printf ok", "timeout": 5})
    assert isinstance(raw, str)
    result = json.loads(raw)

    assert result["output"] == "ok"
    assert result["exit_code"] == 0
    assert fake_env.calls == 4
