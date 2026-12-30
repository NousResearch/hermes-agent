"""The shell wrapper reports each pipeline segment's own exit status."""

import shlex
import shutil
import subprocess

import pytest

from terminal_backends.environment_session_env import _split_cwd_marker, _wrap_command_script

CWD_MARKER = "__HERMES_CWD_test__"
PIPE_MARKER = "__HERMES_PIPE_test__"


def _script(command: str, pipe_marker: str, shell: str) -> str:
    return _wrap_command_script(
        command, quoted_cwd="/tmp", quoted_snap="/nonexistent-snapshot",
        snap_tmp_template="/tmp/hermes-snap.XXXXXX", passthrough_names=(),
        snapshot_ready=False, cwd_marker=CWD_MARKER, pipe_marker=pipe_marker, shell_kind=shell,
    )


def _run_result(command: str, pipe_marker: str = PIPE_MARKER, *, shell: str = "bash") -> subprocess.CompletedProcess:
    return subprocess.run(
        [shell, "-c", _script(command, pipe_marker, shell)], capture_output=True, text=True, check=False,
    )


def _run(command: str) -> str:
    return _run_result(command).stdout


def test_pipeline_status_captures_the_leading_command():
    output = _run("false | true")

    assert f"{PIPE_MARKER}1 0{PIPE_MARKER}" in output


def test_plain_command_reports_one_status():
    output = _run("false")

    assert f"{PIPE_MARKER}1{PIPE_MARKER}" in output


def _seen(result: subprocess.CompletedProcess) -> tuple[int, str, str]:
    """Exit code and output as the model sees them, markers stripped like production does."""
    stdout = result.stdout
    for marker in (PIPE_MARKER, CWD_MARKER):
        split = _split_cwd_marker(stdout, marker)
        stdout = split[1] if split else stdout
    return result.returncode, stdout, result.stderr


@pytest.mark.parametrize(
    ("command", "exit_code", "stdout"),
    [
        ("if false; then echo yes; fi", 0, ""),
        ("while read line; do echo \"$line\"; done < /dev/null", 0, ""),
        ("set -o pipefail; false | true", 1, ""),
        ("! false", 0, ""),
        ("! true", 1, ""),
        ("cat <<'EOF'\nunterminated heredoc", 0, "unterminated heredoc\n"),
        ("exit 3", 3, ""),
        ("trap 'echo T' ERR; false", 1, "T\n"),
    ],
)
def test_capturing_pipestatus_changes_nothing_the_model_sees(command, exit_code, stdout):
    """The capture is side data: the shell's own ``$?`` and output, no wrapper text."""
    seen_code, seen_stdout, seen_stderr = _seen(_run_result(command))

    assert (seen_code, seen_stdout) == (exit_code, stdout)
    assert "__hermes" not in seen_stderr


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("shell", ["bash", "zsh"])
@pytest.mark.parametrize("command", ["echo 'unbalanced", 'echo "unbalanced', "echo $(echo unclosed", "echo hi \\"])
def test_incomplete_commands_keep_the_selected_shells_native_result(shell, command):
    # Bash 3.2 and zsh report syntax errors as 1, modern Bash as 2. They also disagree
    # on a final backslash. The wrapper must preserve the result of the shell's own eval.
    if not shutil.which(shell):
        pytest.skip(f"{shell} is not installed")
    native = subprocess.run(
        [shell, "-c", f"eval {shlex.quote(command)}"], capture_output=True, text=True, check=False)
    code, stdout, stderr = _seen(_run_result(command, shell=shell))
    assert (code, stdout) == (native.returncode, native.stdout)
    assert "__hermes" not in stderr
