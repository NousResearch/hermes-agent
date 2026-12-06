"""Reject echoed CWD-fallback marker templates that are not real landings (#164977)."""

import shutil
import subprocess

import pytest

from terminal_backends.environment import BaseEnvironment
from terminal_backends.environment_output import _BoundedOutputCollector
from terminal_backends.environment_session_env import (
    _is_reported_cwd_path,
    _split_cwd_marker,
)

pytestmark = pytest.mark.platforms("linux", "macos")


class _BashSandbox(BaseEnvironment):
    def _run_bash(self, cmd_string, *, login=False, timeout=120, stdin_data=None):
        return subprocess.Popen(
            ["bash", "-c", cmd_string],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            cwd="/",
        )

    def cleanup(self):
        pass


def test_is_reported_cwd_path_requires_absolute():
    assert _is_reported_cwd_path("/tmp/proj") is True
    assert _is_reported_cwd_path("/tmp/parent ") is True  # trailing space is a legal name
    assert _is_reported_cwd_path("%s") is False
    assert _is_reported_cwd_path("relative") is False
    assert _is_reported_cwd_path("") is False
    assert _is_reported_cwd_path(None) is False


def test_split_cwd_marker_strips_echoed_template_without_claiming_a_path():
    marker = "__HERMES_CWDFB_test__"
    body = f"PID TTY STAT TIME CMD bash -c {marker}%s{marker} tail\n"
    split = _split_cwd_marker(body, marker)
    assert split is not None
    path, cleaned = split
    assert path is None
    assert marker not in cleaned
    assert "%s" not in cleaned
    assert "PID TTY" in cleaned or cleaned == ""  # line fully stripped when it is only the marker


def test_split_cwd_marker_still_returns_absolute_paths():
    marker = "__HERMES_CWDFB_test__"
    # Production strips from the newline before the marker through the marker line.
    body = f"before\n{marker}/tmp/alive{marker}\nafter\n"
    path, cleaned = _split_cwd_marker(body, marker)
    assert path == "/tmp/alive"
    assert cleaned == "beforeafter\n"


def test_control_collector_ignores_percent_s_control_line():
    marker = "__HERMES_CWDFB_test__"
    collector = _BoundedOutputCollector(10_000, control_marker=marker)
    # The fallback line leads the stream (wrapper prints it before the command).
    collector.append(f"\n{marker}%s{marker}\nok\nmore\n")
    text = collector.render()
    assert collector.control_value is None
    assert marker not in text
    assert "ok" in text and "more" in text


def test_control_collector_keeps_absolute_control_line():
    marker = "__HERMES_CWDFB_test__"
    collector = _BoundedOutputCollector(10_000, control_marker=marker)
    collector.append(f"\n{marker}/var/tmp{marker}\nout\n")
    assert collector.control_value == "/var/tmp"
    assert marker not in collector.render()
    assert "out" in collector.render()


def test_execute_ignores_echoed_wrapper_argv_with_percent_s(tmp_path):
    """Issue #164977: a process listing that echoes the wrapper argv must not fake a fallback."""
    env = _BashSandbox(cwd=str(tmp_path), timeout=30)
    marker = env._cwd_fallback_marker
    template = f"{marker}%s{marker}"
    mid = env.execute(
        f"echo 'PID TTY STAT TIME CMD bash -c {template} tail'",
        timeout=30,
        allow_cwd_fallback=True,
    )
    assert "cwd_fallback" not in mid, mid
    assert mid["returncode"] == 0
    assert marker not in mid["output"]
    assert "%s" not in mid["output"]
    assert "PID TTY" in mid["output"]


def test_real_dead_cwd_fallback_still_works_after_echo_guard(tmp_path):
    doomed = tmp_path / "proj" / "sub"
    doomed.mkdir(parents=True)
    env = _BashSandbox(cwd=str(doomed), timeout=30)
    shutil.rmtree(tmp_path / "proj")

    result = env.execute("pwd", timeout=30, allow_cwd_fallback=True)
    assert result["returncode"] == 0, result["output"]
    assert result["cwd_fallback"] == {
        "requested": str(doomed),
        "used": str(tmp_path.resolve()),
    }
