"""Tests for foreground long-sleep promotion in terminal_tool.

A foreground `sleep N` with N >= 60s blocks the whole turn while nothing runs (in 30 days of one
user's sessions it was 280 minutes of single-call terminal time). Promote it to a tracked
background process with notify_on_complete, like an over-cap timeout, so the call returns at once.
"""
import json
import time
from unittest.mock import patch

import pytest


def _env_config(cwd):
    return {
        "env_type": "local", "timeout": 180, "cwd": str(cwd), "host_cwd": None, "modal_mode": "auto",
        "docker_image": "", "modal_image": "", "daytona_image": "",
    }


def test_long_leading_sleep_runs_as_tracked_background(tmp_path, monkeypatch):
    from terminal_backends.process_registry import process_registry
    from tools.terminal_tool import terminal_tool

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    marker = tmp_path / "ran"
    command = f"sleep 60; echo done > {marker}"
    with patch("tools.terminal_tool._get_env_config", return_value=_env_config(tmp_path)), \
         patch("tools.terminal_tool._start_cleanup_thread"), \
         patch("tools.terminal_tool._check_all_guards", return_value={"approved": True}):
        result = json.loads(terminal_tool(command=command, timeout=120))

    assert result.get("error") is None, result
    assert result["session_id"].startswith("proc_")
    assert "auto_backgrounded" not in result
    assert "60s sleep" in result["promoted_from_foreground_sleep"]
    assert "Do NOT re-run it" in result["promoted_from_foreground_sleep"]
    session = process_registry.get(result["session_id"])
    assert session.command == command
    assert not marker.exists()
    process_registry.kill_process(result["session_id"])


def test_short_sleep_stays_foreground(tmp_path, monkeypatch):
    from tools.terminal_tool import terminal_tool

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    with patch("tools.terminal_tool._get_env_config", return_value=_env_config(tmp_path)), \
         patch("tools.terminal_tool._start_cleanup_thread"), \
         patch("tools.terminal_tool._check_all_guards", return_value={"approved": True}):
        result = json.loads(terminal_tool(command="sleep 0.05; printf hi"))

    assert result.get("error") is None and result["exit_code"] == 0
    assert result["output"] == "hi"
    assert "session_id" not in result and "promoted_from_foreground_sleep" not in result


@pytest.mark.parametrize("command, expected", [
    ("sleep 59", None),
    ("sleep 60", 60),
    ("sleep 60; echo hi", 60),
    ("sleep 2m", 120),
    ("sleep 1.5m", 90),
    ("sleep 1h", 3600),
    ("cd /tmp && sleep 600", None),
    ("for i in 1 2; do sleep 60; done", None),
    ("sleep 600\nrm -rf /tmp/x", None),
    ("sleep infinity", None),
])
def test_leading_long_sleep_parser(command, expected):
    from tools.terminal_tool_guards import foreground_sleep_seconds

    assert foreground_sleep_seconds(command) == expected


def test_sleep_is_not_promoted_when_timeout_would_end_it_first():
    from tools.terminal_tool import _plan_execution

    with patch("tools.terminal_tool._get_env_config", return_value=_env_config("/tmp")):
        short = _plan_execution("sleep 60; echo hi", task_id=None, timeout=30, background=False, _host_local=False)
        exact = _plan_execution("sleep 60; echo hi", task_id=None, timeout=60, background=False, _host_local=False)
    assert short.promoted_from_foreground_sleep is None
    assert exact.promoted_from_foreground_sleep == 60
