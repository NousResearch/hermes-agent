"""Tests for ``terminal`` timeout aliases (``timeout_s`` and ``timeout_seconds``).

Models frequently pass ``timeout_s`` (from ``execute_code``) or ``timeout_seconds`` to
``terminal``. Both must act as ``timeout`` across dispatch, execution planning, foreground
cap promotion, and ``deadline_floor``, without emitting a spurious unknown-parameter
``_warning``.
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from tools.calls import handle_function_call
from tools.registry import registry
from tools.terminal_tool import FOREGROUND_MAX_TIMEOUT


def _make_env_config(**overrides):
    config = {
        "env_type": "local",
        "timeout": 180,
        "cwd": "/tmp",
        "host_cwd": None,
        "modal_mode": "auto",
        "docker_image": "",
        "modal_image": "",
        "daytona_image": "",
    }
    config.update(overrides)
    return config


def _dispatch_with_mock_env(args: dict, *, task_id: str = "alias-test"):
    mock_env = MagicMock()
    mock_env.execute.return_value = {"output": "ok\n", "returncode": 0}
    with patch("tools.terminal_tool._get_env_config", return_value=_make_env_config()), \
         patch("tools.terminal_tool._start_cleanup_thread"), \
         patch("tools.terminal_tool._active_environments", {task_id: mock_env}), \
         patch("tools.terminal_tool._last_activity", {task_id: 0}), \
         patch("tools.terminal_tool._check_all_guards", return_value={"approved": True}):
        raw = handle_function_call("terminal", dict(args), task_id=task_id)
    return json.loads(raw), mock_env


class TestTerminalTimeoutAliases:
    @pytest.mark.parametrize("alias,value,expected", [
        ("timeout_s", 400, 400),
        ("timeout_seconds", 450, 450),
        ("timeout_s", "400", 400),
        ("timeout_seconds", "450", 450),
    ])
    def test_alias_sets_effective_timeout_without_warning(self, alias, value, expected):
        result, mock_env = _dispatch_with_mock_env({"command": "echo hi", alias: value})

        assert result.get("error") is None
        assert "_warning" not in result
        assert mock_env.execute.call_args.kwargs["timeout"] == expected

    def test_explicit_timeout_wins_over_aliases(self):
        result, mock_env = _dispatch_with_mock_env(
            {"command": "echo hi", "timeout": 120, "timeout_s": 400, "timeout_seconds": 500}
        )

        assert result.get("error") is None
        assert "_warning" not in result
        assert mock_env.execute.call_args.kwargs["timeout"] == 120

    def test_explicit_none_timeout_falls_back_to_alias(self):
        result, mock_env = _dispatch_with_mock_env(
            {"command": "echo hi", "timeout": None, "timeout_s": 300}
        )

        assert result.get("error") is None
        assert "_warning" not in result
        assert mock_env.execute.call_args.kwargs["timeout"] == 300

    def test_explicit_zero_timeout_is_not_masked_by_alias(self):
        result, mock_env = _dispatch_with_mock_env(
            {"command": "echo hi", "timeout": 0, "timeout_s": 400}
        )

        assert "timeout" in result["error"]
        assert "positive" in result["error"]
        assert "_warning" not in result
        mock_env.execute.assert_not_called()

    @pytest.mark.parametrize("alias,bad_value", [
        ("timeout_s", 0),
        ("timeout_s", -5),
        ("timeout_s", "0"),
        ("timeout_s", "-10"),
        ("timeout_s", "abc"),
        ("timeout_s", True),
        ("timeout_s", False),
        ("timeout_s", float("inf")),
        ("timeout_seconds", 0),
        ("timeout_seconds", "not-a-number"),
    ])
    def test_invalid_or_non_positive_alias_rejected_naming_timeout(self, alias, bad_value):
        result, mock_env = _dispatch_with_mock_env({"command": "echo hi", alias: bad_value})

        assert "timeout" in result["error"]
        assert "positive" in result["error"]
        assert "_warning" not in result
        mock_env.execute.assert_not_called()

    def test_unrecognized_timeout_typo_still_warns(self):
        result, mock_env = _dispatch_with_mock_env({"command": "echo hi", "timeout_sec": 400})

        assert result.get("error") is None
        assert "timeout_sec" in result["_warning"]
        assert mock_env.execute.call_args.kwargs["timeout"] == 180

    @pytest.mark.parametrize("alias,value", [
        ("timeout_s", FOREGROUND_MAX_TIMEOUT + 300),
        ("timeout_seconds", str(FOREGROUND_MAX_TIMEOUT + 300)),
    ])
    def test_over_cap_alias_promotes_to_tracked_background(self, alias, value, tmp_path, monkeypatch):
        from terminal_backends.process_registry import process_registry

        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
        with patch("tools.terminal_tool._get_env_config", return_value=_make_env_config(cwd=str(tmp_path))), \
             patch("tools.terminal_tool._start_cleanup_thread"), \
             patch("tools.terminal_tool._check_all_guards", return_value={"approved": True}):
            result = json.loads(handle_function_call(
                "terminal", {"command": "echo promoted", alias: value}, task_id="alias-promo",
            ))
            # Wait for the background reader thread to finish while the isolated HERMES_HOME is still active.
            process_registry.wait(result["session_id"], timeout=5)

        assert result.get("error") is None
        assert "_warning" not in result
        assert result["output"] == "Background process started"
        assert str(FOREGROUND_MAX_TIMEOUT + 300) in result["promoted_from_foreground"]
        assert str(FOREGROUND_MAX_TIMEOUT) in result["promoted_from_foreground"]


class TestTerminalDeadlineFloorAliases:
    def test_deadline_floor_honors_timeout_aliases(self):
        assert registry.get_deadline_floor("terminal", {"command": "echo hi", "timeout_s": 400}) == 400.0
        assert registry.get_deadline_floor("terminal", {"command": "echo hi", "timeout_seconds": "450"}) == 450.0
        assert registry.get_deadline_floor(
            "terminal", {"command": "echo hi", "timeout": 120, "timeout_s": 400}
        ) == 120.0

    def test_deadline_floor_returns_none_for_over_cap_or_background_alias(self):
        over_cap = FOREGROUND_MAX_TIMEOUT + 300
        assert registry.get_deadline_floor("terminal", {"command": "echo hi", "timeout_s": over_cap}) is None
        assert registry.get_deadline_floor("terminal", {"command": "echo hi", "timeout_seconds": str(over_cap)}) is None
        assert registry.get_deadline_floor(
            "terminal", {"command": "echo hi", "timeout_s": 400, "background": True}
        ) is None

    def test_deadline_floor_ignores_invalid_or_bool_alias_values(self, monkeypatch):
        monkeypatch.setenv("TERMINAL_TIMEOUT", "180")
        assert registry.get_deadline_floor("terminal", {"command": "echo hi", "timeout_s": True}) == 180.0
        assert registry.get_deadline_floor("terminal", {"command": "echo hi", "timeout_s": "abc"}) == 180.0
        assert registry.get_deadline_floor("terminal", {"command": "echo hi", "timeout_s": float("inf")}) == 180.0
