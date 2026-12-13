"""Regression tests for non-integer terminal timeout values.

The schema declares ``timeout`` an integer, but providers and models sometimes
serialize numbers as strings (``"30"``) or send floats. Before boundary
coercion, a str timeout reached the ``timeout <= 0`` comparison in
``_plan_execution`` and raised ``TypeError``, which the generic handler turned
into ``exit_code -1`` plus a logged traceback — one malformed tool call failed
the whole command with no recovery hint for the model.
"""
import json
from unittest.mock import patch


# Mirrors the _get_env_config() return shape (see test_terminal_foreground_timeout_cap).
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


class TestTimeoutTypeCoercion:
    def test_numeric_string_timeout_runs_command(self, tmp_path):
        """timeout="30" (str) must behave like timeout=30: the command runs."""
        from tools.terminal_tool import terminal_tool

        marker = tmp_path / "ran"
        with patch("tools.terminal_tool._get_env_config", return_value=_make_env_config(cwd=str(tmp_path))), \
             patch("tools.terminal_tool._start_cleanup_thread"), \
             patch("tools.terminal_tool._check_all_guards", return_value={"approved": True}):
            result = json.loads(terminal_tool(command=f"echo x >> {marker}", timeout="30"))  # type: ignore[arg-type]

        assert result.get("error") is None
        assert marker.exists()

    def test_garbage_string_timeout_returns_clean_validation_error(self):
        """timeout="abc" must be a tool_error naming the bad value — not a
        TypeError traceback envelope with exit_code -1."""
        from tools.terminal_tool import terminal_tool

        with patch("tools.terminal_tool._get_env_config", return_value=_make_env_config()), \
             patch("tools.terminal_tool._start_cleanup_thread"):
            result = json.loads(terminal_tool(command="echo hi", timeout="abc"))  # type: ignore[arg-type]

        assert "traceback" not in result
        assert "timeout" in result["error"].lower()
        assert "'abc'" in result["error"]

    def test_float_and_numeric_string_timeout_coerce_to_whole_seconds(self):
        from tools.terminal_tool import _plan_execution

        for raw, expected in (("30", 30), ("30.5", 30), (30.9, 30), (45, 45)):
            plan = _plan_execution(
                "echo hi", task_id=None, timeout=raw, background=False, _host_local=True,  # type: ignore[arg-type]
            )
            assert plan.effective_timeout == expected, f"timeout={raw!r}"
            assert isinstance(plan.effective_timeout, int)

    def test_bool_and_list_timeout_rejected(self):
        """bool is an int subclass but never a sane timeout (matches the
        heartbeat guard); containers are rejected by type name."""
        from tools.terminal_tool import _plan_execution, _Rejected

        for raw in (True, [30]):
            try:
                _plan_execution(
                    "echo hi", task_id=None, timeout=raw, background=False, _host_local=True,  # type: ignore[arg-type]
                )
            except _Rejected as r:
                assert "timeout" in json.loads(r.result_json)["error"].lower()
            else:
                raise AssertionError(f"expected _Rejected for timeout={raw!r}")

    def test_zero_and_negative_timeout_still_rejected(self):
        """Coercion must not weaken the existing positive-value guard."""
        from tools.terminal_tool import terminal_tool

        for raw in (0, -5):
            with patch("tools.terminal_tool._get_env_config", return_value=_make_env_config()), \
                 patch("tools.terminal_tool._start_cleanup_thread"):
                result = json.loads(terminal_tool(command="echo hi", timeout=raw))
            assert "positive" in result.get("error", ""), f"timeout={raw!r}: {result}"