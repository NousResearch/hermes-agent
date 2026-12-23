"""Tests for shared tool result classification helpers."""

import json

from tools.results import (
    file_mutation_result_landed,
)


def test_write_file_with_nested_lint_error_counts_as_landed():
    result = json.dumps({
        "bytes_written": 12,
        "lint": {"status": "error", "output": "SyntaxError: invalid syntax"},
    })

    assert file_mutation_result_landed("write_file", result) is True






def test_side_effect_classification_keeps_session_mutations():
    from tools.results import tool_may_have_side_effect

    assert tool_may_have_side_effect("todo") is True
    assert tool_may_have_side_effect("memory") is True
    assert tool_may_have_side_effect("write_file") is True
    assert tool_may_have_side_effect("mcp_unknown") is True
    assert tool_may_have_side_effect("read_file") is False
    assert tool_may_have_side_effect("web_search") is False


def test_startup_signal_crash_keys_on_negative_exit_codes():
    """A fatal-signal startup death (``exited with code -N``: SIGTRAP/-5, SIGSEGV/-11, ...) is an
    environment incompatibility, distinct from an ordinary non-zero exit."""
    from tools.results import is_startup_signal_crash

    assert is_startup_signal_crash("Chromium exited with code -5 during startup.") is True
    assert is_startup_signal_crash("lightpanda serve exited with code -11 before /json/version") is True
    assert is_startup_signal_crash("Chromium exited with code 1 during startup.") is False
    assert is_startup_signal_crash("Chromium did not expose a DevTools endpoint in time.") is False
    assert is_startup_signal_crash("exited with code -") is False
    # Bounded head window, same as the other text classifiers.
    assert is_startup_signal_crash("x" * 601 + "exited with code -5") is False


def test_permanent_backend_failure_reads_typed_flag_then_error_text():
    from tools.results import is_permanent_backend_failure

    # The typed marker browser_exec sets on a startup-crash route error.
    typed = json.dumps({
        "error": "The local browser could not be started: Chromium exited with code -5 during startup.",
        "backend_startup_crash": True,
    })
    assert is_permanent_backend_failure(typed) is True
    # Text-only fallback: a failed result whose error quotes a signal death.
    assert is_permanent_backend_failure(json.dumps({"error": "Chromium exited with code -5 during startup."})) is True
    assert is_permanent_backend_failure(json.dumps({"error": {"message": "Chromium exited with code -5"}})) is True
    assert is_permanent_backend_failure("Chromium exited with code -5 during startup.") is True
    # Ordinary failures and non-failures are not permanent.
    assert is_permanent_backend_failure(json.dumps({"error": "upstream timeout"})) is False
    assert is_permanent_backend_failure(json.dumps({"exit_code": 1, "stderr": "boom"})) is False
    # A successful result quoting such text is not a backend failure (mirrors is_rate_limited).
    assert is_permanent_backend_failure(json.dumps({"status": "success", "output": "saw 'exited with code -5'"})) is False
    assert is_permanent_backend_failure(None) is False
