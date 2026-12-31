"""Regression tests for the tool-error log status suffix (#125238, #125248 review).

Two layers:
- helper level: the formatter and its truncated-only gate in ``agent.tool_error_status``;
- emitted-line level: the actual WARNING from ``_commit_tool_result`` (sequential path)
  and the INFO failure line on the concurrent worker path.
"""
import json
import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.tool_error_status import _error_status_suffix, error_status_suffix
from agent.tool_executor import _ToolCallRef, _commit_tool_result
from tools.budget_config import DEFAULT_BUDGET


def test_terminal_result_suffix_exposes_exit_code_and_error():
    serialized = json.dumps({"output": "boom\n" * 100, "exit_code": 1, "error": None})
    assert _error_status_suffix(serialized) == " exit_code=1 error=None"


def test_accepts_dict_result_directly():
    assert _error_status_suffix({"output": "x", "exit_code": 2, "error": "nope"}) == " exit_code=2 error='nope'"


def test_non_object_or_plain_string_contributes_nothing():
    assert _error_status_suffix("plain traceback text") == ""
    assert _error_status_suffix("[1, 2, 3]") == ""
    assert _error_status_suffix(42) == ""


def test_result_without_status_fields_adds_no_suffix():
    assert _error_status_suffix(json.dumps({"output": "x"})) == ""


def test_error_value_is_bounded_exit_code_stays_intact():
    """A huge ``error`` payload must not re-inflate the log line the 200-char preview
    bounds (#125248 review); ``exit_code`` stays untruncated."""
    huge = "E" * (200 * 1024)
    suffix = _error_status_suffix({"output": "x" * 500, "error": huge, "exit_code": 137})
    assert suffix.startswith(" exit_code=137")
    error_part = suffix.split(" error=", 1)[1]
    assert len(error_part) <= 200 + len("... (+204692 chars elided)") + 2  # repr quotes + marker
    assert error_part.startswith("'")
    assert error_part.endswith(f"... (+{200 * 1024 + 2 - 200} chars elided)'")


def test_suffix_gate_appends_only_for_truncated_previews():
    """The suffix must fire only when the preview cut hid the status fields; a complete
    preview stays byte-identical (no duplicated fields, JSON stays parseable)."""
    full = json.dumps({"output": "boom\n" * 100, "exit_code": 1, "error": None})
    assert "exit_code" not in full[:200]  # the cut really does hide the status fields
    assert error_status_suffix(full, full[:200], full).endswith(" exit_code=1 error=None")
    assert error_status_suffix(full, full, full) == ""  # complete preview -> no suffix
    assert error_status_suffix(full, "?" * 200, full) == ""  # preview is not a prefix -> conservative
    assert error_status_suffix("not json", "not js", "not json") == ""  # no status fields anyway
    # non-str preview (verbose mode logs a dict whole): never treated as truncated
    assert error_status_suffix({"output": "x", "exit_code": 1}, {"output": "x", "exit_code": 1}) == ""


def test_suffix_gate_fallback_when_full_text_unestablishable():
    full = json.dumps({"output": "boom\n" * 100, "exit_code": 1, "error": None})
    assert error_status_suffix(full, full[:200]).endswith(" exit_code=1 error=None")
    short = json.dumps({"output": "x", "exit_code": 2})
    assert error_status_suffix(short, short) == ""  # under the cutoff -> cannot be truncated
    leading = json.dumps({"exit_code": 1, "output": "boom\n" * 100})
    assert error_status_suffix(leading, leading[:200]) == ""  # status keys already visible


# ── emitted-line coverage: the WARNING from _commit_tool_result ────────────


def _commit_agent():
    """Minimal agent stub with exactly the surface ``_commit_tool_result`` touches."""
    return SimpleNamespace(
        verbose_logging=False,
        quiet_mode=True,
        tool_progress_callback=None,
        tool_start_callback=None,
        tool_complete_callback=None,
        _append_guardrail_observation=lambda name, args, result, **kw: result,
        _record_file_mutation_result=lambda *a, **kw: None,
        _touch_activity=lambda *a, **kw: None,
        _subdirectory_hints=SimpleNamespace(check_tool_call=lambda *a, **kw: None),
        _tool_result_content_for_active_model=lambda name, result: result,
        _flush_messages_to_session_db=lambda messages: True,
    )


def _commit_error(agent, function_result):
    ref = _ToolCallRef("terminal", {"command": "false"}, "task-1", "call-1", [])
    return _commit_tool_result(
        agent, [], ref, function_result,
        budget=DEFAULT_BUDGET, tool_duration=1.23, is_error=True, blocked=False,
        effect_disposition=None, observed=True,
        # Mirrors the sequential call site (tool_executor._publish_sequential_result).
        error_preview=lambda res: res[:200] if isinstance(res, str) and not agent.verbose_logging else res,
        error_full_text=lambda res: res if isinstance(res, str) else None,
    )


def _warning_line(caplog):
    return next(r.getMessage() for r in caplog.records if "returned error" in r.getMessage())


def test_warning_appends_suffix_only_when_truncation_hides_status(caplog):
    """LONG result, output first: exit_code lands after the 200-char cut, so the
    emitted WARNING must end with the suffix and expose exit_code (#125238)."""
    long_result = json.dumps({"output": "boom\n" * 100, "exit_code": 1, "error": None})
    with caplog.at_level(logging.WARNING, logger="agent.tool_executor"):
        assert _commit_error(_commit_agent(), long_result) is not None
    line = _warning_line(caplog)
    assert line == f"Tool terminal returned error (1.23s): {long_result[:200]} exit_code=1 error=None"


def test_warning_keeps_complete_json_payload_byte_identical(caplog):
    """SHORT complete JSON result: the preview is the whole payload, so the warning
    must carry NO suffix and the logged payload must still json.loads (#125248 review)."""
    short_result = json.dumps({"output": "x", "exit_code": 2, "error": "nope"})
    assert len(short_result) < 200
    with caplog.at_level(logging.WARNING, logger="agent.tool_executor"):
        assert _commit_error(_commit_agent(), short_result) is not None
    line = _warning_line(caplog)
    assert line == f"Tool terminal returned error (1.23s): {short_result}"
    assert json.loads(line.split(": ", 1)[1]) == {"output": "x", "exit_code": 2, "error": "nope"}


# ── emitted-line coverage: the concurrent worker INFO failure line ─────────


@pytest.fixture(autouse=True)
def _isolate_hermes(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir(exist_ok=True)


class _FakeToolCall:
    def __init__(self, name, call_id):
        self.function = SimpleNamespace(name=name, arguments="{}")
        self.id = call_id


class _FakeAssistantMsg:
    def __init__(self, tool_calls):
        self.tool_calls = tool_calls


def _make_concurrent_agent(monkeypatch):
    """Minimal AIAgent-like stub for ``execute_tool_calls_concurrent``, mirroring
    tests/agent/test_start_order_gate.py."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("HERMES_INFERENCE_PROVIDER", "")
    import run_agent as _ra

    class _Stub:
        _interrupt_requested = False
        _interrupt_message = None
        _execution_thread_id = threading.current_thread().ident
        _interrupt_thread_signal_pending = False
        log_prefix = ""
        quiet_mode = True
        verbose_logging = False
        log_prefix_chars = 200
        tool_progress_callback = None
        tool_start_callback = None
        tool_complete_callback = None
        tool_progress_mode = "off"
        _checkpoint_mgr = MagicMock(enabled=False)
        _todo_store = MagicMock()
        _session_db = None
        valid_tool_names = set()
        _turns_since_memory = 0
        _iters_since_skill = 0
        _current_tool = None
        _last_activity = 0
        _print_fn = print
        session_id = ""
        _current_turn_id = ""
        _current_api_request_id = ""
        _active_children: list = []

        def __init__(self):
            self._tool_worker_threads: set = set()
            self._tool_worker_threads_lock = threading.Lock()
            self._active_children_lock = threading.Lock()

        def _touch_activity(self, desc):
            self._last_activity = time.time()

        def _vprint(self, msg, force=False):
            pass

        def _safe_print(self, msg):
            pass

        def _should_emit_quiet_tool_messages(self):
            return False

        def _should_start_quiet_spinner(self):
            return False

        def _has_stream_consumers(self):
            return False

        def _tool_result_content_for_active_model(self, name, result):
            return result

        def _record_file_mutation_result(self, *a, **kw):
            pass

    stub = _Stub()
    stub._subdirectory_hints = MagicMock()
    stub._subdirectory_hints.check_tool_call = lambda *a, **kw: None
    stub._flush_messages_to_session_db = lambda *a, **kw: True
    stub._append_guardrail_observation = lambda name, result, *a, **kw: result
    stub._execute_tool_calls_concurrent = (
        _ra.AIAgent._execute_tool_calls_concurrent.__get__(stub)
    )
    stub.interrupt = _ra.AIAgent.interrupt.__get__(stub)
    stub.clear_interrupt = _ra.AIAgent.clear_interrupt.__get__(stub)
    stub._apply_pending_steer_to_tool_results = lambda *a, **kw: None
    stub._guardrail_block_result = lambda d: json.dumps({"error": "blocked"})
    stub._tool_guardrails = MagicMock()
    stub._tool_guardrails.before_call = lambda name, args: MagicMock(allows_execution=True)
    return stub


def test_concurrent_failure_info_line_carries_suffix(caplog, monkeypatch):
    """The concurrent batch failure log must reuse the same formatter: a long result
    whose status fields sit past the cut still exposes exit_code at INFO level."""
    import agent.tool_executor as te

    monkeypatch.setattr(te, "_resolve_concurrent_tool_timeout", lambda: 2.5)
    agent = _make_concurrent_agent(monkeypatch)
    payload = json.dumps({"output": "K" * 500, "exit_code": 3, "error": "segfault"})
    agent._invoke_tool = MagicMock(side_effect=lambda *a, **kw: payload)

    messages: list = []
    with caplog.at_level(logging.INFO, logger="agent.tool_executor"):
        agent._execute_tool_calls_concurrent(_FakeAssistantMsg([_FakeToolCall("terminal", "tc_1")]), messages, "task")

    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("tool terminal failed"))
    assert line.startswith("tool terminal failed (")
    assert line.endswith(f"{payload[:200]} exit_code=3 error='segfault'")
