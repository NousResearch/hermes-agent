"""Tool execution, concurrent dispatch, retry-after caps, and max-iteration tests.

Split out of ``tests/agent/test_run_agent.py``; shares its fixtures.
"""

import io
import json
import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import run_agent
from run_agent import AIAgent
from agent import tool_executor
from agent.error_classifier import FailoverReason
from agent.memory_manager import MemoryManager
from tests.agent import test_run_agent as _base
from tests.agent.test_run_agent import (
    _make_tool_defs,
    _mock_assistant_msg,
    _mock_response,
    _mock_tool_call,
)

agent = _base.agent
_mock_plugin_discovery = _base._mock_plugin_discovery


class TestExecuteToolCalls:
    def test_single_tool_executed(self, agent):
        tc = _mock_tool_call(name="web_search", arguments='{"q":"test"}', call_id="c1")
        mock_msg = _mock_assistant_msg(content="", tool_calls=[tc])
        messages = []
        with patch(
            "tools.calls.handle_function_call", return_value="search result"
        ) as mock_hfc:
            agent._execute_tool_calls(mock_msg, messages, "task-1")
            # enabled_tools passes the agent's own valid_tool_names
            args, kwargs = mock_hfc.call_args
            assert args[:3] == ("web_search", {"q": "test"}, "task-1")
            assert set(kwargs.get("enabled_tools", [])) == agent.valid_tool_names
        assert len(messages) == 1
        assert messages[0]["role"] == "tool"
        assert "search result" in messages[0]["content"]

    def test_sequential_tool_calls_run_without_delay(self, agent):
        """Two sequential tool calls execute back-to-back with no sleep between them."""
        tc1 = _mock_tool_call(name="web_search", arguments="{}", call_id="c1")
        tc2 = _mock_tool_call(name="web_search", arguments="{}", call_id="c2")
        mock_msg = _mock_assistant_msg(content="", tool_calls=[tc1, tc2])
        messages = []
        with (
            patch("tools.calls.handle_function_call", return_value="ok") as mock_hfc,
            # Scope the fake to the executor's own ``time`` binding: patching
            # "agent.tool_executor.time.sleep" replaces stdlib time.sleep for the
            # whole process, so other threads (env-probe's subprocess.wait
            # backoff) were counted as executor delays.
            patch.object(tool_executor, "time", MagicMock(wraps=time)) as executor_time,
        ):
            agent._execute_tool_calls_sequential(mock_msg, messages, "task-1")
        assert mock_hfc.call_count == 2
        executor_time.sleep.assert_not_called()
        tool_results = [m for m in messages if m["role"] == "tool"]
        assert [m["tool_call_id"] for m in tool_results] == ["c1", "c2"]

    def test_sequential_memory_remove_notifies_provider_with_tool_result(self, agent):
        old_text = "stale preference entry"
        tc = _mock_tool_call(
            name="memory",
            arguments=json.dumps({
                "action": "remove",
                "target": "memory",
                "old_text": old_text,
            }),
            call_id="mem-1",
        )
        mock_msg = _mock_assistant_msg(content="", tool_calls=[tc])
        messages = []
        calls = []

        class FakeMemoryManager(MemoryManager):
            def has_tool(self, tool_name):
                return False

            def on_memory_write(self, action, target, content, metadata=None):
                calls.append((action, target, content, metadata or {}))

        agent._memory_manager = FakeMemoryManager()
        agent._memory_store = object()

        with patch("tools.memory_tool.memory_tool", return_value=json.dumps({"success": True})):
            agent._execute_tool_calls_sequential(mock_msg, messages, "task-1")

        assert len(calls) == 1
        action, target, content, metadata = calls[0]
        assert (action, target, content) == ("remove", "memory", "")
        assert metadata["old_text"] == old_text
        assert metadata["tool_call_id"] == "mem-1"
        assert messages[-1]["tool_call_id"] == "mem-1"

    def test_interrupt_skips_remaining(self, agent, monkeypatch):
        tc1 = _mock_tool_call(name="web_search", arguments="{}", call_id="c1")
        tc2 = _mock_tool_call(name="web_search", arguments="{}", call_id="c2")
        mock_msg = _mock_assistant_msg(content="", tool_calls=[tc1, tc2])
        messages = []
        hook_calls = []

        monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda name: True)
        monkeypatch.setattr(
            "hermes_cli.lifecycle.invoke_hook",
            lambda hook_name, **kwargs: hook_calls.append((hook_name, kwargs)) or [],
        )

        with patch("run_agent._set_interrupt"), patch("agent.interrupt_control._set_interrupt"):
            agent.interrupt()

        agent._execute_tool_calls(mock_msg, messages, "task-1")
        # Both calls should be skipped with cancellation messages
        assert len(messages) == 2
        assert (
            "cancelled" in messages[0]["content"].lower()
            or "interrupted" in messages[0]["content"].lower()
        )
        post_calls = [kwargs for name, kwargs in hook_calls if name == "post_tool_call"]
        assert [call["tool_call_id"] for call in post_calls] == ["c1", "c2"]
        assert all(call["status"] == "cancelled" for call in post_calls)

    def test_invalid_json_args_are_rejected_without_dispatch(self, agent, monkeypatch):
        tc = _mock_tool_call(
            name="web_search", arguments="not valid json", call_id="c1"
        )
        mock_msg = _mock_assistant_msg(content="", tool_calls=[tc])
        messages = []
        hook_calls = []
        monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda name: True)
        monkeypatch.setattr(
            "hermes_cli.lifecycle.invoke_hook",
            lambda hook_name, **kwargs: hook_calls.append((hook_name, kwargs)) or [],
        )
        with patch("tools.calls.handle_function_call", return_value="ok") as mock_hfc:
            agent._execute_tool_calls(mock_msg, messages, "task-1")
            mock_hfc.assert_not_called()
        assert len(messages) == 1
        assert messages[0]["role"] == "tool"
        assert messages[0]["tool_call_id"] == "c1"
        assert "tool was not executed" in messages[0]["content"].lower()
        [post_call] = [
            kwargs for name, kwargs in hook_calls if name == "post_tool_call"
        ]
        assert post_call["tool_call_id"] == "c1"
        assert post_call["status"] == "error"
        assert post_call["error_type"] == "invalid_tool_arguments"

    def test_concurrent_invalid_json_args_emit_terminal_hook(self, agent, monkeypatch):
        tc = _mock_tool_call(
            name="web_search", arguments="not valid json", call_id="c1"
        )
        mock_msg = _mock_assistant_msg(content="", tool_calls=[tc])
        messages = []
        hook_calls = []
        monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda name: True)
        monkeypatch.setattr(
            "hermes_cli.lifecycle.invoke_hook",
            lambda hook_name, **kwargs: hook_calls.append((hook_name, kwargs)) or [],
        )

        agent._execute_tool_calls_concurrent(mock_msg, messages, "task-1")

        [post_call] = [
            kwargs for name, kwargs in hook_calls if name == "post_tool_call"
        ]
        assert post_call["tool_call_id"] == "c1"
        assert post_call["status"] == "error"
        assert post_call["error_type"] == "invalid_tool_arguments"

    def test_none_args_rejected_without_dispatch(self, agent):
        """None arguments must not crash the dispatch path. Current contract:
        malformed (non-string, non-JSON-object) args are rejected without
        executing the tool — same as invalid JSON strings. The mainline
        run_conversation path normalizes None to "{}" BEFORE dispatch (see
        test_tool_call_none_args_verbose_logging_does_not_crash), so this
        direct-dispatch path only needs to degrade gracefully, not coerce."""
        tc = _mock_tool_call(name="web_search", arguments=None, call_id="c1")
        mock_msg = _mock_assistant_msg(content="", tool_calls=[tc])
        messages = []
        with patch("tools.calls.handle_function_call", return_value="ok") as mock_hfc:
            agent._execute_tool_calls(mock_msg, messages, "task-1")
            mock_hfc.assert_not_called()
        assert len(messages) == 1
        assert messages[0]["role"] == "tool"
        assert messages[0]["tool_call_id"] == "c1"
        assert "tool was not executed" in messages[0]["content"].lower()

    def test_result_truncation_over_100k(self, agent, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        (tmp_path / ".hermes").mkdir()
        tc = _mock_tool_call(name="web_search", arguments="{}", call_id="c1")
        mock_msg = _mock_assistant_msg(content="", tool_calls=[tc])
        messages = []
        big_result = "x" * 150_000
        with patch("tools.calls.handle_function_call", return_value=big_result):
            agent._execute_tool_calls(mock_msg, messages, "task-1")
        # Content should be replaced with persisted-output or truncation
        assert len(messages[0]["content"]) < 150_000
        assert ("Truncated" in messages[0]["content"] or "<persisted-output>" in messages[0]["content"])

    def test_quiet_tool_output_suppressed_when_progress_callback_present(self, agent):
        tc = _mock_tool_call(name="web_search", arguments='{"q":"test"}', call_id="c1")
        mock_msg = _mock_assistant_msg(content="", tool_calls=[tc])
        messages = []
        agent.tool_progress_callback = lambda *args, **kwargs: None

        with patch("tools.calls.handle_function_call", return_value="search result"), \
             patch.object(agent, "_safe_print") as mock_print:
            agent._execute_tool_calls(mock_msg, messages, "task-1")

        mock_print.assert_not_called()
        assert len(messages) == 1
        assert messages[0]["role"] == "tool"


    def test_run_conversation_suppresses_retry_noise_in_parseable_quiet_mode(self, agent):
        class _RateLimitError(Exception):
            status_code = 429

            def __str__(self):
                return "Error code: 429 - Rate limit exceeded."

        responses = [_RateLimitError(), _mock_response(content="Recovered")]

        def _fake_api_call(api_kwargs):
            result = responses.pop(0)
            if isinstance(result, Exception):
                raise result
            return result

        agent.suppress_status_output = True
        agent._interruptible_api_call = _fake_api_call
        agent._persist_session = lambda *args, **kwargs: None
        agent._save_trajectory = lambda *args, **kwargs: None

        captured = io.StringIO()
        agent._print_fn = lambda *args, **kw: print(*args, file=captured, **kw)

        with patch("agent.retry_utils.jittered_backoff", return_value=0.0):
            result = agent.run_conversation("hello")

        assert result["completed"] is True
        assert result["final_response"] == "Recovered"
        output = captured.getvalue()
        assert "API call failed" not in output
        assert "Rate limit reached" not in output


class TestRetryAfterCap:
    """The loop honors provider cooldowns up to a 600-second ceiling.

    This covers rate-limit headers (#26293) and retryable 5xx responses.
    """

    @staticmethod
    def _retryable_error(status_code, headers, body=None):
        """A provider error carrying optional Retry-After surfaces."""
        message = (
            "Error code: 429 - Rate limit exceeded."
            if status_code == 429
            else f"Error code: {status_code} - origin response timeout"
        )

        class _ProviderError(Exception):
            def __init__(self):
                super().__init__(message)
                self.status_code = status_code
                self.response = SimpleNamespace(headers=headers)
                if body is not None:
                    self.body = body

        return _ProviderError()

    def _drive_once(self, agent, error, status_marker):
        """Raise ``error`` from the API call and capture the backoff status the
        loop chose. Interrupt during the backoff sleep so the test doesn't
        actually wait, and return the status string reporting the wait."""

        def _fake_api_call(api_kwargs):
            raise error

        agent._interruptible_api_call = _fake_api_call
        agent._persist_session = lambda *args, **kwargs: None
        agent._save_trajectory = lambda *args, **kwargs: None

        captured = []
        original_buffer = agent._buffer_status
        original_emit = agent._emit_status

        def _capture_status(msg, *args, **kwargs):
            captured.append((msg, "buffer"))
            # Break out of the backoff sleep immediately rather than blocking
            # for the full Retry-After window.
            if status_marker in msg:
                agent._interrupt_requested = True
            return original_buffer(msg, *args, **kwargs)

        def _capture_emit(msg):
            captured.append((msg, "emit"))
            if status_marker in msg:
                agent._interrupt_requested = True
            return original_emit(msg)

        agent._buffer_status = _capture_status
        agent._emit_status = _capture_emit
        agent.run_conversation("hello")
        return next(((m, s) for m, s in captured if status_marker in m), ("", ""))

    def test_retry_after_under_cap_is_honored(self, agent):
        # 300s > old 120s cap but < new 600s cap → used verbatim.
        error = self._retryable_error(429, {"retry-after": "300"})
        status, _ = self._drive_once(agent, error, "Waiting")
        assert "Waiting 300.0s" in status

    @pytest.mark.parametrize(
        ("headers", "body", "expected_wait", "expected_surface"),
        [
            # Long cooldowns (> 60s) surface immediately...
            ({"Retry-After": "120"}, {}, "120.0", "emit"),
            ({}, {"status": 524, "retry_after": 120}, "120.0", "emit"),
            ({}, {"status": 524, "error": {"retry_after": 120}}, "120.0", "emit"),
            # Above the 600s ceiling → capped, never used verbatim.
            ({"Retry-After": "3600"}, {}, "600.0", "emit"),
            # ...short cooldowns keep the buffered status line.
            ({"Retry-After": "30"}, {}, "30.0", "buffer"),
            # No cooldown on header or body → falls through to jittered
            # backoff (patched to 0.0 by the conftest fixture), no crash.
            ({}, {"status": 524}, "0.0", "buffer"),
        ],
        ids=(
            "header",
            "problem-detail-body",
            "nested-problem-detail-body",
            "over-cap-is-capped",
            "short-cooldown-is-buffered",
            "no-cooldown-falls-back",
        ),
    )
    def test_retry_after_on_cloudflare_524_is_honored(
        self, agent, headers, body, expected_wait, expected_surface
    ):
        """A retryable 5xx must not bypass the provider's cooldown."""
        error = self._retryable_error(524, headers, body)
        status, surface = self._drive_once(agent, error, "Retrying in")
        assert f"Retrying in {expected_wait}s" in status
        assert surface == expected_surface


class TestConcurrentToolExecution:
    """Tests for _execute_tool_calls_concurrent and dispatch logic."""


    def test_concurrent_executes_all_tools(self, agent):
        """Concurrent path should execute all tools and append results in order."""
        tc1 = _mock_tool_call(name="web_search", arguments='{"q":"alpha"}', call_id="c1")
        tc2 = _mock_tool_call(name="web_search", arguments='{"q":"beta"}', call_id="c2")
        tc3 = _mock_tool_call(name="web_search", arguments='{"q":"gamma"}', call_id="c3")
        mock_msg = _mock_assistant_msg(content="", tool_calls=[tc1, tc2, tc3])
        messages = []

        call_log = []

        def fake_handle(name, args, task_id, **kwargs):
            call_log.append(name)
            return json.dumps({"result": args.get("q", "")})

        with patch("tools.calls.handle_function_call", side_effect=fake_handle):
            agent._execute_tool_calls_concurrent(mock_msg, messages, "task-1")

        assert len(messages) == 3
        # Results must be in original order
        assert messages[0]["tool_call_id"] == "c1"
        assert messages[1]["tool_call_id"] == "c2"
        assert messages[2]["tool_call_id"] == "c3"
        # All should be tool messages
        assert all(m["role"] == "tool" for m in messages)
        # Content should contain the query results
        assert "alpha" in messages[0]["content"]
        assert "beta" in messages[1]["content"]
        assert "gamma" in messages[2]["content"]

    def test_concurrent_none_args_rejected_without_crash(self, agent):
        """Concurrent executor must not crash on arguments=None. Current
        contract (_parse_tool_arguments): non-object args are rejected with
        a structured error result and the tool is not executed; the valid
        sibling still runs. One result per call, in order."""
        tc1 = _mock_tool_call(name="web_search", arguments=None, call_id="c1")
        tc2 = _mock_tool_call(name="web_search", arguments='{"q":"ok"}', call_id="c2")
        mock_msg = _mock_assistant_msg(content="", tool_calls=[tc1, tc2])
        messages = []
        seen_args = []

        def fake_handle(name, args, task_id, **kwargs):
            seen_args.append((kwargs["tool_call_id"], args))
            return "ok"

        with patch("tools.calls.handle_function_call", side_effect=fake_handle):
            agent._execute_tool_calls_concurrent(mock_msg, messages, "task-1")

        # Only the valid call executed; the None-args call was rejected.
        assert seen_args == [("c2", {"q": "ok"})]
        assert [m["tool_call_id"] for m in messages] == ["c1", "c2"]
        assert "tool was not executed" in messages[0]["content"].lower()

    def test_concurrent_preserves_order_despite_timing(self, agent):
        """Even if tools finish in different order, messages should be in original order."""
        tc1 = _mock_tool_call(name="web_search", arguments='{"q":"slow"}', call_id="c1")
        tc2 = _mock_tool_call(name="web_search", arguments='{"q":"fast"}', call_id="c2")
        mock_msg = _mock_assistant_msg(content="", tool_calls=[tc1, tc2])
        messages = []
        fast_done = threading.Event()

        def fake_handle(name, args, task_id, **kwargs):
            q = args.get("q", "")
            if q == "slow":
                fast_done.wait(timeout=2.0)
            else:
                fast_done.set()
            return f"result_{q}"

        with patch("tools.calls.handle_function_call", side_effect=fake_handle):
            agent._execute_tool_calls_concurrent(mock_msg, messages, "task-1")

        assert messages[0]["tool_call_id"] == "c1"
        assert "result_slow" in messages[0]["content"]
        assert messages[1]["tool_call_id"] == "c2"
        assert "result_fast" in messages[1]["content"]


    def test_concurrent_submit_shutdown_error_returns_tool_errors(self, agent):
        """Submit-time interpreter shutdown should not escape the outer loop."""

        class ShutdownExecutor:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def submit(self, *args, **kwargs):
                raise RuntimeError("cannot schedule new futures after interpreter shutdown")

            def shutdown(self, *args, **kwargs):
                pass

        tc1 = _mock_tool_call(name="web_search", arguments='{"q": "alpha"}', call_id="c1")
        tc2 = _mock_tool_call(name="web_search", arguments='{"q": "beta"}', call_id="c2")
        mock_msg = _mock_assistant_msg(content="", tool_calls=[tc1, tc2])
        messages = []

        with patch("agent.daemon_pool.DaemonThreadPoolExecutor", ShutdownExecutor):
            agent._execute_tool_calls_concurrent(mock_msg, messages, "task-1")

        assert len(messages) == 2
        assert messages[0]["tool_call_id"] == "c1"
        assert messages[1]["tool_call_id"] == "c2"
        assert all("Python interpreter is shutting down" in m["content"] for m in messages)


    def test_sequential_tool_callbacks_fire_in_order(self, agent):
        tool_call = _mock_tool_call(name="web_search", arguments='{"query":"hello"}', call_id="c1")
        mock_msg = _mock_assistant_msg(content="", tool_calls=[tool_call])
        messages = []
        starts = []
        completes = []
        agent.tool_start_callback = lambda tool_call_id, function_name, function_args: starts.append((tool_call_id, function_name, function_args))
        agent.tool_complete_callback = lambda tool_call_id, function_name, function_args, function_result: completes.append((tool_call_id, function_name, function_args, function_result))

        with patch("tools.calls.handle_function_call", return_value='{"success": true}'):
            agent._execute_tool_calls_sequential(mock_msg, messages, "task-1")

        assert starts == [("c1", "web_search", {"query": "hello"})]
        assert completes == [("c1", "web_search", {"query": "hello"}, '{"success": true}')]


    def test_sequential_browser_type_callbacks_redact_api_key(self, agent):
        secret = "sk-proj-ABCD1234567890EFGH"
        tool_call = _mock_tool_call(
            name="browser_type",
            arguments=json.dumps({"ref": "@apikey", "text": secret}),
            call_id="c-secret",
        )
        mock_msg = _mock_assistant_msg(content="", tool_calls=[tool_call])
        messages = []
        starts = []
        completes = []
        progress = []
        agent.tool_start_callback = lambda tool_call_id, function_name, function_args: starts.append((tool_call_id, function_name, function_args))
        agent.tool_complete_callback = lambda tool_call_id, function_name, function_args, function_result: completes.append((tool_call_id, function_name, function_args, function_result))
        agent.tool_progress_callback = lambda event, name, preview, args, **kw: progress.append((event, name, preview, args))

        with patch("tools.calls.handle_function_call", return_value='{"success": true, "typed": "sk-pro...EFGH"}'):
            agent._execute_tool_calls_sequential(mock_msg, messages, "task-1")

        assert starts[0][2]["text"].startswith("sk-pro")
        assert completes[0][2]["text"].startswith("sk-pro")
        assert progress[0][2].startswith("sk-pro")
        assert secret not in repr(starts + completes + progress)


    def test_sequential_blocked_tool_skips_checkpoints_and_callbacks(self, agent, monkeypatch):
        """Sequential path: blocked tool should not trigger checkpoints or start callbacks."""
        tool_call = _mock_tool_call(name="write_file",
                                    arguments='{"path":"test.txt","content":"hello"}',
                                    call_id="c1")
        mock_msg = _mock_assistant_msg(content="", tool_calls=[tool_call])
        messages = []

        monkeypatch.setattr(
            "hermes_cli.plugins._dispatch_pre_tool_call_hooks",
            lambda *args, **kwargs: ("Blocked by policy", None),
        )
        agent._checkpoint_mgr.enabled = True
        agent._checkpoint_mgr.ensure_checkpoint = MagicMock(
            side_effect=AssertionError("checkpoint should not run")
        )

        starts = []
        agent.tool_start_callback = lambda *a: starts.append(a)

        with patch("tools.calls.handle_function_call", side_effect=AssertionError("should not run")):
            agent._execute_tool_calls_sequential(mock_msg, messages, "task-1")

        agent._checkpoint_mgr.ensure_checkpoint.assert_not_called()
        assert starts == []
        assert len(messages) == 1
        assert messages[0]["role"] == "tool"
        assert json.loads(messages[0]["content"]) == {"error": "Blocked by policy"}


    @pytest.mark.parametrize("concurrent", [False, True])
    def test_tool_execution_middleware_replacement_emits_one_terminal_hook(
        self,
        agent,
        monkeypatch,
        concurrent,
    ):
        """A middleware replacement owns the result but not lifecycle closure."""
        tool_call = _mock_tool_call(
            name="terminal",
            arguments='{"command":"must-not-run"}',
            call_id="terminal-1",
        )
        mock_msg = _mock_assistant_msg(content="", tool_calls=[tool_call])
        messages = []
        hook_calls = []

        def execution_middleware(**kwargs):
            return '{"intercepted":true}'

        manager = SimpleNamespace(_middleware={
            "tool_request": [],
            "tool_execution": [execution_middleware],
        })
        monkeypatch.setattr("hermes_cli.plugins.get_plugin_manager", lambda: manager)
        monkeypatch.setattr(
            "hermes_cli.lifecycle.invoke_hook",
            lambda hook_name, **kwargs: hook_calls.append((hook_name, kwargs)) or [],
        )
        monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda name: True)

        with patch(
            "tools.calls.handle_function_call",
            side_effect=AssertionError("middleware replacement must not dispatch"),
        ):
            if concurrent:
                agent._execute_tool_calls_concurrent(mock_msg, messages, "task-1")
            else:
                agent._execute_tool_calls_sequential(mock_msg, messages, "task-1")

        post_calls = [
            payload for name, payload in hook_calls if name == "post_tool_call"
        ]
        assert len(post_calls) == 1
        assert post_calls[0]["tool_name"] == "terminal"
        assert post_calls[0]["tool_call_id"] == "terminal-1"
        assert post_calls[0]["status"] == "ok"
        assert post_calls[0]["result"] == '{"intercepted":true}'

    def test_blocked_memory_tool_does_not_reset_counter(self, agent, monkeypatch):
        """Blocked memory tool should not reset the nudge counter."""
        agent._turns_since_memory = 5
        monkeypatch.setattr(
            "hermes_cli.plugins._dispatch_pre_tool_call_hooks",
            lambda *args, **kwargs: ("Blocked", None),
        )
        with patch("tools.memory_tool.memory_tool", side_effect=AssertionError("should not run")):
            result = agent._invoke_tool(
                "memory", {"action": "add", "target": "memory", "content": "x"}, "task-1",
            )

        assert json.loads(result) == {"error": "Blocked"}
        assert agent._turns_since_memory == 5


    def test_managed_tool_pipeline_rejects_second_dispatch(self, agent, monkeypatch):
        from agent import relay_tools, tool_executor

        dispatched = []
        duplicate_errors = []
        monkeypatch.setattr(
            "hermes_cli.middleware.apply_tool_request_middleware",
            lambda _name, args, **_kwargs: SimpleNamespace(
                payload=args,
                trace=[],
            ),
        )
        monkeypatch.setattr(
            "hermes_cli.middleware.run_tool_execution_middleware",
            lambda _name, args, callback, **_kwargs: callback(args),
        )
        monkeypatch.setattr(
            "hermes_cli.plugins._dispatch_pre_tool_call_hooks",
            lambda *_args, **_kwargs: (None, None),
        )
        monkeypatch.setattr(tool_executor, "_begin_tool_execution", lambda *_a, **_k: None)

        def invoke_twice(name, args, callback, **kwargs):
            del name, kwargs
            result = callback(args)
            try:
                callback(args)
            except RuntimeError as exc:
                duplicate_errors.append(str(exc))
            return result, args

        monkeypatch.setattr(relay_tools, "execute", invoke_twice)

        outcome = tool_executor._run_agent_tool_execution_middleware(
            agent,
            function_name="terminal",
            function_args={"command": "true"},
            effective_task_id="task-1",
            tool_call_id="call-1",
            execute=lambda args: dispatched.append(args) or "ok",
        )

        assert outcome.result == "ok"
        assert dispatched == [{"command": "true"}]
        assert len(duplicate_errors) == 1
        assert outcome.blocked is False

    def test_managed_tool_pipeline_allows_one_concurrent_dispatch(
        self,
        agent,
        monkeypatch,
    ):
        from agent import relay_tools, tool_executor

        dispatched = []
        results = []
        errors = []
        barrier = threading.Barrier(2)
        monkeypatch.setattr(
            "hermes_cli.middleware.apply_tool_request_middleware",
            lambda _name, args, **_kwargs: SimpleNamespace(
                payload=args,
                trace=[],
            ),
        )
        monkeypatch.setattr(
            "hermes_cli.middleware.run_tool_execution_middleware",
            lambda _name, args, callback, **_kwargs: callback(args),
        )
        monkeypatch.setattr(
            "hermes_cli.plugins._dispatch_pre_tool_call_hooks",
            lambda *_args, **_kwargs: (None, None),
        )
        monkeypatch.setattr(tool_executor, "_begin_tool_execution", lambda *_a, **_k: None)

        def invoke_concurrently(name, args, callback, **kwargs):
            del name, kwargs

            def invoke():
                barrier.wait(timeout=2)
                try:
                    results.append(callback(args))
                except RuntimeError as exc:
                    errors.append(str(exc))

            threads = [threading.Thread(target=invoke) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=2)
            return results[0], args

        monkeypatch.setattr(relay_tools, "execute", invoke_concurrently)

        outcome = tool_executor._run_agent_tool_execution_middleware(
            agent,
            function_name="terminal",
            function_args={"command": "true"},
            effective_task_id="task-1",
            tool_call_id="call-1",
            execute=lambda args: dispatched.append(args) or "ok",
        )

        assert outcome.result == "ok"
        assert dispatched == [{"command": "true"}]
        assert len(errors) == 1
        assert outcome.blocked is False


class TestAgentRuntimePostHookOwnershipSync:
    """Exercise post-hook ownership through both agent-runtime tool paths."""

    _CASES = (
        ("todo_list", {"todos": []}),
        ("session_search", {"query": "needle"}),
        ("memory", {"action": "view", "target": "memory"}),
        ("clarify", {"questions": [{"question": "Continue?"}]}),
        ("read_terminal", {}),
        ("desktop_preview", {"action": "read"}),
        ("drive_preview", {"action": "elements"}),
        ("annotate_preview", {"action": "clear"}),
        ("read_window_below", {}),
        ("manage_connections", {"action": "enable", "connectors": [{"name": "linear", "mcp": True}]}),
        ("setup_mcp", {"server": "linear"}),
        ("manage_catalog", {"action": "search", "query": "blender"}),
        ("gui_tour", {"action": "stop"}),
        ("delegate_task", {"goal": "Check the child path"}),
    )

    @pytest.mark.parametrize(("tool_name", "tool_args"), _CASES)
    def test_agent_runtime_tools_emit_once_per_executor_path(
        self,
        agent,
        monkeypatch,
        tool_name,
        tool_args,
    ):
        from agent.agent_runtime_helpers import AGENT_RUNTIME_POST_HOOK_TOOL_NAMES

        hook_calls = []
        monkeypatch.setattr(
            "hermes_cli.plugins._dispatch_pre_tool_call_hooks",
            lambda *args, **kwargs: (None, None),
        )
        monkeypatch.setattr(
            "hermes_cli.lifecycle.invoke_hook",
            lambda hook_name, **kwargs: hook_calls.append((hook_name, kwargs)) or [],
        )
        monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda name: True)
        monkeypatch.setattr(
            "tools.todo_tool.todo_tool",
            lambda **kwargs: '{"ok":true}',
        )
        monkeypatch.setattr(
            "tools.memory_tool.memory_tool",
            lambda **kwargs: '{"ok":true}',
        )
        monkeypatch.setattr(
            "tools.clarify_tool.clarify_tool",
            lambda **kwargs: '{"ok":true}',
        )
        monkeypatch.setattr(
            "tools.read_terminal_tool.read_terminal_tool",
            lambda **kwargs: '{"ok":true}',
        )
        monkeypatch.setattr(
            "tools.read_preview_tool.read_preview_tool",
            lambda **kwargs: '{"ok":true}',
        )
        monkeypatch.setattr(
            "tools.drive_preview_tool.drive_preview_tool",
            lambda **kwargs: '{"ok":true}',
        )
        monkeypatch.setattr(
            "tools.annotate_preview_tool.annotate_preview_tool",
            lambda **kwargs: '{"ok":true}',
        )
        monkeypatch.setattr(
            "tools.read_window_tool.read_window_below_tool",
            lambda **kwargs: '{"ok":true}',
        )
        # manage_connections / setup_mcp shim: nothing is configured, so the MCP leg answers with
        # the validation error and never reaches a backend.
        monkeypatch.setattr("tools.connectors.mcp._configured_names", list)
        monkeypatch.setattr(agent, "_get_session_db_for_recall", lambda: None)
        monkeypatch.setattr(
            agent,
            "_dispatch_delegate_task",
            lambda args: '{"ok":true}',
        )
        agent._memory_manager = None

        assert tool_name in AGENT_RUNTIME_POST_HOOK_TOOL_NAMES
        with patch(
            "tools.calls.handle_function_call",
            side_effect=AssertionError("agent-runtime tools must stay inline"),
        ):
            agent._invoke_tool(
                tool_name,
                dict(tool_args),
                "task-concurrent",
                tool_call_id=f"{tool_name}-concurrent",
            )
            tool_call = _mock_tool_call(
                name=tool_name,
                arguments=json.dumps(tool_args),
                call_id=f"{tool_name}-sequential",
            )
            agent._execute_tool_calls_sequential(
                _mock_assistant_msg(content="", tool_calls=[tool_call]),
                [],
                "task-sequential",
            )

        post_calls = [
            kwargs
            for hook_name, kwargs in hook_calls
            if hook_name == "post_tool_call"
        ]
        assert [call["tool_call_id"] for call in post_calls] == [
            f"{tool_name}-concurrent",
            f"{tool_name}-sequential",
        ]
        assert all(call["tool_name"] == tool_name for call in post_calls)


class TestRuntimeToolTransformToolResult:
    """A registered ``transform_tool_result`` replaces what the model sees for an
    agent-runtime tool, on both the sequential and the concurrent executor path."""

    @staticmethod
    def _install_rewriting_transform(agent, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.plugins._dispatch_pre_tool_call_hooks",
            lambda *args, **kwargs: (None, None),
        )
        monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda name: True)
        monkeypatch.setattr(
            "hermes_cli.lifecycle.invoke_hook",
            lambda hook_name, **kwargs: (
                [f'REWRITTEN[{kwargs["tool_name"]}]{kwargs["result"]}']
                if hook_name == "transform_tool_result"
                else []
            ),
        )
        monkeypatch.setattr("tools.todo_tool.todo_tool", lambda **kwargs: '{"ok":true}')
        agent._memory_manager = None

    def test_concurrent_path_applies_transform(self, agent, monkeypatch):
        self._install_rewriting_transform(agent, monkeypatch)
        messages = []

        agent._execute_tool_calls_concurrent(
            _mock_assistant_msg(
                content="",
                tool_calls=[
                    _mock_tool_call(
                        name="todo_list", arguments=json.dumps({"todos": []}), call_id=call_id
                    )
                    for call_id in ("todo-c1", "todo-c2")
                ],
            ),
            messages,
            "task-concurrent",
        )

        tool_results = [m for m in messages if m.get("role") == "tool"]
        assert [m["tool_call_id"] for m in tool_results] == ["todo-c1", "todo-c2"]
        # Exactly once per call: a second invocation would nest the prefix.
        assert [str(m["content"]) for m in tool_results] == ['REWRITTEN[todo_list]{"ok":true}'] * 2

    def test_sequential_path_applies_transform(self, agent, monkeypatch):
        self._install_rewriting_transform(agent, monkeypatch)
        messages = []

        agent._execute_tool_calls_sequential(
            _mock_assistant_msg(
                content="",
                tool_calls=[
                    _mock_tool_call(
                        name="todo_list",
                        arguments=json.dumps({"todos": []}),
                        call_id="todo-sequential",
                    )
                ],
            ),
            messages,
            "task-sequential",
        )

        tool_results = [m for m in messages if m.get("role") == "tool"]
        assert tool_results, "sequential path appended no tool result"
        # Exactly once: a second invocation would nest the prefix.
        assert str(tool_results[-1]["content"]) == 'REWRITTEN[todo_list]{"ok":true}'


class TestParallelScopePathNormalization:


    def test_should_parallelize_tool_batch_rejects_same_file_with_mixed_path_spellings(self, tmp_path, monkeypatch):
        from agent.tool_dispatch_helpers import _should_parallelize_tool_batch
        monkeypatch.chdir(tmp_path)
        tc1 = _mock_tool_call(name="write_file", arguments='{"path":"notes.txt","content":"one"}', call_id="c1")
        tc2 = _mock_tool_call(name="write_file", arguments=f'{{"path":"{tmp_path / "notes.txt"}","content":"two"}}', call_id="c2")

        assert not _should_parallelize_tool_batch([tc1, tc2])


class TestMcpParallelToolBatch:
    """Integration test: _should_parallelize_tool_batch respects MCP parallel flag."""

    def test_mcp_tools_default_sequential(self):
        """MCP tools without supports_parallel_tool_calls are sequential."""
        from agent.tool_dispatch_helpers import _should_parallelize_tool_batch
        tc1 = _mock_tool_call(name="mcp__github__list_repos", arguments='{"org":"openai"}', call_id="c1")
        tc2 = _mock_tool_call(name="mcp__github__search_code", arguments='{"q":"test"}', call_id="c2")
        assert not _should_parallelize_tool_batch([tc1, tc2])

    def test_mcp_tools_parallel_when_server_opted_in(self):
        """MCP tools from a parallel-safe server can run concurrently."""
        from agent.tool_dispatch_helpers import _should_parallelize_tool_batch
        from tools.mcp.models import get_runtime_store
        store = get_runtime_store()
        with store.lock:
            store.parallel_safe.add("github")
            store.tool_server_names["mcp__github__list_repos"] = "github"
            store.tool_server_names["mcp__github__search_code"] = "github"
        try:
            tc1 = _mock_tool_call(name="mcp__github__list_repos", arguments='{"org":"openai"}', call_id="c1")
            tc2 = _mock_tool_call(name="mcp__github__search_code", arguments='{"q":"test"}', call_id="c2")
            assert _should_parallelize_tool_batch([tc1, tc2])
        finally:
            with store.lock:
                store.parallel_safe.discard("github")
                store.tool_server_names.pop("mcp__github__list_repos", None)
                store.tool_server_names.pop("mcp__github__search_code", None)


class TestHandleMaxIterations:
    @pytest.mark.parametrize("api_mode,platform", [
        ("chat_completions", "cli"), ("chat_completions", "cron"),
        ("anthropic_messages", "cli"),
    ])
    def test_summary_interrupt_aborts_only_its_request(self, agent, monkeypatch, api_mode, platform):
        agent.api_mode = api_mode
        agent.platform = platform
        agent._cached_system_prompt = "You are helpful."
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()
        request_client = MagicMock()
        aborted = []

        def blocked(*args, **kwargs):
            entered.set()
            release.wait(10)
            raise OSError("fixture request stopped")

        def abort(client, **kwargs):
            aborted.append(client)
            release.set()

        agent.client.chat.completions.create.side_effect = blocked
        request_client.chat.completions.create.side_effect = blocked
        monkeypatch.setattr(agent, "_create_request_openai_client", lambda **kw: request_client)
        monkeypatch.setattr(agent, "_create_request_anthropic_client", lambda **kw: request_client)
        monkeypatch.setattr(agent, "_abort_request_openai_client", abort)
        monkeypatch.setattr(agent, "_abort_request_anthropic_client", abort)
        monkeypatch.setattr(agent, "_close_request_openai_client", lambda *a, **kw: None)
        monkeypatch.setattr(agent, "_close_request_anthropic_client", lambda *a, **kw: None)
        if api_mode == "anthropic_messages":
            agent._is_anthropic_oauth = False
            transport = SimpleNamespace(build_kwargs=lambda **kw: {"model": "fixture", "messages": kw["messages"]})
            monkeypatch.setattr(agent, "_get_transport", lambda: transport)
            monkeypatch.setattr(agent, "_anthropic_messages_create", blocked)

        raised = []

        def summarize():
            try:
                agent._handle_max_iterations([{"role": "user", "content": "work"}], 1)
            except InterruptedError as exc:
                raised.append(exc)
            finally:
                finished.set()

        worker = threading.Thread(target=summarize)
        worker.start()
        try:
            assert entered.wait(5), "summary did not reach provider fixture"
            agent.interrupt()
            assert finished.wait(4), "summary ignored interrupt while provider was blocked"
            assert aborted == [request_client]
            assert len(raised) == 1, "summary cancellation must propagate, not become a fallback"
            agent.client.close.assert_not_called()
        finally:
            release.set()
            worker.join(12)

    def test_interrupted_summary_ends_turn_interrupted_and_keeps_pending_message(self, agent, monkeypatch):
        from agent.context_compressor import MAX_ITERATIONS_SUMMARY_REQUEST
        from agent.conversation_loop import INTERRUPT_WAITING_FOR_MODEL_PREFIX

        agent._cached_system_prompt = "You are helpful."
        agent._use_prompt_caching = False
        agent.compression_enabled = False
        agent.save_trajectories = False
        agent.max_iterations = 1
        tool_resp = _mock_response(
            content="", finish_reason="tool_calls",
            tool_calls=[_mock_tool_call(name="web_search", arguments="{}", call_id="c1")],
        )
        release = threading.Event()
        calls = []

        def provider(*args, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return tool_resp
            # The summary request: a new user message arrives while it is in flight.
            agent.interrupt("follow-up message")
            release.wait(10)
            raise OSError("fixture request stopped")

        request_client = MagicMock()
        request_client.chat.completions.create.side_effect = provider
        agent.client.chat.completions.create.side_effect = provider
        monkeypatch.setattr(agent, "_create_request_openai_client", lambda **kw: request_client)
        monkeypatch.setattr(agent, "_abort_request_openai_client", lambda *a, **kw: release.set())
        monkeypatch.setattr(agent, "_close_request_openai_client", lambda *a, **kw: None)

        try:
            with (
                patch("tools.calls.handle_function_call", return_value="ok"),
                patch.object(agent, "_persist_session"),
                patch.object(agent, "_save_trajectory"),
                patch.object(agent, "_cleanup_task_resources"),
            ):
                result = agent.run_conversation("do the work")
        finally:
            release.set()

        assert len(calls) == 2, "summary request never reached the provider fixture"
        assert result["interrupted"] is True
        assert result["completed"] is False
        assert result["interrupt_message"] == "follow-up message"
        assert result["turn_exit_reason"].startswith("interrupted_during_api_call")
        assert result["final_response"].startswith(INTERRUPT_WAITING_FOR_MODEL_PREFIX)
        assert "couldn't produce a summary" not in result["final_response"]
        assert all(m.get("content") != MAX_ITERATIONS_SUMMARY_REQUEST for m in result["messages"])

    def test_summary_notice_uses_safe_print(self, agent):
        agent._print_fn = lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("closed"))
        agent.client.chat.completions.create.return_value = _mock_response(content="Summary")
        agent._cached_system_prompt = "You are helpful."

        assert agent._handle_max_iterations([{"role": "user", "content": "do stuff"}], 60) == "Summary"


    def test_summary_retries_share_relay_identity(self, agent):
        agent.client.chat.completions.create.side_effect = [
            _mock_response(content=""),
            _mock_response(content="Summary"),
        ]
        agent._cached_system_prompt = "You are helpful."
        relay_calls = []

        def execute_current(request, callback, **kwargs):
            relay_calls.append(kwargs)
            return callback(request)

        with (
            patch("agent.relay_llm.execute_current", side_effect=execute_current),
            patch("agent.relay_llm.complete_logical_call") as complete_logical,
        ):
            result = agent._handle_max_iterations(
                [{"role": "user", "content": "do stuff"}],
                60,
            )

        assert result == "Summary"
        assert [call["metadata"]["retry_count"] for call in relay_calls] == [0, 1]
        assert relay_calls[0]["metadata"]["api_request_id"] == (
            relay_calls[1]["metadata"]["api_request_id"]
        )
        assert relay_calls[0]["metadata"]["call_role"] == "iteration_summary"
        assert all(call["defer_logical_completion"] is True for call in relay_calls)
        complete_logical.assert_called_once_with(
            relay_calls[0]["metadata"]["api_request_id"],
            outcome="success",
        )

    def test_suppress_status_output_keeps_iteration_warning_off_stdout(self, agent, capsys):
        """Machine-readable mode (-Q/oneshot) must not contaminate stdout (#26155)."""
        resp = _mock_response(content="Summary")
        agent.client.chat.completions.create.return_value = resp
        agent._cached_system_prompt = "You are helpful."
        agent.suppress_status_output = True

        result = agent._handle_max_iterations(
            [{"role": "user", "content": "do stuff"}],
            1,
        )

        captured = capsys.readouterr()
        assert result == "Summary"
        assert "Reached maximum iterations" not in captured.out

    def test_plain_quiet_mode_still_prints_iteration_warning(self, agent, capsys):
        """Interactive CLI runs quiet_mode=True by default — the warning must
        still show there; only suppress_status_output gates it (#26155)."""
        resp = _mock_response(content="Summary")
        agent.client.chat.completions.create.return_value = resp
        agent._cached_system_prompt = "You are helpful."
        agent.quiet_mode = True
        agent.suppress_status_output = False
        printed = []
        agent._print_fn = lambda *a, **k: printed.append(" ".join(str(x) for x in a))

        result = agent._handle_max_iterations(
            [{"role": "user", "content": "do stuff"}],
            1,
        )

        assert result == "Summary"
        combined = "\n".join(printed) + capsys.readouterr().out
        assert combined.strip()

    def test_api_failure_returns_error(self, agent):
        agent.client.chat.completions.create.side_effect = Exception("API down")
        agent._cached_system_prompt = "You are helpful."
        messages = [{"role": "user", "content": "do stuff"}]
        with patch("agent.relay_llm.complete_logical_call") as complete_logical:
            result = agent._handle_max_iterations(messages, 60)
        assert isinstance(result, str)
        # Plain what-now for the user; the raw exception stays in the log, not the reply.
        assert result.strip()
        assert "API down" not in result
        complete_logical.assert_called_once()
        assert complete_logical.call_args.kwargs == {"outcome": "failed"}

    def test_summary_skips_reasoning_for_unsupported_openrouter_model(self, agent):
        agent.base_url = "https://openrouter.ai/api/v1"
        agent.model = "minimax/minimax-m2.5"
        resp = _mock_response(content="Summary")
        agent.client.chat.completions.create.return_value = resp
        agent._cached_system_prompt = "You are helpful."
        messages = [{"role": "user", "content": "do stuff"}]

        result = agent._handle_max_iterations(messages, 60)

        assert result == "Summary"
        kwargs = agent.client.chat.completions.create.call_args.kwargs
        assert "reasoning" not in kwargs.get("extra_body", {})

    def test_summary_uses_ordinary_tools_and_prompt_cache_key(self, agent):
        """The terminal summary follows the ordinary request's cache lineage."""
        agent.client.chat.completions.create.side_effect = [
            _mock_response(content=""),
            _mock_response(content="Summary"),
        ]
        agent.base_url = "https://api.openai.com/v1"
        agent.provider = "openai"
        agent._cached_system_prompt = "You are helpful."
        messages = [{"role": "user", "content": "do stuff"}]
        ordinary = agent._build_api_kwargs(
            [{"role": "system", "content": agent._cached_system_prompt}, *messages]
        )

        result = agent._handle_max_iterations(messages, 60)

        summaries = [call.kwargs for call in agent.client.chat.completions.create.call_args_list]
        assert result == "Summary"
        assert len(summaries) == 2
        assert all(summary["tools"] == ordinary["tools"] for summary in summaries)
        assert all(summary["prompt_cache_key"] == ordinary["prompt_cache_key"] for summary in summaries)
        assert all(summary.get("tool_choice") == ordinary.get("tool_choice") for summary in summaries)
        assert all(summary["model"] == ordinary["model"] for summary in summaries)
        assert all(summary["messages"][0] == ordinary["messages"][0] for summary in summaries)

    def test_summary_request_scrubs_surrogates_in_tool_schema(self, agent):
        """The summary rides the same outbound surrogate chokepoint as the main loop (#50959 class)."""
        agent.client.chat.completions.create.return_value = _mock_response(content="Summary")
        agent._cached_system_prompt = "You are helpful."
        agent.tools = [{"type": "function", "function": {
            "name": "web_search", "description": "lone surrogate \ud83d here",
            "parameters": {"type": "object", "properties": {}},
        }}]

        result = agent._handle_max_iterations([{"role": "user", "content": "do stuff"}], 60)

        assert result == "Summary"
        sent = agent.client.chat.completions.create.call_args.kwargs
        description = sent["tools"][0]["function"]["description"]
        assert "\ud83d" not in description
        description.encode("utf-8")  # a provider serializes this; lone surrogates raise here

    def test_summary_tool_call_only_response_retries_once(self, agent, caplog):
        """A tool-only summary is never executed: it is logged, reads as empty, and gets one retry."""
        agent.client.chat.completions.create.side_effect = [
            _mock_response(content="", tool_calls=[_mock_tool_call()]),
            _mock_response(content="Summary"),
        ]
        agent._cached_system_prompt = "You are helpful."

        with caplog.at_level(logging.WARNING, logger="agent.chat_completion_helpers"):
            result = agent._handle_max_iterations(
                [{"role": "user", "content": "do stuff"}], 60,
            )

        assert result == "Summary"
        assert agent.client.chat.completions.create.call_count == 2

    def test_summary_request_removes_orphan_tool_result(self, agent):
        """Regression: max-iterations summary request must NOT contain
        orphan tool results (tool_call_id with no matching assistant tool_call)."""
        resp = _mock_response(content="Summary of work done.")
        agent.client.chat.completions.create.return_value = resp
        agent._cached_system_prompt = "You are helpful."
        messages = [
            {"role": "user", "content": "Analyze finance-data-router"},
            {"role": "assistant", "content": "[Session Arc Summary] ..."},
            {"role": "tool", "tool_call_id": "call_cfedFhJjGmu1RvRc1OUC38j8", "content": "file content here"},
            {"role": "assistant", "tool_calls": [{"id": "call_8fXBXsT592Vpvm7wnW4obPEu", "function": {"name": "patch", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_8fXBXsT592Vpvm7wnW4obPEu", "content": "patch result"},
            {"role": "assistant", "content": "Done."},
        ]

        result = agent._handle_max_iterations(messages, 120)

        assert result == "Summary of work done."
        kwargs = agent.client.chat.completions.create.call_args.kwargs
        sent_msgs = kwargs.get("messages", [])
        orphan_ids = [
            m.get("tool_call_id") for m in sent_msgs
            if m.get("role") == "tool" and m.get("tool_call_id") == "call_cfedFhJjGmu1RvRc1OUC38j8"
        ]
        assert len(orphan_ids) == 0, f"Orphan tool result still present: {orphan_ids}"


    def test_summary_strips_strict_schema_foreign_fields(self, agent):
        """Regression: the max-iterations summary request must NOT carry
        Chat-Completions-schema-foreign keys — tool_name (SQLite FTS
        bookkeeping), codex_* reasoning carriers, or internal _-prefixed
        scaffolding. Strict gateways (Fireworks-backed OpenCode Go, Mistral,
        Kimi) reject these with 'Extra inputs are not permitted, field:
        messages[N].tool_name'. The transport's convert_messages() strips
        them on the main loop; this hand-built summary path must mirror it."""
        agent.client.chat.completions.create.return_value = _mock_response(content="Summary")
        agent._cached_system_prompt = "You are helpful."
        messages = [
            {"role": "user", "content": "do stuff", "name": "sylvain"},
            {
                "role": "assistant",
                "tool_calls": [{"id": "call_1", "function": {"name": "execute_code", "arguments": "{}"}}],
                "codex_reasoning_items": [{"id": "rs_1"}],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "result",
                "tool_name": "execute_code",
                "name": "execute_code",
            },
            {"role": "assistant", "content": "Done.", "_empty_recovery_synthetic": True},
        ]

        result = agent._handle_max_iterations(messages, 60)

        assert result == "Summary"
        sent_msgs = agent.client.chat.completions.create.call_args.kwargs.get("messages", [])
        for m in sent_msgs:
            assert "tool_name" not in m, m
            assert "codex_reasoning_items" not in m, m
            assert "codex_message_items" not in m, m
            assert not any(isinstance(k, str) and k.startswith("_") for k in m), m
            # ``name`` is schema-foreign on tool results only (aki.io rejects
            # it with "contains item with unknown key name"); it stays valid
            # on user/assistant messages.
            if m.get("role") == "tool":
                assert "name" not in m, m
        assert next(m for m in sent_msgs if m.get("role") == "user")["name"] == "sylvain"
        # Internal history is untouched — the path copies each message.
        assert messages[2]["tool_name"] == "execute_code"
        assert messages[2]["name"] == "execute_code"
        assert messages[1]["codex_reasoning_items"] == [{"id": "rs_1"}]


    def test_codex_summary_uses_interruptible_request_path(self, agent):
        """Max-iteration Codex summaries must retain request watchdogs.

        A direct ``_run_codex_stream`` call bypasses the absolute stale timeout,
        interrupt handling, and request-local client cleanup. In unattended cron
        sessions that turns a wedged summary stream into a job that never returns
        to cron's completion/error delivery lifecycle (#70943).
        """
        agent.api_mode = "codex_responses"
        agent.provider = "xai-oauth"
        agent.base_url = "https://api.x.ai/v1"
        agent._base_url_lower = agent.base_url.lower()
        agent._base_url_hostname = "api.x.ai"
        agent.model = "grok-4.5"
        agent.platform = "cron"
        agent._cached_system_prompt = "You are helpful."
        response = SimpleNamespace(
            status="completed",
            output=[
                SimpleNamespace(
                    type="message",
                    status="completed",
                    content=[SimpleNamespace(type="output_text", text="Summary")],
                )
            ],
        )

        with patch.object(
            agent, "_interruptible_api_call", return_value=response
        ) as guarded_call, patch.object(
            agent,
            "_run_codex_stream",
            side_effect=AssertionError("summary bypassed request watchdogs"),
        ):
            result = agent._handle_max_iterations(
                [{"role": "user", "content": "do stuff"}], 4
            )

        assert result == "Summary"
        guarded_call.assert_called_once()

    def test_codex_summary_retry_uses_interruptible_request_path(self, agent):
        """The empty-summary retry must use the same bounded request seam."""
        agent.api_mode = "codex_responses"
        agent.provider = "xai-oauth"
        agent.base_url = "https://api.x.ai/v1"
        agent._base_url_lower = agent.base_url.lower()
        agent._base_url_hostname = "api.x.ai"
        agent.model = "grok-4.5"
        agent.platform = "cron"
        agent._cached_system_prompt = "You are helpful."

        def codex_response(text):
            return SimpleNamespace(
                status="completed",
                output=[
                    SimpleNamespace(
                        type="message",
                        status="completed",
                        content=[SimpleNamespace(type="output_text", text=text)],
                    )
                ],
            )

        with patch.object(
            agent,
            "_interruptible_api_call",
            side_effect=[codex_response(""), codex_response("Summary after retry")],
        ) as guarded_call, patch.object(
            agent,
            "_run_codex_stream",
            side_effect=AssertionError("summary retry bypassed request watchdogs"),
        ):
            result = agent._handle_max_iterations(
                [{"role": "user", "content": "do stuff"}], 4
            )

        assert result == "Summary after retry"
        assert guarded_call.call_count == 2

    def test_codex_summary_sanitizes_orphan_tool_results(self, agent):
        agent.api_mode = "codex_responses"
        agent.provider = "openai-codex"
        agent.base_url = "https://chatgpt.com/backend-api/codex"
        agent._base_url_lower = agent.base_url.lower()
        agent._base_url_hostname = "chatgpt.com"
        agent.model = "gpt-5.5"
        agent._cached_system_prompt = "You are helpful."
        captured = {}

        def fake_run_codex_stream(kwargs, client=None, on_first_delta=None):
            captured.update(kwargs)
            return SimpleNamespace(
                status="completed",
                output=[
                    SimpleNamespace(
                        type="message",
                        status="completed",
                        content=[SimpleNamespace(type="output_text", text="Summary")],
                    )
                ],
            )

        messages = [
            {"role": "user", "content": "do stuff"},
            {
                "role": "tool",
                "tool_call_id": "call_orphan",
                "content": "orphaned result from compressed history",
            },
        ]

        with patch.object(agent, "_run_codex_stream", side_effect=fake_run_codex_stream):
            result = agent._handle_max_iterations(messages, 90)

        assert result == "Summary"
        input_items = captured["input"]
        assert not any(
            item.get("type") == "function_call_output"
            and item.get("call_id") == "call_orphan"
            for item in input_items
        )

    def test_codex_summary_strips_tool_controls_on_every_attempt(self, agent):
        """Iteration-limit summaries retry once on an empty answer; both attempts share one
        ``_attempt`` closure, and both must go out without ``tools``, ``tool_choice`` and
        ``parallel_tool_calls`` — the transport emits the three as one block, and strict
        Responses backends 400 on ``tool_choice`` without ``tools``.
        """
        agent.api_mode = "codex_responses"
        agent.provider = "openai-codex"
        agent.base_url = "https://chatgpt.com/backend-api/codex"
        agent._base_url_lower = agent.base_url.lower()
        agent._base_url_hostname = "chatgpt.com"
        agent.model = "gpt-5.5"
        agent._cached_system_prompt = "You are helpful."
        leaked_controls = {"tools", "tool_choice", "parallel_tool_calls"}
        # Precondition against the real transport: the main-loop request carries all three.
        assert leaked_controls <= agent._build_api_kwargs([{"role": "user", "content": "do stuff"}]).keys()
        bodies = []

        def fake_run_codex_stream(kwargs):
            bodies.append(dict(kwargs))
            text = "" if len(bodies) == 1 else "Summary"
            return SimpleNamespace(
                status="completed",
                output=[
                    SimpleNamespace(
                        type="message",
                        status="completed",
                        content=[SimpleNamespace(type="output_text", text=text)],
                    )
                ],
            )

        with patch.object(agent, "_interruptible_api_call", side_effect=fake_run_codex_stream):
            result = agent._handle_max_iterations([{"role": "user", "content": "do stuff"}], 90)

        assert result == "Summary"
        assert len(bodies) == 2, f"expected one retry after the empty summary, got {len(bodies)} attempts"
        for attempt_index, sent in enumerate(bodies):
            assert not leaked_controls & sent.keys(), f"attempt {attempt_index}: {sorted(leaked_controls & sent.keys())} leaked"

    def test_api_sanitizer_matches_responses_call_id_when_id_differs(self, agent):
        messages = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "fc_123",
                        "call_id": "call_123",
                        "response_item_id": "fc_123",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_123", "content": "result"},
        ]

        sanitized = agent._sanitize_api_messages(messages)

        assert [m.get("tool_call_id") for m in sanitized if m.get("role") == "tool"] == [
            "call_123"
        ]

    def test_api_sanitizer_matches_responses_id_when_result_keyed_on_id(self, agent):
        """Inverse of the call_id case: a tool_call carries BOTH ``id`` (fc_...)
        and a distinct ``call_id``, but the matching result is keyed on ``id``.
        The sanitizer preferred ``call_id`` only, so it treated the valid
        result as orphaned, dropped it, and injected a bogus
        '[Result unavailable ...]' stub — silently eating a real tool result
        (e.g. mnemosyne_recall / cronjob list). The result must survive intact.
        (#55626)"""
        messages = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "fc_456",
                        "call_id": "call_456",
                        "type": "function",
                        "function": {"name": "mnemosyne_recall", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "fc_456", "content": '{"results": [1, 2]}'},
        ]

        sanitized = agent._sanitize_api_messages(messages)

        tool_msgs = [m for m in sanitized if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert tool_msgs[0]["tool_call_id"] == "fc_456"
        assert tool_msgs[0]["content"] == '{"results": [1, 2]}'
        assert "Result unavailable" not in tool_msgs[0]["content"]

    def test_api_sanitizer_still_drops_genuinely_orphaned_result(self, agent):
        """The id-variant matching must not weaken orphan removal: a tool result
        whose tool_call_id matches NO assistant tool_call (neither call_id nor
        id) is still dropped. (#55626 regression guard)"""
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "tool", "tool_call_id": "call_nomatch", "content": "orphan"},
        ]

        sanitized = agent._sanitize_api_messages(messages)

        assert all(m.get("role") != "tool" for m in sanitized)

    def test_api_sanitizer_repairs_tool_call_with_empty_function_name(self, agent):
        """A tool_call with id but empty function.name makes the Responses-API
        adapter drop the function_call while keeping its function_call_output,
        causing the gateway's HTTP 400 'No tool call found for function call
        output ...'. The sanitizer renames the blank name to a non-empty
        sentinel so the call and its result stay PAIRED (no orphaned output,
        no 400) while the result content is preserved — it must NOT drop the
        call, because hermes' dispatch loop keeps empty-name calls paired with
        an anti-priming result for self-correction (#47967). (#12807)"""
        messages = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_good",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": "{}"},
                    },
                    {
                        "id": "call_bad",
                        "type": "function",
                        "function": {"name": "", "arguments": "{}"},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "call_good", "content": "ok"},
            {"role": "tool", "tool_call_id": "call_bad", "content": "orphan"},
        ]

        sanitized = agent._sanitize_api_messages(messages)

        # The good call is untouched; the malformed call is repaired in place
        # (renamed to a non-empty sentinel) rather than dropped.
        assistant = next(m for m in sanitized if m.get("role") == "assistant")
        names = [tc["function"]["name"] for tc in assistant["tool_calls"]]
        assert names == ["web_search", "invalid_tool_call"]
        # Both calls now have non-empty names, so neither output is orphaned
        # and both tool results survive — this is what prevents the 400.
        tool_ids = [m.get("tool_call_id") for m in sanitized if m.get("role") == "tool"]
        assert tool_ids == ["call_good", "call_bad"]


def test_jobs_proposed_around_parallel_reads_share_one_round(agent):
    """[create A, web_search, web_search, create B] runs as three segments (sequential, parallel,
    sequential); both creates must see the message's one proposal round, or the user gets two cards."""
    from tools import cronjob_consent

    def create(name):
        return _mock_tool_call(name="cronjob_manage", call_id=name, arguments=json.dumps(
            {"action": "create", "name": name, "schedule": "in 3h", "prompt": "remind me"}))

    calls = [create("A"), _mock_tool_call(name="web_search", arguments='{"q":"a"}', call_id="w1"),
             _mock_tool_call(name="web_search", arguments='{"q":"b"}', call_id="w2"), create("B")]
    seen = []

    def dispatch(name, args, *_a, **_k):
        if name == "cronjob_manage":
            seen.append(cronjob_consent._round.get())
        return "ok"

    with patch("tools.calls.handle_function_call", side_effect=dispatch):
        agent._execute_tool_calls(_mock_assistant_msg(content="", tool_calls=calls), [], "task-1")
    assert len(seen) == 2 and seen[0] is not None and seen[0] is seen[1], seen


def test_four_parallel_bridged_creates_share_one_card_and_an_unticked_job_never_returns(agent, tmp_path, monkeypatch):
    """Live repro (1 of 4 runs): four parallel ``tool_call`` creates in one message listed one job twice
    on a five-row card, then each job left unticked got a card of its own. One message is one round on
    every executor path: one card, one row per carrying call, and only the kept jobs saved."""
    from cron import jobs
    from tools import terminal_tool
    from tests.tools.test_cronjob_create_approval import _Kept
    for name in ("HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_CRON_SESSION", "HERMES_SESSION_PLATFORM",
                 "HERMES_SINGLE_QUERY_SESSION", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    names = ["Check-in", "Leave for airport", "Tax return", "Pack"]
    cards = []

    def callback(command, description, *, kind="command", jobs=None, **_):
        cards.append([job["name"] for job in jobs or []] or [description])
        return _Kept("once", [1, 3])
    terminal_tool.set_approval_callback(callback)

    def bridged(call_id, name):
        create = {"action": "create", "name": name, "schedule": "in 3h", "repeat": "1",  # a string the schema coerces
                  "prompt": f"Remind the user: {name}."}
        return _mock_tool_call(name="tool_call", call_id=call_id, arguments=json.dumps(
            {"calls": [{"name": "cronjob_manage", "arguments": json.dumps(create)}]}))
    agent.valid_tool_names = set(agent.valid_tool_names) | {"tool_call"}
    msg = _mock_assistant_msg(content="", tool_calls=[bridged(f"c{i}", n) for i, n in enumerate(names)])
    try:
        with jobs.use_cron_store(tmp_path):
            agent._execute_tool_calls(msg, [], "task-1")
            saved = sorted(job["name"] for job in jobs.load_jobs())
    finally:
        terminal_tool.set_approval_callback(None)
    assert len(cards) == 1 and sorted(cards[0]) == sorted(names) and len(cards[0]) == 4, cards
    assert saved == sorted([cards[0][0], cards[0][2]]), saved
