"""Tests for delegation.include_tool_trace across sync, background, fallback,
summary-budget, and subagent_stop hook paths.

Verifies that:
  * omission happens in agent/subagents/results.py strictly AFTER
    _fire_subagent_stop_hooks so subagent_stop.tool_call_history stays
    intact and redacted even when include_tool_trace=false;
  * synchronous, background, forced-sync fallback, and summary-budget
    recovery paths all share the single projection boundary;
  * background tests use event-based queue waits (no polling sleeps).
"""

from __future__ import annotations

import json
import os
import queue
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from agent.completion_notices.rendering import format_process_notification
from agent.subagents import background as ad
from agent.subagents.spawn import delegate_task
from hermes_cli import plugins
from terminal_backends.process_registry import process_registry
from tests.waiting import wait_until


def _make_mock_parent(depth: int = 0) -> MagicMock:
    parent = MagicMock()
    parent.base_url = "https://openrouter.ai/api/v1"
    parent.api_key = "***"
    parent.provider = "openrouter"
    parent.api_mode = "chat_completions"
    parent.model = "anthropic/claude-sonnet-4"
    parent.platform = "cli"
    parent.providers_allowed = None
    parent.providers_ignored = None
    parent.providers_order = None
    parent.provider_sort = None
    parent._session_db = None
    parent._delegate_depth = depth
    parent._active_children = []
    parent._active_children_lock = threading.Lock()
    parent._print_fn = None
    parent.tool_progress_callback = None
    parent.thinking_callback = None
    parent._memory_manager = None
    return parent


def _make_traced_mock_child(final_response: str = "done") -> MagicMock:
    """Mock child whose conversation contains one paired tool call with a
    credential-bearing URL target so a real tool_trace is constructed."""
    mock_child = MagicMock()
    mock_child.model = "claude-sonnet-4-6"
    mock_child.session_prompt_tokens = 5000
    mock_child.session_completion_tokens = 1200
    mock_child.run_conversation.return_value = {
        "final_response": final_response,
        "completed": True,
        "interrupted": False,
        "api_calls": 3,
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "tc_1",
                        "function": {
                            "name": "web_extract",
                            "arguments": json.dumps(
                                {
                                    "url": "https://user:secret@example.test:8443/report?token=xyz",
                                    "token": "must-not-leak",
                                }
                            ),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "tc_1", "content": '{"results": [1,2,3]}'},
            {"role": "assistant", "content": final_response},
        ],
    }
    return mock_child


class TestIncludeToolTraceSyncAndHooks(unittest.TestCase):
    """Synchronous delegation projection and subagent_stop hook preservation."""

    def _run_traced_delegation(self) -> dict:
        parent = _make_mock_parent(depth=0)
        with patch("run_agent.AIAgent") as mock_agent:
            mock_agent.return_value = _make_traced_mock_child()
            result = json.loads(delegate_task(goal="Trace config test", parent_agent=parent))
        return result["results"][0]

    def test_disabled_omits_parent_tool_trace_and_retains_redacted_hook_history(self):
        """With delegation.include_tool_trace: false in config.yaml, the parent
        result omits ONLY tool_trace while _run_single_child still builds it so
        subagent_stop receives the full redacted tool_call_history."""
        captured = []
        original_mgr = plugins._plugin_manager
        fresh_mgr = plugins.PluginManager()
        fresh_mgr._hooks.setdefault("subagent_stop", []).append(
            lambda **kwargs: captured.append(kwargs)
        )
        plugins._plugin_manager = fresh_mgr
        try:
            with tempfile.TemporaryDirectory() as td:
                with open(os.path.join(td, "config.yaml"), "w", encoding="utf-8") as fh:
                    fh.write("delegation:\n  include_tool_trace: false\n")
                with patch.dict(os.environ, {"HERMES_HOME": td}):
                    entry = self._run_traced_delegation()
        finally:
            plugins._plugin_manager = original_mgr

        self.assertNotIn("tool_trace", entry)
        self.assertEqual(entry["status"], "completed")
        self.assertEqual(entry["summary"], "done")
        self.assertEqual(entry["model"], "claude-sonnet-4-6")
        self.assertEqual(entry["exit_reason"], "completed")
        self.assertEqual(entry["api_calls"], 3)
        self.assertEqual(entry["tokens"]["input"], 5000)
        self.assertEqual(entry["tokens"]["output"], 1200)
        self.assertIn("duration_seconds", entry)

        self.assertEqual(len(captured), 1)
        history = captured[0]["tool_call_history"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["tool_name"], "web_extract")
        self.assertEqual(history[0]["status"], "ok")
        self.assertEqual(
            history[0]["tool_input"],
            {
                "argument_keys": ["token", "url"],
                "targets": {"url": "https://example.test:8443/report"},
            },
        )

    @patch("agent.subagents.config._load_config", return_value={})
    def test_tool_trace_present_by_default(self, _mock_cfg):
        entry = self._run_traced_delegation()

        self.assertIn("tool_trace", entry)
        self.assertEqual(len(entry["tool_trace"]), 1)
        self.assertEqual(entry["tool_trace"][0]["tool"], "web_extract")

    @patch("agent.subagents.config._load_config", return_value={"include_tool_trace": True})
    def test_tool_trace_present_when_explicitly_enabled(self, _mock_cfg):
        entry = self._run_traced_delegation()

        self.assertIn("tool_trace", entry)
        self.assertEqual(entry["tool_trace"][0]["tool"], "web_extract")


class TestIncludeToolTraceAggregateBoundary(unittest.TestCase):
    """Shared finalization projection across background, forced-sync fallback,
    and summary-budget recovery paths using event-based queue waits."""

    def setUp(self):
        self._queue = process_registry.completion_queue
        ad._reset_for_tests()
        self._drain_all()

    def tearDown(self):
        wait_until(
            lambda: ad.active_count() == 0,
            timeout=5.0,
            what="background delegation workers to finish",
        )
        ad._reset_for_tests()
        self._drain_all()

    def _drain_all(self):
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _wait_for_completion_event(self, delegation_id: str | None = None, timeout: float = 10.0):
        """Block directly on completion_queue.get(timeout=...) (event-based wait)."""
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                evt = self._queue.get(timeout=remaining)
            except queue.Empty:
                return None
            if delegation_id is None or evt.get("delegation_id") == delegation_id:
                return evt

    def _background_event(self, cfg: dict) -> dict:
        parent = _make_mock_parent(depth=0)
        parent.session_id = "sess-bg-trace"
        parent._interrupt_requested = False

        with patch("agent.subagents.config._load_config", return_value=cfg), \
                patch("run_agent.AIAgent") as mock_agent:
            mock_agent.return_value = _make_traced_mock_child()
            out = json.loads(
                delegate_task(goal="bg trace", background=True, parent_agent=parent)
            )
            self.assertEqual(out.get("status"), "dispatched", out)
            self.assertEqual(out.get("mode"), "background")
            evt = self._wait_for_completion_event(delegation_id=out.get("delegation_id"))

        self.assertIsNotNone(evt, "background completion event never arrived")
        self.assertEqual(evt["type"], "async_delegation")
        return evt

    def test_background_completion_omits_trace_when_disabled(self):
        """Background aggregate event omits tool_trace when disabled while
        preserving diagnostics and clean completion notice rendering."""
        evt = self._background_event({"include_tool_trace": False})
        entry = evt["results"][0]

        self.assertNotIn("tool_trace", entry)
        self.assertEqual(entry["status"], "completed")
        self.assertEqual(entry["summary"], "done")
        self.assertEqual(entry["api_calls"], 3)
        self.assertEqual(entry["exit_reason"], "completed")
        self.assertEqual(entry["tokens"]["input"], 5000)

        rendered = format_process_notification(evt)
        self.assertIn("done", rendered)
        self.assertIn("status=completed", rendered)

    def test_background_completion_keeps_trace_by_default(self):
        evt = self._background_event({})
        entry = evt["results"][0]

        self.assertIn("tool_trace", entry)
        self.assertEqual(len(entry["tool_trace"]), 1)
        self.assertEqual(entry["tool_trace"][0]["tool"], "web_extract")

    def test_forced_sync_fallback_omits_trace_when_disabled(self):
        """background=True without async delivery falls back to synchronous
        execution — same projection boundary, tool_trace omitted."""
        parent = _make_mock_parent(depth=0)
        parent._interrupt_requested = False

        with patch(
            "agent.subagents.config._load_config",
            return_value={"include_tool_trace": False},
        ), patch(
            "gateway.session_context.async_delivery_supported",
            return_value=False,
        ), patch(
            "agent.subagents.background._current_origin_session_id",
            return_value="",
        ), patch("run_agent.AIAgent") as mock_agent:
            mock_agent.return_value = _make_traced_mock_child()
            out = json.loads(
                delegate_task(goal="fallback trace", background=True, parent_agent=parent)
            )

        self.assertNotEqual(out.get("status"), "dispatched")
        self.assertIn("SYNCHRONOUSLY", out.get("note", ""))
        entry = out["results"][0]
        self.assertNotIn("tool_trace", entry)
        self.assertEqual(entry["status"], "completed")
        self.assertEqual(entry["summary"], "done")

    def test_summary_budget_recovery_fields_survive_trace_omission(self):
        """summary_truncated/summary_full_path survive trace omission."""
        big = "HEAD_MARKER\n" + ("X" * 5000) + "\nTAIL_MARKER"

        with tempfile.TemporaryDirectory() as td, \
                patch.dict(os.environ, {"HERMES_HOME": os.path.join(td, ".hermes")}), \
                patch(
                    "agent.subagents.config._load_config",
                    return_value={"include_tool_trace": False, "max_summary_chars": 600},
                ), \
                patch("run_agent.AIAgent") as mock_agent:
            parent = _make_mock_parent(depth=0)
            parent.context_compressor = None
            mock_agent.return_value = _make_traced_mock_child(final_response=big)

            out = json.loads(delegate_task(goal="budget trace", parent_agent=parent))
            entry = out["results"][0]

            self.assertNotIn("tool_trace", entry)
            self.assertIs(entry["summary_truncated"], True)
            path = entry.get("summary_full_path")
            self.assertTrue(path and os.path.exists(path), entry)
            with open(path, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), big)
            self.assertIn("HEAD_MARKER", entry["summary"])
            self.assertIn("TAIL_MARKER", entry["summary"])
            self.assertIn("read_file", entry["summary"])
