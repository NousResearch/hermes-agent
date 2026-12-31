#!/usr/bin/env python3
"""A subagent's estimated cost stays inside Hermes.

The parent model gets the child's token counts, never a dollar figure: the estimate reads 0 when the
price is unknown. The spend still folds into the parent session total through the internal
_child_cost_usd field, which is stripped before serialization.
"""

import json
import threading
import unittest
from unittest.mock import MagicMock, patch

from agent.subagents.spawn import delegate_task


def _make_mock_parent(depth=0):
    parent = MagicMock()
    parent.base_url = "https://openrouter.ai/api/v1"
    parent.api_key = "test-key"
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
    parent.session_estimated_cost_usd = 0.0
    parent.session_cost_source = "none"
    parent.session_cost_status = "unknown"
    return parent


def _make_mock_child(cost=0.1234567, cost_status="estimated"):
    child = MagicMock()
    child.run_conversation.return_value = {
        "final_response": "done",
        "completed": True,
        "api_calls": 2,
        "messages": [],
    }
    child.session_prompt_tokens = 100
    child.session_completion_tokens = 50
    child.session_estimated_cost_usd = cost
    child.session_cost_status = cost_status
    child.model = "anthropic/claude-sonnet-4"
    child.session_id = "child-session"
    return child


class TestCostInResultEntry(unittest.TestCase):
    def _run(self, child):
        parent = _make_mock_parent()
        with patch("run_agent.AIAgent", return_value=child):
            result = json.loads(
                delegate_task(goal="Test per-delegation cost", parent_agent=parent)
            )
        return parent, result

    def test_entry_carries_tokens_and_no_cost(self):
        for cost, status in ((0.1234567, "estimated"), (0.0, "unknown")):
            _, result = self._run(_make_mock_child(cost=cost, cost_status=status))
            entry = result["results"][0]
            self.assertEqual(entry["tokens"], {"input": 100, "output": 50})
            self.assertFalse({"cost_usd", "cost_status"} & set(entry))

    def test_internal_child_cost_field_still_stripped(self):
        child = _make_mock_child(cost=0.25)
        _, result = self._run(child)
        for entry in result["results"]:
            self.assertNotIn("_child_cost_usd", entry)
            self.assertNotIn("_child_role", entry)

    def test_parent_rollup_unchanged(self):
        child = _make_mock_child(cost=0.25)
        parent, _ = self._run(child)
        self.assertAlmostEqual(parent.session_estimated_cost_usd, 0.25, places=6)
        self.assertEqual(parent.session_cost_source, "subagent")
        self.assertEqual(parent.session_cost_status, "estimated")

    def test_non_numeric_child_cost_degrades_to_zero(self):
        child = _make_mock_child(cost=0.0)
        child.session_estimated_cost_usd = "not-a-number"
        parent, _ = self._run(child)
        self.assertEqual(parent.session_estimated_cost_usd, 0.0)
