"""Subagent iteration budget: unlimited by default (like ``agent.max_turns``), a positive int caps.

Drives the real ``delegate_task`` spawn path against a temp HERMES_HOME config.yaml; only the child
``AIAgent`` class is replaced so no provider is called.
"""

import threading
from unittest.mock import MagicMock, patch

import pytest

import run_agent  # the patch target, imported up front rather than inside the patched call
from agent.subagents.spawn import delegate_task
from hermes_cli.config import TURN_LIMIT_UNLIMITED
from hermes_constants import get_hermes_home


def _parent():
    parent = MagicMock()
    parent.base_url = "https://openrouter.ai/api/v1"
    parent.api_key = "sk-test"
    parent.provider = "openrouter"
    parent.api_mode = "chat_completions"
    parent.model = "anthropic/claude-sonnet-4"
    parent.platform = "cli"
    parent.providers_allowed = parent.providers_ignored = parent.providers_order = parent.provider_sort = None
    parent._session_db = None
    parent._delegate_depth = 0
    parent._active_children = []
    parent._active_children_lock = threading.Lock()
    parent._print_fn = None
    parent.tool_progress_callback = None
    parent.thinking_callback = None
    return parent


def _spawned_child_budget(config_text: str) -> int:
    (get_hermes_home() / "config.yaml").write_text(config_text, encoding="utf-8")
    with patch("run_agent.AIAgent") as agent_cls:
        child = MagicMock()
        child.run_conversation.return_value = {"final_response": "done", "completed": True, "api_calls": 1}
        agent_cls.return_value = child
        delegate_task(goal="budget probe", parent_agent=_parent())
    return agent_cls.call_args.kwargs["max_iterations"]


@pytest.mark.parametrize("config_text", [
    "model:\n  default: test/model\n",              # no delegation section at all
    "delegation:\n  max_concurrent_children: 2\n",   # section present, key unset
    "delegation:\n  max_iterations: unlimited\n",    # explicit, same spelling agent.max_turns takes
])
def test_unset_delegation_max_iterations_spawns_an_unlimited_child(config_text):
    assert _spawned_child_budget(config_text) == TURN_LIMIT_UNLIMITED


def test_positive_delegation_max_iterations_still_caps_the_child():
    assert _spawned_child_budget("delegation:\n  max_iterations: 7\n") == 7
