"""``Allow until my next message``: an approval that covers the rest of the current task only.

The answer approves the same approval keys a session answer would, in this chat only, and ends at
the next top-level turn (the person's next message). Subagents of the current turn keep it.
"""
import threading
import types

import pytest

from agent import turn_context
from approval import context as approval_context
from approval import gate as mod
from approval import task_grants

SESSION_KEY = "test-task-scope"


@pytest.fixture
def gateway_session(monkeypatch):
    mod._gateway_queues.clear()
    mod._gateway_notify_cbs.clear()
    mod._session_approved.clear()
    task_grants._grants.clear()
    for k in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_INTERACTIVE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION_KEY)
    monkeypatch.setattr(mod, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual", "timeout": 60})
    yield
    mod._gateway_queues.clear()
    mod._gateway_notify_cbs.clear()
    task_grants._grants.clear()


def _gate(command: str, answer: str | None):
    """Run the real command gate; answer its card with *answer* if one is raised.
    Returns ``(result, asked)``."""
    asked = threading.Event()

    def notify(_data):
        asked.set()
        threading.Thread(target=mod.resolve_gateway_approval, args=(SESSION_KEY, answer or "deny")).start()

    mod.register_gateway_notify(SESSION_KEY, notify)
    holder = {}
    thread = threading.Thread(target=lambda: holder.update(result=mod.check_all_command_guards(command, "local")))
    thread.start()
    thread.join(timeout=10)
    assert not thread.is_alive(), "gate never finished"
    return holder["result"], asked.is_set()


def test_task_answer_covers_related_commands_until_the_next_message(gateway_session):
    result, asked = _gate("rm -rf .git", "task")
    assert asked and result["approved"] is True

    # Same kind of action later in the same task: no second card.
    result, asked = _gate("rm -rf node_modules", None)
    assert not asked and result["approved"] is True
    assert result["pre_approved"][0]["scope"] == "task"
    # Another chat is not covered.
    assert not mod.is_approved("another-chat", result["pre_approved"][0]["description"])

    # A subagent's turn is part of the same task and keeps it.
    turn_context._end_previous_task(types.SimpleNamespace(_delegate_depth=1))
    result, asked = _gate("rm -rf dist", None)
    assert not asked and result["approved"] is True

    # The person's next message starts a new task: it asks again.
    turn_context._end_previous_task(types.SimpleNamespace())
    result, asked = _gate("rm -rf build", None)
    assert asked and result["approved"] is False

