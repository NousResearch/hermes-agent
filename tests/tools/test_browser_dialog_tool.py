"""browser_dialog without a browser: which supervisor is asked, what it is told, what the agent gets back."""

import json

import pytest

from browser.supervisor import SUPERVISOR_REGISTRY
from tools.browser_dialog_tool import _browser_dialog_check, browser_dialog


class _Supervisor:
    """Records the answers it is given and replies with a fixed result."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def respond_to_dialog(self, action, prompt_text=None, dialog_id=None):
        self.calls.append((action, prompt_text, dialog_id))
        return self.reply


@pytest.fixture
def attached(monkeypatch):
    """The supervisors attached per task id; none to begin with."""
    by_task = {}
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", by_task)
    return by_task


@pytest.mark.parametrize("task", [{}, {"task_id": "my-task"}])
def test_a_task_without_a_supervisor_gets_an_error(attached, task):
    other = attached["other-task"] = _Supervisor({"ok": True})

    data = json.loads(browser_dialog(action="accept", **task))

    assert data["success"] is False
    assert "No CDP supervisor" in data["error"]
    assert other.calls == []


@pytest.mark.parametrize("answer,told", [
    ({"action": "accept"}, ("accept", None, None)),
    ({"action": "dismiss"}, ("dismiss", None, None)),
    ({"action": "accept", "prompt_text": "my answer", "dialog_id": "d-42"}, ("accept", "my answer", "d-42")),
])
@pytest.mark.parametrize("task_id,key", [(None, "default"), ("my-task", "my-task")])
def test_the_answer_reaches_the_tasks_supervisor(attached, answer, told, task_id, key):
    dialog = {"id": "d-42", "type": "prompt", "message": "name?"}
    supervisor = attached[key] = _Supervisor({"ok": True, "dialog": dialog})

    data = json.loads(browser_dialog(**answer, task_id=task_id))

    assert data == {"success": True, "action": answer["action"], "dialog": dialog}
    assert supervisor.calls == [told]


@pytest.mark.parametrize("reply,error", [
    ({"ok": False, "error": "dialog already handled"}, "dialog already handled"),
    ({"ok": False}, "unknown error"),
])
def test_a_refused_answer_returns_the_supervisors_reason(attached, reply, error):
    attached["default"] = _Supervisor(reply)
    assert json.loads(browser_dialog(action="accept")) == {"success": False, "error": error}


@pytest.mark.parametrize("available", [True, False])
def test_the_tool_is_offered_together_with_browser_cdp(monkeypatch, available):
    monkeypatch.setattr("tools.browser_cdp_tool._browser_cdp_check", lambda: available)
    assert _browser_dialog_check() is available
