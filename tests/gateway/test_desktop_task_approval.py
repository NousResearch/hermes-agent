"""Desktop chats on the canonical gateway offer and honor "Allow until my next message".

The approval card a Desktop chat shows is the ``approval.request`` frame ``PendingControls``
publishes; the answer comes back through ``PendingControls.respond``. The stored prompt (what
``/v1/runs`` peers, hosted rooms and plugin hooks read) keeps its choices.
"""
import threading
import types

import pytest

from agent import turn_context
from approval import context as approval_context
from approval import gate
from approval import task_grants
from gateway.session_pending_controls import PendingControls
from persistence.core.errors import AuthorityRefusal

KEY = "desktop-task-scope"


class _Events:
    def __init__(self):
        self.lock = threading.RLock()
        self.frames = []

    def publish(self, session_id, payload, *, event_type="message.complete", execution=None):
        self.frames.append((event_type, dict(payload)))
        return True


@pytest.fixture
def desktop_chat(monkeypatch):
    for store in (gate._gateway_queues, gate._gateway_notify_cbs, gate._session_approved, task_grants._grants):
        store.clear()
    for name in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_INTERACTIVE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", KEY)
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual", "timeout": 60})
    events = _Events()
    controls = PendingControls(events)
    yield events, controls
    for store in (gate._gateway_queues, gate._gateway_notify_cbs, gate._session_approved, task_grants._grants):
        store.clear()


def _turn(events, controls, command, answer):
    """Run the real command gate; each card goes through PendingControls the way the gateway
    raises it, and the Desktop answers *answer* through ``respond``. Returns (result, cards)."""
    cards = []

    def notify(data):
        controls.register("s", KEY, 1, data)
        event_type, prompt = events.frames[-1]
        assert event_type == "approval.request"
        cards.append(prompt)
        threading.Thread(target=controls.respond, args=("s", 1, prompt["prompt_id"], {"choice": answer})).start()

    gate.register_gateway_notify(KEY, notify)
    held = {}
    worker = threading.Thread(target=lambda: held.update(result=gate.check_all_command_guards(command, "local")))
    worker.start()
    worker.join(timeout=10)
    assert not worker.is_alive(), "gate never finished"
    return held["result"], cards


def test_desktop_task_answer_covers_the_task_and_asks_again_next_message(desktop_chat):
    events, controls = desktop_chat
    result, cards = _turn(events, controls, "rm -rf ~/demo-project/build", "task")
    assert [c["choices"] for c in cards] == [["once", "deny", "task", "session", "always"]]
    assert result["approved"] is True
    # The stored prompt peers read is unchanged.
    assert all("task" not in prompt["choices"] for _route, prompt in controls.pending.values())

    result, cards = _turn(events, controls, "rm -rf ~/demo-project/dist", "deny")
    assert cards == [] and result["approved"] is True

    turn_context._end_previous_task(types.SimpleNamespace())  # the next message
    result, cards = _turn(events, controls, "rm -rf ~/demo-project/cache", "deny")
    assert len(cards) == 1 and result["approved"] is False


@pytest.mark.parametrize("restriction", [{"allow_session": False}, {"smart_denied": True}, {"edit": {"path": "f"}}])
def test_prompts_without_a_session_answer_gain_no_task_answer(desktop_chat, restriction):
    events, controls = desktop_chat
    seen = {}

    def notify(data):
        controls.register("s", KEY, 1, {**data, **restriction})
        prompt = events.frames[-1][1]
        seen["choices"] = prompt["choices"]
        try:
            controls.respond("s", 1, prompt["prompt_id"], {"choice": "task"})
        except AuthorityRefusal as refused:
            seen["refused"] = str(refused)
        threading.Thread(target=controls.respond, args=("s", 1, prompt["prompt_id"], {"choice": "deny"})).start()

    gate.register_gateway_notify(KEY, notify)
    held = {}
    worker = threading.Thread(target=lambda: held.update(result=gate.check_all_command_guards("rm -rf ~/demo-project/x", "local")))
    worker.start()
    worker.join(timeout=10)
    assert "task" not in seen["choices"] and "refused" in seen
    assert held["result"]["approved"] is False
    assert not task_grants._grants
