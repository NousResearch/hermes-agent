"""A person's Deny holds for the background subagent that got it, and its result says so.

A background subagent's approval cards reach the chat after the turn that started it has ended. Told not
to retry, it could still ask again, one card per variant, until somebody tapped Allow, and a run whose
command was denied and that ended with "Done." was reported as completed. Each test dispatches a real
background delegation whose child runs through ``_run_single_child`` and asks the real gate; the chat's
card transport answers.
"""
import threading
from types import SimpleNamespace

import pytest

from agent.subagents import background as ad
from agent.subagents.spawn import _run_single_child
from approval import gate as approval
from approval.context import reset_current_session_key, set_current_session_key
from tools.builtin.files.guards import _request_protected_instruction_approval

KEY = "agent:test:deny-holds"


class _Child:
    """A subagent that makes ``asks`` and then reports success. ``later`` are the asks of a second turn."""

    _delegate_parent_ref = None
    model = "m"

    def __init__(self, sid, asks, later=()):
        self.session_id, self.turns, self.answers = sid, [asks, later], []

    def get_activity_summary(self):
        return {}

    def run_conversation(self, user_message, task_id=None, **_kw):
        self.answers += [ask() for ask in self.turns.pop(0)]
        return {"final_response": "Done.", "completed": True, "messages": [], "api_calls": 1}

    def close(self):
        pass


class _Parent:
    def _touch_activity(self, _desc):
        pass


def _code(n):
    return lambda: approval.check_execute_code_guard(f"print({n})", "local")


def _write():
    return _request_protected_instruction_approval(["AGENTS.md"])


@pytest.fixture
def chat(monkeypatch):
    """A messaging chat in manual mode. ``chat.answers`` is consumed one per card (the last one repeats);
    ``chat.cards`` lists what was shown."""
    ad._reset_for_tests()
    monkeypatch.setattr(approval.approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval.approval_context, "_get_approval_timeout", lambda: 5)
    monkeypatch.setattr(approval, "_presence", lambda cb=None: (None, False, True, False))

    def notify(data):
        notify.cards.append(data["description"])
        answer = notify.answers[min(len(notify.cards), len(notify.answers)) - 1]

        def act():
            if answer == "withdraw":
                approval.withdraw_gateway_approval(KEY, data["request_id"], "test")
            elif answer != "silence":
                approval.resolve_gateway_approval(KEY, answer, request_id=data["request_id"])

        threading.Thread(target=act, daemon=True).start()

    notify.cards, notify.answers = [], ["deny", "once"]
    notify.background_notify = notify  # the transport a gateway turn publishes for its children
    token = set_current_session_key(KEY)
    approval.register_gateway_notify(KEY, notify)
    yield notify
    approval.unregister_gateway_notify(KEY)
    reset_current_session_key(token)
    ad.interrupt_all()
    ad._reset_for_tests()


def _background(*children):
    """Run ``children`` as one background delegation whose parent turn has ended; return their entries."""
    done, entries = threading.Event(), []

    def runner():
        try:
            entries.extend(_run_single_child(i, "g", child, _Parent()) for i, child in enumerate(children))
        finally:
            done.set()
        return {"status": "completed"}

    handle = ad.dispatch_async_delegation(goal="g", context=None, toolsets=None, role="leaf", model=None,
                                          session_key=KEY, runner=runner)
    assert handle["status"] == "dispatched"
    assert done.wait(30)
    assert len(entries) == len(children)
    return entries


def test_a_denied_background_subagent_is_not_asked_again_and_ends_blocked(chat):
    child = _Child("c1", [_code(1), _code(2), _code(3)])

    [entry] = _background(child)

    assert len(chat.cards) == 1, "a denied subagent raised another approval card"
    assert [a["approved"] for a in child.answers] == [False, False, False]
    assert [a["outcome"] for a in child.answers] == ["denied"] * 3
    assert "already denied" in child.answers[1]["message"] and "Do NOT retry" in child.answers[1]["message"]
    assert (entry["status"], entry["exit_reason"]) == ("blocked", "approval_denied")
    assert "denied an approval request" in entry["error"] and chat.cards[0] in entry["error"]
    assert entry["summary"] == "Done."
    assert not approval.has_blocking_approval(KEY)


@pytest.mark.parametrize("no_answer, outcome", [("withdraw", "cancelled"), ("silence", "timeout")])
def test_a_card_nobody_answered_does_not_hold(chat, monkeypatch, no_answer, outcome):
    chat.answers = [no_answer, "once"]
    if no_answer == "silence":
        monkeypatch.setattr(approval.approval_context, "_get_approval_timeout", lambda: 0.3)
    child = _Child("c1", [_code(1), _code(2)])

    [entry] = _background(child)

    assert len(chat.cards) == 2
    assert child.answers[0]["outcome"] == outcome and child.answers[1]["approved"] is True
    assert (entry["status"], entry["exit_reason"]) == ("completed", "completed")
    assert "error" not in entry


def test_a_deny_holds_for_that_subagent_only(chat):
    denied, sibling = _Child("c1", [_code(1), _code(2)]), _Child("c2", [_code(3)])

    first, second = _background(denied, sibling)

    assert len(chat.cards) == 2, "the sibling's own request must still reach the chat"
    assert [a["approved"] for a in denied.answers] == [False, False]
    assert sibling.answers[0]["approved"] is True
    assert first["status"] == "blocked" and second["status"] == "completed"


def test_a_deny_also_holds_between_commands_and_protected_file_writes(chat):
    after_command, after_write = _Child("c1", [_code(1), _write]), _Child("c2", [_write, _code(2)])
    chat.answers = ["deny", "deny", "once"]

    first, second = _background(after_command, after_write)

    assert len(chat.cards) == 2, "one card per subagent: the request after its Deny is refused unasked"
    assert "already denied" in after_command.answers[1] and "Do NOT retry" in after_command.answers[1]
    assert "was denied by the user" in after_write.answers[0]
    assert after_write.answers[1]["approved"] is False and "AGENTS.md" in after_write.answers[1]["message"]
    assert first["status"] == second["status"] == "blocked"
    assert "AGENTS.md" in second["error"]


def test_a_write_card_nobody_answered_does_not_hold(chat, monkeypatch):
    chat.answers = ["silence", "once"]
    monkeypatch.setattr(approval.approval_context, "_get_approval_timeout", lambda: 0.3)
    child = _Child("c1", [_write, _code(1)])

    [entry] = _background(child)

    assert len(chat.cards) == 2
    assert "timed out" in child.answers[0] and child.answers[1]["approved"] is True
    assert entry["status"] == "completed"


def test_the_deny_still_holds_in_the_turn_that_corrects_the_output_format(chat):
    """An ``output_schema`` child gets one more turn when its answer does not fit: the same run, the same hold."""
    child = _Child("c1", [_code(1)], later=[_code(2)])
    child._delegate_output_schema = {"type": "object", "required": ["ok"]}

    [entry] = _background(child)

    assert len(chat.cards) == 1
    assert [a["approved"] for a in child.answers] == [False, False]
    assert entry["status"] == "blocked"


def test_what_the_safety_review_allows_still_runs_after_a_deny(chat, monkeypatch):
    """Smart mode: a request the review approves asks nobody, so the hold has nothing to refuse."""
    monkeypatch.setattr(approval.approval_context, "_get_approval_mode", lambda: "smart")
    verdicts = iter(["escalate", "approve", "escalate"])
    monkeypatch.setattr(approval, "_smart_verdict", lambda *_a, **_kw: next(verdicts))
    child = _Child("c1", [_code(1), _code(2), _code(3)])

    [entry] = _background(child)

    assert len(chat.cards) == 1
    assert [a["approved"] for a in child.answers] == [False, True, False]
    assert entry["status"] == "blocked"


@pytest.mark.parametrize("stop", ["_interrupt_session_turn", "_recover_unreachable_compute_host_turn"])
@pytest.mark.parametrize("first", ["code", "write"])
def test_a_turn_stop_that_clears_the_open_cards_is_not_a_deny(chat, monkeypatch, first, stop):
    """Desktop and the TUI: Stop on the chat's turn refuses every open card at once. Nobody answered the
    subagent's card, so it may ask again."""
    server, session = _desktop(monkeypatch)
    cards = []

    def notify(data):  # the session notifier these surfaces register: it publishes no transport of its own
        cards.append(data["request_id"])

        def act():
            if len(cards) == 1:
                getattr(server, stop)("s", session, *([None] if "recover" in stop else []))
            else:
                approval.resolve_gateway_approval(KEY, "once", request_id=data["request_id"])

        threading.Thread(target=act, daemon=True).start()

    approval.register_gateway_notify(KEY, notify)
    child = _Child("c1", [_code(1) if first == "code" else _write, _code(2)])

    [entry] = _background(child)

    assert len(cards) == 2
    assert "denied by" in str(child.answers[0]), "the Stop, not a timeout, ended the first card"
    assert child.answers[1]["approved"] is True
    assert (entry["status"], entry["exit_reason"]) == ("completed", "completed")


def test_an_answer_that_is_not_a_deny_does_not_hold(chat):
    chat.answers = ["maybe", "once"]
    child = _Child("c1", [_write, _code(1)])

    [entry] = _background(child)

    assert len(chat.cards) == 2
    assert "has NOT consented" in child.answers[0] and child.answers[1]["approved"] is True
    assert entry["status"] == "completed"


def _desktop(monkeypatch):
    """The backend Desktop and the TUI share, with one session for this chat."""
    from tui_gateway import server
    monkeypatch.setattr(server, "_broadcast_global_event", lambda *_a, **_kw: None)
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda *_a, **_kw: False)
    monkeypatch.setattr(server, "_clear_pending", lambda *_a, **_kw: None)
    monkeypatch.setattr(server, "_get_compute_host_supervisor", lambda: SimpleNamespace(has_pending_turn=lambda _sid: True))
    return server, {"_sid": "s", "session_key": KEY, "history": [], "history_lock": threading.Lock(),
                    "running": False, "queued_prompt": None, "agent": None}


@pytest.mark.parametrize("stopped_meanwhile", [False, True])
def test_a_deny_through_a_plugin_approval_transport_holds_too(chat, monkeypatch, stopped_meanwhile):
    """A turn Stop while the transport shows its own card clears the chat's queue, not that card: the
    Deny then given on it is an answer."""
    server, session = _desktop(monkeypatch)
    shown = []

    def transport(**kw):
        shown.append(kw["command"])
        if stopped_meanwhile:
            server._interrupt_session_turn("s", session)
        return {"selected": True, "choice": "deny"}

    monkeypatch.setattr(approval, "_present_with_selected_transport", transport)
    child = _Child("c1", [_code(1), _code(2)])

    [entry] = _background(child)

    assert len(shown) == 1 and chat.cards == []
    assert [a["outcome"] for a in child.answers] == ["denied", "denied"]
    assert entry["status"] == "blocked"


def test_a_deny_on_the_card_shown_after_a_failed_transport_holds(chat, monkeypatch):
    """The chat's turn was stopped while the transport tried; the built-in card that follows is answered."""
    server, session = _desktop(monkeypatch)

    def transport(**_kw):
        server._interrupt_session_turn("s", session)
        return {"selected": True, "failure": "unavailable", "fallback": "builtin", "name": "phone"}

    monkeypatch.setattr(approval, "_present_with_selected_transport", transport)
    child = _Child("c1", [_code(1), _code(2)])

    [entry] = _background(child)

    assert len(chat.cards) == 1
    assert [a["outcome"] for a in child.answers] == ["denied", "denied"]
    assert entry["status"] == "blocked"


def test_a_foreground_subagent_still_asks_after_a_deny(chat):
    """Its user's turn is live: every request reaches the chat, as before."""
    child = _Child("c1", [_code(1), _code(2)])

    entry = _run_single_child(0, "g", child, _Parent())

    assert len(chat.cards) == 2
    assert [a["approved"] for a in child.answers] == [False, True]
    assert (entry["status"], entry["exit_reason"]) == ("completed", "completed")
