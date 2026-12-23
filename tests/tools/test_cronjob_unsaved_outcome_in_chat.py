"""A messaging chat hears when a job it allowed was not saved (#174862).

The typed answer or button says what the person allowed; the save runs after it. When a first run passed
while the card waited, or create refused the job, only the model's next turn knew. The line goes out through
the chat transport the card used, with no model turn, and only when it corrects that answer.
"""

import json
from concurrent.futures import Future
from datetime import timedelta
from types import SimpleNamespace

import pytest

import gateway.run  # load bootstrap before the per-test home I/O guard
import model_tools  # discovery registers cronjob_manage
from gateway.config import Platform
from gateway.run_turn_runner import TurnRunner
from gateway.run_turn_runner_approval_transport import approval_transport
from gateway.session import SessionSource
from gateway.turn_context import TurnContext
from tests.tools.cronjob_approval_support import _CREATE, _in_turn, cron_store_env
from tests.waiting import wait_until

_SOON = {**_CREATE, "name": "Check-in", "schedule": "in 3h", "repeat": None}
_LATER = {**_CREATE, "name": "Pack", "schedule": "in 5h", "repeat": None}


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """A Telegram topic whose turn already ended; ``sent`` is every message its adapter was given."""
    import asyncio
    from approval import gate
    from approval.context import reset_current_session_key, set_current_session_key
    env = cron_store_env(tmp_path, monkeypatch)
    store = next(env)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    sent, attempts, faults = [], [], []

    class Adapter:
        splits_long_messages = True

        async def send(self, chat_id, text, metadata=None):
            if faults and (refusal := faults[0](text)) is not None:
                attempts.append(text)
                return refusal
            sent.append((chat_id, (metadata or {}).get("thread_id"), text))
            return SimpleNamespace(success=True, message_id=str(len(sent)), raw_response=None)

    def schedule(self, coro, *_args):
        future = Future()
        future.set_result(asyncio.run(coro))
        return future
    monkeypatch.setattr(TurnRunner, "_schedule", schedule)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="a", chat_type="dm", user_id="u")
    ctx = TurnContext(session_key="chat", source=source, _status_adapter_pinned=Adapter(), _status_chat_id="a",
                      _status_thread_metadata={"thread_id": "t"})

    def propose(*creates):
        gate.register_gateway_notify("chat", approval_transport(TurnRunner(None, ctx)))
        token = set_current_session_key("chat")
        try:
            _in_turn(*creates, session="sess-chat")
        finally:
            reset_current_session_key(token)
            gate.unregister_gateway_notify("chat")
        ctx._status_chat_id = "newer-chat"  # the finished turn's context is not what the line is sent to

    def answer(choice="once"):
        card = wait_until(lambda: (gate.list_gateway_approvals("chat") or [None])[0], what="a card")
        assert gate.resolve_gateway_approval("chat", choice, request_id=card["request_id"]) == 1
        return card

    def settled():
        from cron.session_notes import pop_session_notes
        from tools import cronjob_turn_proposals as turn
        note = wait_until(lambda: pop_session_notes("sess-chat"), what="the note for the model's next turn")
        wait_until(lambda: "chat" not in turn._waiting, what="the suggestion to finish")
        return note
    yield SimpleNamespace(store=store, sent=sent, attempts=attempts, faults=faults, propose=propose, answer=answer, settled=settled)
    gate.clear_session("chat")
    next(env, None)


def test_a_job_whose_first_run_passed_while_the_card_waited_is_reported_once(chat, monkeypatch):
    chat.propose(_SOON, _LATER)
    wait_until(lambda: chat.sent, what="the card's text")
    now = chat.store._hermes_now
    monkeypatch.setattr(chat.store, "_hermes_now", lambda: now() + timedelta(hours=4))
    chat.answer()
    chat.settled()
    assert [j["name"] for j in chat.store.load_jobs()] == ["Pack"]
    assert chat.sent[1:] == [("a", "t", 'Saved: "Pack" \u00b7 Could not be saved (its first run passed, or it was '
                                        'refused): "Check-in"')]


@pytest.mark.parametrize("result, line", [
    ({"success": False, "error": "refused"}, 'Could not be saved (its first run passed, or it was refused): "Check-in"'),
    ({"success": False, "job_saved": True, "job_id": "abc", "error": "provider refused"},
     'Saved, but the scheduler has not accepted it yet (pause and resume it to retry): "Check-in"'),
    ({"success": True, "job_id": "abc"}, None),
])
def test_only_a_save_that_did_not_go_through_adds_a_line(chat, monkeypatch, result, line):
    from tools import cronjob_tools
    chat.propose(_SOON)
    wait_until(lambda: chat.sent, what="the card's text")
    monkeypatch.setattr(cronjob_tools, "_cronjob_handler", lambda _args: json.dumps(result))
    chat.answer()
    chat.settled()
    assert [text for _chat, _thread, text in chat.sent[1:]] == ([line] if line else [])


def test_a_declined_card_adds_no_line(chat):
    chat.propose(_SOON)
    chat.answer("deny")
    chat.settled()
    assert len(chat.sent) == 1 and chat.store.load_jobs() == []


@pytest.mark.parametrize("other_fails", [False, True])
def test_a_kept_job_declined_on_its_own_card_is_not_reported_again(chat, monkeypatch, other_fails):
    from tools import cronjob_consent
    chat.propose(_SOON, *([_LATER] if other_fails else []))
    wait_until(lambda: chat.sent, what="the card's text")

    def outward(job):
        if job["name"] == "Pack":
            raise ValueError("refused")
        return ["it posts to #eng"]
    monkeypatch.setattr(cronjob_consent, "outward_reasons", outward)
    chat.answer()
    wait_until(lambda: len(chat.sent) > 1, what="the kept job's own card")
    chat.answer("deny")
    assert "not saved" in chat.settled()
    assert [text for _chat, _thread, text in chat.sent[2:]] == (
        ['Could not be saved (its first run passed, or it was refused): "Pack"'] if other_fails else [])
    assert chat.store.load_jobs() == []


def test_a_chat_reset_while_the_job_was_saving_gets_no_late_line(chat, monkeypatch):
    from approval import gate
    from tools import cronjob_tools

    def refuse(_args):
        gate.clear_session("chat")  # /new lands during the save: the chat belongs to a newer conversation
        return json.dumps({"success": False, "error": "refused"})
    chat.propose(_SOON)
    wait_until(lambda: chat.sent, what="the card's text")
    monkeypatch.setattr(cronjob_tools, "_cronjob_handler", refuse)
    chat.answer()
    chat.settled()
    assert len(chat.sent) == 1


@pytest.mark.parametrize("ending, told", [("failed", True), ("destination_refused", False), ("reset", False)])
def test_a_kept_job_whose_own_card_never_arrived_is_reported_where_the_chat_can_still_be_reached(
        chat, monkeypatch, ending, told):
    """The person allowed the job and saw nothing after it: not a decline, not a timeout. A destination the
    connector refused gets nothing more, and a chat reset meanwhile belongs to a newer conversation."""
    from approval import gate
    from tools import cronjob_consent

    def fault(text):
        if ending != "destination_refused" and "Asks every time" not in text:
            return None  # only the card is rejected: a later short line gets through
        if ending == "reset":
            gate.clear_session("chat")
        raw = {"success": False, "code": "egress_declined"} if ending == "destination_refused" else None
        return SimpleNamespace(success=False, error="rejected", raw_response=raw)
    chat.propose(_SOON)
    wait_until(lambda: chat.sent, what="the card's text")
    monkeypatch.setattr(cronjob_consent, "outward_reasons", lambda job: ["it posts to #eng"])
    chat.faults.append(fault)
    chat.answer()
    assert "not saved" in chat.settled()
    assert chat.store.load_jobs() == []
    assert len(chat.attempts) == 1 and "Asks every time" in chat.attempts[0]  # the card, tried once
    assert [text for _chat, _thread, text in chat.sent[1:]] == (
        ['Could not be saved (its first run passed, or it was refused): "Check-in"'] if told else [])
