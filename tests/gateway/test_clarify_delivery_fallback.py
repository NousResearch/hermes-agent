"""A clarify card that cannot render is retried as plain text, and a card that fails late does
not pass for user inactivity (#112684).

Real ``TurnRunner._clarify_callback_sync`` + real ``approval.clarify_gateway`` + a real gateway loop
thread; the adapter is Telegram-shaped (``SendResult`` shapes from
``plugins/platforms/telegram/adapter.py::_send_prompt``) with a native ``send_clarify`` override.
"""

import asyncio
import json
import threading
import time
from types import SimpleNamespace

import pytest

from gateway.platforms.base import BasePlatformAdapter, SendResult
from approval import clarify_gateway as cm

UNDELIVERED = "[clarify prompt could not be delivered"  # prefix shared by every delivery notice
PICK = [{"qid": "q0", "question": "Pick?", "choices": ["alpha", "beta"], "multi_select": False}]


class _CardAdapter(BasePlatformAdapter):
    """Native card override; ``card`` is the coroutine function the card send runs."""

    def __init__(self, card):
        self.card = card
        self.sent_text: list[str] = []
        self.cards = 0
        self.on_text_sent = None

    def pause_typing_for_chat(self, chat_id):
        return None

    def resume_typing_for_chat(self, chat_id):
        return None

    async def send_clarify(self, **kwargs):
        self.cards += 1
        return await self.card()

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent_text.append(content)
        if self.on_text_sent is not None:
            callback, self.on_text_sent = self.on_text_sent, None
            callback()
        return SendResult(success=True, message_id="t1")

    async def retire_clarify_card(self, clarify_id, notice):
        return None

    async def connect(self):
        return True

    async def disconnect(self):
        return None

    async def get_chat_info(self, chat_id):
        return {}


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)


def _runner(adapter, loop, monkeypatch, timeout=5):
    from gateway.run_turn_runner import TurnRunner

    runner = object.__new__(TurnRunner)
    runner._ctx = SimpleNamespace(
        _status_adapter=adapter, _status_chat_id="42", _status_thread_metadata=None,
        session_key="sk-fallback", stream_consumer_holder=[None], _loop_for_step=loop)
    runner._close_native_stream_boundary = lambda *a, **k: None
    monkeypatch.setattr(cm, "get_clarify_timeout", lambda: timeout)
    return runner


def test_abandoned_worker_cannot_register_a_late_question(loop, monkeypatch):
    adapter = _CardAdapter(None)
    runner = _runner(adapter, loop, monkeypatch, timeout=2)
    runner._ctx.abandoned = threading.Event()
    runner._ctx.abandoned.set()
    _answer_once_text_prompt_is_seen(adapter, "beta")
    assert runner._ask_clarify_question("Pick?", ["alpha", "beta"], False) == (cm.CANCELLED, False)
    assert not cm.has_pending("sk-fallback")
    assert not adapter.cards and not adapter.sent_text


def _answer_once_text_prompt_is_seen(adapter, text):
    """Answer causally from the adapter's plain-text send, never from a timing poll."""
    adapter.on_text_sent = lambda: cm.attempt_text_response(
        cm.get_pending_for_session("sk-fallback", include_choice_prompts=True).clarify_id, text)


# --- Atom: the platform rejects the native card -> plain-text question instead of a sentinel ---


def test_rejected_card_is_reasked_as_plain_text_and_the_typed_answer_counts(loop, monkeypatch):
    async def rejected():
        return SendResult(success=False, error="Bad Request: BUTTON_TYPE_INVALID")

    adapter = _CardAdapter(rejected)
    _answer_once_text_prompt_is_seen(adapter, "2")
    reply = _runner(adapter, loop, monkeypatch)._clarify_callback_sync(PICK)
    assert reply == {"answers": {"q0": "beta"}, "outcome": "submitted"}  # the numbered text prompt maps "2" back to the choice
    assert adapter.cards == 1
    assert len(adapter.sent_text) == 1 and "1. alpha" in adapter.sent_text[0]


def test_declined_card_is_never_reasked_as_text(loop, monkeypatch):
    """A connector egress DECLINE refused the destination: re-sending the question as text into
    that chat is the exfiltration the guard exists to stop."""
    async def declined():
        return SendResult(success=False, error="egress declined: destination not allowed")

    adapter = _CardAdapter(declined)
    reply = _runner(adapter, loop, monkeypatch)._clarify_callback_sync(PICK)
    assert reply["outcome"] == "undelivered"
    assert reply["notice"].startswith(UNDELIVERED)
    assert adapter.sent_text == []


# --- Atom: the card send outruns the ack window, then fails -------------------------------


def test_card_failing_after_the_ack_window_falls_back_to_text_instead_of_waiting(loop, monkeypatch):
    from gateway import run_turn_runner_clarify_delivery as delivery

    monkeypatch.setattr(delivery, "SEND_ACK_WINDOW", 0.2)

    async def late_failure():
        await asyncio.sleep(0.6)
        return SendResult(success=False, error="Timed out: pool timeout")

    adapter = _CardAdapter(late_failure)
    _answer_once_text_prompt_is_seen(adapter, "beta")
    started = time.monotonic()
    reply = _runner(adapter, loop, monkeypatch, timeout=30)._clarify_callback_sync(PICK)
    elapsed = time.monotonic() - started
    assert reply["answers"] == {"q0": "beta"}
    assert len(adapter.sent_text) == 1  # the plain-text prompt was actually sent, once
    assert elapsed < 0.2 + 2  # released right after the ack window + late failure, never clarify_timeout


def test_card_resolving_ambiguous_after_the_ack_window_stays_armed_for_a_button_tap(loop, monkeypatch):
    """A relay lost-ack (``raw_response.ambiguous``) after the window means the card MAY have posted:
    the registration must stay armed so the user's later button tap still answers — the same
    invariant ``_abort_for_outcome`` keeps for an immediate ambiguous outcome. Before: the late watch
    treated it like a definitive failure, released the wait with the delivery notice and the tap was
    lost (no pending entry)."""
    from gateway import run_turn_runner_clarify_delivery as delivery

    monkeypatch.setattr(delivery, "SEND_ACK_WINDOW", 0.2)

    async def late_ambiguous():
        await asyncio.sleep(0.6)
        return SendResult(success=False, raw_response={"ambiguous": True})

    adapter = _CardAdapter(late_ambiguous)
    pending_at_tap = []

    def _tap_button():
        time.sleep(1.5)
        entry = cm.get_pending_for_session("sk-fallback", include_choice_prompts=True)
        pending_at_tap.append(entry)
        if entry is not None:
            cm.resolve_gateway_clarify(entry.clarify_id, "beta")
    tap = threading.Thread(target=_tap_button, daemon=True)
    tap.start()

    response, answered = _runner(adapter, loop, monkeypatch, timeout=30)._ask_clarify_question(
        "Pick?", ["alpha", "beta"], False)
    tap.join(timeout=5)  # never let a late tap leak into the next test's registration
    assert pending_at_tap and pending_at_tap[0] is not None  # still armed when the tap arrived
    assert (response, answered) == ("beta", True)
    assert adapter.sent_text == []  # possibly-delivered: never re-sent as text


def test_card_and_text_both_failing_late_release_the_wait_with_the_delivery_notice(loop, monkeypatch):
    """Before: a card whose send failed after the window left the agent blocked for the whole
    clarify_timeout and then reported ``[user did not respond within Nm]`` for a question the user
    never saw."""
    from gateway import run_turn_runner_clarify_delivery as delivery

    monkeypatch.setattr(delivery, "SEND_ACK_WINDOW", 0.2)

    async def late_failure():
        await asyncio.sleep(0.6)
        return SendResult(success=False, error="Timed out: pool timeout")

    class _NoTextEither(_CardAdapter):
        async def send(self, chat_id, content, reply_to=None, metadata=None):
            self.sent_text.append(content)
            return SendResult(success=False, error="Timed out")

    adapter = _NoTextEither(late_failure)
    started = time.monotonic()
    response, answered = _runner(adapter, loop, monkeypatch, timeout=30)._ask_clarify_question(
        "Pick?", ["alpha", "beta"], False)
    assert (response, answered) == (UNDELIVERED + "]", False)
    assert time.monotonic() - started < 10
    assert len(adapter.sent_text) == 1  # the text fallback was tried exactly once


def test_card_declined_after_the_ack_window_releases_with_the_declined_notice(loop, monkeypatch):
    """A late connector DECLINE is as definitive as an immediate one: no text retry, and the
    notice names the refusal (``UNDELIVERED_DECLINED``) instead of the generic delivery failure."""
    from gateway import run_turn_runner_clarify_delivery as delivery

    monkeypatch.setattr(delivery, "SEND_ACK_WINDOW", 0.2)

    async def late_decline():
        await asyncio.sleep(0.6)
        return SendResult(success=False, error="egress declined: destination not allowed")

    adapter = _CardAdapter(late_decline)
    response, answered = _runner(adapter, loop, monkeypatch, timeout=30)._ask_clarify_question(
        "Pick?", ["alpha", "beta"], False)
    assert (response, answered) == (delivery.UNDELIVERED_DECLINED, False)
    assert adapter.sent_text == []


# --- Atom: no chat surface at all -----------------------------------------------------------


def test_no_status_adapter_reports_the_missing_surface_not_inactivity(loop, monkeypatch):
    runner = _runner(None, loop, monkeypatch)
    reply = runner._clarify_callback_sync(
        [{"qid": "q0", "question": "One?", "choices": ["a"], "multi_select": False}])
    assert reply["outcome"] == "undelivered"
    assert reply["notice"].startswith(UNDELIVERED)


# --- Atom: a question delivered as numbered text is the session's open question ------------


@pytest.mark.parametrize("late", [False, True])
def test_a_text_fallback_question_is_registered_for_viewers_and_a_later_owner(loop, monkeypatch, late):
    """The card fails (at once, or after the ack window) and the numbered text arrives: while the
    waiter is active the owner holds the same question it would for a native card."""
    from gateway import run_turn_runner_clarify_delivery as delivery

    monkeypatch.setattr(delivery, "SEND_ACK_WINDOW", 0.2)

    async def rejected():
        if late:
            await asyncio.sleep(0.6)  # health: allow HX013 -- a failure after the ack window is under test
        return SendResult(success=False, error="Bad Request: BUTTON_TYPE_INVALID")

    adapter = _CardAdapter(rejected)
    opened, settled = [], []

    def register_clarify(session_id, generation, entry, timeout_s=None):
        waiting = cm.get_pending_for_session("sk-fallback", include_choice_prompts=True)
        opened.append((entry.clarify_id, waiting is not None and waiting.clarify_id == entry.clarify_id))
        cm.attempt_text_response(entry.clarify_id, "beta")  # answered only once the owner holds it

    owner = SimpleNamespace(register_clarify=register_clarify,
                            sessions={"s": SimpleNamespace(controls=SimpleNamespace(snapshot=lambda *a: ()))})
    monkeypatch.setattr("gateway.session_prompt_restore.settle_prompt",
                        lambda _authority, _session_id, clarify_id: settled.append(clarify_id))
    runner = _runner(adapter, loop, monkeypatch, timeout=3)
    runner._approval_owner = (owner, "s", 1)
    response, answered = runner._ask_clarify_question("Pick?", ["alpha", "beta"], False)
    assert (response, answered) == ("beta", True) and len(adapter.sent_text) == 1
    [(clarify_id, while_waiting)] = opened
    assert while_waiting and settled == [clarify_id], "the question opened once, then settled"


@pytest.mark.parametrize("case", [
    "followup", "ack-off", "other-sender", "queue-mode", "text-queue", "held", "automation", "other-thread",
    "bot", "voice", "group",
])
def test_clarify_yields_to_a_waiting_telegram_dm_without_answering_for_the_user(
        case, tmp_path, loop, monkeypatch):
    """A second message sent before the question belongs to the next turn (#177636)."""
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_authority import LiveSession, SessionAuthority
    from tests.fixtures.storage_seed import seed_session, settle_claim
    from tests.gateway.fixtures.storage_handles import storage_handle

    async def declined():
        return SendResult(success=False, error="egress declined: destination not allowed")

    adapter = _CardAdapter(declined)
    turn = _runner(adapter, loop, monkeypatch)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", user_id="42")
    if case == "group":
        source.chat_type = "group"
    turn._ctx.source = source
    turn._ctx.mute_notification_reply = False
    turn._ctx._run_still_current = lambda: True
    notified = threading.Event()
    adapter.on_text_sent = notified.set
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "false" if case == "ack-off" else "true")
    turn._runner = SimpleNamespace(
        _effective_busy_input_mode=lambda _: "queue" if case == "queue-mode" else "interrupt",
        _effective_busy_text_mode=lambda _: "queue" if case == "text-queue" else "interrupt",
    )
    store = storage_handle(tmp_path)
    seed_session(store, "chat", "telegram")
    epoch = store.runtime.begin_epoch(instance_id="test")
    authority = SessionAuthority(turn._runner, profile_id="default", instance_id="test", epoch=epoch, persistence=store)
    live = authority.sessions["chat"] = LiveSession(source, "sk-fallback")

    def admit(key, sender, text, thread=None, automation=False):
        src = SessionSource(platform=Platform.TELEGRAM, chat_id="42", user_id=sender, thread_id=thread)
        envelope = {"source": dict(src.to_dict(), is_bot=False), "route": live.route, "event": {"message_id": key}}
        if case == "voice" and key == "two":
            envelope["message_type"] = "voice"
        if case == "bot" and key == "two":
            envelope["source"]["is_bot"] = True
        if automation:
            envelope["automation"] = {"kind": "notice"}
        identity = json.dumps([src.profile, "telegram", "42", thread, sender], separators=(",", ":"))
        store.admissions.admit(epoch=epoch, principal_id="messaging:" + identity, session_id="chat",
                               request_id=key, payload={"text": text, "native_text_v1": envelope})

    admit("one", "42", "Make a PDF")
    running = store.admissions.claim(epoch=epoch, session_id="chat")
    authority.executing["chat"] = running.generation
    turn._approval_owner = authority, "chat", running.generation
    admit("two", "43" if case == "other-sender" else "42", "https://example.org/source",
          thread="9" if case == "other-thread" else None, automation=case == "automation")
    if case == "held":
        live.held_requests.add("two")
    questions = [dict(qid="q0", question="Which link?", choices=None, multi_select=False)]
    reply = turn._clarify_callback_sync(questions)
    if case in {"followup", "ack-off"}:
        from agent.i18n import t
        assert turn._clarify_callback_sync(questions) == reply
        if case == "followup":
            assert notified.wait(timeout=3)
        assert adapter.cards == 0
        assert adapter.sent_text == ([t("gateway.busy.queued_head")] if case == "followup" else [])
        assert reply["outcome"] == "cancelled" and not reply["answers"]
        assert "queued" in reply["notice"] and "example.org" not in reply["notice"]
        assert cm.get_pending_for_session("sk-fallback") is None
    else:
        assert adapter.cards == 1
        assert reply["outcome"] == "undelivered"

    settle_claim(store, running, "completed")
    following = store.admissions.claim(epoch=epoch, session_id="chat")
    assert following.request_id == "two" and following.payload["text"] == "https://example.org/source"
    settle_claim(store, following, "completed")
    assert store.admissions.claim(epoch=epoch, session_id="chat") is None
