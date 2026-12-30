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


# --- Atom: a local route whose card registration is refused ---------------------------------


def test_local_card_refused_releases_at_once_instead_of_a_silent_text_send(loop, monkeypatch):
    """A local viewer's card is the registered prompt; ``LocalSessionAdapter.send`` publishes
    nothing. When registration is refused (``stale_generation``: the turn is not the session's
    running claim), the plain-text fallback ACKed a message no one received and the turn waited
    the whole clarify_timeout behind ``Running clarify``. Real adapter + real ``_send_shared_clarify``."""
    from gateway.platforms.base import Platform
    from gateway.session_local import LocalSessionAdapter
    from hermes_state_runtime import RuntimeStoreError

    class _RefusingAuthority:
        sessions = {"s1": SimpleNamespace(controls=SimpleNamespace(snapshot=lambda *a: None))}

        def register_clarify(self, *a, **k):
            raise RuntimeStoreError("stale_generation")

    adapter = LocalSessionAdapter(SimpleNamespace(sessions={}))
    adapter.pause_typing_for_chat = lambda chat_id: None
    runner = _runner(adapter, loop, monkeypatch, timeout=30)
    runner._ctx.source = SimpleNamespace(platform=Platform.LOCAL)
    runner._approval_owner = (_RefusingAuthority(), "s1", 7)
    started = time.monotonic()
    response, answered = runner._ask_clarify_question("Pick?", ["alpha", "beta"], False)
    assert (response, answered) == (UNDELIVERED + "]", False)
    assert time.monotonic() - started < 10  # never the 30 s clarify_timeout
    assert cm.get_pending_for_session("sk-fallback", include_choice_prompts=True) is None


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
