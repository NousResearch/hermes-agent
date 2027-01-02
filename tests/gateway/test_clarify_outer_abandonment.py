"""An outer timeout keeps gateway cleanup, but cannot become a plugin answer."""
from concurrent.futures import Future
from unittest.mock import patch

import pytest

from approval import clarify_gateway as cm
from approval.clarify_scope import ClarifyWaitAbandoned, ClarifyWaitScope, bind_wait_scope
from tests.gateway.test_clarify_card_retire_on_timeout import (
    _CardAdapter, _THREE_QUESTIONS, _run_clarify,
)


def test_abandoned_nested_clarify_retires_card_without_rearming_or_next_question():
    scope = ClarifyWaitScope()

    class Adapter(_CardAdapter):
        async def send_clarify(self, **kwargs):
            response = await super().send_clarify(**kwargs)
            scope.cancel()  # Outer deadline, after registration and send, before waiting.
            return response

    adapter = Adapter()
    try:
        with bind_wait_scope(scope), pytest.raises(ClarifyWaitAbandoned):
            _run_clarify(adapter, questions=_THREE_QUESTIONS, via_tool=True)
        assert len(adapter.asked) == len(adapter.retired) == 1
        assert adapter.resumed == 0
        assert not cm.has_pending("sk1")
    finally:
        cm.clear_session("sk1")


def test_abandoned_wait_disarms_late_delivery_fallback(monkeypatch):
    import gateway.run as gateway_run
    from gateway.run_turn_runner_clarify_delivery import _clarify_send_then_wait

    scope = ClarifyWaitScope()
    future = Future()
    monkeypatch.setattr(gateway_run, "_approval_send_outcome", lambda *a, **kw: "ambiguous")
    with bind_wait_scope(scope):
        entry = cm.register("outer-cancel", "outer-cancel-session", "Continue?", None)
        original_wait = entry.event.wait

        def wait(timeout):
            scope.cancel()
            return original_wait(timeout)

        monkeypatch.setattr(entry.event, "wait", wait)
        response, answered = _clarify_send_then_wait(
            future, clarify_id=entry.clarify_id, session_key=entry.session_key, clarify_mod=cm,
            fallback=lambda: pytest.fail("abandoned prompt tried a late fallback"),
        )
    assert response == cm.CANCELLED and not answered
    assert not cm.has_pending(entry.session_key)
    monkeypatch.setattr(gateway_run, "_approval_send_outcome", lambda *a, **kw: "failed")
    future.set_result(None)


@pytest.mark.parametrize("outcome", ["failed", "declined", "ambiguous", "sent"])
def test_abandonment_during_send_ack_cannot_fallback_or_clear_successor(monkeypatch, outcome):
    import gateway.run as gateway_run
    from gateway.run_turn_runner_clarify_delivery import _clarify_send_then_wait

    scope = ClarifyWaitScope()
    def disposition(*args, **kwargs):
        scope.cancel()
        cm.register("successor", "ack-session", "New turn?", None)
        return outcome

    monkeypatch.setattr(gateway_run, "_approval_send_outcome", disposition)
    try:
        with bind_wait_scope(scope):
            cm.register("abandoned", "ack-session", "Old turn?", None)
            # The gateway callback is on another context, as in the real gateway.
            def external_disposition(*args, **kwargs):
                with bind_wait_scope(None):
                    return disposition(*args, **kwargs)
            monkeypatch.setattr(gateway_run, "_approval_send_outcome", external_disposition)
            reply = _clarify_send_then_wait(
                None, clarify_id="abandoned", session_key="ack-session", clarify_mod=cm,
                fallback=lambda: pytest.fail("abandoned send retried as text"),
            )
        assert reply == (cm.CANCELLED, False)
        assert cm.resolve_gateway_clarify("successor", "still active")
    finally:
        cm.clear_session("ack-session")


@pytest.mark.parametrize("outcome", ["failed", "declined"])
def test_late_watch_rechecks_ownership_after_disposition(monkeypatch, outcome):
    from gateway.run_turn_runner_clarify_delivery import _LateFailureWatch
    scope = ClarifyWaitScope()
    with bind_wait_scope(scope):
        cm.register("late-owned", "late-session", "Old?", None)
    cm.register("late-other", "late-session", "Other?", None)
    future = Future()
    watch = _LateFailureWatch(
        future, clarify_id="late-owned", session_key="late-session", clarify_mod=cm,
        fallback=lambda: pytest.fail("cancelled watch retried as text"),
    )
    def disposition(_future):
        scope.cancel()  # after _armed was read, before fallback/release
        return outcome
    monkeypatch.setattr(watch, "_outcome", disposition)
    try:
        # Invoke directly: Future logs callback exceptions rather than raising them.
        watch._on_card_done(future)
        assert cm.resolve_gateway_clarify("late-other", "still active")
    finally:
        watch.disarm()
        cm.clear_session("late-session")


def test_queued_text_fallback_does_not_start_after_abandonment():
    import asyncio
    from gateway.run_turn_runner_clarify_delivery import text_fallback_coro
    from tests.gateway.test_clarify_delivery_fallback import _CardAdapter

    async def unused_card():
        pytest.fail("native card should not be sent")
    adapter = _CardAdapter(unused_card)
    scope = ClarifyWaitScope()
    with bind_wait_scope(scope):
        cm.register("queued", "queued-session", "Old?", None)
    queued = text_fallback_coro(adapter, chat_id="42", clarify_id="queued", question="Old?", choices=None)
    scope.cancel()
    assert queued is not None
    result = asyncio.run(queued)
    assert result.success is False
    assert adapter.sent_text == []
    assert not cm.has_pending("queued-session")


@pytest.mark.parametrize("pending", [True, False])
def test_text_fallback_push_marker_and_pending_fence_compose(pending):
    """#132516's human-decision marker rides only on a fallback whose prompt is still pending."""
    import asyncio
    from gateway.run_turn_runner_clarify_delivery import text_fallback_coro
    from tests.gateway.test_clarify_delivery_fallback import _CardAdapter

    class Adapter(_CardAdapter):
        def __init__(self):
            super().__init__(None)
            self.sent_metadata = []

        async def send(self, chat_id, content, reply_to=None, metadata=None):
            self.sent_metadata.append(metadata)
            return await super().send(chat_id, content, reply_to=reply_to, metadata=metadata)

    adapter = Adapter()
    cm.register("marked", "marked-session", "Which env?", None)
    try:
        queued = text_fallback_coro(adapter, chat_id="42", clarify_id="marked", question="Which env?",
                                    choices=None, session_key="marked-session", metadata={"thread_id": "t1"})
        if not pending:
            assert cm.cancel_prompt("marked")  # settled while the fallback was queued
        assert asyncio.run(queued).success is pending
        assert adapter.sent_metadata == ([{"thread_id": "t1", "is_approval_prompt": True}] if pending else [])
    finally:
        cm.clear_session("marked-session")


@pytest.mark.parametrize("cancel_at", ["boundary", "flush", "queued"])
def test_initial_card_never_starts_after_outer_abandonment(monkeypatch, cancel_at):
    import asyncio
    from types import SimpleNamespace
    from gateway.run_turn_runner import TurnRunner
    from tools.clarify_tool import clarify_tool
    scope = ClarifyWaitScope()
    adapter = _CardAdapter()
    runner = object.__new__(TurnRunner)
    def cancel():
        scope.cancel()
        with bind_wait_scope(None):
            cm.register("initial-successor", "initial-session", "New?", None)
    def flush(**kwargs):
        if cancel_at == "flush":
            cancel()
    runner._ctx = SimpleNamespace(
        _status_adapter=adapter, _status_chat_id="42", _status_thread_metadata={},
        session_key="initial-session", stream_consumer_holder=[SimpleNamespace(flush_pending_sync=flush)])
    runner._close_native_stream_boundary = lambda *a, **kw: cancel() if cancel_at == "boundary" else None
    def schedule(coro, label):
        if cancel_at == "queued" and label == "Clarify send failed to schedule":
            cancel()
        result = asyncio.run(coro)
        return SimpleNamespace(result=lambda timeout=None: result)
    runner._schedule = schedule
    events = []

    def fake_invoke_hook(name, **kwargs):
        if name.startswith("on_human_input_"):
            events.append((name, kwargs.get("outcome")))
        return []
    try:
        with bind_wait_scope(scope), pytest.raises(ClarifyWaitAbandoned), \
                patch("hermes_cli.plugins.invoke_hook", side_effect=fake_invoke_hook):
            clarify_tool([{"question": "Old?"}], callback=runner._clarify_callback_sync)
        assert adapter.asked == []
        # The withdrawn prompt resolves its observers once, as the gateway's cancellation.
        assert events == [("on_human_input_request", None), ("on_human_input_resolved", "cancelled")]
        assert cm.resolve_gateway_clarify("initial-successor", "still active")
    finally:
        cm.clear_session("initial-session")


def test_card_held_for_its_explanation_is_withdrawn_after_outer_abandonment():
    """The card waits for its explanation's send (#102413); an outer deadline in that wait posts no card."""
    import asyncio
    import concurrent.futures
    from types import SimpleNamespace
    from gateway.run_turn_runner import TurnRunner
    from tools.clarify_tool import clarify_tool
    scope = ClarifyWaitScope()
    adapter = _CardAdapter()
    explanation = concurrent.futures.Future()
    runner = object.__new__(TurnRunner)
    runner._approval_owner = None
    runner._clarify_context_send = explanation
    runner._ctx = SimpleNamespace(
        _status_adapter=adapter, _status_chat_id="42", _status_thread_metadata={},
        session_key="explained-session", stream_consumer_holder=[None], _run_still_current=lambda: True)
    runner._close_native_stream_boundary = lambda *a, **kw: None

    async def abandon_while_explanation_sends(coro):
        card = asyncio.ensure_future(coro)
        for _ in range(5):
            await asyncio.sleep(0)
        assert not card.done()  # admitted by the pending fence, now held for its explanation
        scope.cancel()
        with bind_wait_scope(None):
            cm.register("explained-successor", "explained-session", "New?", None)
        explanation.set_result(True)
        return await card

    def schedule(coro, label):
        if label == "Clarify send failed to schedule":
            coro = abandon_while_explanation_sends(coro)
        fut = concurrent.futures.Future()
        fut.set_result(asyncio.run(coro))
        return fut
    runner._schedule = schedule
    events = []

    def fake_invoke_hook(name, **kwargs):
        if name.startswith("on_human_input_"):
            events.append((name, kwargs.get("outcome")))
        return []
    try:
        with bind_wait_scope(scope), pytest.raises(ClarifyWaitAbandoned), \
                patch("hermes_cli.plugins.invoke_hook", side_effect=fake_invoke_hook):
            clarify_tool([{"question": "Old?"}], callback=runner._clarify_callback_sync)
        assert adapter.asked == []
        assert events == [("on_human_input_request", None), ("on_human_input_resolved", "cancelled")]
        assert cm.resolve_gateway_clarify("explained-successor", "still active")
    finally:
        cm.clear_session("explained-session")


@pytest.mark.parametrize("settle,at", [
    ("clear", "boundary"), ("clear", "queued"), ("cancel", "boundary"), ("answer", "boundary"), ("answer", "queued"),
])
def test_prompt_settled_before_its_card_posts_keeps_its_outcome(caplog, settle, at):
    """Cleared by another turn's teardown (``clear_session``), cancelled, or answered before the
    pending fence lets its card go: no card, and the outcome is upstream's (``cancelled`` through the
    withdrawn-card path, or the answer), never a ``timed_out`` or a send failure."""
    import asyncio
    import concurrent.futures
    import logging
    from types import SimpleNamespace
    from gateway.run_turn_runner import TurnRunner
    adapter = _CardAdapter()
    runner = object.__new__(TurnRunner)
    runner._approval_owner = None
    runner._ctx = SimpleNamespace(
        _status_adapter=adapter, _status_chat_id="42", _status_thread_metadata={},
        session_key="settled-session", stream_consumer_holder=[None])

    def settle_prompt():
        entry = cm.get_pending_for_session("settled-session", include_choice_prompts=True)
        if settle == "clear":
            assert cm.clear_session("settled-session") == 1
        else:
            assert cm.resolve_gateway_clarify(entry.clarify_id, cm.CANCELLED if settle == "cancel" else "staging")
    runner._close_native_stream_boundary = lambda *a, **kw: settle_prompt() if at == "boundary" else None

    def schedule(coro, label):
        if at == "queued" and label == "Clarify send failed to schedule":
            settle_prompt()  # after scheduling, before the send coroutine starts
        fut = concurrent.futures.Future()
        fut.set_result(asyncio.run(coro))
        return fut
    runner._schedule = schedule
    question = [{"qid": "q0", "question": "Which env?", "choices": ["a", "b"], "multi_select": False}]
    try:
        with patch.object(cm, "get_clarify_timeout", return_value=0.05), caplog.at_level(logging.WARNING):
            reply = runner._clarify_callback_sync(question)
        warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
                    and r.name in ("gateway.run", "gateway.run_turn_runner_clarify_delivery")]
        if settle == "answer":
            assert reply == {"answers": {"q0": "staging"}, "outcome": "submitted"}
            assert warnings == []
        else:
            assert reply == {"answers": {}, "outcome": "cancelled"}
            assert warnings == ["Prompt send failed: clarify prompt withdrawn before posting"]  # upstream's own
        assert adapter.asked == []  # the fence posts no card for a settled prompt
    finally:
        cm.clear_session("settled-session")


@pytest.mark.parametrize("error", ["Bad Request: BUTTON_TYPE_INVALID", "egress declined: destination not allowed"])
def test_closed_turns_failed_card_spares_the_next_turns_prompt(error):
    """The turn closes while its card is in flight (``_cancel_abandoned_tasks`` withdraws its prompt) and
    the next turn asks before the card fails. The late failure re-asks nothing as text and tears down
    only its own prompt, so the successor's question stays answerable."""
    import asyncio
    import concurrent.futures
    import threading
    from types import SimpleNamespace
    from gateway.platforms.base import SendResult
    from gateway.run_turn_followup_ack import _cancel_abandoned_tasks
    from gateway.run_turn_runner import TurnRunner
    from tests.gateway.test_clarify_delivery_fallback import _CardAdapter as _TextFallbackAdapter

    class _Owner:  # the closing turn's generation still owns the session
        def _is_session_run_current(self, session_key, generation):
            return True

        def _release_running_agent_state(self, session_key, *, run_generation=None):
            return False

    runner = object.__new__(TurnRunner)
    runner._approval_owner = None
    runner._close_native_stream_boundary = lambda *a, **kw: None

    async def card():
        loop = SimpleNamespace(call_soon_threadsafe=lambda fn: fn())
        _cancel_abandoned_tasks(SimpleNamespace(get_loop=lambda: loop), [], runner._ctx, _Owner())
        cm.register("successor", "closed-session", "New?", None)
        return SendResult(success=False, error=error)

    adapter = _TextFallbackAdapter(card)
    runner._ctx = SimpleNamespace(
        _status_adapter=adapter, _status_chat_id="42", _status_thread_metadata=None, session_key="closed-session",
        stream_consumer_holder=[None], abandoned=threading.Event(), run_generation=1, agent_holder=[None],
        streaming_tts_consumer_holder=[None])

    def schedule(coro, label):
        fut = concurrent.futures.Future()
        fut.set_result(asyncio.run(coro))
        return fut
    runner._schedule = schedule
    try:
        with patch.object(cm, "get_clarify_timeout", return_value=0.05):
            assert runner._ask_clarify_question("Old?", ["a", "b"], False)[1] is False
        assert runner._ctx.abandoned.is_set() and adapter.cards == 1
        assert adapter.sent_text == []  # no plain-text re-ask of the withdrawn question
        assert cm.resolve_gateway_clarify("successor", "still active")
    finally:
        cm.clear_session("closed-session")


def test_late_card_failure_after_an_answer_keeps_the_answer(monkeypatch):
    """The late watch releases the waiter only for a prompt still pending: a card that fails after the
    ack window, once the user has already answered, cannot turn the answer into a delivery notice."""
    import gateway.run as gateway_run
    from gateway.platforms.base import SendResult
    from gateway.run_turn_runner_clarify_delivery import _clarify_send_then_wait
    real_outcome = gateway_run._approval_send_outcome
    first = iter(["ambiguous"])  # the card's ack window ran out: the watch arms
    monkeypatch.setattr(gateway_run, "_approval_send_outcome",
                        lambda fut, timeout: next(first, None) or real_outcome(fut, timeout))
    card = Future()
    entry = cm.register("late-answered", "late-answered-session", "Which env?", None)
    real_wait = entry.event.wait

    def wait(timeout):
        assert cm.resolve_gateway_clarify("late-answered", "staging")
        card.set_result(SendResult(success=False, error="card failed late"))  # watch callback runs here
        return real_wait(timeout)
    monkeypatch.setattr(entry.event, "wait", wait)
    try:
        assert _clarify_send_then_wait(card, clarify_id="late-answered", session_key="late-answered-session",
                                       clarify_mod=cm, fallback=None) == ("staging", True)
    finally:
        cm.clear_session("late-answered-session")


@pytest.mark.parametrize("abandoned", [True, False])
def test_touched_question_panel_ends_only_with_its_abandoned_call(monkeypatch, abandoned):
    """A local viewer's panel waits outside the queue, and every pick or keystroke starts its timeout again
    (``clarify.activity``): an abandoned call's wait ends all the same, a live call's goes on to its answer."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    from functools import partial
    from gateway import session_server_requests as requests
    from gateway.session_clarify_batch import ask_clarify_batch
    from tests.gateway.test_local_viewer_clarify_batch import _turn
    from tests.waiting import wait_until
    from tools.clarify_tool import clarify_tool
    from tools.context import propagate_context_to_thread

    monkeypatch.setattr(cm, "get_clarify_timeout", lambda: 1)
    turn, peer = _turn()
    events, scope = turn._approval_owner[0].sessions["s1"].event_stream, ClarifyWaitScope()

    def ask():
        return clarify_tool([{"question": "Where?"}], callback=partial(ask_clarify_batch, turn))

    with ThreadPoolExecutor(1) as pool:
        with bind_wait_scope(scope):
            asked = pool.submit(propagate_context_to_thread(ask))
        frame = wait_until(lambda: next((f for f in peer.frames if f.get("method") == "clarify"), None))
        if abandoned:
            scope.cancel()
        until = time.monotonic() + (8 if abandoned else 2)  # both longer than the question's own timeout
        while not asked.done() and time.monotonic() < until:
            requests.renew(frame["id"], events)
            time.sleep(0.05)
        assert asked.done() is abandoned
        if abandoned:
            assert isinstance(asked.exception(), ClarifyWaitAbandoned)
            assert not requests.renew(frame["id"], events) and requests.open_requests(events, "s1") == []
        else:
            requests.resolve({"id": frame["id"], "result": {"answers": {"q0": "staging"}}})
            assert "staging" in asked.result(timeout=5)
