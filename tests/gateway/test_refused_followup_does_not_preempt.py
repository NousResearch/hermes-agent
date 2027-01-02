"""A busy copy of an already admitted message must not preempt the running turn (#118349, #149150).

Incident: a Slack ``message_changed`` replay of a thread root (same ts as an already admitted row,
other content) reached ``_hm_admit_to_fifo`` while the user's genuine reply was running.
``_hm_busy_preempt`` interrupted the run, then ``admit_message`` refused the copy with
``admission_conflict`` (ALREADY_ADMITTED_REPLY): the genuine turn ended with api_calls=0 and
nothing replaced it. The lookup runs against a real ``SessionAuthority`` and ``state.db``.
"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_envelope import native_principal_id, native_request_id
from gateway.session_ingress import ALREADY_ADMITTED_REPLY

ROOT_TS = "1797287756.129739"


def _source():
    return SessionSource(platform=Platform.SLACK, chat_id="C1", chat_type="channel",
                         user_id="U1", thread_id=ROOT_TS)


def _event(message_id, text="thread root replayed by message_changed"):
    return MessageEvent(text=text, message_type=MessageType.TEXT, source=_source(), message_id=message_id)


def _admit_root(owner):
    """The thread root as admission committed it earlier in this route's session."""
    source = _source()
    ref = owner.register(source)
    owner.persistence.admissions.admit(
        epoch=owner.epoch, principal_id=native_principal_id(source), session_id=ref.session_id,
        request_id=native_request_id(ROOT_TS), payload={'native_text_v1': {'text': 'the original root'}})


def _busy_runner(mode="interrupt"):
    runner = object.__new__(GatewayRunner)
    agent = SimpleNamespace(interrupt=lambda *a, **k: None)
    state = SimpleNamespace(turn=SimpleNamespace(started_ts=100.0, agent=agent, busy_ack_ts=0))
    runner._draining = False
    runner._peek_session_state = lambda _key: state
    runner._effective_busy_input_mode = lambda _source: mode
    runner._effective_busy_text_mode = lambda _source: mode
    runner._delivery_adapter_for = lambda _source: object()
    runner._clarify_takeover = lambda *_a: False
    runner._route_plaintext_approval_while_busy = AsyncMock(return_value=False)
    runner._hm_post_admission_consume = AsyncMock(return_value=(False, None))
    runner._resolve_busy_steer_or_redirect = AsyncMock(
        return_value=SimpleNamespace(steered=mode == "steer", redirected=False, effective_mode=mode))
    runner._busy_interrupt_and_ack = AsyncMock()
    return runner


async def _follow_up(owner, runner, event, reply):
    key = "slack:C1:" + ROOT_TS
    with patch("gateway.session_ingress.admit_message", new_callable=AsyncMock, return_value=reply) as admit:
        result = await runner._hm_admit_to_fifo(owner, event, event.source, key, True)
    return result, admit


@pytest.mark.asyncio
async def test_already_admitted_copy_does_not_interrupt_running_turn(owner):
    _admit_root(owner)
    runner = _busy_runner()
    (owned, reply), admit = await _follow_up(owner, runner, _event(ROOT_TS), ALREADY_ADMITTED_REPLY)

    assert (owned, reply) == (True, ALREADY_ADMITTED_REPLY)
    admit.assert_awaited_once()  # admission still answers the copy (resolves or refuses it)
    # The copy was never committed: the turn it would have replaced must keep running.
    runner._busy_interrupt_and_ack.assert_not_awaited()
    runner._resolve_busy_steer_or_redirect.assert_not_awaited()


@pytest.mark.asyncio
async def test_already_admitted_copy_is_not_consumed_as_a_steer(owner):
    _admit_root(owner)
    runner = _busy_runner("steer")
    (owned, reply), admit = await _follow_up(owner, runner, _event(ROOT_TS), ALREADY_ADMITTED_REPLY)

    assert (owned, reply) == (True, ALREADY_ADMITTED_REPLY)
    runner._resolve_busy_steer_or_redirect.assert_not_awaited()  # never injected into the running turn
    admit.assert_awaited_once()


@pytest.mark.asyncio
async def test_new_follow_up_still_interrupts_running_turn(owner):
    _admit_root(owner)
    runner = _busy_runner()
    await _follow_up(owner, runner, _event("1797287799.000100", "a genuinely new reply"), None)

    runner._busy_interrupt_and_ack.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["edit_revision", "sender"])
async def test_distinct_input_with_admitted_id_still_interrupts(owner, change):
    _admit_root(owner)
    runner = _busy_runner()
    event = _event(ROOT_TS, "a distinct input")
    if change == "edit_revision":
        event.edit_revision = "r2"
    else:
        event.source = replace(event.source, user_id="U2")
    await _follow_up(owner, runner, event, None)

    runner._busy_interrupt_and_ack.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_lookup_keeps_the_busy_action(owner):
    _admit_root(owner)
    runner = _busy_runner()
    with patch("gateway.session_ingress._find_native_admission", side_effect=RuntimeError("db gone")):
        await _follow_up(owner, runner, _event(ROOT_TS), ALREADY_ADMITTED_REPLY)

    runner._busy_interrupt_and_ack.assert_awaited_once()  # fails open: the follow-up keeps its busy action
