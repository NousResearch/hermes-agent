"""A chat turn that dies mid-flight must never leave the chat with bare silence (t_8c32070b).

The observed incident: a DM got the 💭 status line, then the turn ground for 49 minutes while
the chat saw nothing; a mid-turn provider failure (the 429/503 class this board's attempt
history is full of) is the sharper edge — the chat either receives a short explicit failure
notice or the reply is retried. These pin the notice path at the admission seam the adapter
sends from: the value ``admit_message`` returns to the waiting adapter lifecycle, and — for a
fast failure that settles before the admitting caller registers its delivery waiter (the
same race ``test_native_reply_delivered_once`` pins for a *successful* reply) — the drain's
own ``deliver_settled`` send. Exactly one notice, on either timing, never silence.

A bot peer is the exception (#137027, ``gateway/bot_peer_notices``): any message starts a turn
on its side, so a notice here answers a notice there forever. Bot-peer failures stay silent in
the chat and loud in gateway.log — both timings pinned below.
"""
import asyncio

import pytest

from gateway.session_contract import Submission


async def _failure_authority(tmp_path, monkeypatch, *, turn_started, gate=None):
    """Authority whose turn dies mid-flight with the observed provider 429 class."""
    from tests.gateway.test_prompt_attachments import _authority

    async def boom(event):
        turn_started.set()
        if gate is not None:
            await gate.wait()
        raise RuntimeError('HTTP 429: Too Many Requests — provider at capacity')
    return await _authority(tmp_path, monkeypatch, boom)


def _source(authority):
    return authority.sessions['s'].source


@pytest.mark.asyncio
async def test_midturn_provider_failure_resolves_the_native_waiter_with_a_failure_notice(tmp_path, monkeypatch):
    """Waiter registered while the doomed turn runs: the adapter lifecycle must receive a
    short explicit notice it can send, not the None that means silence."""
    from gateway import session_ingress
    from gateway.platforms.event import MessageEvent
    from gateway.session_contract import SessionActor, SessionRef

    turn_started, gate = asyncio.Event(), asyncio.Event()
    authority = await _failure_authority(tmp_path, monkeypatch, turn_started=turn_started, gate=gate)
    authority.runner._adapter_for_source = lambda source: object()

    async def must_not_double_send(*args):
        raise AssertionError('a turn with a live delivery waiter is sent by the adapter, not the drain')
    monkeypatch.setattr(session_ingress, 'deliver_response', must_not_double_send)

    actor = SessionActor('human', 'p', frozenset({'session:submit'}), 't')

    async def admit_native(event):
        return await authority.submit(actor, Submission('m1', SessionRef('p', 's'), {'text': 'hi'}, 'queue'))
    monkeypatch.setattr(authority, 'admit_native', admit_native)

    first = asyncio.create_task(
        session_ingress.admit_message(authority, MessageEvent(text='hi', source=_source(authority))))
    await asyncio.wait_for(turn_started.wait(), 10)  # the doomed turn is running
    while not authority.waiters:  # the admitting caller resumed and registered its waiter
        await asyncio.sleep(0)
    gate.set()  # the turn dies mid-flight

    reply = await asyncio.wait_for(first, 10)
    assert reply, 'bare silence: a failed turn gave the chat nothing to send'
    assert 'fail' in reply.lower(), f'notice is not an explicit failure notice: {reply!r}'
    assert len(reply) <= 240, 'the failure notice must be short'


@pytest.mark.asyncio
async def test_fast_midturn_failure_notices_the_chat_when_the_waiter_registers_late(tmp_path, monkeypatch):
    """A fast 429 that fully settles before the admitting caller registers its waiter: the
    drain owes the send (``deliver_settled``), and the chat still receives exactly one notice."""
    from gateway import session_ingress
    from gateway.platforms.event import MessageEvent
    from gateway.session_contract import SessionActor, SessionRef

    turn_started = asyncio.Event()
    authority = await _failure_authority(tmp_path, monkeypatch, turn_started=turn_started)
    authority.runner._adapter_for_source = lambda source: object()
    drain_sent = []

    async def deliver(adapter, event, session_key, response):
        drain_sent.append(response)
        return True
    monkeypatch.setattr(session_ingress, 'deliver_response', deliver)

    actor = SessionActor('human', 'p', frozenset({'session:submit'}), 't')

    async def admit_native(event):
        receipt = await authority.submit(actor, Submission('m1', SessionRef('p', 's'), {'text': 'hi'}, 'queue'))
        await asyncio.wait_for(turn_started.wait(), 10)
        task = authority.sessions['s'].task  # the drain finishes the whole failed turn...
        while task is None:
            await asyncio.sleep(0)
            task = authority.sessions['s'].task
        await asyncio.wait_for(task, 10)
        return receipt  # ...before the admitting caller resumes to register its waiter
    monkeypatch.setattr(authority, 'admit_native', admit_native)

    adapter_sent = await asyncio.wait_for(
        session_ingress.admit_message(authority, MessageEvent(text='hi', source=_source(authority))), 10)
    await asyncio.wait_for(authority.sessions['s'].task, 10)
    deliveries = drain_sent + ([adapter_sent] if adapter_sent else [])
    assert len(deliveries) == 1, f'the failure notice was sent {len(deliveries)} times: {deliveries}'
    assert deliveries[0], 'bare silence: nothing was sent to the chat'
    assert 'fail' in deliveries[0].lower()
    assert not authority.native_waiters and not authority.pending_deliveries


@pytest.mark.asyncio
async def test_bot_peer_failure_with_a_live_waiter_sends_nothing(tmp_path, monkeypatch):
    """#137027: the same fast-death arm, source.is_bot True. A notice to a bot peer starts a
    turn there whose reply starts one here — a loop. The bot peer gets nothing: the failed
    turn resolves its waiter with no reply, and nothing is registered for the drain to send."""
    from gateway import session_ingress
    from gateway.platforms.event import MessageEvent
    from gateway.session_contract import SessionActor, SessionRef

    turn_started, gate = asyncio.Event(), asyncio.Event()
    authority = await _failure_authority(tmp_path, monkeypatch, turn_started=turn_started, gate=gate)
    authority.runner._adapter_for_source = lambda source: object()
    _source(authority).is_bot = True

    async def must_not_send(*args):
        raise AssertionError('a failure notice reached a bot-peer chat (#137027 reply loop)')
    monkeypatch.setattr(session_ingress, 'deliver_response', must_not_send)

    actor = SessionActor('human', 'p', frozenset({'session:submit'}), 't')

    async def admit_native(event):
        return await authority.submit(actor, Submission('m1', SessionRef('p', 's'), {'text': 'hi'}, 'queue'))
    monkeypatch.setattr(authority, 'admit_native', admit_native)

    first = asyncio.create_task(
        session_ingress.admit_message(authority, MessageEvent(text='hi', source=_source(authority))))
    await asyncio.wait_for(turn_started.wait(), 10)  # the doomed turn is running
    while not authority.waiters:  # the admitting caller resumed and registered its waiter
        await asyncio.sleep(0)
    gate.set()  # the turn dies mid-flight

    reply = await asyncio.wait_for(first, 10)
    assert not reply, f'a bot peer was handed a failure notice to send: {reply!r}'
    assert not session_ingress.waiter_replies(authority) and not authority.pending_deliveries


@pytest.mark.asyncio
async def test_bot_peer_fast_failure_with_a_late_waiter_sends_nothing(tmp_path, monkeypatch):
    """#137027 on the drain-delivered timing: the fast death settles before the waiter
    registers, and the bot peer still receives zero sends."""
    from gateway import session_ingress
    from gateway.platforms.event import MessageEvent
    from gateway.session_contract import SessionActor, SessionRef

    turn_started = asyncio.Event()
    authority = await _failure_authority(tmp_path, monkeypatch, turn_started=turn_started)
    authority.runner._adapter_for_source = lambda source: object()
    _source(authority).is_bot = True
    drain_sent = []

    async def deliver(adapter, event, session_key, response):
        drain_sent.append(response)
        return True
    monkeypatch.setattr(session_ingress, 'deliver_response', deliver)

    actor = SessionActor('human', 'p', frozenset({'session:submit'}), 't')

    async def admit_native(event):
        receipt = await authority.submit(actor, Submission('m1', SessionRef('p', 's'), {'text': 'hi'}, 'queue'))
        await asyncio.wait_for(turn_started.wait(), 10)
        task = authority.sessions['s'].task  # the drain finishes the whole failed turn...
        while task is None:
            await asyncio.sleep(0)
            task = authority.sessions['s'].task
        await asyncio.wait_for(task, 10)
        return receipt  # ...before the admitting caller resumes to register its waiter
    monkeypatch.setattr(authority, 'admit_native', admit_native)

    adapter_sent = await asyncio.wait_for(
        session_ingress.admit_message(authority, MessageEvent(text='hi', source=_source(authority))), 10)
    await asyncio.wait_for(authority.sessions['s'].task, 10)
    assert not drain_sent, f'a bot-peer chat was sent {len(drain_sent)} failure notices: {drain_sent}'
    assert not adapter_sent, f'a bot peer was handed a failure notice to send: {adapter_sent!r}'
    assert not authority.native_waiters and not authority.pending_deliveries
