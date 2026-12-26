"""A chat message whose turn was lost in a crash settles, its chat is told once, and the chat keeps going (#164405, #166028).

The turn's side effects are unknown, so it is never re-run; but pausing the chat behind it only
made the bot look dead until someone ran /discard. Real runner, authority and SQLite through the
production boot path (``recover_profile_native_sessions``); the Telegram transport is stubbed.
"""
import asyncio
from contextlib import asynccontextmanager

import pytest

STOPPED = 'interrupted before Hermes finished it'


@asynccontextmanager
async def _crashed_chat(tmp_path, monkeypatch, chats=('42',), send=None, viewer_batch=False):
    """A Telegram chat (or several) whose first message was running when the owner died, a second queued
    behind it: ``(runner, booted authority, {chat: (lost, follower)}, sent)``. ``viewer_batch``: a Desktop
    viewer's message ran in the same lost execution, so it needs a person's decision and never settles."""
    from types import SimpleNamespace
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.base import SendResult
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_ingress_context import native_callback, register_transport_home
    from hermes_constants import get_hermes_home
    from tests.gateway.test_command_bypass_active_session import _StubAdapter

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', '42')
    monkeypatch.setattr('gateway.run._hermes_home', tmp_path)
    runner = GatewayRunner(GatewayConfig(multiplex_profiles=False, sessions_dir=tmp_path / 'sessions'))
    adapter = _StubAdapter(PlatformConfig(enabled=True, token='fixture', typing_indicator=False), Platform.TELEGRAM)
    sent = []

    async def record(chat_id, content, **kwargs):
        if send is not None:
            await send(chat_id, content)
        sent.append((str(chat_id), content))
        return SendResult(success=True, message_id=str(len(sent)))
    monkeypatch.setattr(adapter, 'send', record)
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._wire_adapter_handlers(adapter)
    register_transport_home(runner, None, tmp_path)
    dead = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='dead')
    dead._schedule = lambda ref: None
    try:
        rows = {}
        for chat in chats:
            source = adapter.build_source(chat_id=chat, chat_type='dm', user_id='42')
            admitted, batch = [], ()
            for text in (f'book the flight {chat}', f'and a hotel {chat}'):
                event = MessageEvent(text=text, source=source, message_id=text)
                with native_callback(runner, event, get_hermes_home()):
                    admitted.append(await dead.admit_native(event))
                if viewer_batch and len(admitted) == 1:
                    from gateway.session_contract import SessionActor, Submission
                    viewer = SessionActor('desktop-viewer', dead.profile_id, frozenset({'session:submit'}), 'viewer')
                    await dead.submit(viewer, Submission(request_id=f'viewer {chat}', ref=admitted[0].ref,
                                                         payload={'text': 'and pick a window seat'}, intent='queue'))
                    batch = tuple(row.admission_id for row in dead.persistence.admissions.list(
                        session_id=admitted[0].ref.session_id) if row.request_id == f'viewer {chat}')
            # Running when the process died.
            lost = dead.persistence.admissions.claim(epoch=dead.epoch, session_id=admitted[0].ref.session_id,
                                                     **({'head': admitted[0].admission_id, 'batch': batch} if batch else {}))
            rows[chat] = SimpleNamespace(lost=lost, follower=admitted[1], source=source)
        booted = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='booted')
        yield runner, booted, rows, sent
    finally:
        runner.session_store.close_all_db_handles()


async def _notices_sent(authority):
    await asyncio.gather(*list(getattr(authority, 'lost_turn_notices', ())))


@pytest.mark.asyncio
async def test_a_crash_lost_chat_turn_settles_at_boot_tells_the_chat_once_and_its_queue_runs(tmp_path, monkeypatch):
    """Two recovery passes racing over the same lost turn (#164405): one transition, one notice."""
    from gateway.run_runtime import recover_profile_native_sessions
    async with _crashed_chat(tmp_path, monkeypatch) as (runner, booted, rows, sent):
        chat = rows['42']
        scheduled = []
        booted._schedule = scheduled.append
        outcomes = await asyncio.gather(recover_profile_native_sessions(runner, booted),
                                        recover_profile_native_sessions(runner, booted))
        await _notices_sent(booted)
        row = booted.persistence.admissions.get(admission_id=chat.lost.admission_id)
        assert (row.status, row.outcome) == ('terminal', 'interrupted')
        notices = [text for _, text in sent if STOPPED in text]
        assert len(notices) == 1 and 'not be run again' in notices[0] and 'partly run' in notices[0], sent
        follower = booted.persistence.admissions.get(admission_id=chat.follower.admission_id)
        sid = chat.lost.target_session_id
        assert follower.status == 'queued' and {o[sid] for o in outcomes} == {'ready'}
        assert {r.session_id for r in scheduled} == {sid}


@pytest.mark.asyncio
async def test_a_chat_turn_lost_while_hermes_keeps_running_is_not_blamed_on_a_restart(tmp_path, monkeypatch):
    """A lost managed worker is fenced ``unknown`` by the owner that is still running. The chat and its
    transcript get the same notice as after a crash, so it may name no restart and must still say to
    check for partial effects before resending."""
    from gateway.run_runtime import recover_profile_native_sessions
    from gateway.session_unattended_unknown import settle_unattended_unknown
    async with _crashed_chat(tmp_path, monkeypatch) as (runner, booted, rows, sent):
        booted._schedule = lambda ref: None
        await recover_profile_native_sessions(runner, booted)
        await _notices_sent(booted)
        sent.clear()
        ref, repo = rows['42'].follower.ref, booted.persistence.admissions
        running = repo.claim(epoch=booted.epoch, session_id=ref.session_id)
        repo.mark_unknown(epoch=booted.epoch, admission_id=running.admission_id, generation=running.generation)
        assert await settle_unattended_unknown(booted, ref)
        await _notices_sent(booted)
        assert repo.get(admission_id=running.admission_id).outcome == 'interrupted'
        [(_, told)] = sent
        assert 'restart' not in told.lower() and STOPPED in told, told
        assert 'check what it did before you send it again' in told, told


def test_a_stored_lost_turn_notice_is_still_a_failed_turn_after_its_wording_changed():
    """Rows written before the reworded notice keep their failed-turn display."""
    from agent.turn_failure_copy import (
        FAILED_TURN_DISPLAY_KIND, LOST_CHAT_TURN_NOTICE, untyped_failed_turn_display_kind,
    )
    stored = ('Hermes restarted before it finished your last message, so that request was stopped and will '
              'not be run again. It may have partly run: check what it did before you send it again. The '
              'conversation is not paused, so your next message runs normally.')
    for text in (stored, LOST_CHAT_TURN_NOTICE):
        assert untyped_failed_turn_display_kind('assistant', text) == FAILED_TURN_DISPLAY_KIND
    assert untyped_failed_turn_display_kind('assistant', f'It said: {stored}') is None


@pytest.mark.asyncio
@pytest.mark.parametrize('settled_by_other_pass', [True, False])
async def test_boot_rechecks_a_lost_turn_after_another_pass(tmp_path, monkeypatch, settled_by_other_pass):
    """Deterministic order for the race above (#173715): pass B reads the lost turn ``unknown`` on the loop,
    then parks before the settle's own SQLite re-read while pass A runs to completion. A settled the chat
    turn: B's re-read finds nothing unknown and B must report ``ready`` and schedule the queue, not a
    stale ``unknown_execution``. A Desktop viewer's message in the same lost execution: nothing settles it,
    so both passes keep the queue paused."""
    import threading
    from gateway.run_runtime import recover_profile_native_sessions
    async with _crashed_chat(tmp_path, monkeypatch, viewer_batch=not settled_by_other_pass) as (
            runner, booted, rows, sent):
        chat = rows['42']
        sid = chat.lost.target_session_id
        scheduled = []
        booted._schedule = scheduled.append
        store = booted.persistence.admissions
        real_list, loop_read, parked, release = store.list, threading.Event(), threading.Event(), threading.Event()

        def staged(*args, **kwargs):
            # A gate on the real store, not a stand-in: every call returns real SQLite rows.
            if threading.current_thread() is threading.main_thread():
                loop_read.set()  # recover_native_sessions's on-loop read of the session's rows
            elif loop_read.is_set() and not parked.is_set() and kwargs == {'session_id': sid}:
                parked.set()     # the settle's off-loop re-read: hold pass B here
                assert release.wait(10)
            return real_list(*args, **kwargs)
        monkeypatch.setattr(store, 'list', staged)
        late = asyncio.create_task(recover_profile_native_sessions(runner, booted))
        try:
            assert await asyncio.to_thread(parked.wait, 10)
            first = await recover_profile_native_sessions(runner, booted)
        finally:
            release.set()
            second = await late
        await _notices_sent(booted)
        lost = booted.persistence.admissions.get(admission_id=chat.lost.admission_id)
        follower = booted.persistence.admissions.get(admission_id=chat.follower.admission_id)
        notices = [text for _, text in sent if STOPPED in text]
        assert follower.status == 'queued'
        if settled_by_other_pass:
            assert (lost.status, lost.outcome) == ('terminal', 'interrupted') and len(notices) == 1, sent
            assert (first[sid], second[sid]) == ('ready', 'ready')
            assert {r.session_id for r in scheduled} == {sid}
        else:
            assert lost.status == 'unknown' and notices == [], sent
            assert (first[sid], second[sid]) == ('unknown_execution', 'unknown_execution')
            assert scheduled == []


@pytest.mark.asyncio
@pytest.mark.parametrize('race', [False, True])
async def test_a_message_redelivered_before_recovery_gets_one_notice_and_no_pause(tmp_path, monkeypatch, race):
    """Telegram redelivers the lost message to the new owner before startup recovery: it must not be
    told the chat is paused (send /discard) and then that it is not (#166028). ``race``: a concurrent
    drain settles the turn between this message's read and its pause; the exact admission and
    generation are re-read first, so no pause goes out."""
    from gateway import session_unattended_unknown
    from gateway.platforms.event import MessageEvent
    from gateway.run_runtime import recover_profile_native_sessions
    from gateway.session_ingress import admit_message
    from gateway.session_ingress_context import native_callback
    from hermes_constants import get_hermes_home
    async with _crashed_chat(tmp_path, monkeypatch) as (runner, booted, rows, sent):
        chat = rows['42']
        booted._schedule = lambda ref: None
        if race:
            settle = session_unattended_unknown.settle_unattended_unknown

            async def lost_the_race(authority, ref):
                await settle(authority, ref)  # the concurrent drain wins and tells the chat
                return False                  # this caller saw no unknown row left to settle
            monkeypatch.setattr(session_unattended_unknown, 'settle_unattended_unknown', lost_the_race)
        again = MessageEvent(text='book the flight 42', source=chat.source, message_id='book the flight 42')
        with native_callback(runner, again, get_hermes_home()):
            reply = await admit_message(booted, again)
        await recover_profile_native_sessions(runner, booted)
        await _notices_sent(booted)
        assert reply is None, reply
        texts = [text for _, text in sent]
        assert not [t for t in texts if '/discard' in t], texts
        assert len([t for t in texts if STOPPED in t]) == 1, texts
        row = booted.persistence.admissions.get(admission_id=chat.lost.admission_id)
        assert (row.status, row.outcome) == ('terminal', 'interrupted')


@pytest.mark.asyncio
@pytest.mark.parametrize('ending', ['cancelled_handler', 'gateway_stop', 'stuck_send'])
async def test_a_settled_lost_turn_s_one_notice_is_sent_however_its_caller_ends(tmp_path, monkeypatch, ending):
    """The notice belongs to the commit. ``cancelled_handler``: the redelivery handler that won the
    settlement is cancelled the moment it commits. ``gateway_stop``: a whole-gateway stop begins
    while the notice is still sending, and its adapters go only after it is out. ``stuck_send``: a
    send that never finishes and whose cancellation cleanup waits for the disconnect must not hold the
    stop past its budget: it is cancelled at the deadline and never joined, and teardown proceeds."""
    import contextlib
    from gateway.platforms.event import MessageEvent
    from gateway.run_runtime import recover_profile_native_sessions, settle_gateway_runtime
    from gateway.session_ingress import admit_message
    from gateway.session_ingress_context import native_callback
    from hermes_constants import get_hermes_home
    entered, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def slow_send(chat_id, content):
        if ending in ('gateway_stop', 'stuck_send') and STOPPED in content:
            entered.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await closed.wait()  # its cleanup waits for the adapter's disconnect
                raise
        if closed.is_set():
            raise ConnectionError('adapter disconnected')
    async with _crashed_chat(tmp_path, monkeypatch, send=slow_send) as (runner, booted, rows, sent):
        chat = rows['42']
        booted._schedule = lambda ref: None
        if ending == 'cancelled_handler':
            loop, handler = asyncio.get_running_loop(), []
            repo = booted.persistence.admissions
            resolve = repo.resolve_unknown

            def committed_then_cancelled(**kwargs):
                record = resolve(**kwargs)
                loop.call_soon_threadsafe(handler[0].cancel)
                return record
            monkeypatch.setattr(repo, 'resolve_unknown', committed_then_cancelled)
            again = MessageEvent(text='book the flight 42', source=chat.source, message_id='book the flight 42')
            with native_callback(runner, again, get_hermes_home()):
                handler.append(asyncio.create_task(admit_message(booted, again)))
            with contextlib.suppress(asyncio.CancelledError):
                await handler[0]
            from gateway.session_runtime_workers import join_authority_work
            await join_authority_work(booted, 10)  # the shielded commit and its follow-up finish on their own
            await _notices_sent(booted)
        elif ending == 'stuck_send':
            recovery = asyncio.create_task(recover_profile_native_sessions(runner, booted))
            await asyncio.wait_for(entered.wait(), 4)
            await recovery
            # Budget 10.5 s minus the 10 s stop tail: 0.5 s for settlement and notices together.
            await asyncio.wait_for(settle_gateway_runtime(runner, budget=10.5), 3)
            closed.set()  # teardown went ahead: the cancelled send's cleanup now ends on its own
            for _ in range(20):
                await asyncio.sleep(0)
            assert not booted.lost_turn_notices
        else:
            recovery = asyncio.create_task(recover_profile_native_sessions(runner, booted))
            await asyncio.wait_for(entered.wait(), 4)
            asyncio.get_running_loop().call_later(0.3, release.set)
            await recovery
            await settle_gateway_runtime(runner, budget=30)
            closed.set()  # the adapters are torn down now
        row = booted.persistence.admissions.get(admission_id=chat.lost.admission_id)
        assert (row.status, row.outcome) == ('terminal', 'interrupted')
        assert len([text for _, text in sent if STOPPED in text]) == (0 if ending == 'stuck_send' else 1), sent
