"""GW-10 (#139532): an ``unknown`` admission no person is waiting on settles as interrupted.

A turn lost across an owner restart is fenced ``unknown`` and pauses the session's FIFO until a
person resolves it, because only they know whether to resend it. An automation delivery (a cron
run, a ``local_automation_v1`` completion, a native automation envelope) has nobody to ask: it
settles ``interrupted`` (never replayed), the transcript gets a notice, and the FIFO moves on.
Real ``SessionStore`` SQLite, two real owner epochs; no store monkeypatching.
"""
import contextlib
import logging
import queue
import sqlite3
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore
from gateway.session_authority import LiveSession, admission_row, initialize_session_authority
from gateway.session_contract import SessionRef, Submission
from gateway.session_controls import AuthorityConnection
from persistence.authority.vocabulary import CRON_PRINCIPAL_ID
from persistence.core.errors import CorruptStoreError
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.waiting import async_wait_until


class Peer:
    def __init__(self):
        self.frames = queue.Queue()

    def write(self, frame):
        self.frames.put(frame)
        return True


def _runner(tmp_path, monkeypatch, executed):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())

    async def answer(event):
        from gateway.session_results import execution_result
        executed.append(event.text)
        execution_result.get()['result'] = {'final_response': 'ACK_' + event.text, 'completed': True, 'messages': []}
        return 'ACK_' + event.text

    runner = SimpleNamespace(_session_db=store.persistence, session_store=store, _draining=False,
                             _handle_message=answer, _adapter_for_source=lambda source: None)
    return store, runner


async def _lost_head_then_restart(tmp_path, monkeypatch, executed, admit_head):
    """Owner 1 admits a head (via ``admit_head``) and a person's follower, claims the head, dies.
    Owner 2 starts on the same store. Returns (store, owner2, head_id, follower_id)."""
    store, runner = _runner(tmp_path, monkeypatch, executed)
    db = store.persistence
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='gw10')
    seed_session(db, 's', 'telegram')
    first = await initialize_session_authority(runner, profile_id='p', instance_id='owner-1')
    first.sessions['s'] = LiveSession(source, 's')
    ref = SessionRef('p', 's')
    actor = AuthorityConnection(first, Peer(), {'user_id': 'human'}).actor
    first._schedule = lambda ref: None
    head_id = await admit_head(first, actor, ref)
    follower = await first.submit(actor, Submission('follower', ref, {'text': 'FOLLOWER'}, 'queue'))
    claimed = db.admissions.claim(epoch=first.epoch, session_id='s')
    assert claimed.admission_id == head_id
    seed_messages(db, 's', {'role': 'user', 'content': 'HEAD'})  # the lost turn got as far as its user row
    second = await initialize_session_authority(runner, profile_id='p', instance_id='owner-2')
    second.sessions['s'] = LiveSession(source, 's')
    return store, second, head_id, follower.admission_id


async def _automation_head(authority, _actor, _ref):
    row, _created = authority.persistence.admissions.admit(
        epoch=authority.epoch, principal_id='automation:agent:main:telegram:dm:gw10', session_id='s',
        request_id='completion-1', payload={'text': 'HEAD', 'local_automation_v1': {'identity': 'proc-1', 'owner': 's'}})
    return row.admission_id


async def _cron_head(authority, _actor, _ref):
    row, _created = authority.persistence.admissions.admit(
        epoch=authority.epoch, principal_id=CRON_PRINCIPAL_ID, session_id='s', request_id='cron:job:exec-1',
        payload={'text': 'HEAD'})
    return row.admission_id


async def _webhook_head(authority, _actor, _ref):
    # A webhook delivery: a messaging principal and a native envelope carrying its delivery
    # destination, no automation block. The provider already got its 202; nobody can resend it.
    row, _created = authority.persistence.admissions.admit(
        epoch=authority.epoch, principal_id='messaging:[null,"webhook","r",null,null]', session_id='s',
        request_id='delivery-1', payload={'text': 'HEAD', 'native_text_v1': {
            'event': {'message_id': 'delivery-1'}, 'webhook_delivery': {'deliver': 'log'}, 'webhook_route': 'digest'}})
    return row.admission_id


async def _person_head(authority, actor, ref):
    receipt = await authority.submit(actor, Submission('head', ref, {'text': 'HEAD'}, 'queue'))
    return receipt.admission_id


def _statuses(db):
    return {r.admission_id: (r.status, r.outcome) for r in db.admissions.list(session_id='s', pending_only=False)}


@pytest.mark.asyncio
@pytest.mark.parametrize('admit_head', [_automation_head, _cron_head, _webhook_head],
                         ids=['local_automation_v1', 'cron', 'webhook_delivery'])
async def test_unknown_automation_settles_interrupted_and_fifo_moves_on(tmp_path, monkeypatch, caplog, admit_head):
    executed = []
    with caplog.at_level(logging.WARNING):
        store, authority, head_id, follower_id = await _lost_head_then_restart(tmp_path, monkeypatch, executed, admit_head)
    try:
        assert 'unknown_execution' not in caplog.text  # settled, so no lost-turn barrier to warn about
        # The restart settled the lost automation turn: terminal/interrupted, never `unknown`.
        assert _statuses(authority.persistence)[head_id] == ('terminal', 'interrupted')
        authority._schedule(SessionRef('p', 's'))
        live = authority.sessions['s']
        await async_wait_until(lambda: live.task is not None and live.task.done(), what='drain finished')
        # The follower ran exactly once; the automation input was never replayed.
        assert executed == ['FOLLOWER']
        assert _statuses(authority.persistence)[follower_id] == ('terminal', 'completed')
        # A Hermes notice in the transcript says the automated delivery was interrupted.
        messages = transcript_rows(authority.persistence, 's')
        notices = [m for m in messages if m.get('display_kind') == 'failed_turn']
        assert notices and 'automat' in notices[0]['content'].lower(), messages
    finally:
        store.close_all_db_handles()


def _damage_page_of(text, db_path):
    """Garbage over the page that holds *text* in the closed *db_path*: what a failing disk leaves."""
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        conn.execute('VACUUM')  # leaves no old copy of the text after the real one
        conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        page_size = conn.execute('PRAGMA page_size').fetchone()[0]
    with open(db_path, 'r+b') as store:
        store.seek(store.read().rindex(text) // page_size * page_size)
        store.write(b'\xde\xad\xbe\xef' * (page_size // 4))


@pytest.mark.asyncio
async def test_damage_only_the_file_cleanup_reads_does_not_end_the_start(tmp_path, monkeypatch):
    """Settling a lost automation also cleans up old files, which reads every finished turn. No later start does it
    again, so the next one would open; Desktop stops at the first."""
    store, runner = _runner(tmp_path, monkeypatch, [])
    db = store.persistence
    first = await initialize_session_authority(runner, profile_id='p', instance_id='owner-1')
    for session_id in ('old', 's'):
        seed_session(db, session_id, 'telegram')
    for request_id in ('a', 'b'):  # long, so each fills a page
        old, _created = db.admissions.admit(epoch=first.epoch, principal_id='human', session_id='old',
                                            request_id=request_id, payload={'text': request_id * 3000})
        claimed = db.admissions.claim(epoch=first.epoch, session_id='old')
        db.admissions.settle(epoch=first.epoch, admission_id=old.admission_id, generation=claimed.generation,
                             outcome='completed')
    lost_id = await _cron_head(first, None, None)
    assert db.admissions.claim(epoch=first.epoch, session_id='s').admission_id == lost_id
    store.close_all_db_handles()
    _damage_page_of(b'a' * 3000, tmp_path / 'state.db')
    store, runner = _runner(tmp_path, monkeypatch, [])
    try:
        second = await initialize_session_authority(runner, profile_id='p', instance_id='owner-2')
        lost = second.persistence.admissions.get(admission_id=lost_id)
        assert (lost.status, lost.outcome) == ('terminal', 'interrupted')
        with pytest.raises(CorruptStoreError):  # what the cleanup met
            second.persistence.admissions.settled_media()
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_persons_unknown_turn_still_pauses_the_fifo(tmp_path, monkeypatch, caplog):
    executed = []
    with caplog.at_level(logging.WARNING):
        store, authority, head_id, follower_id = await _lost_head_then_restart(tmp_path, monkeypatch, executed, _person_head)
    try:
        # Boot names the barrier even before any route or adapter recovers to send a pause notice.
        warnings = [r.getMessage() for r in caplog.records if 'unknown_execution' in r.getMessage()]
        assert len(warnings) == 1 and f'Session s admission {head_id}' in warnings[0], caplog.text
        assert '/discard' in warnings[0] and 'not replayed' in warnings[0] and 'HEAD' not in warnings[0]
        assert _statuses(authority.persistence)[head_id] == ('unknown', None)
        authority._schedule(SessionRef('p', 's'))
        live = authority.sessions['s']
        await async_wait_until(lambda: live.task is not None and live.task.done(), what='drain paused')
        assert executed == []
        assert _statuses(authority.persistence)[follower_id] == ('queued', None)
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_automation_fenced_unknown_in_this_owner_settles_on_the_drain(tmp_path, monkeypatch):
    """The drain path: an automation head this owner fences ``unknown`` (a lost managed worker
    commits that verdict without a restart) settles on the next claim instead of pausing."""
    executed = []
    store, runner = _runner(tmp_path, monkeypatch, executed)
    db = store.persistence
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='gw10')
    seed_session(db, 's', 'telegram')
    authority = await initialize_session_authority(runner, profile_id='p', instance_id='owner-1')
    authority.sessions['s'] = LiveSession(source, 's')
    ref = SessionRef('p', 's')
    actor = AuthorityConnection(authority, Peer(), {'user_id': 'human'}).actor
    authority._schedule = lambda ref: None
    head_id = await _automation_head(authority, actor, ref)
    follower = await authority.submit(actor, Submission('follower', ref, {'text': 'FOLLOWER'}, 'queue'))
    claimed = db.admissions.claim(epoch=authority.epoch, session_id='s')
    assert claimed.admission_id == head_id
    # The managed-worker verdict: the claimed row is committed ``unknown`` under this same epoch.
    assert db.admissions.mark_unknown(epoch=authority.epoch, admission_id=head_id, generation=claimed.generation) == 'unknown'
    try:
        del authority._schedule
        authority._schedule(ref)
        live = authority.sessions['s']
        await async_wait_until(lambda: live.task is not None and live.task.done(), what='drain finished')
        assert executed == ['FOLLOWER']
        statuses = _statuses(db)
        assert statuses[head_id] == ('terminal', 'interrupted')
        assert statuses[follower.admission_id] == ('terminal', 'completed')
        # Nothing restarted on this path: the notice must not claim a restart (review #141357).
        notices = [m['content'] for m in transcript_rows(db, 's') if m.get('display_kind') == 'failed_turn']
        assert notices and all('restart' not in n.lower() for n in notices), notices
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_messaging_pause_notice_names_discard_and_discard_resumes_the_fifo(tmp_path, monkeypatch):
    """Messaging: the paused notice says why and offers `/discard` in the chat; `/discard` there
    resolves the person's lost turn through the same ``resolve_unknown`` and the follower runs."""
    from gateway.session_ingress import pause_notice
    from gateway.slash_commands_session import discard_lost_turns
    executed = []
    store, authority, head_id, _follower_id = await _lost_head_then_restart(tmp_path, monkeypatch, executed, _person_head)
    try:
        notice = pause_notice(authority, SessionRef('p', 's'), 'unknown_execution')
        assert '/discard' in notice and 'restarted' in notice, notice
        reply = await discard_lost_turns(authority, 's')
        assert '1' in reply and 'discard' in reply.lower(), reply
        live = authority.sessions['s']
        await async_wait_until(lambda: live.task is not None and live.task.done(), what='drain finished')
        assert executed == ['FOLLOWER']
        assert _statuses(authority.persistence)[head_id] == ('terminal', 'interrupted')
        assert 'nothing' in (await discard_lost_turns(authority, 's')).lower()
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_captured_completed_automation_result_gets_no_restart_notice(tmp_path, monkeypatch):
    """Review #141357 F6: an automation turn fenced ``unknown`` only because its settlement write
    failed, while this owner holds its completed result, commits that result as completed. Its
    transcript must not also claim the turn was interrupted by a restart."""
    from gateway.session_persistence import authority_persistence
    from gateway.session_results import admission_result
    from gateway.session_settlement_recovery import recover_failed_settlement
    from gateway.session_unattended_unknown import settle_unattended_unknown
    store, runner = _runner(tmp_path, monkeypatch, [])
    db = store.persistence
    seed_session(db, 's', 'telegram')
    authority = await initialize_session_authority(runner, profile_id='p', instance_id='owner-1')
    authority.sessions['s'] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id='gw10'), 's')
    authority._schedule = lambda ref: None
    try:
        db.admissions.admit(epoch=authority.epoch, principal_id='automation:probe', session_id='s',
                            request_id='done', payload={'text': 'done'})
        row = admission_row(db.admissions.claim(epoch=authority.epoch, session_id='s'))
        seed_messages(db, 's', {'role': 'user', 'content': 'done'}, {'role': 'assistant', 'content': 'REAL_FINISHED_ANSWER'})
        authority.pending_results[row['admission_id']] = {'result': {
            'final_response': 'REAL_FINISHED_ANSWER', 'completed': True, 'messages': []}, 'usage': {}}
        await recover_failed_settlement(authority, row)
        assert await settle_unattended_unknown(authority, SessionRef('p', 's'))
        assert _statuses(db)[row['admission_id']] == ('terminal', 'completed')
        assert admission_result(authority_persistence(authority), row['admission_id'])['result']['final_response'] == 'REAL_FINISHED_ANSWER'
        assert not [m for m in transcript_rows(db, 's') if m.get('display_kind') == 'failed_turn']
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_lost_automation_worker_settles_on_its_own_exit_and_runs_the_queued_follower(tmp_path, monkeypatch):
    """Review #141357 F2: a managed worker lost mid-turn fences its automation head ``unknown`` and
    raises ManagedExecutionUnknown. That same drain settles it and runs the follower already queued,
    without waiting for an unrelated wake."""
    from gateway.session_managed_worker import ManagedExecutionUnknown
    from gateway.session_settlement_recovery import recover_failed_settlement
    store, runner = _runner(tmp_path, monkeypatch, [])
    db = store.persistence
    seed_session(db, 's', 'telegram')
    authority = await initialize_session_authority(runner, profile_id='p', instance_id='owner-1')
    authority.sessions['s'] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id='gw10'), 's')
    ref = SessionRef('p', 's')
    actor = AuthorityConnection(authority, Peer(), {'user_id': 'human'}).actor
    ran = []
    try:
        authority._schedule = lambda ref: None
        head_id = await _automation_head(authority, actor, ref)
        follower = await authority.submit(actor, Submission('follower', ref, {'text': 'FOLLOWER'}, 'queue'))

        async def execute(owner, ref, row):
            if row['admission_id'] == head_id:
                await recover_failed_settlement(owner, row)
                raise ManagedExecutionUnknown('managed_worker_unknown')
            ran.append(row['payload']['text'])
            return 'ACK'
        monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
        del authority._schedule
        authority._schedule(ref)
        live = authority.sessions['s']
        await async_wait_until(lambda: live.task is not None and live.task.done(), what='drain finished')
        assert ran == ['FOLLOWER']
        statuses = _statuses(db)
        assert statuses[head_id] == ('terminal', 'interrupted')
        assert statuses[follower.admission_id][0] == 'terminal'
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('lands', ['before_the_read', 'during_the_read', 'after_the_pause'])
async def test_a_discard_during_the_lost_workers_own_exit_still_runs_the_queued_follower(tmp_path, monkeypatch, lands):
    """A person's /discard resolves the lost turn while the drain that ran it is on its way out: its
    wake only marks that drain, which must go on to the follower instead of ending with it queued."""
    from gateway import session_ingress, session_unattended_unknown
    from gateway.session_managed_worker import ManagedExecutionUnknown
    from gateway.session_settlement_recovery import recover_failed_settlement
    from gateway.slash_commands_session import discard_lost_turns
    store, runner = _runner(tmp_path, monkeypatch, [])
    db = store.persistence
    seed_session(db, 's', 'telegram')
    authority = await initialize_session_authority(runner, profile_id='p', instance_id='owner-1')
    authority.sessions['s'] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id='gw10'), 's')
    ref = SessionRef('p', 's')
    actor = AuthorityConnection(authority, Peer(), {'user_id': 'human'}).actor
    ran = []
    try:
        authority._schedule = lambda ref: None
        head = await authority.submit(actor, Submission('head', ref, {'text': 'HEAD'}, 'queue'))
        replies = []

        async def discard():
            if not replies:
                replies.append(await discard_lost_turns(authority, 's'))
        read, delivered = session_unattended_unknown.unknown_admission_current, session_ingress.fire_post_delivery

        async def read_then_discard(owner, ref):
            current = await read(owner, ref)
            if lands == 'during_the_read':
                assert current or replies  # the first read saw the turn unknown
                await discard()
            return current

        async def discard_then_deliver(owner, admission_id):
            if lands == 'after_the_pause' and admission_id == head.admission_id:
                await discard()
            return await delivered(owner, admission_id)
        monkeypatch.setattr(session_unattended_unknown, 'unknown_admission_current', read_then_discard)
        monkeypatch.setattr(session_ingress, 'fire_post_delivery', discard_then_deliver)
        follower = await authority.submit(actor, Submission('follower', ref, {'text': 'FOLLOWER'}, 'queue'))

        async def execute(owner, ref, row):
            if row['admission_id'] == head.admission_id:
                await recover_failed_settlement(owner, row)
                if lands == 'before_the_read':
                    await discard()
                raise ManagedExecutionUnknown('managed_worker_unknown')
            ran.append(row['payload']['text'])
            return 'ACK'
        monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
        del authority._schedule
        authority._schedule(ref)
        live = authority.sessions['s']
        await async_wait_until(lambda: live.task is not None and live.task.done(), what='drain finished')
        assert '1' in replies[0] and ran == ['FOLLOWER']
        statuses = _statuses(db)
        assert statuses[head.admission_id] == ('terminal', 'interrupted')
        assert statuses[follower.admission_id][0] == 'terminal'
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_lost_turn_nobody_resolved_pauses_the_queue_however_many_messages_arrive(tmp_path, monkeypatch):
    """New input wakes the drain during every read; an unresolved turn must still pause it."""
    from gateway import session_unattended_unknown
    from gateway.session_managed_worker import ManagedExecutionUnknown
    from gateway.session_settlement_recovery import recover_failed_settlement
    store, runner = _runner(tmp_path, monkeypatch, [])
    db = store.persistence
    seed_session(db, 's', 'telegram')
    authority = await initialize_session_authority(runner, profile_id='p', instance_id='owner-1')
    authority.sessions['s'] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id='gw10'), 's')
    ref = SessionRef('p', 's')
    actor = AuthorityConnection(authority, Peer(), {'user_id': 'human'}).actor
    ran = []
    try:
        authority._schedule = lambda ref: None
        head = await authority.submit(actor, Submission('head', ref, {'text': 'HEAD'}, 'queue'))
        follower = await authority.submit(actor, Submission('follower', ref, {'text': 'FOLLOWER'}, 'queue'))
        del authority._schedule
        settle = session_unattended_unknown.settle_unattended_unknown

        async def busy_chat(owner, ref):
            settled = await settle(owner, ref)
            owner._schedule(ref)
            return settled

        async def execute(owner, ref, row):
            ran.append(row['payload']['text'])
            await recover_failed_settlement(owner, row)
            raise ManagedExecutionUnknown('managed_worker_unknown')
        monkeypatch.setattr(session_unattended_unknown, 'settle_unattended_unknown', busy_chat)
        monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
        authority._schedule(ref)
        live = authority.sessions['s']
        await async_wait_until(lambda: live.task is not None and live.task.done(), what='drain paused')
        assert ran == ['HEAD']
        statuses = _statuses(db)
        assert statuses[head.admission_id][0] == 'unknown' and statuses[follower.admission_id][0] == 'queued'
    finally:
        store.close_all_db_handles()
