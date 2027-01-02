"""A person's Stop (``session.interrupt hold_queue``) holds the queue behind the turn it stopped.

Desktop's Stop shows the queue paused: the owner must not run the next queued message after the
stopped turn unwinds, until the person resumes the queue (``prompt.resume_queue``) or sends new
input. An interrupt without ``hold_queue`` (send-now) keeps the FIFO flowing.
"""
import asyncio

import pytest

from persistence.core.errors import AuthorityRefusal
from tests.gateway.test_prompt_queued_controls import Turn, _call, _connection, _ledger, interactive
from tests.gateway.test_session_authority_cancel_settlement import REF, _authority, _submit


class StoppableTurn(Turn):
    """``Turn`` whose agent's hard interrupt ends the running execution, as a real Stop does."""

    def __init__(self, monkeypatch):
        super().__init__(monkeypatch)
        self.agent.interrupt = lambda *args, **kwargs: self.release.set()


def _held(frames):
    infos = [f['params']['payload'] for f in frames
             if f['params']['type'] == 'session.info' and 'pending' in f['params']['payload']]
    return infos[-1].get('queue_held') if infos else None


async def _stop_with_queued_follow_up(tmp_path, monkeypatch, **interrupt):
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, frames = StoppableTurn(monkeypatch), []
    authority.sessions['s'].event_stream.observers.add(frames.append)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    await _submit(authority, 'follow-up')
    conn = _connection(authority)
    generation = authority._handle(REF).execution_generation
    reply = await _call(conn, 'session.interrupt', execution_generation=generation, **interrupt)
    assert 'error' not in reply, reply
    await asyncio.wait_for(authority.sessions['s'].task, 30)
    return db, authority, turn, frames, conn


@pytest.mark.asyncio
async def test_stop_holds_the_queued_message_until_the_person_resumes(tmp_path, monkeypatch):
    db, authority, turn, frames, conn = await _stop_with_queued_follow_up(tmp_path, monkeypatch, hold_queue=True)
    with db:
        assert turn.ran == ['running'], 'the owner ran the next queued message after a Stop'
        assert ('follow-up', 'queued', None) in _ledger(authority.persistence)
        assert _held(frames) is True, 'viewers are not told the queue is held'

        resumed = await _call(conn, 'prompt.resume_queue')
        assert 'error' not in resumed, resumed
        await asyncio.wait_for(authority.sessions['s'].task, 30)
    assert turn.ran == ['running', 'follow-up']
    assert _held(frames) is False


@pytest.mark.asyncio
async def test_a_new_message_resumes_a_held_queue_in_order(tmp_path, monkeypatch):
    db, authority, turn, _frames, conn = await _stop_with_queued_follow_up(tmp_path, monkeypatch, hold_queue=True)
    with db:
        sent = await _call(conn, 'prompt.submit', submission_id='fresh', text='fresh')
        assert 'error' not in sent, sent
        await asyncio.wait_for(authority.sessions['s'].task, 30)
    assert turn.ran == ['running', 'follow-up', 'fresh']


@pytest.mark.asyncio
async def test_an_interrupt_without_hold_keeps_the_queue_flowing(tmp_path, monkeypatch):
    db, _auth, turn, frames, _conn = await _stop_with_queued_follow_up(tmp_path, monkeypatch)
    with db:
        assert turn.ran == ['running', 'follow-up']
        assert _held(frames) is False


@pytest.mark.asyncio
@pytest.mark.parametrize(('params', 'expected'), [({}, 'active'), ({'hold_queue': False}, 'paused'),
                                                ({'hold_queue': True}, 'paused')])
async def test_only_a_persons_stop_of_a_running_generation_pauses_the_goal(tmp_path, monkeypatch, params, expected):
    from hermes_cli.goals import GoalState

    db, authority = _authority(tmp_path, monkeypatch)
    with db:
        interactive(authority.persistence)
        meta = authority.persistence.state_meta
        active = GoalState('finish the work').to_json()
        meta.set('goal:s', active)
        conn = _connection(authority)
        turn = StoppableTurn(monkeypatch)
        await _submit(authority, 'running')
        await asyncio.wait_for(turn.claimed.wait(), 30)
        generation = authority._handle(REF).execution_generation
        stale = await _call(conn, 'session.interrupt', execution_generation=generation + 1, hold_queue=True)
        assert 'error' in stale and meta.get('goal:s') == active
        running = authority.sessions['s'].task
        reply = await _call(conn, 'session.interrupt', execution_generation=generation, **params)
        assert 'error' not in reply, reply
        await asyncio.wait_for(running, 30)
        assert GoalState.from_json(meta.get('goal:s')).status == expected
        # An idle replay can have a matching execution generation; it must not pause a fresh goal.
        meta.set('goal:s', active)
        await _call(conn, 'session.interrupt', execution_generation=generation, hold_queue=True)
        assert meta.get('goal:s') == active


@pytest.mark.asyncio
async def test_a_stop_while_the_next_claim_is_in_flight_still_holds_it(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn = StoppableTurn(monkeypatch)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    await _submit(authority, 'follow-up')
    generation = authority._handle(REF).execution_generation
    entered, gate = asyncio.Event(), asyncio.Event()

    async def classic_turn_holds(route):  # a wait between the drain's hold check and its claim
        entered.set()
        await gate.wait()
        return False
    monkeypatch.setattr(authority, '_classic_turn_holds', classic_turn_holds)
    turn.release.set()  # the turn finishes on its own; the drain moves on to claim 'follow-up'
    await asyncio.wait_for(entered.wait(), 30)
    reply = await _call(_connection(authority), 'session.interrupt', execution_generation=generation, hold_queue=True)
    assert 'error' not in reply, reply
    gate.set()
    await asyncio.wait_for(authority.sessions['s'].task, 30)
    with db:
        assert turn.ran == ['running'], 'a claim already past its hold check started the held message'
        assert ('follow-up', 'queued', None) in _ledger(authority.persistence)


@pytest.mark.asyncio
async def test_an_edit_of_a_held_message_stays_held_across_a_drain_mid_edit(tmp_path, monkeypatch):
    db, authority, turn, _frames, conn = await _stop_with_queued_follow_up(tmp_path, monkeypatch, hold_queue=True)
    live, submit = authority.sessions['s'], authority.submit

    async def submit_after_a_drain(*args, **kwargs):  # a drain reads the FIFO before the edit commits
        authority._schedule(REF)
        await asyncio.wait_for(live.task, 30)
        return await submit(*args, **kwargs)
    monkeypatch.setattr(authority, 'submit', submit_after_a_drain)
    with db:
        held = next(r for r in authority.persistence.admissions.list(session_id='s') if r.status == 'queued')
        reply = await _call(conn, 'prompt.replace_queued', admission_id=held.admission_id,
                            submission_id='follow-up-edited', text='follow-up, edited')
        assert 'error' not in reply, reply
        await asyncio.wait_for(live.task, 30)
        assert turn.ran == ['running'], 'the edit of a held message ran without Resume'
        assert ('follow-up-edited', 'queued', None) in _ledger(authority.persistence)


@pytest.mark.asyncio
async def test_a_retried_send_of_the_held_message_does_not_resume_the_queue(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    sent = await _call(conn, 'prompt.submit', submission_id='follow-up', text='follow-up')
    assert 'error' not in sent, sent
    generation = authority._handle(REF).execution_generation
    stopped = await _call(conn, 'session.interrupt', execution_generation=generation, hold_queue=True)
    assert 'error' not in stopped, stopped
    await asyncio.wait_for(authority.sessions['s'].task, 30)
    with db:
        retried = await _call(conn, 'prompt.submit', submission_id='follow-up', text='follow-up')  # a lost receipt
        assert retried.get('result', {}).get('admission_id') == sent['result']['admission_id'], retried
        task = authority.sessions['s'].task
        if task is not None:
            await asyncio.wait_for(task, 30)
        assert turn.ran == ['running'], 'retrying the held message resumed the queue'


@pytest.mark.asyncio
async def test_a_claim_returned_to_a_hold_is_shown_queued_and_held(tmp_path, monkeypatch):
    """The claim commits while the Stop runs: its hold can read (and publish) the row as started. The
    returned claim must be published queued again, or viewers lose the row and its Resume."""
    import threading
    from gateway.session_queue_hold import hold
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, frames = StoppableTurn(monkeypatch), []
    authority.sessions['s'].event_stream.observers.add(frames.append)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    await _submit(authority, 'follow-up')
    generation = authority._handle(REF).execution_generation
    admissions, committed, proceed = authority.persistence.admissions, threading.Event(), threading.Event()
    claim = admissions.claim

    def claim_then_wait(**kwargs):  # the claim's write commits, then its loop-side stamp waits
        row = claim(**kwargs)
        if row is not None:
            committed.set()
            proceed.wait(30)
        return row
    monkeypatch.setattr(admissions, 'claim', claim_then_wait)
    turn.release.set()
    await asyncio.wait_for(asyncio.to_thread(committed.wait, 30), 35)
    assert hold(authority, REF, generation)  # the Stop's hold, read while that claim is committed
    proceed.set()
    await asyncio.wait_for(authority.sessions['s'].task, 30)
    with db:
        assert turn.ran == ['running']
        assert ('follow-up', 'queued', None) in _ledger(authority.persistence)
    infos = [f['params']['payload'] for f in frames
             if f['params']['type'] == 'session.info' and 'pending' in f['params']['payload']]
    last = infos[-1]
    assert [row['status'] for row in last['pending']] == ['queued'], last['pending']
    assert last['queue_held'] is True


async def _settled(authority):
    task = authority.sessions['s'].task
    if task is not None:
        await asyncio.wait_for(task, 30)


# Where a person's duplicate send of the message their Stop holds (two submits racing under one
# submission id, or a retry after a lost receipt) stands when the Stop lands.
_DUPLICATE_AT = ('before_the_stop', 'overlapping_the_first_send_and_the_stop', 'after_the_stop')


@pytest.mark.asyncio
@pytest.mark.parametrize('duplicate_at', _DUPLICATE_AT)
async def test_a_duplicate_send_of_the_held_message_never_releases_the_hold(tmp_path, monkeypatch, duplicate_at):
    """Only input the owner admitted as new (the admission's own ``created``) resumes the queue: a
    duplicate's idempotent receipt names the very row the Stop held, at every interleaving."""
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, first, duplicate = StoppableTurn(monkeypatch), _connection(authority), _connection(authority)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    waiting, gate, submit = asyncio.Event(), asyncio.Event(), authority.submit

    async def duplicate_waits_at_the_authority(actor, request, **kwargs):
        if request.request_id == 'dup' and not waiting.is_set() and duplicate_at.startswith('overlapping'):
            waiting.set()  # past every connection-side check, before its admission
            await gate.wait()
        return await submit(actor, request, **kwargs)
    monkeypatch.setattr(authority, 'submit', duplicate_waits_at_the_authority)

    async def send(conn):
        return await _call(conn, 'prompt.submit', submission_id='dup', text='dup')
    racing = None
    if duplicate_at.startswith('overlapping'):
        racing = asyncio.create_task(send(duplicate))
        await asyncio.wait_for(waiting.wait(), 30)
    sent = await send(first)
    if duplicate_at == 'before_the_stop':
        await send(duplicate)
    stopped = await _call(first, 'session.interrupt', execution_generation=authority._handle(REF).execution_generation,
                          hold_queue=True)
    assert 'error' not in stopped, stopped
    await _settled(authority)
    gate.set()
    again = await racing if racing is not None else await send(duplicate)
    await _settled(authority)
    with db:
        assert again['result']['admission_id'] == sent['result']['admission_id'], again
        assert turn.ran == ['running'], f'a duplicate send ({duplicate_at}) released the hold'
        assert ('dup', 'queued', None) in _ledger(authority.persistence)
        resumed = await _call(first, 'prompt.resume_queue')
        assert 'error' not in resumed, resumed
        await _settled(authority)
    assert turn.ran == ['running', 'dup']


# Every wait of the drain between its head check and its exit, where a Resume can land after a
# Stop held the claim in flight. The Stop lands in the preflight, after the drain's hold check, except
# at ``claim_return``: there it lands after the claim committed, and the claim's stamp returns it.
_RESUME_AT = ('preflight', 'claim_write', 'claim_return', 'after_the_drain')


@pytest.mark.asyncio
@pytest.mark.parametrize('resume_at', _RESUME_AT)
async def test_resume_runs_the_held_message_wherever_the_drain_is(tmp_path, monkeypatch, resume_at):
    """Resume's success means the queue runs: the hold lifted and a drain that will claim the head,
    whether the drain is mid-preflight, mid-claim, returning a held claim, or already gone."""
    import threading

    from gateway.session_queue_hold import hold, store_hold
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    await _submit(authority, 'next')
    generation = authority._handle(REF).execution_generation
    paused, go = asyncio.Event(), asyncio.Event()
    armed = {'preflight': resume_at != 'claim_return', 'claim_write': resume_at == 'claim_write',
             'committed': resume_at == 'claim_return', 'claim_return': resume_at == 'claim_return'}

    async def classic_turn_holds(route):  # the Stop lands here, after the drain's hold check
        if armed['preflight']:
            armed['preflight'] = False
            paused.set()
            await go.wait()
        return False
    monkeypatch.setattr(authority, '_classic_turn_holds', classic_turn_holds)
    admissions, loop = authority.persistence.admissions, asyncio.get_running_loop()
    claim, in_write, write_go = admissions.claim, asyncio.Event(), threading.Event()
    committed, commit_go = asyncio.Event(), threading.Event()

    def claim_waits(**kwargs):
        if armed['claim_write']:
            armed['claim_write'] = False
            loop.call_soon_threadsafe(in_write.set)
            write_go.wait(30)
        row = claim(**kwargs)
        if row and armed['committed']:  # committed; its loop-side stamp has not run
            armed['committed'] = False
            loop.call_soon_threadsafe(committed.set)
            commit_go.wait(30)
        return row
    monkeypatch.setattr(admissions, 'claim', claim_waits)
    returning, return_go, return_claim = asyncio.Event(), asyncio.Event(), authority._return_claim

    async def return_waits(*args):
        if armed['claim_return']:
            armed['claim_return'] = False
            returning.set()
            await return_go.wait()
        return await return_claim(*args)
    monkeypatch.setattr(authority, '_return_claim', return_waits)

    turn.release.set()
    if resume_at == 'claim_return':
        await asyncio.wait_for(committed.wait(), 30)
        assert hold(authority, REF, generation)  # the Stop's own steps, read while that claim is committed
        await store_hold(authority, REF)
        commit_go.set()
    else:
        await asyncio.wait_for(paused.wait(), 30)
        stopped = await _call(conn, 'session.interrupt', execution_generation=generation, hold_queue=True)
        assert 'error' not in stopped, stopped
    if resume_at == 'preflight':
        resumed = await _call(conn, 'prompt.resume_queue')
        go.set()
    else:
        go.set()
        if resume_at == 'claim_write':
            await asyncio.wait_for(in_write.wait(), 30)
        elif resume_at == 'claim_return':
            await asyncio.wait_for(returning.wait(), 30)
        else:
            await _settled(authority)
        resumed = await _call(conn, 'prompt.resume_queue')
        write_go.set()
        return_go.set()
    assert 'error' not in resumed, resumed
    await _settled(authority)
    with db:
        assert turn.ran == ['running', 'next'], f'Resume ({resume_at}) succeeded but the held message never ran'
        assert not authority.sessions['s'].held_requests


@pytest.mark.asyncio
async def test_attachment_interrupt_runs_before_existing_queue_without_replacing_it(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    with db:
        current = await _submit(authority, 'A')
        await asyncio.wait_for(turn.claimed.wait(), 30)
        waiting = [await _submit(authority, name) for name in ('B', 'C')]
        params = dict(submission_id='D', text='@file:layout.txt', interrupt_admission_id=current.admission_id)
        try:
            refused = await _call(conn, 'prompt.submit', **params, attachments=[{'path': 'missing', 'mime': 'image/png'}])
            assert 'error' in refused and not turn.release.is_set()
            reply = await _call(conn, 'prompt.submit', **params)
            assert 'error' not in reply, reply
            assert turn.release.is_set()
        finally:
            turn.release.set()
            await asyncio.wait_for(authority.sessions['s'].task, 30)
        assert turn.ran == ['A', '@file:layout.txt', 'B', 'C']
        assert [db.admissions.get(admission_id=r.admission_id).request_id for r in waiting] == ['B', 'C']


@pytest.mark.asyncio
async def test_send_next_runs_the_queued_message_first_and_the_rest_in_order(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    with db:
        await _submit(authority, 'A')
        await asyncio.wait_for(turn.claimed.wait(), 30)
        queued = {name: await _submit(authority, name) for name in ('B', 'C')}
        try:
            reply = await _call(conn, 'prompt.send_queued_next', admission_id=queued['C'].admission_id)
            assert 'error' not in reply, reply
            assert turn.release.is_set(), 'the reply being written was not interrupted'
        finally:
            turn.release.set()
            await asyncio.wait_for(authority.sessions['s'].task, 30)
        assert turn.ran == ['A', 'C', 'B']
        assert authority.persistence.admissions.get(
            admission_id=queued['C'].admission_id).request_id == 'C', 'the same message, not a copy'


@pytest.mark.asyncio
@pytest.mark.parametrize('stop', [False, True], ids=['summary-finishes', 'person-presses-stop'])
async def test_send_next_lets_a_running_summary_finish_and_stop_does_not(tmp_path, monkeypatch, stop):
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    compacting, probed = True, asyncio.Event()

    async def in_flight(session_key):
        probed.set()
        return compacting
    authority.runner._session_has_compression_in_flight = in_flight
    with db:
        await _submit(authority, 'A')
        await asyncio.wait_for(turn.claimed.wait(), 30)
        queued = await _submit(authority, 'B')
        try:
            reply = await _call(conn, 'prompt.send_queued_next', admission_id=queued.admission_id)
            assert 'error' not in reply, reply
            for _ in range(2):  # the waiting interrupt keeps reading the lock and keeps its hands off
                probed.clear()
                await asyncio.wait_for(probed.wait(), 30)
            assert not turn.release.is_set(), 'the running summary was thrown away'
            if stop:
                generation = authority._handle(REF).execution_generation
                await _call(conn, 'session.interrupt', execution_generation=generation)
            else:
                compacting = False
            await asyncio.wait_for(turn.release.wait(), 30)
        finally:
            turn.release.set()
            await asyncio.wait_for(authority.sessions['s'].task, 30)
        assert turn.ran == ['A', 'B']


@pytest.mark.asyncio
async def test_queueing_and_send_next_never_read_the_launch_source_on_the_owner_loop(tmp_path, monkeypatch):
    import hermes_state_loop_guard as guard
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    guard.install('record')
    try:
        with db:
            guard.clear()
            await _submit(authority, 'A')
            await asyncio.wait_for(turn.claimed.wait(), 30)
            queued = await _submit(authority, 'B')
            authority.launch_sources.clear()  # as after a restart or a retirement: the verb reads it itself
            reply = await _call(conn, 'prompt.send_queued_next', admission_id=queued.admission_id)
            assert 'error' not in reply, reply
            await asyncio.wait_for(authority.sessions['s'].task, 30)
            readers = {record['function'] for record in guard.recorded()}
    finally:
        turn.release.set()
        guard.uninstall()
    assert turn.ran == ['A', 'B']
    assert '_interactive' not in readers, readers


@pytest.mark.asyncio
async def test_send_next_on_a_stopped_queue_resumes_it(tmp_path, monkeypatch):
    db, authority, turn, frames, conn = await _stop_with_queued_follow_up(tmp_path, monkeypatch, hold_queue=True)
    with db:
        follow_up = authority.persistence.admissions.find(principal_id='human', session_id='s', request_id='follow-up')
        reply = await _call(conn, 'prompt.send_queued_next', admission_id=follow_up.admission_id)
        assert 'error' not in reply, reply
        await asyncio.wait_for(authority.sessions['s'].task, 30)
        assert not authority.persistence.admissions.queue_hold(session_id='s'), 'a restart would pause it again'
    assert turn.ran == ['running', 'follow-up']
    assert _held(frames) is False


def _next_owner(tmp_path, name):
    """The owner a restart brings up on the same store: a new epoch, the old one's started work
    recovered, and a view of the hold that has read nothing yet."""
    from types import SimpleNamespace

    from gateway.session_authority import LiveSession, SessionAuthority
    from tests.gateway.fixtures.storage_handles import storage_handle
    persistence = storage_handle(tmp_path)
    epoch = persistence.runtime.begin_epoch(instance_id=name)
    persistence.admissions.recover(epoch=epoch)
    runner = SimpleNamespace(_draining=False, config=SimpleNamespace(multiplex_profiles=False),
                             _adapter_for_source=lambda source: None)
    authority = SessionAuthority(runner, profile_id='owned', instance_id=name, epoch=epoch, persistence=persistence)
    authority.sessions['s'] = LiveSession(SimpleNamespace(platform=None, user_id='human'), 'route')
    return authority


async def _restarted_drain(tmp_path, name):
    """The next owner and its startup drain over the session's queued rows."""
    authority, frames = _next_owner(tmp_path, name), []
    authority.sessions['s'].event_stream.observers.add(frames.append)
    authority._schedule(REF)
    await _settled(authority)
    return authority, frames


@pytest.mark.asyncio
async def test_a_stop_holds_the_queue_across_restarts_an_edit_and_a_cancel(tmp_path, monkeypatch):
    """The hold is stored: no later owner runs a held row, an edit's replacement or the rows a cancel
    left, until the person resumes the queue."""
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn = StoppableTurn(monkeypatch)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    for name in ('edited', 'cancelled', 'kept'):
        await _submit(authority, name)
    stopped = await _call(_connection(authority), 'session.interrupt', hold_queue=True,
                          execution_generation=authority._handle(REF).execution_generation)
    assert 'error' not in stopped, stopped
    await _settled(authority)
    with db:
        assert db.admissions.queue_hold(session_id='s') == {'edited', 'cancelled', 'kept'}
        restarted, frames = await _restarted_drain(tmp_path, 'restart-1')
        assert turn.ran == ['running'], 'a restart ran the messages a Stop held'
        assert _held(frames) is True, 'the restarted owner does not show the queue held'
        conn = _connection(restarted)
        queued = {r.request_id: r.admission_id for r in db.admissions.list(session_id='s')}
        edit = await _call(conn, 'prompt.replace_queued', admission_id=queued['edited'],
                           submission_id='edited-2', text='edited, again')
        cancel = await _call(conn, 'prompt.cancel', admission_id=queued['cancelled'])
        assert 'error' not in edit and 'error' not in cancel, (edit, cancel)
        await _settled(restarted)
        assert turn.ran == ['running'], 'an edit or a cancel of a held message resumed the queue'
        resumed_owner, _frames = await _restarted_drain(tmp_path, 'restart-2')
        assert turn.ran == ['running'], 'a second restart ran the held queue'
        with pytest.raises(AuthorityRefusal, match='^queue_held$'):  # a claim racing the drain
            db.admissions.claim(epoch=resumed_owner.epoch, session_id='s')
        resumed = await _call(_connection(resumed_owner), 'prompt.resume_queue')
        assert 'error' not in resumed, resumed
        await _settled(resumed_owner)
        assert db.admissions.queue_hold(session_id='s') == frozenset()
    assert turn.ran == ['running', 'kept', 'edited, again']


@pytest.mark.asyncio
async def test_resume_releases_a_stored_hold_the_restarted_owner_never_read(tmp_path, monkeypatch):
    """A Resume before any drain of the new owner read the stored hold still runs the queue."""
    db, _owner, turn, _frames, _conn = await _stop_with_queued_follow_up(tmp_path, monkeypatch, hold_queue=True)
    with db:
        restarted = _next_owner(tmp_path, 'restart-1')
        assert not restarted.sessions['s'].held_requests
        resumed = await _call(_connection(restarted), 'prompt.resume_queue')
        assert 'error' not in resumed, resumed
        await _settled(restarted)
    assert turn.ran == ['running', 'follow-up']


@pytest.mark.asyncio
async def test_a_resume_while_the_drain_reads_the_stored_hold_is_not_undone(tmp_path, monkeypatch):
    """The restarted owner's first drain reads the stored hold before the head's preflight: a Resume that
    commits during that read wins, and the read (taken before it) is never put back in the view."""
    import threading
    db, _owner, turn, _frames, _conn = await _stop_with_queued_follow_up(tmp_path, monkeypatch, hold_queue=True)
    restarted = _next_owner(tmp_path, 'restart-1')
    admissions, loop = restarted.persistence.admissions, asyncio.get_running_loop()
    read, reading, read_go = admissions.queue_hold, asyncio.Event(), threading.Event()

    def read_waits(**kwargs):
        held = read(**kwargs)
        if held and not reading.is_set():
            loop.call_soon_threadsafe(reading.set)
            read_go.wait(30)
        return held
    monkeypatch.setattr(admissions, 'queue_hold', read_waits)
    with db:
        restarted._schedule(REF)
        await asyncio.wait_for(reading.wait(), 30)
        resumed = await _call(_connection(restarted), 'prompt.resume_queue')
        assert 'error' not in resumed, resumed
        read_go.set()
        await _settled(restarted)
        assert not restarted.sessions['s'].held_requests
    assert turn.ran == ['running', 'follow-up'], 'a stored hold read before the Resume paused the queue again'


@pytest.mark.asyncio
async def test_a_resume_whose_caller_is_cancelled_mid_write_still_runs_the_queue(tmp_path, monkeypatch):
    """A Resume's caller cancelled while the store clears the hold (a socket closing) still releases this
    owner's view and drains: a retry finds nothing stored, so it would run nothing either."""
    import threading

    from gateway.session_queue_hold import resume_queue
    db, _owner, turn, _frames, _conn = await _stop_with_queued_follow_up(tmp_path, monkeypatch, hold_queue=True)
    restarted = _next_owner(tmp_path, 'restart-1')
    admissions, loop = restarted.persistence.admissions, asyncio.get_running_loop()
    clear, writing, write_go = admissions.release_queue_hold, asyncio.Event(), threading.Event()

    def clear_waits(**kwargs):
        loop.call_soon_threadsafe(writing.set)
        write_go.wait(30)
        return clear(**kwargs)
    monkeypatch.setattr(admissions, 'release_queue_hold', clear_waits)
    with db:
        caller = asyncio.create_task(resume_queue(_connection(restarted), REF, {}))
        await asyncio.wait_for(writing.wait(), 30)
        caller.cancel()
        write_go.set()
        with pytest.raises(asyncio.CancelledError):
            await caller
        await asyncio.wait_for(asyncio.gather(*restarted._mutation_tasks), 30)
        await _settled(restarted)
        assert db.admissions.queue_hold(session_id='s') == frozenset()
    assert turn.ran == ['running', 'follow-up'], 'a cancelled Resume cleared the stored hold but ran nothing'


@pytest.mark.asyncio
async def test_a_restarted_owner_runs_no_preflight_or_claim_for_a_stored_held_head(tmp_path, monkeypatch):
    """The restarted owner's first drain reads the stored hold before the head's preflight (the local
    session's reopen write among it): a held head costs that owner no preflight and no claim."""
    from gateway import session_queue_batch
    db, _owner, turn, _frames, _conn = await _stop_with_queued_follow_up(tmp_path, monkeypatch, hold_queue=True)
    restarted = _next_owner(tmp_path, 'restart-1')
    admissions, preflights, claims = restarted.persistence.admissions, [], []
    ready, claim = session_queue_batch.ready_batch, admissions.claim

    async def counted_ready(*args, **kwargs):
        preflights.append(True)
        return await ready(*args, **kwargs)

    def counted_claim(**kwargs):
        claims.append(True)
        return claim(**kwargs)
    monkeypatch.setattr(session_queue_batch, 'ready_batch', counted_ready)
    monkeypatch.setattr(admissions, 'claim', counted_claim)
    with db:
        restarted._schedule(REF)
        await _settled(restarted)
        assert (preflights, claims) == ([], []), 'a held head was prepared and claimed before the store refused it'
        assert restarted.sessions['s'].held_requests == {'follow-up'}
        resumed = await _call(_connection(restarted), 'prompt.resume_queue')
        assert 'error' not in resumed, resumed
        await _settled(restarted)
    assert turn.ran == ['running', 'follow-up']
    assert claims, 'the resumed queue never reached the claim'


@pytest.mark.asyncio
async def test_new_input_behind_an_unknown_turn_leaves_a_restarted_owner_reading_the_hold(tmp_path, monkeypatch):
    """A restarted owner whose view has not read the stored hold yet, and whose stopped turn is
    ``unknown``: a person's new input does not release the hold (the fence keeps it), so once that
    turn is resolved the drain still reads the hold before the head's preflight, and shows it held."""
    from gateway import session_finite, session_queue_batch
    from tests.fixtures.storage_holder import raw_holder
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, execute = StoppableTurn(monkeypatch), session_finite.execute_finite_admission

    async def lost(authority, ref, row):  # the stopped turn's settlement fails: its row stays unknown
        result = await execute(authority, ref, row)
        raw_holder(authority.persistence)._execute_write(lambda conn: conn.execute(
            "UPDATE sessions SET runtime_generation=runtime_generation+1 WHERE id='s'"))
        return result
    monkeypatch.setattr(session_finite, 'execute_finite_admission', lost)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    await _submit(authority, 'follow-up')
    stopped = await _call(_connection(authority), 'session.interrupt', hold_queue=True,
                          execution_generation=authority._handle(REF).execution_generation)
    assert 'error' not in stopped, stopped
    await _settled(authority)
    with db:
        unknown, = [r for r in db.admissions.list(session_id='s') if r.status == 'unknown']
        restarted, frames = _next_owner(tmp_path, 'restart-1'), []
        restarted.sessions['s'].event_stream.observers.add(frames.append)
        sent = await _call(_connection(restarted), 'prompt.submit', submission_id='fresh', text='fresh')
        assert 'error' not in sent, sent
        await _settled(restarted)
        assert db.admissions.queue_hold(session_id='s') == {'follow-up'}
        admissions, preflights, claims = restarted.persistence.admissions, [], []
        ready, claim = session_queue_batch.ready_batch, admissions.claim

        async def counted_ready(*args, **kwargs):
            preflights.append(True)
            return await ready(*args, **kwargs)

        def counted_claim(**kwargs):
            claims.append(True)
            return claim(**kwargs)
        monkeypatch.setattr(session_queue_batch, 'ready_batch', counted_ready)
        monkeypatch.setattr(admissions, 'claim', counted_claim)
        db.admissions.resolve_unknown(epoch=restarted.epoch, admission_id=unknown.admission_id,
                                      generation=unknown.generation)
        restarted._schedule(REF)
        await _settled(restarted)
        assert (preflights, claims) == ([], []), 'new input under the fence dropped the hold the store kept'
        assert restarted.sessions['s'].held_requests == {'follow-up'}
        assert _held(frames) is True
    assert turn.ran == ['running']


def _seen(monkeypatch, name='store_hold'):
    """An event set when a Stop reaches ``session_queue_hold.<name>`` (its hold is in the view by then)."""
    from gateway import session_queue_hold
    reached, original = asyncio.Event(), getattr(session_queue_hold, name)

    async def seen(*args, **kwargs):
        reached.set()
        return await original(*args, **kwargs)
    monkeypatch.setattr(session_queue_hold, name, seen)
    return reached


@pytest.mark.asyncio
@pytest.mark.parametrize('release', ('resume', 'new_input'))
async def test_a_release_committed_before_a_later_stop_never_lifts_that_stop(tmp_path, monkeypatch, release):
    """A Resume (or a person's new input) whose write committed, but whose follow-up has not run yet, is
    older than a Stop that lands meanwhile: the queue stays held until the next Resume."""
    import threading
    db, authority, turn, _frames, conn = await _stop_with_queued_follow_up(tmp_path, monkeypatch, hold_queue=True)
    admissions, loop = authority.persistence.admissions, asyncio.get_running_loop()
    name = 'release_queue_hold' if release == 'resume' else 'admit'
    write, committed, go, armed = getattr(admissions, name), asyncio.Event(), threading.Event(), [True]

    def commit_then_wait(**kwargs):  # the release committed; its loop-side follow-up has not run
        result = write(**kwargs)
        if armed and (release == 'resume' or kwargs.get('request_id') == 'fresh'):
            armed.clear()
            loop.call_soon_threadsafe(committed.set)
            go.wait(30)
        return result
    monkeypatch.setattr(admissions, name, commit_then_wait)
    hold_queue, stop_stores = admissions.hold_queue, threading.Event()

    def hold_queue_late(**kwargs):  # the later Stop's write lands only after any drain the release started
        stop_stores.wait(10)
        return hold_queue(**kwargs)
    monkeypatch.setattr(admissions, 'hold_queue', hold_queue_late)
    stopped = _seen(monkeypatch)
    with db:
        releasing = asyncio.create_task(_call(conn, 'prompt.resume_queue') if release == 'resume' else
                                        _call(conn, 'prompt.submit', submission_id='fresh', text='fresh'))
        await asyncio.wait_for(committed.wait(), 30)
        stopping = asyncio.create_task(_call(_connection(authority), 'session.interrupt', hold_queue=True,
                                             execution_generation=authority._handle(REF).execution_generation))
        await asyncio.wait_for(stopped.wait(), 30)  # the later Stop holds the queue; its write waits its turn
        go.set()
        released = await asyncio.wait_for(releasing, 30)
        await _settled(authority)
        stop_stores.set()
        stop = await asyncio.wait_for(stopping, 30)
        assert 'error' not in released and 'error' not in stop, (released, stop)
        await _settled(authority)
        assert turn.ran == ['running'], f'an earlier {release} undid the later Stop'
        assert 'follow-up' in db.admissions.queue_hold(session_id='s')
        resumed = await _call(conn, 'prompt.resume_queue')
        assert 'error' not in resumed, resumed
        await _settled(authority)
    assert turn.ran == ['running', 'follow-up', *(['fresh'] if release == 'new_input' else [])]


@pytest.mark.asyncio
async def test_an_edit_racing_a_stop_keeps_its_replacement_held_across_a_restart(tmp_path, monkeypatch):
    """The edit read no hold, then a Stop held the row it replaces before the edit's write committed
    (ahead of the Stop's own write): the replacement is held, on this owner and the next."""
    import threading
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    old = await _submit(authority, 'old')
    admissions, loop = authority.persistence.admissions, asyncio.get_running_loop()
    entered, go, admit = asyncio.Event(), threading.Event(), admissions.admit

    def admit_waits(**kwargs):  # the edit, past its hold check, at the entry of its admission write
        if kwargs.get('request_id') == 'new':
            loop.call_soon_threadsafe(entered.set)
            go.wait(30)
        return admit(**kwargs)
    monkeypatch.setattr(admissions, 'admit', admit_waits)
    stopped = _seen(monkeypatch)
    with db:
        editing = asyncio.create_task(_call(conn, 'prompt.replace_queued', admission_id=old.admission_id,
                                            submission_id='new', text='new'))
        await asyncio.wait_for(entered.wait(), 30)
        stopping = asyncio.create_task(_call(_connection(authority), 'session.interrupt', hold_queue=True,
                                             execution_generation=authority._handle(REF).execution_generation))
        await asyncio.wait_for(stopped.wait(), 30)
        go.set()
        replies = await asyncio.wait_for(asyncio.gather(editing, stopping), 30)
        assert all('error' not in reply for reply in replies), replies
        await _settled(authority)
        assert turn.ran == ['running'], 'the edit racing the Stop ran without Resume'
        assert 'new' in db.admissions.queue_hold(session_id='s')
        restarted, _frames = await _restarted_drain(tmp_path, 'restart-1')
        assert turn.ran == ['running'], 'a restart ran the edit the Stop held'
        resumed = await _call(_connection(restarted), 'prompt.resume_queue')
        assert 'error' not in resumed, resumed
        await _settled(restarted)
    assert turn.ran == ['running', 'new']


@pytest.mark.asyncio
async def test_a_discard_landing_after_new_input_commits_prepares_no_held_head(tmp_path, monkeypatch):
    """New input commits behind an ``unknown`` turn (the store keeps the hold), then that turn is
    discarded before the owner reads the rows: the view follows the commit's decision, so the restarted
    owner's drain reads the stored hold before any preflight."""
    from gateway import session_finite, session_queue_batch
    from tests.fixtures.storage_holder import raw_holder
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, execute = StoppableTurn(monkeypatch), session_finite.execute_finite_admission

    async def lost(authority, ref, row):  # the stopped turn's settlement fails: its row stays unknown
        result = await execute(authority, ref, row)
        raw_holder(authority.persistence)._execute_write(lambda conn: conn.execute(
            "UPDATE sessions SET runtime_generation=runtime_generation+1 WHERE id='s'"))
        return result
    monkeypatch.setattr(session_finite, 'execute_finite_admission', lost)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    await _submit(authority, 'follow-up')
    stopped = await _call(_connection(authority), 'session.interrupt', hold_queue=True,
                          execution_generation=authority._handle(REF).execution_generation)
    assert 'error' not in stopped, stopped
    await _settled(authority)
    with db:
        unknown, = [r for r in db.admissions.list(session_id='s') if r.status == 'unknown']
        restarted = _next_owner(tmp_path, 'restart-1')
        admissions, preflights, claims = restarted.persistence.admissions, [], []
        ready, claim, admit = session_queue_batch.ready_batch, admissions.claim, admissions.admit

        def admit_then_discard(**kwargs):  # Discard lands between the commit and the owner's next read
            result = admit(**kwargs)
            admissions.resolve_unknown(epoch=restarted.epoch, admission_id=unknown.admission_id,
                                       generation=unknown.generation)
            return result

        async def counted_ready(*args, **kwargs):
            preflights.append(True)
            return await ready(*args, **kwargs)

        def counted_claim(**kwargs):
            claims.append(True)
            return claim(**kwargs)
        monkeypatch.setattr(admissions, 'admit', admit_then_discard)
        monkeypatch.setattr(session_queue_batch, 'ready_batch', counted_ready)
        monkeypatch.setattr(admissions, 'claim', counted_claim)
        sent = await _call(_connection(restarted), 'prompt.submit', submission_id='fresh', text='fresh')
        assert 'error' not in sent, sent
        await _settled(restarted)
        assert db.admissions.queue_hold(session_id='s') == {'follow-up'}
        assert (preflights, claims) == ([], []), 'the drain prepared a head the store still holds'
        assert restarted.sessions['s'].held_requests == {'follow-up'}
    assert turn.ran == ['running']


@pytest.mark.asyncio
async def test_a_stop_whose_hold_was_not_stored_says_so_and_still_holds(tmp_path, monkeypatch):
    """A failed store keeps the Stop and this owner's hold, but tells the client (``hold_stored``): an
    owner restart would release that hold."""
    from persistence.core.errors import TransientStoreError
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    await _submit(authority, 'follow-up')

    def busy(**kwargs):
        raise TransientStoreError('the writer stayed busy', reason='busy')
    monkeypatch.setattr(authority.persistence.admissions, 'hold_queue', busy)
    with db:
        reply = await _call(conn, 'session.interrupt', hold_queue=True,
                            execution_generation=authority._handle(REF).execution_generation)
        assert reply.get('result', {}).get('hold_stored') is False, reply
        await _settled(authority)
        assert turn.ran == ['running'], 'a Stop whose hold was not stored stopped holding the queue'
        assert authority.sessions['s'].held_requests == {'follow-up'}


@pytest.mark.asyncio
async def test_a_held_route_wake_moved_to_the_rotated_session_stays_held(tmp_path, monkeypatch):
    """``move_route_wakes`` cancels a queued loop-tick on the old session and re-admits it on the session
    the route rotated to: a tick the old session's Stop held is held there too, in the store and the view."""
    import json
    from types import SimpleNamespace

    from gateway.session_automation import move_route_wakes
    from tests.fixtures.storage_seed import seed_session
    db, authority = _authority(tmp_path, monkeypatch)
    seed_session(authority.persistence, 's2', 'test')
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)  # the claim below is the drain's
    runner = authority.runner
    runner.session_authority = authority
    runner.session_store = SimpleNamespace(lookup_by_session_key=lambda key: SimpleNamespace(session_id='s2'))
    tick = json.dumps(['loop-tick', 'job-1'])
    with db:
        db.admissions.admit(epoch=authority.epoch, principal_id='automation:route', session_id='s', request_id=tick,
                            payload={'text': 'tick', 'native_text_v1': {'automation': {'owner': 's'}, 'provenance': []}})
        db.admissions.hold_queue(epoch=authority.epoch, session_id='s', request_ids=[tick])
        authority.sessions['s'].held_requests.add(tick)
        await move_route_wakes(runner, 'route', 's')
        assert [r.request_id for r in db.admissions.list(session_id='s2')] == [tick]
        assert db.admissions.queue_hold(session_id='s2') == {tick}
        assert authority.sessions['s2'].held_requests == {tick}
        with pytest.raises(AuthorityRefusal, match='^queue_held$'):
            db.admissions.claim(epoch=authority.epoch, session_id='s2')


@pytest.mark.asyncio
async def test_new_input_after_a_stop_answers_its_receipt_though_a_later_hold_read_fails(tmp_path, monkeypatch):
    """The new input's own commit decides whether it lifted the Stop: a hold read failing after that commit
    (a busy writer) must not answer ``storage_unavailable`` for a prompt the owner then runs, and the
    client's retry of it runs nothing twice."""
    from persistence.core.errors import TransientStoreError
    db, authority, turn, _frames, conn = await _stop_with_queued_follow_up(tmp_path, monkeypatch, hold_queue=True)
    admissions = authority.persistence.admissions
    read = admissions.queue_hold

    def busy(**kwargs):
        raise TransientStoreError('the writer stayed busy', reason='busy')
    with db:
        monkeypatch.setattr(admissions, 'queue_hold', busy)
        sent = await _call(conn, 'prompt.submit', submission_id='fresh', text='fresh')
        monkeypatch.setattr(admissions, 'queue_hold', read)
        assert 'error' not in sent, sent
        await _settled(authority)
        retried = await _call(conn, 'prompt.submit', submission_id='fresh', text='fresh')
        assert 'error' not in retried, retried
        await _settled(authority)
    assert turn.ran == ['running', 'follow-up', 'fresh']


def _route_runner(authority, new_session_id='s2'):
    """``authority``'s runner on a route that rotates (or already rotated) to *new_session_id*."""
    from types import SimpleNamespace
    runner = authority.runner
    runner.session_authority = authority
    entry = SimpleNamespace(session_id=new_session_id)
    runner.session_store = SimpleNamespace(lookup_by_session_key=lambda key: entry, reset_session=lambda key: entry)
    return runner


async def _held_on(authority, session_id):
    """Whether the drain of *session_id* stops at its head (the hold), as it does before any preflight."""
    from gateway import session_queue_hold
    from gateway.session_contract import SessionRef
    ref = SessionRef('owned', session_id)
    first = session_queue_hold.next_queued(authority._pending_rows(ref))
    return await session_queue_hold.drain_holds_head(authority, ref, authority.sessions[session_id], first)


@pytest.mark.asyncio
async def test_a_route_wake_an_unstored_stop_held_stays_held_where_it_moves(tmp_path, monkeypatch):
    """The Stop's write failed (``hold_stored`` false), so only the old view holds the tick: the session
    the route rotated to holds it too, until a Resume or new input, though the store moved no hold."""
    import json

    from gateway.session_automation import move_route_wakes
    from tests.fixtures.storage_seed import seed_session
    db, authority = _authority(tmp_path, monkeypatch)
    seed_session(authority.persistence, 's2', 'test')
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    tick = json.dumps(['loop-tick', 'job-1'])
    with db:
        db.admissions.admit(epoch=authority.epoch, principal_id='automation:route', session_id='s', request_id=tick,
                            payload={'text': 'tick', 'native_text_v1': {'automation': {'owner': 's'}, 'provenance': []}})
        authority.sessions['s'].held_requests.add(tick)
        await move_route_wakes(_route_runner(authority), 'route', 's')
        assert [r.request_id for r in db.admissions.list(session_id='s2')] == [tick]
        assert db.admissions.queue_hold(session_id='s2') == frozenset()
        assert authority.sessions['s2'].held_requests == {tick}
        assert await _held_on(authority, 's2'), 'the moved wake runs on the new session without Resume'


@pytest.mark.asyncio
async def test_a_message_an_unstored_stop_held_stays_held_when_the_reset_rehomes_it(tmp_path, monkeypatch):
    """The compression-exhaustion reset moves queued native messages to the fresh session: one the old
    view holds (its Stop's write failed) is held there too, before the fresh FIFO can drain."""
    from gateway.session_automation import reset_and_rehome_messages
    from tests.fixtures.storage_seed import seed_session
    db, authority = _authority(tmp_path, monkeypatch)
    seed_session(authority.persistence, 's2', 'test')
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    with db:
        db.admissions.admit(epoch=authority.epoch, principal_id='messaging:human', session_id='s', request_id='held',
                            payload={'text': 'held'})
        authority.sessions['s'].held_requests.add('held')
        entry, release = await reset_and_rehome_messages(_route_runner(authority), 'route', 's')
        release()
        assert entry.session_id == 's2'
        assert [r.request_id for r in db.admissions.list(session_id='s2')] == ['held']
        assert authority.sessions['s2'].held_requests == {'held'}
        assert await _held_on(authority, 's2'), 'the rehomed message runs on the fresh session without Resume'


@pytest.mark.asyncio
async def test_a_refused_replacement_of_a_held_row_never_holds_its_id(tmp_path, monkeypatch):
    """A fold or supersede reserved against a held row is held through it only while its write is in
    flight. Refused (the row was cancelled first), its id is not held: a later Stop stores no
    never-admitted id, and the same id queued alone afterwards (a fold's fallback) is not paused."""
    from gateway import session_queue_hold
    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    live = authority.sessions['s']
    with db:
        held = await _submit(authority, 'held')
        live.held_requests.add('held')  # a person's Stop
        session_queue_hold.reserve(authority, REF, held.admission_id, 'result', 'automation:route')
        assert session_queue_hold.holds_head(live, {'request_id': 'result'}), 'an in-flight replacement escaped'
        session_queue_hold.retire(authority, REF, 'result')  # its write was refused
        assert session_queue_hold.hold(authority, REF, 0) and await session_queue_hold.store_hold(authority, REF)
        assert db.admissions.queue_hold(session_id='s') == {'held'}
        db.admissions.cancel(epoch=authority.epoch, admission_id=held.admission_id)
        await _submit(authority, 'result')
        assert not await _held_on(authority, 's'), 'a refused replacement left its id paused'
        # A committed one stays held under its own id.
        session_queue_hold.reserve(authority, REF, held.admission_id, 'edit', 'human', old_request_id='held')
        session_queue_hold.retire(authority, REF, 'edit', committed=True)
        assert 'edit' in live.held_requests


async def _stop_during_reset(tmp_path, monkeypatch, fail_on=None):
    """A Stop holding a queued native message while a reset's ``rehome_queued`` is mid-write: the move
    commits first, then the Stop's ordered write. *fail_on* names a session whose hold write fails."""
    import threading

    from gateway.session_automation import reset_and_rehome_messages
    from persistence.core.errors import TransientStoreError
    from tests.fixtures.storage_seed import seed_session
    db, authority = _authority(tmp_path, monkeypatch)
    seed_session(authority.persistence, 's2', 'test')
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    admissions, loop = authority.persistence.admissions, asyncio.get_running_loop()
    rehome, hold_queue, entered, go = admissions.rehome_queued, admissions.hold_queue, asyncio.Event(), threading.Event()

    def rehome_waits(**kwargs):
        loop.call_soon_threadsafe(entered.set)
        go.wait(30)
        return rehome(**kwargs)

    def hold_queue_or_busy(**kwargs):
        if kwargs['session_id'] == fail_on:
            raise TransientStoreError('the writer stayed busy', reason='busy')
        return hold_queue(**kwargs)
    monkeypatch.setattr(admissions, 'rehome_queued', rehome_waits)
    monkeypatch.setattr(admissions, 'hold_queue', hold_queue_or_busy)
    stopped = _seen(monkeypatch)
    db.admissions.admit(epoch=authority.epoch, principal_id='messaging:human', session_id='s', request_id='human-1',
                        payload={'text': 'human-1'})
    resetting = asyncio.create_task(reset_and_rehome_messages(_route_runner(authority), 'route', 's'))
    await asyncio.wait_for(entered.wait(), 30)
    stopping = asyncio.create_task(_call(_connection(authority), 'session.interrupt', hold_queue=True,
                                         execution_generation=authority._handle(REF).execution_generation))
    await asyncio.wait_for(stopped.wait(), 30)  # held in the old view; its write waits behind the move
    go.set()
    _entry, release = await asyncio.wait_for(resetting, 30)
    release()
    return db, authority, await asyncio.wait_for(stopping, 30)


@pytest.mark.asyncio
async def test_a_stop_overlapping_a_reset_stores_its_hold_where_the_message_moved(tmp_path, monkeypatch):
    """The reset moved the held message before the Stop's write ran: the hold is stored on the session the
    message moved to (it keeps its admission id), so a restarted owner there refuses to claim it."""
    db, _, stop = await _stop_during_reset(tmp_path, monkeypatch)
    with db:
        assert 'error' not in stop and 'hold_stored' not in stop['result'], stop
        assert [r.request_id for r in db.admissions.list(session_id='s2')] == ['human-1']
        assert 'human-1' in db.admissions.queue_hold(session_id='s2'), 'the hold stayed on the old session only'
        restarted = _next_owner(tmp_path, 'restart-1')
        with pytest.raises(AuthorityRefusal, match='^queue_held$'):
            db.admissions.claim(epoch=restarted.epoch, session_id='s2')


@pytest.mark.asyncio
async def test_a_stop_whose_moved_hold_was_not_stored_says_so_and_still_holds(tmp_path, monkeypatch):
    db, authority, stop = await _stop_during_reset(tmp_path, monkeypatch, fail_on='s2')
    with db:
        assert stop.get('result', {}).get('hold_stored') is False, stop
        assert authority.sessions['s2'].held_requests == {'human-1'}
        assert await _held_on(authority, 's2')


@pytest.mark.asyncio
async def test_new_input_behind_an_unknown_turn_keeps_an_unstored_stop_until_resume(tmp_path, monkeypatch):
    """The Stop's write failed (``hold_stored`` false) and the stopped turn is ``unknown``: a person's new
    input does not release the view's hold (the fence kept it, though no hold was stored), so a Discard of
    that turn runs nothing until the person resumes the queue."""
    from gateway import session_finite
    from persistence.core.errors import TransientStoreError
    from tests.fixtures.storage_holder import raw_holder
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, execute, conn = StoppableTurn(monkeypatch), session_finite.execute_finite_admission, _connection(authority)
    lose = [True]

    async def lost(authority, ref, row):  # the stopped turn's settlement fails: its row stays unknown
        result = await execute(authority, ref, row)
        if lose:
            lose.clear()
            raw_holder(authority.persistence)._execute_write(lambda conn: conn.execute(
                "UPDATE sessions SET runtime_generation=runtime_generation+1 WHERE id='s'"))
        return result

    def busy(**kwargs):
        raise TransientStoreError('the writer stayed busy', reason='busy')
    monkeypatch.setattr(session_finite, 'execute_finite_admission', lost)
    admissions = authority.persistence.admissions
    hold_queue = admissions.hold_queue
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    await _submit(authority, 'follow-up')
    with db:
        monkeypatch.setattr(admissions, 'hold_queue', busy)
        stopped = await _call(conn, 'session.interrupt', hold_queue=True,
                              execution_generation=authority._handle(REF).execution_generation)
        monkeypatch.setattr(admissions, 'hold_queue', hold_queue)
        assert stopped.get('result', {}).get('hold_stored') is False, stopped
        await _settled(authority)
        sent = await _call(conn, 'prompt.submit', submission_id='fresh', text='fresh')
        assert 'error' not in sent, sent
        await _settled(authority)
        assert authority.sessions['s'].held_requests == {'follow-up'}, 'new input under the fence dropped the pause'
        unknown, = [r for r in db.admissions.list(session_id='s') if r.status == 'unknown']
        discarded = await _call(conn, 'prompt.resolve_unknown', admission_id=unknown.admission_id,
                                execution_generation=unknown.generation)
        assert 'error' not in discarded, discarded
        await _settled(authority)
        assert turn.ran == ['running'], 'Discard ran the paused follow-up without Resume'
        resumed = await _call(conn, 'prompt.resume_queue')
        assert 'error' not in resumed, resumed
        await _settled(authority)
    assert turn.ran == ['running', 'follow-up', 'fresh']


@pytest.mark.asyncio
async def test_hold_queue_arms_before_wait_for_hold_stop_yield(monkeypatch, tmp_path):
    """Stop with ``hold_queue=True`` must arm the queue hold in the same loop step Stop is accepted,
    strictly before ``wait_for_hold_stop`` yields, so a finishing turn's drain cannot claim the next
    queued row during that await."""
    import gateway.session_managed_worker as managed_worker

    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    await _submit(authority, 'follow-up')
    yield_hit = asyncio.Event()

    async def slow_wait_for_hold_stop(auth, sid, gen):
        yield_hit.set()
        turn.release.set()
        await _settled(auth)

    monkeypatch.setattr(managed_worker, 'wait_for_hold_stop', slow_wait_for_hold_stop)
    with db:
        stopped = await _call(conn, 'session.interrupt', hold_queue=True,
                              execution_generation=authority._handle(REF).execution_generation)
        assert 'error' not in stopped, stopped
        assert yield_hit.is_set()
        await _settled(authority)
        assert turn.ran == ['running'], f'drain claimed held row during wait_for_hold_stop yield: {turn.ran}'
        assert authority.sessions['s'].held_requests == {'follow-up'}
        assert await authority.persistence.aio.admissions.queue_hold(session_id='s') == {'follow-up'}
        resumed = await _call(conn, 'prompt.resume_queue')
        assert 'error' not in resumed, resumed
        await _settled(authority)
    assert turn.ran == ['running', 'follow-up']


@pytest.mark.asyncio
async def test_hold_error_still_latches_and_delivers_stop(monkeypatch, tmp_path):
    """A failure inside ``hold()`` must not prevent Stop from latching and interrupting the running agent."""
    from gateway import session_queue_hold

    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    await _submit(authority, 'follow-up')
    gen = authority._handle(REF).execution_generation
    monkeypatch.setattr(session_queue_hold, 'hold', lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('boom')))
    with db:
        with pytest.raises(RuntimeError, match='boom'):
            await conn.interrupt(REF, {'execution_generation': gen, 'hold_queue': True})
        assert authority.pending_stops.get('s') == gen or authority.delivered_stops.get('s') == gen
        turn.release.set()
        await _settled(authority)


@pytest.mark.asyncio
async def test_resume_during_wait_for_hold_stop_is_not_reheld(monkeypatch, tmp_path):
    """If Resume lands while Stop awaits ``wait_for_hold_stop``, the queue stays resumed both in memory
    and in the store."""
    import gateway.session_managed_worker as managed_worker

    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    await _submit(authority, 'follow-up')

    async def resume_during_wait(auth, sid, gen):
        resumed = await _call(conn, 'prompt.resume_queue')
        assert 'error' not in resumed, resumed
        turn.release.set()
        await _settled(auth)

    monkeypatch.setattr(managed_worker, 'wait_for_hold_stop', resume_during_wait)
    with db:
        stopped = await _call(conn, 'session.interrupt', hold_queue=True,
                              execution_generation=authority._handle(REF).execution_generation)
        assert 'error' not in stopped, stopped
        await _settled(authority)
        assert not authority.sessions['s'].held_requests
        assert not await authority.persistence.aio.admissions.queue_hold(session_id='s')
    assert turn.ran == ['running', 'follow-up']


@pytest.mark.asyncio
async def test_wait_for_hold_stop_error_still_persists_durable_hold(monkeypatch, tmp_path):
    """If ``wait_for_hold_stop`` raises after Stop armed the hold, the durable hold write still
    completes so SQLite and memory do not diverge."""
    import gateway.session_managed_worker as managed_worker

    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    await _submit(authority, 'follow-up')

    async def fail_wait(auth, sid, gen):
        raise RuntimeError('hold-stop failed')

    monkeypatch.setattr(managed_worker, 'wait_for_hold_stop', fail_wait)
    with db:
        with pytest.raises(RuntimeError, match='hold-stop failed'):
            await conn.interrupt(REF, {'execution_generation': authority._handle(REF).execution_generation,
                                       'hold_queue': True})
        assert authority.sessions['s'].held_requests == {'follow-up'}
        assert await authority.persistence.aio.admissions.queue_hold(session_id='s') == {'follow-up'}
        turn.release.set()
        await _settled(authority)
        assert turn.ran == ['running']


@pytest.mark.asyncio
async def test_caller_cancellation_still_persists_durable_hold(monkeypatch, tmp_path):
    """Cancelling the Stop caller must not cancel the tracked durable hold write."""
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    with db:
        await _submit(authority, 'running')
        await asyncio.wait_for(turn.claimed.wait(), 30)
        await _submit(authority, 'follow-up')
        task = asyncio.create_task(conn.interrupt(REF, {
            'execution_generation': authority._handle(REF).execution_generation,
            'hold_queue': True,
        }))
        asyncio.get_running_loop().call_soon(task.cancel)
        with pytest.raises(asyncio.CancelledError):
            await task
        await _settled(authority)
        assert turn.ran == ['running']
        assert authority.sessions['s'].held_requests == {'follow-up'}
        assert await authority.persistence.aio.admissions.queue_hold(session_id='s') == {'follow-up'}


@pytest.mark.asyncio
async def test_restore_during_store_hold_does_not_skip_durable_hold(monkeypatch, tmp_path):
    """A concurrent ``restore()`` bumping ``hold_version`` must not cause ``store_hold`` to skip SQLite persistence."""
    from gateway import session_queue_hold

    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    await _submit(authority, 'follow-up')
    import gateway.session_managed_worker as managed_worker

    async def restore_during_wait(auth, sid, gen):
        await session_queue_hold.restore(auth, REF, auth.sessions[sid])

    monkeypatch.setattr(managed_worker, 'wait_for_hold_stop', restore_during_wait)
    with db:
        stopped = await _call(conn, 'session.interrupt', hold_queue=True,
                              execution_generation=authority._handle(REF).execution_generation)
        assert 'error' not in stopped, stopped
        assert await authority.persistence.aio.admissions.queue_hold(session_id='s') == {'follow-up'}
        turn.release.set()
        await _settled(authority)
        assert turn.ran == ['running']


def _paused_capture(monkeypatch):
    """The attachment copy of the next submission, parked in its worker: (entered, release)."""
    import threading

    import gateway.session_ingress_media as media
    entered, release, original = threading.Event(), threading.Event(), media.capture_native_media

    def paused(paths):
        entered.set()
        assert release.wait(30)
        return original(paths)
    monkeypatch.setattr(media, 'capture_native_media', paused)
    return entered, release


def _image():
    from gateway.platforms.base import cache_image_from_bytes
    from tests.gateway.test_prompt_attachments import _ONE_PX_PNG
    return [{'path': cache_image_from_bytes(_ONE_PX_PNG, '.png'), 'mime': 'image/png'}]


@pytest.mark.asyncio
@pytest.mark.parametrize('resumed_during_the_copy', [False, True])
async def test_a_stop_holds_messages_sent_before_it_that_have_no_row_yet(tmp_path, monkeypatch, resumed_during_the_copy):
    """An image still being copied and the text waiting behind it were sent before the Stop: both stay
    queued, across a restart too, until the person resumes. A Resume during the copy already did that."""
    from tests.waiting import async_wait_until
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    entered, release = _paused_capture(monkeypatch)
    with db:
        sends = [asyncio.create_task(_call(conn, 'prompt.submit', submission_id='image', text='image', attachments=_image()))]
        assert await asyncio.to_thread(entered.wait, 30)
        sends.append(asyncio.create_task(_call(conn, 'prompt.submit', submission_id='text', text='text')))
        await async_wait_until(lambda: authority.sessions['s'].mutation_lock._waiters, timeout=30,
                               what='the text waiting behind the image')
        stopped = _seen(monkeypatch)
        calls = [asyncio.create_task(_call(_connection(authority), 'session.interrupt', hold_queue=True,
                                           execution_generation=authority._handle(REF).execution_generation))]
        await asyncio.wait_for(turn.release.wait(), 30)
        if resumed_during_the_copy:
            await asyncio.wait_for(stopped.wait(), 30)
            calls.append(asyncio.create_task(_call(conn, 'prompt.resume_queue')))
            await async_wait_until(lambda: len(authority._ordered_writes._waiters or ()) == 2, timeout=30,
                                   what='the writes of the Stop and the Resume behind the copy')
        release.set()
        replies = await asyncio.wait_for(asyncio.gather(*sends, *calls), 30)
        assert all('error' not in reply for reply in replies), replies
        await _settled(authority)
        if not resumed_during_the_copy:
            assert turn.ran == ['running'], 'a message sent before the Stop ran right after it'
            assert db.admissions.queue_hold(session_id='s') == {'image', 'text'}
            authority, _frames = await _restarted_drain(tmp_path, 'restart-1')
            assert turn.ran == ['running'], 'a restart ran a message the Stop held'
            resumed = await _call(_connection(authority), 'prompt.resume_queue')
            assert 'error' not in resumed, resumed
            await _settled(authority)
        assert db.admissions.queue_hold(session_id='s') == frozenset()
        assert not authority.sessions['s'].hold_successors
    assert turn.ran == ['running', 'image', 'text']


@pytest.mark.asyncio
async def test_input_refused_or_abandoned_before_its_write_leaves_nothing_to_hold(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    live, conn = authority.sessions['s'], _connection(authority)
    with db:
        async with live.mutation_lock:
            waiting = asyncio.create_task(_submit(authority, 'abandoned'))
            await asyncio.sleep(0)
            assert set(live.hold_successors) == {'abandoned'}
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
        refused = await _call(conn, 'prompt.submit', submission_id='refused', text='x',
                              attachments=[{'path': '/nowhere/a.png', 'mime': 'image/png'}])
        assert 'error' in refused
        assert not live.hold_successors and not live.held_requests


def _parked_preflight(monkeypatch, wait):
    """One wait a chat message passes before its admission, parked in its worker: (entered, release)."""
    import threading

    from gateway import session_config, session_inbox
    from tui_gateway import server
    owner, name = {'inbox': (session_inbox, '_continuable'), 'voice': (server, '_consume_typed_stop_phrase')}[wait]
    entered, release, original = threading.Event(), threading.Event(), getattr(owner, name)

    def parked(*args, **kwargs):
        entered.set()
        assert release.wait(30)
        return original(*args, **kwargs)
    monkeypatch.setattr(owner, name, parked)
    if wait == 'voice':
        monkeypatch.setattr(session_config, 'local_voice_enabled', lambda _session_id: True)
    return entered, release


@pytest.mark.asyncio
@pytest.mark.parametrize('wait', ['inbox', 'voice'])
async def test_a_stop_holds_a_message_still_in_its_checks_before_admission(tmp_path, monkeypatch, wait):
    """The message was sent before the Stop, so it stays queued and does not lift that Stop. One sent
    after the Stop still resumes the queue, in order."""
    from gateway.config import Platform
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    live = authority.sessions['s']
    with db:
        queued = await _call(conn, 'prompt.submit', submission_id='queued', text='queued')
        assert 'error' not in queued, queued
        entered, release = _parked_preflight(monkeypatch, wait)
        try:
            if wait == 'voice':  # only a local chat of the sender has a voice mode
                live.source.platform, live.source.user_id = Platform.LOCAL, conn.actor.subject
            send = asyncio.create_task(_call(conn, 'prompt.submit', submission_id='checked', text='checked'))
            assert await asyncio.to_thread(entered.wait, 30)
            live.source.platform = None  # the turns run on the test's own agent
            stopped = await _call(_connection(authority), 'session.interrupt', hold_queue=True,
                                  execution_generation=authority._handle(REF).execution_generation)
            assert 'error' not in stopped, stopped
        finally:
            release.set()
        sent = await asyncio.wait_for(send, 30)
        assert 'error' not in sent, sent
        await _settled(authority)
        assert turn.ran == ['running'], 'a message sent before the Stop lifted it'
        assert db.admissions.queue_hold(session_id='s') == {'queued', 'checked'}
        after = await _call(conn, 'prompt.submit', submission_id='after', text='after')
        assert 'error' not in after, after
        await _settled(authority)
        assert db.admissions.queue_hold(session_id='s') == frozenset()
        assert not live.held_requests and not live.hold_successors
    assert turn.ran == ['running', 'queued', 'checked', 'after']


@pytest.mark.asyncio
@pytest.mark.parametrize('ending', ['refused', 'cancelled'])
async def test_a_message_that_ends_in_its_checks_leaves_no_hold_behind(tmp_path, monkeypatch, ending):
    """A Stop landed during those checks, then they failed or their caller left: nothing stays reserved,
    and the next message runs."""
    from gateway import session_inbox
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    live, entered, proceed = authority.sessions['s'], asyncio.Event(), asyncio.Event()

    async def fails(_connection, _ref):
        entered.set()
        await proceed.wait()
        raise AuthorityRefusal('revision_conflict')
    with db:
        with monkeypatch.context() as patched:
            patched.setattr(session_inbox, 'continue_if_inbox', fails)
            send = asyncio.create_task(_call(conn, 'prompt.submit', submission_id='gone', text='gone'))
            await asyncio.wait_for(entered.wait(), 30)
            stopped = await _call(_connection(authority), 'session.interrupt', hold_queue=True,
                                  execution_generation=authority._handle(REF).execution_generation)
            assert 'error' not in stopped, stopped
            if ending == 'cancelled':
                send.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await send
            else:
                proceed.set()
                assert 'error' in await asyncio.wait_for(send, 30)
        assert not live.hold_successors and not live.held_requests
        await _settled(authority)
        after = await _call(conn, 'prompt.submit', submission_id='after', text='after')
        assert 'error' not in after, after
        await _settled(authority)
        assert db.admissions.queue_hold(session_id='s') == frozenset()
    assert turn.ran == ['running', 'after']


class _OverlappingRetries:
    """Connections sending the same submission ``x``, each parked in its checks before admission until its
    own gate opens."""

    def __init__(self, authority, monkeypatch):
        from gateway import session_inbox
        self.authority, self.live = authority, authority.sessions['s']
        self.gates, self.parked, self.sends = [], asyncio.Queue(), []

        async def checks(_connection, _ref):
            gate = asyncio.Event()
            self.gates.append(gate)
            self.parked.put_nowait(gate)
            await gate.wait()
        monkeypatch.setattr(session_inbox, 'continue_if_inbox', checks)

    async def send(self, **params):
        self.sends.append(asyncio.create_task(_call(_connection(self.authority), 'prompt.submit', submission_id='x',
                                                    **{'text': 'x', **params})))
        await asyncio.wait_for(self.parked.get(), 30)

    async def stop(self):
        reply = await _call(_connection(self.authority), 'session.interrupt', hold_queue=True,
                            execution_generation=self.authority._handle(REF).execution_generation)
        assert 'error' not in reply, reply

    async def cancel(self, index):
        self.sends[index].cancel()
        with pytest.raises(asyncio.CancelledError):
            await self.sends[index]

    async def finish(self, index):
        self.gates[index].set()
        return await asyncio.wait_for(self.sends[index], 30)


async def _overlapping(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn = StoppableTurn(monkeypatch)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    return db, authority, turn, _OverlappingRetries(authority, monkeypatch)


@pytest.mark.asyncio
@pytest.mark.parametrize('first', ['cancelled after the Stop', 'cancelled before the Stop', 'refused by its write'])
async def test_a_stop_holds_an_overlapping_retry_whose_first_caller_left(tmp_path, monkeypatch, first):
    """Both sends of the message came before the Stop. The first one leaving takes nothing from the
    retry: the message stays queued until the person resumes."""
    db, authority, turn, retries = await _overlapping(tmp_path, monkeypatch)
    with db:
        await retries.send(**({'attachments': [{'path': '/nowhere/a.png', 'mime': 'image/png'}]}
                              if first == 'refused by its write' else {}))
        await retries.send()
        if first == 'cancelled before the Stop':
            await retries.cancel(0)
        await retries.stop()
        if first == 'cancelled after the Stop':
            await retries.cancel(0)
        elif first == 'refused by its write':
            assert 'error' in await retries.finish(0)
        sent = await retries.finish(1)
        assert 'error' not in sent, sent
        await _settled(authority)
        assert turn.ran == ['running'], 'the retry ran without Resume'
        assert db.admissions.queue_hold(session_id='s') == {'x'}
        assert not retries.live.hold_successors
        resumed = await _call(_connection(authority), 'prompt.resume_queue')
        assert 'error' not in resumed, resumed
        await _settled(authority)
        assert db.admissions.queue_hold(session_id='s') == frozenset()
        assert not retries.live.held_requests
    assert turn.ran == ['running', 'x']


@pytest.mark.asyncio
async def test_a_retry_sent_after_the_stop_resumes_the_queue_once_the_stopped_send_left(tmp_path, monkeypatch):
    """Only the first send came before the Stop. Once it is gone the retry is new input like any other."""
    db, authority, turn, retries = await _overlapping(tmp_path, monkeypatch)
    await _submit(authority, 'queued')
    with db:
        await retries.send()
        await retries.stop()
        await retries.send()
        await retries.cancel(0)
        sent = await retries.finish(1)
        assert 'error' not in sent, sent
        await _settled(authority)
        assert db.admissions.queue_hold(session_id='s') == frozenset()
        assert not retries.live.hold_successors and not retries.live.held_requests
    assert turn.ran == ['running', 'queued', 'x']


@pytest.mark.asyncio
@pytest.mark.parametrize('stopped_again', [False, True])
async def test_a_retry_already_writing_keeps_only_a_stop_sent_after_it(tmp_path, monkeypatch, stopped_again):
    """The send a Stop overtook is refused by its write while the write of a retry sent after that Stop
    waits behind it: the retry resumes the queue, unless a second Stop overtook the retry too."""
    import threading

    from gateway import session_ingress_media as media
    from tests.waiting import async_wait_until
    db, authority, turn, retries = await _overlapping(tmp_path, monkeypatch)
    await _submit(authority, 'queued')
    entered, release, original = threading.Event(), threading.Event(), media.admit_attachments

    def paused(attachments, **kwargs):
        if attachments:
            entered.set()
            assert release.wait(30)
        return original(attachments, **kwargs)
    monkeypatch.setattr(media, 'admit_attachments', paused)
    with db:
        stops = []
        try:
            await retries.send(attachments=[{'path': '/nowhere/a.png', 'mime': 'image/png'}])
            retries.gates[0].set()
            assert await asyncio.to_thread(entered.wait, 30)
            stops.append(asyncio.create_task(retries.stop()))
            await asyncio.wait_for(turn.release.wait(), 30)
            await retries.cancel(0)
            await retries.send()
            retries.gates[1].set()
            await async_wait_until(lambda: len(authority._ordered_writes._waiters or ()) == 2, timeout=30,
                                   what='the writes of the Stop and the retry behind the refused one')
            if stopped_again:
                stops.append(asyncio.create_task(retries.stop()))
                await async_wait_until(lambda: retries.live.hold_stops == 2, timeout=30, what='the second Stop')
        finally:
            release.set()
        await asyncio.wait_for(asyncio.gather(*stops), 30)
        sent = await retries.finish(1)
        assert 'error' not in sent, sent
        await _settled(authority)
        assert not retries.live.hold_successors
        if stopped_again:
            assert turn.ran == ['running'], 'the second Stop did not hold the retry'
            assert db.admissions.queue_hold(session_id='s') == retries.live.held_requests == {'queued', 'x'}
            resumed = await _call(_connection(authority), 'prompt.resume_queue')
            assert 'error' not in resumed, resumed
            await _settled(authority)
        assert turn.ran == ['running', 'queued', 'x'], 'the retry waits for a Resume nobody owes'
        assert db.admissions.queue_hold(session_id='s') == frozenset() == retries.live.held_requests


@pytest.mark.asyncio
@pytest.mark.parametrize('order', [(0, 1), (1, 0)])
async def test_overlapping_retries_that_both_leave_keep_nothing_reserved(tmp_path, monkeypatch, order):
    db, authority, turn, retries = await _overlapping(tmp_path, monkeypatch)
    with db:
        await retries.send()
        await retries.send()
        await retries.stop()
        await retries.cancel(order[0])
        assert set(retries.live.hold_successors) == {'x'}, 'the caller still waiting lost its reservation'
        await retries.cancel(order[1])
        assert not retries.live.hold_successors and not retries.live.held_requests
        await _settled(authority)
        await _submit(authority, 'after')
        await _settled(authority)
        assert db.admissions.queue_hold(session_id='s') == frozenset()
    assert turn.ran == ['running', 'after']


@pytest.mark.asyncio
async def test_a_send_cancelled_during_its_write_leaves_the_stop_to_its_row(tmp_path, monkeypatch):
    """The first send's write commits without its caller while the retry still waits: the one row is
    held once, and the retry's receipt neither runs it nor keeps anything reserved."""
    db, authority, turn, retries = await _overlapping(tmp_path, monkeypatch)
    entered, release = _paused_capture(monkeypatch)
    with db:
        image = _image()
        await retries.send(attachments=image)
        await retries.send(attachments=image)
        retries.gates[0].set()
        assert await asyncio.to_thread(entered.wait, 30)
        stop = asyncio.create_task(retries.stop())
        await asyncio.wait_for(turn.release.wait(), 30)
        await retries.cancel(0)
        assert set(retries.live.hold_successors) == {'x'}
        release.set()
        await asyncio.wait_for(stop, 30)
        sent = await retries.finish(1)
        assert 'error' not in sent, sent
        await _settled(authority)
        assert turn.ran == ['running']
        assert db.admissions.queue_hold(session_id='s') == {'x'}
        assert retries.live.held_requests == {'x'} and not retries.live.hold_successors
        assert [r.request_id for r in db.admissions.list(session_id='s') if r.status == 'queued'] == ['x']
