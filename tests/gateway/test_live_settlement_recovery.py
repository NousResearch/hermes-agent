"""An owner that is still alive must expose a failed settlement as recoverable uncertainty."""
import asyncio

import pytest

from gateway.session_contract import Submission
from persistence.core.errors import AuthorityRefusal
from tests.gateway.test_session_authority_cancel_settlement import _authority, ACTOR, REF


@pytest.mark.asyncio
@pytest.mark.parametrize('retry_recovery_write', [False, True])
async def test_failed_commit_retains_result_and_releases_fifo_for_explicit_discard(tmp_path, monkeypatch, retry_recovery_write):
    from gateway import session_results
    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    calls = []
    frames = []
    authority.sessions['s'].event_stream.observers.add(frames.append)
    async def execute(owner, ref, row):
        calls.append(row['request_id'])
        owner.pending_results[row['admission_id']] = {
            'result': {'final_response': row['request_id'] + ' done', 'completed': True}, 'usage': {}}
        return row['request_id'] + ' done'
    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    original = session_results.finish_result
    from gateway import session_settlement_recovery as recovery
    # Settlement retries a transient failure a bounded number of times; storage that stays down
    # across every attempt is what leaves the claim as recoverable uncertainty.
    monkeypatch.setattr(recovery, '_SETTLE_RETRY_DELAYS_S', (0.01, 0.01), raising=False)
    def unavailable(*args, **kwargs):
        raise OSError('settlement storage unavailable')
    monkeypatch.setattr(session_results, 'finish_result', unavailable)
    if retry_recovery_write:
        from gateway import session_settlement_recovery
        mark = session_settlement_recovery._mark_unknown
        def unavailable_once(*args):
            monkeypatch.setattr(session_settlement_recovery, '_mark_unknown', mark)
            raise OSError('recovery write temporarily unavailable')
        monkeypatch.setattr(session_settlement_recovery, '_mark_unknown', unavailable_once)
    with db:
        head = await authority.submit(ACTOR, Submission('head', REF, {'text': 'head'}, 'queue'))
        follower = await authority.submit(ACTOR, Submission('follower', REF, {'text': 'follower'}, 'queue'))
        waiting = [authority.waiters.setdefault(receipt.admission_id, asyncio.get_running_loop().create_future())
                   for receipt in (head, follower)]
        await asyncio.wait_for(authority._drain(REF), 5)
        monkeypatch.setattr(session_results, 'finish_result', original)
        row = authority.persistence.admissions.get(admission_id=head.admission_id)
        assert row.status == 'unknown' and row.owner_epoch == authority.epoch
        assert authority.pending_results[head.admission_id]['result']['final_response'] == 'head done'
        for waiter in waiting:
            with pytest.raises(AuthorityRefusal, match='unknown_execution'):
                await waiter
        assert not any(frame['params']['type'] == 'message.complete' for frame in frames)
        await authority.resolve_unknown(ACTOR, REF, head.admission_id, row.generation)
        assert head.admission_id not in authority.pending_results
        # The answer was produced in this owner; only its receipt write failed. Resolution
        # commits that exact result instead of discarding it, and viewers get its completion.
        from gateway.session_persistence import authority_persistence
        from gateway.session_results import admission_result
        resolved = authority.persistence.admissions.get(admission_id=head.admission_id)
        assert (resolved.status, resolved.outcome) == ('terminal', 'completed')
        assert admission_result(authority_persistence(authority), head.admission_id)['result']['final_response'] == 'head done'
        complete, = [f['params']['payload'] for f in frames if f['params']['type'] == 'message.complete']
        assert (complete['admission_id'], complete['text']) == (head.admission_id, 'head done')
        await asyncio.wait_for(authority._drain(REF), 5)
        assert calls == ['head', 'follower']
        assert authority.persistence.admissions.get(admission_id=follower.admission_id).status == 'terminal'


@pytest.mark.asyncio
async def test_commit_then_error_publishes_the_exact_committed_result(tmp_path, monkeypatch):
    from gateway import session_results
    db, authority = _authority(tmp_path, monkeypatch)
    frames = []
    authority.sessions['s'].event_stream.observers.add(frames.append)
    async def execute(owner, ref, row):
        owner.pending_results[row['admission_id']] = {
            'result': {'final_response': 'done', 'completed': True, 'response_reused': True}, 'usage': {}}
        return 'done'
    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    original = session_results.finish_result
    def fail_after_commit(*args, **kwargs):
        monkeypatch.setattr(session_results, 'finish_result', original)
        original(*args, **kwargs)
        raise OSError('commit response lost')
    monkeypatch.setattr(session_results, 'finish_result', fail_after_commit)
    with db:
        receipt = await authority.submit(ACTOR, Submission('committed', REF, {'text': 'work'}, 'queue'))
        await asyncio.wait_for(authority.sessions['s'].task, 5)
        row = authority.persistence.admissions.get(admission_id=receipt.admission_id)
        assert row.status == 'terminal' and row.outcome == 'completed'
        complete, = [f['params']['payload'] for f in frames if f['params']['type'] == 'message.complete']
        assert complete['text'] == 'done' and complete['response_reused'] is True
        assert receipt.admission_id not in authority.pending_results


@pytest.mark.asyncio
async def test_transient_settlement_failure_commits_the_completed_result(tmp_path, monkeypatch):
    """One locked/full write must not turn a finished answer into an ``unknown`` turn whose result
    lives only in memory: settlement retries, commits the exact result once, and the FIFO moves on."""
    from gateway import session_results
    from gateway import session_settlement_recovery as recovery
    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    monkeypatch.setattr(recovery, '_SETTLE_RETRY_DELAYS_S', (0.01, 0.01), raising=False)
    calls, frames = [], []
    authority.sessions['s'].event_stream.observers.add(frames.append)
    async def execute(owner, ref, row):
        calls.append(row['request_id'])
        owner.pending_results[row['admission_id']] = {
            'result': {'final_response': row['request_id'] + ' done', 'completed': True}, 'usage': {}}
        return row['request_id'] + ' done'
    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    original = session_results.finish_result
    def fail_once(*args, **kwargs):
        monkeypatch.setattr(session_results, 'finish_result', original)
        raise OSError('temporary settlement write failure')
    monkeypatch.setattr(session_results, 'finish_result', fail_once)
    with db:
        head = await authority.submit(ACTOR, Submission('head', REF, {'text': 'head'}, 'queue'))
        follower = await authority.submit(ACTOR, Submission('follower', REF, {'text': 'follower'}, 'queue'))
        waiter = authority.waiters.setdefault(head.admission_id, asyncio.get_running_loop().create_future())
        await asyncio.wait_for(authority._drain(REF), 5)
        assert await waiter == 'head done'
        row = authority.persistence.admissions.get(admission_id=head.admission_id)
        assert (row.status, row.outcome) == ('terminal', 'completed')
        assert head.admission_id not in authority.pending_results
        assert authority.persistence.admissions.get(admission_id=follower.admission_id).status == 'terminal'
    assert calls == ['head', 'follower'], 'a settlement retry must never re-run inference'
    completions = [f['params']['payload'] for f in frames if f['params']['type'] == 'message.complete']
    assert [c['text'] for c in completions] == ['head done', 'follower done']


@pytest.mark.asyncio
@pytest.mark.parametrize('storage_down', [False, True])
async def test_recovered_native_reply_is_sent_only_after_its_outcome_commits(tmp_path, monkeypatch, storage_down):
    """A recovered turn with no live delivery waiter is answered by the drain itself. The platform
    send must follow the terminal commit: if settlement cannot commit, the admission is fenced
    unknown and the user is never told an answer the FIFO lost. Inference runs exactly once."""
    from gateway import session_ingress, session_results
    from gateway import session_settlement_recovery as recovery
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_authority import LiveSession
    from gateway.session_contract import SessionActor, SessionRef
    from tests.gateway.test_prompt_attachments import _authority as _store_authority

    calls, sent = [], []
    async def answer(event):
        calls.append(event.text)
        return 'model reply'
    authority = await _store_authority(tmp_path, monkeypatch, answer)
    authority.sessions['s'] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id='c'), 's')
    authority.runner._adapter_for_source = lambda source: object()
    async def deliver(adapter, event, session_key, response):
        sent.append((response, authority.persistence.admissions.get(admission_id=event.message_id).status))
    monkeypatch.setattr(session_ingress, 'deliver_response', deliver)
    if storage_down:
        monkeypatch.setattr(recovery, '_SETTLE_RETRY_DELAYS_S', (0.01,), raising=False)
        def unavailable(*args, **kwargs):
            raise OSError('settlement storage unavailable')
        monkeypatch.setattr(session_results, 'finish_result', unavailable)
    actor = SessionActor('human', 'p', frozenset({'session:submit'}), 't')
    receipt = await authority.submit(actor, Submission('recovered', SessionRef('p', 's'), {'text': 'hi'}, 'queue'))
    await asyncio.wait_for(authority.sessions['s'].task, 10)
    status = authority.persistence.admissions.get(admission_id=receipt.admission_id).status
    assert calls == ['hi']
    if storage_down:
        assert status == 'unknown' and sent == [], 'an unsettled admission was answered externally'
    else:
        assert status == 'terminal' and sent == [('model reply', 'terminal')]
    assert receipt.admission_id not in authority.pending_deliveries


@pytest.mark.asyncio
async def test_full_disk_ends_the_turn_for_its_viewers_and_settles_once_space_returns(tmp_path, monkeypatch):
    """Every write fails on a full disk, the unknown fence's stamp too. The viewer still gets the
    reply's terminal frame at once, saying it is not saved, and a viewer that missed that frame
    recovers the same turn from its receipt, with the result its exit code reads (a ``--max-turns``
    stop). Once space returns the exact result commits, the FIFO moves on with no /discard, and the
    head is never completed twice."""
    from gateway import session_results
    from gateway import session_settlement_recovery as recovery
    from gateway.session_controls import AuthorityConnection
    from hermes_cli.turn_exit import turn_exit_code
    from persistence.core.errors import DiskFull
    from tests.waiting import async_wait_until
    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    monkeypatch.setattr(recovery, '_SETTLE_RETRY_DELAYS_S', (0.01, 0.01), raising=False)
    monkeypatch.setattr(recovery, '_FULL_DISK_RETRY_S', 0.02, raising=False)
    calls, frames = [], []
    authority.sessions['s'].event_stream.observers.add(frames.append)
    async def execute(owner, ref, row):
        calls.append(row['request_id'])
        budget_stop = {'completed': False, 'turn_exit_reason': 'max_iterations_reached(2/2)'}
        owner.pending_results[row['admission_id']] = {'result': {
            'final_response': row['request_id'] + ' done', **(budget_stop if row['request_id'] == 'head' else {})},
            'usage': {}}
        return row['request_id'] + ' done'
    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    original, disk = session_results.finish_result, {'full': True}
    def finish(*args, **kwargs):
        if disk['full']:
            raise DiskFull('database or disk is full')
        return original(*args, **kwargs)
    def stamp(*args):
        raise DiskFull('database or disk is full')
    monkeypatch.setattr(session_results, 'finish_result', finish)
    monkeypatch.setattr(recovery, '_mark_unknown', stamp)  # the unknown fence cannot write either
    def completions():
        return [f['params']['payload'] for f in frames if f['params']['type'] == 'message.complete']
    with db:
        head = await authority.submit(ACTOR, Submission('head', REF, {'text': 'head'}, 'queue'))
        follower = await authority.submit(ACTOR, Submission('follower', REF, {'text': 'follower'}, 'queue'))
        drain = asyncio.create_task(authority._drain(REF))
        await async_wait_until(lambda: completions() or drain.done(), timeout=5, what="the head's completion")
        shown, = completions()
        assert (shown['admission_id'], shown['text'], shown['status']) == (head.admission_id, 'head done', 'complete')
        assert shown['failure_reason'] == 'disk_full' and 'not saved' in shown['warning']
        assert authority.persistence.admissions.get(admission_id=head.admission_id).status == 'started'
        # A viewer that resumes now (or lost the frame to a replay gap) must not wait for a frame
        # that is not coming: the head is no longer pending, and its receipt carries the result.
        late = AuthorityConnection(authority, object(), {'user_id': 'human'})
        try:
            resumed = await late.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}})
            assert head.admission_id not in [p['admission_id'] for p in resumed['result']['pending']], resumed
            receipt = await late.receipt(REF, {'session_id': REF.session_id, 'admission_id': head.admission_id,
                                               'include_result': True})
        finally:
            await late.close()
        assert (receipt['status'], receipt['outcome']) == ('terminal', 'completed')
        assert turn_exit_code(receipt['result'], kanban_worker=False) == 1, 'unfinished work must not exit 0'
        # A viewer recovering from the receipt prints the warning its peers got with the frame.
        assert receipt['result']['storage_warning'] == shown['warning']
        disk['full'] = False
        await asyncio.wait_for(drain, 5)
        row = authority.persistence.admissions.get(admission_id=head.admission_id)
        assert (row.status, row.outcome) == ('terminal', 'completed')
        stored = session_results.admission_result(authority.persistence, head.admission_id)
        assert stored['result']['storage_warning'] == shown['warning']
        assert authority.persistence.admissions.get(admission_id=follower.admission_id).status == 'terminal'
    assert calls == ['head', 'follower'], 'a settlement retry must never re-run inference'
    assert [c['text'] for c in completions()] == ['head done', 'follower done']


def _full_disk_owner(tmp_path, monkeypatch, failures, persisted_turn=None):
    """An owner whose settlement writes raise ``failures`` in order (``disk['full']`` repeats DiskFull
    until cleared), with the head's reply and every frame its viewers get."""
    from gateway import session_results
    from gateway import session_settlement_recovery as recovery
    from persistence.core.errors import DiskFull
    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    monkeypatch.setattr(recovery, '_SETTLE_RETRY_DELAYS_S', (0.01, 0.01), raising=False)
    monkeypatch.setattr(recovery, '_FULL_DISK_RETRY_S', 0.02, raising=False)
    frames, disk = [], {'full': False}
    authority.sessions['s'].event_stream.observers.add(frames.append)
    async def execute(owner, ref, row):
        result = {'final_response': row['request_id'] + ' done', 'completed': True}
        if persisted_turn is not None:
            result['persisted_turn'] = persisted_turn
        owner.pending_results[row['admission_id']] = {'result': result, 'usage': {}}
        return row['request_id'] + ' done'
    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    original = session_results.finish_result
    def finish(*args, **kwargs):
        if failures:
            raise failures.pop(0)
        if disk['full']:
            raise DiskFull('database or disk is full')
        return original(*args, **kwargs)
    monkeypatch.setattr(session_results, 'finish_result', finish)
    def completions():
        return [f['params']['payload'] for f in frames if f['params']['type'] == 'message.complete']
    return db, authority, disk, completions


@pytest.mark.asyncio
async def test_a_receipt_read_racing_the_late_settlement_reads_the_turn_its_viewers_saw_end(tmp_path, monkeypatch):
    """The full-disk frame ended the turn, then the retried settlement commits and clears ``shown``
    between a receipt's row read and its stream-lock read: the receipt must not say ``started``, since
    the resume snapshot no longer lists the turn and no second frame is coming."""
    import threading
    import time
    from gateway.session_controls import AuthorityConnection
    from persistence.core.errors import DiskFull
    from tests.waiting import async_wait_until
    db, authority, disk, completions = _full_disk_owner(
        tmp_path, monkeypatch, [DiskFull('database or disk is full')] * 3)
    disk['full'] = True
    live, store = authority.sessions['s'], authority.persistence.admissions
    read, armed = store.get, threading.Event()
    def get(**kwargs):
        row = read(**kwargs)
        if armed.is_set() and kwargs.get('admission_id') == head.admission_id:
            armed.clear()
            disk['full'] = False  # space returns after the row was read as started
            deadline = time.monotonic() + 5
            while head.admission_id in live.shown and time.monotonic() < deadline:
                time.sleep(0.005)
        return row
    monkeypatch.setattr(store, 'get', get)
    with db:
        head = await authority.submit(ACTOR, Submission('head', REF, {'text': 'head'}, 'queue'))
        drain = asyncio.create_task(authority._drain(REF))
        await async_wait_until(lambda: completions() or drain.done(), timeout=5, what="the head's completion")
        armed.set()
        late = AuthorityConnection(authority, object(), {'user_id': 'human'})
        try:
            receipt = await late.receipt(REF, {'session_id': REF.session_id, 'admission_id': head.admission_id,
                                               'include_result': True})
        finally:
            await late.close()
        assert head.admission_id not in live.shown, 'the settlement must land during the receipt read'
        assert (receipt['status'], receipt['outcome']) == ('terminal', 'completed'), receipt
        assert receipt['result']['final_response'] == 'head done'
        await asyncio.wait_for(drain, 5)
    assert [c['text'] for c in completions()] == ['head done']


@pytest.mark.asyncio
async def test_a_contended_write_after_the_full_disk_frame_never_revokes_the_shown_end(tmp_path, monkeypatch):
    """Once viewers were shown the turn's end, the settlement retry rides out any storage error (a
    held writer here, after the full disk): the turn never turns ``unknown``, its receipt stays
    terminal and no second ``message.complete`` is published when the exact settlement lands."""
    from gateway.session_controls import AuthorityConnection
    from persistence.core.errors import DiskFull, StoreContention
    # The agent's own flush committed the reply (its row address); only the outcome write was refused.
    db, authority, _disk, completions = _full_disk_owner(
        tmp_path, monkeypatch, [DiskFull('database or disk is full')] * 3 + [StoreContention('database is locked')],
        persisted_turn={'row_ids': [1, 2], 'user_row_id': 1, 'final_assistant_row_id': 2, 'complete': True})
    with db:
        head = await authority.submit(ACTOR, Submission('head', REF, {'text': 'head'}, 'queue'))
        await asyncio.wait_for(authority._drain(REF), 5)
        late = AuthorityConnection(authority, object(), {'user_id': 'human'})
        try:
            receipt = await late.receipt(REF, {'session_id': REF.session_id, 'admission_id': head.admission_id,
                                               'include_result': True})
        finally:
            await late.close()
        row = authority.persistence.admissions.get(admission_id=head.admission_id)
    assert (row.status, row.outcome) == ('terminal', 'completed')
    assert (receipt['status'], receipt['outcome']) == ('terminal', 'completed'), receipt
    assert [(c['admission_id'], c['failure_reason']) for c in completions()] == [(head.admission_id, 'disk_full')]
    warning = completions()[0]['warning']
    assert 'could not record how this turn ended' in warning and 'not saved' not in warning, warning
    # Settled now: "will record the rest" would be stale, so the stored result no longer carries it.
    assert 'storage_warning' not in receipt['result'], receipt['result']
