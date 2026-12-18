"""Open prompts across viewer reconnects and real owner restarts (``gateway/session_prompt_restore.py``).

A real ``SessionAuthority`` over a real state.db with a running claim opens the prompts through the
same ``register_clarify`` / ``register_approval`` calls the turn makes (here from a worker thread, so
each record is written before the next step); every answer goes
through ``SessionAuthority.respond`` as a client's ``clarify.respond`` / ``approval.respond`` does, and
the restored question comes from ``attach``'s snapshot. A restart is a new runner, a new epoch and
the same store, as in ``test_unviewed_completion_notes``.
"""
from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from types import SimpleNamespace

import pytest

from approval import clarify_gateway, gate as approval
from approval.gateway_wait import _ApprovalEntry
from gateway.session_contract import SessionActor
from persistence.core.errors import AuthorityRefusal, FenceStale
from persistence_assembly import close_stores_under
from tests.gateway.test_session_end_delegations import _local
from tests.gateway.test_unviewed_completion_notes import _restart
from tests.waiting import async_wait_until, wait_until

CAPS = frozenset({'session:create', 'session:submit', 'session:read', 'session:respond', 'session:approve',
                  'session:control'})
ACTOR = SessionActor('test-owner', 'default', CAPS, 'fixture')
OPERATOR = SessionActor('operator', 'default', CAPS | {'session:operator'}, 'fixture-2')


async def _running_turn(authority, ref):
    store = authority.persistence
    store.admissions.admit(epoch=authority.epoch, principal_id='test-owner', session_id=ref.session_id,
                           request_id='turn', payload={'text': 'deploy it'})
    return store.admissions.claim(epoch=authority.epoch, session_id=ref.session_id).generation


async def _clarify(authority, ref, generation, clarify_id, timeout_s=600):
    route = authority.sessions[ref.session_id].route
    entry = clarify_gateway.register(clarify_id, route, 'Deploy where?', ['staging', 'prod'])
    # Opened off the loop: on the loop (a messaging card, a managed worker) the record is an unawaited write.
    await asyncio.to_thread(authority.register_clarify, ref.session_id, generation, entry, timeout_s=timeout_s)
    return entry


async def _approval(authority, ref, generation):
    route = authority.sessions[ref.session_id].route
    entry = _ApprovalEntry({'command': 'rm -rf build', 'description': 'dangerous', 'timeout_s': 600})
    approval._gateway_queues.setdefault(route, []).append(entry)
    await asyncio.to_thread(authority.register_approval, ref.session_id, generation, route, entry.data)
    return entry


def _record(authority, ref, prompt_id):
    from gateway import session_prompt_ledger as ledger
    raw = authority.persistence.state_meta.get(ledger.KEY_PREFIX + ref.session_id)
    return ledger._find(ledger._decode(raw), prompt_id)


def _lost_admission(authority, ref):
    return next(r for r in authority.persistence.admissions.list(session_id=ref.session_id) if r.status == 'unknown')


def _restored_admissions(authority, ref):
    return [r for r in authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
            if r.request_id.startswith('clarify-restored:')]


@pytest.fixture()
def owner(tmp_path, monkeypatch):
    state = {}

    async def start():
        runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
        state.update(authority=authority, route=authority.sessions[ref.session_id].route)
        return runner, authority, ref
    yield start
    approval._gateway_queues.pop(state.get('route'), None)
    clarify_gateway.clear_session(state.get('route'))
    if 'authority' in state:
        close_stores_under(state['authority'].persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_a_reconnecting_viewer_counts_down_from_the_original_deadline(owner, monkeypatch):
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    await _clarify(authority, ref, generation, 'q-live')
    [shown] = (await authority.attach(ACTOR, ref, history=False)).prompts
    assert shown['deadline_at'] == shown['created_at'] + 600 and 0 < shown['remaining_s'] <= 600
    later = SimpleNamespace(time=lambda: shown['created_at'] + 100)  # the snapshot's clock, 100 s on
    monkeypatch.setattr('gateway.session_pending_controls.time', later)
    [reshown] = (await authority.attach(ACTOR, ref, history=False)).prompts  # the viewer reconnects
    assert reshown['deadline_at'] == shown['deadline_at'], 'the deadline is never reset'
    assert reshown['remaining_s'] == pytest.approx(500)


@pytest.mark.asyncio
async def test_a_live_prompt_takes_one_answer_and_refuses_a_late_one(owner, monkeypatch):
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    entry = await _clarify(authority, ref, generation, 'q-once')
    await authority.attach(ACTOR, ref, history=False)
    reply = await authority.respond(ACTOR, ref, generation, 'q-once', {'answer': 'staging'}, kind='clarify')
    assert reply['status'] == 'resolved' and entry.response == 'staging'
    entry.event.clear()  # even a waiter still listening never hears a second answer
    again = await authority.respond(ACTOR, ref, generation, 'q-once', {'answer': 'prod'}, kind='clarify')
    assert again['status'] == 'already_resolved' and entry.response == 'staging'

    late = await _clarify(authority, ref, generation, 'q-late', timeout_s=60)
    [deadline] = [p['deadline_at'] for p in (await authority.attach(ACTOR, ref, history=False)).prompts
                  if p['prompt_id'] == 'q-late']
    monkeypatch.setattr('gateway.session_prompt_restore.time', SimpleNamespace(time=lambda: deadline + 1))
    with pytest.raises(AuthorityRefusal) as refused:
        await authority.respond(ACTOR, ref, generation, 'q-late', {'answer': 'staging'}, kind='clarify')
    assert (refused.value.reason, refused.value.field) == ('stale_generation', 'deadline_at')
    assert not late.event.is_set(), 'the waiter was still open; the deadline alone refused it'


@pytest.mark.asyncio
async def test_a_question_survives_two_restarts_and_its_one_answer_is_admitted_once(owner, tmp_path, monkeypatch):
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    shown = await _clarify(authority, ref, generation, 'q-restart')
    old_approval = await _approval(authority, ref, generation)
    [before] = [p for p in (await authority.attach(ACTOR, ref, history=False)).prompts if p['kind'] == 'clarify']

    _runner, authority = await _restart(tmp_path, monkeypatch, authority)
    restored = (await authority.attach(ACTOR, ref, history=False)).prompts
    assert [p['prompt_id'] for p in restored] == ['q-restart'], 'the question is back; the approval is not'
    [question] = restored
    assert question['restored'] is True and question['choices'] == ['staging', 'prod']
    assert question['deadline_at'] == before['deadline_at'] and question['remaining_s'] <= before['remaining_s']

    with pytest.raises(FenceStale) as stale_epoch:
        await authority.respond(ACTOR, ref, generation, old_approval.data['request_id'], {'choice': 'once'})
    assert stale_epoch.value.reason == 'stale_epoch', 'consent given to the dead owner is never applied'
    with pytest.raises(AuthorityRefusal) as stale:
        await authority.respond(ACTOR, ref, generation + 1, 'q-restart', {'answer': 'staging'}, kind='clarify')
    assert stale.value.reason == 'stale_generation'
    assert (await authority.respond(ACTOR, ref, generation, 'q-restart', {'answer': 'staging'},
                                    kind='clarify'))['status'] == 'resolved'
    for retry in ('staging', 'prod'):  # an exact retry (a lost acknowledgement) and a second answer
        reply = await authority.respond(ACTOR, ref, generation, 'q-restart', {'answer': retry}, kind='clarify')
        assert reply['status'] == 'already_resolved'
    [admitted] = _restored_admissions(authority, ref)
    assert admitted.principal_id == 'test-owner' and admitted.payload['text'].endswith('\nstaging')
    assert shown.response is None, 'the dead owner\'s waiter is never answered'

    _runner, authority = await _restart(tmp_path, monkeypatch, authority)
    assert (await authority.attach(ACTOR, ref, history=False)).prompts == ()
    assert (await authority.respond(ACTOR, ref, generation, 'q-restart', {'answer': 'staging'},
                                    kind='clarify'))['status'] == 'already_resolved'
    assert len(_restored_admissions(authority, ref)) == 1


@pytest.mark.asyncio
async def test_a_restarted_owner_cannot_answer_a_previous_dispatch(owner, tmp_path, monkeypatch):
    from approval.notify_lease import acquire
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    live = authority.sessions[ref.session_id]
    entry = _ApprovalEntry({'command': 'probe', 'request_id': 'child'})
    entry.owner = acquire(live.route)
    approval._gateway_queues.setdefault(live.route, []).append(entry)
    try:
        live.controls.register(ref.session_id, live.route, generation, entry.data, dispatch=(entry.owner, authority.epoch))
        [shown] = (await authority.attach(ACTOR, ref, history=False)).prompts
        assert shown['lifetime'] == 'dispatch' and _record(authority, ref, 'child') is None
        _runner, successor = await _restart(tmp_path, monkeypatch, authority)
        assert not (await successor.attach(ACTOR, ref, history=False)).prompts
        with pytest.raises(AuthorityRefusal) as refused:
            await successor.respond(ACTOR, ref, generation, 'child', {'choice': 'once'})
        assert refused.value.reason == 'stale_generation' and entry.result is None
    finally:
        entry.owner.release()


@pytest.mark.asyncio
async def test_an_approval_answered_natively_is_settled_before_the_agent_acts(owner):
    from gateway import session_prompt_ledger as ledger
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    entry = await _approval(authority, ref, generation)
    route, request_id = authority.sessions[ref.session_id].route, entry.data['request_id']
    approval.resolve_gateway_approval(route, 'once', request_id=request_id)  # a chat button tap
    # The agent thread's wait then runs the settle observers (``gateway_wait._drop_entry``) before it
    # acts on the grant: run them as it does, off the loop.
    assert entry.observers, 'the ledger observes the wait'
    for hook in entry.observers:
        await asyncio.to_thread(hook, 'resolved')
    record = ledger._find(ledger._decode(authority.persistence.state_meta.get(ledger.KEY_PREFIX + ref.session_id)),
                          request_id)
    assert record['state'] == ledger.SETTLED, 'a later owner reads the wait as ended'

@pytest.mark.asyncio
async def test_a_question_answered_live_is_never_admitted_again_after_a_restart(owner, tmp_path, monkeypatch):
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    entry = await _clarify(authority, ref, generation, 'q-live')
    await authority.attach(ACTOR, ref, history=False)
    reply = await authority.respond(ACTOR, ref, generation, 'q-live', {'answer': 'staging'}, kind='clarify')
    assert reply['status'] == 'resolved' and entry.response == 'staging'

    _runner, authority = await _restart(tmp_path, monkeypatch, authority)
    assert (await authority.attach(ACTOR, ref, history=False)).prompts == ()
    retry = await authority.respond(ACTOR, ref, generation, 'q-live', {'answer': 'staging'}, kind='clarify')
    assert retry['status'] == 'already_resolved'
    assert _restored_admissions(authority, ref) == [], 'the waiter already took this answer'


@pytest.mark.asyncio
async def test_a_worker_prompt_refusing_an_answer_still_takes_the_corrected_one(owner):
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    taken = []
    authority.sessions[ref.session_id].controls.remote_responders['q-worker'] = lambda *answer: taken.append(answer)
    entry = SimpleNamespace(clarify_id='q-worker', question='Deploy where?', choices=['staging', 'prod'],
                            multi_select=False, event=None)
    await asyncio.to_thread(authority.register_clarify, ref.session_id, generation, entry)
    await authority.attach(ACTOR, ref, history=False)
    with pytest.raises(AuthorityRefusal) as oversize:
        await authority.respond(ACTOR, ref, generation, 'q-worker', {'answer': 'x' * 16385}, kind='clarify')
    assert oversize.value.reason == 'invalid_params' and taken == []
    reply = await authority.respond(ACTOR, ref, generation, 'q-worker', {'answer': 'staging'}, kind='clarify')
    assert reply['status'] == 'resolved' and taken == [('clarify', 'q-worker', 'staging')]


@pytest.mark.asyncio
async def test_a_question_without_a_viewer_timeout_ends_with_its_turn(owner, tmp_path, monkeypatch):
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    await _clarify(authority, ref, generation, 'q-chat', timeout_s=None)  # a messaging card carries none
    record = _record(authority, ref, 'q-chat')
    assert record['deadline_at'] > record['created_at'], 'the record keeps the clarify wait window'

    _runner, authority = await _restart(tmp_path, monkeypatch, authority)
    [question] = (await authority.attach(ACTOR, ref, history=False)).prompts
    assert question['prompt_id'] == 'q-chat' and question['remaining_s'] is not None
    lost = _lost_admission(authority, ref)
    await authority.resolve_unknown(ACTOR, ref, lost.admission_id, lost.generation)  # Discard
    assert (await authority.attach(ACTOR, ref, history=False)).prompts == (), 'a discarded turn asks nothing'
    with pytest.raises(AuthorityRefusal) as resolved:
        await authority.respond(ACTOR, ref, generation, 'q-chat', {'answer': 'staging'}, kind='clarify')
    assert (resolved.value.reason, resolved.value.field) == ('stale_generation', 'execution_generation')
    assert _restored_admissions(authority, ref) == []


@pytest.mark.asyncio
async def test_a_restored_answer_that_was_never_admitted_can_be_given_again(owner, tmp_path, monkeypatch):
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    await _clarify(authority, ref, generation, 'q-retry')
    _runner, authority = await _restart(tmp_path, monkeypatch, authority)
    await authority.attach(ACTOR, ref, history=False)
    submit, refused = authority.submit, []

    async def draining_once(actor, submission):
        if not refused:
            refused.append(submission.request_id)
            raise AuthorityRefusal('runtime_draining')
        return await submit(actor, submission)
    monkeypatch.setattr(authority, 'submit', draining_once)
    with pytest.raises(AuthorityRefusal, match='runtime_draining'):
        await authority.respond(ACTOR, ref, generation, 'q-retry', {'answer': 'staging'}, kind='clarify')
    [again] = (await authority.attach(ACTOR, ref, history=False)).prompts
    assert again['prompt_id'] == 'q-retry', 'the question is open again'
    reply = await authority.respond(ACTOR, ref, generation, 'q-retry', {'answer': 'prod'}, kind='clarify')
    assert reply['status'] == 'resolved'
    [admitted] = _restored_admissions(authority, ref)
    assert admitted.payload['text'].endswith('\nprod')


@pytest.mark.asyncio
async def test_a_second_person_answering_a_restored_question_adds_no_input(owner, tmp_path, monkeypatch):
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    await _clarify(authority, ref, generation, 'q-two')
    _runner, authority = await _restart(tmp_path, monkeypatch, authority)
    for actor in (ACTOR, OPERATOR):
        await authority.attach(actor, ref, history=False)
    first = await authority.respond(ACTOR, ref, generation, 'q-two', {'answer': 'staging'}, kind='clarify')
    second = await authority.respond(OPERATOR, ref, generation, 'q-two', {'answer': 'staging'}, kind='clarify')
    assert (first['status'], second['status']) == ('resolved', 'already_resolved')
    [admitted] = _restored_admissions(authority, ref)
    assert admitted.principal_id == 'test-owner'


async def _restored_question(owner, tmp_path, monkeypatch, clarify_id):
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    await _clarify(authority, ref, generation, clarify_id)
    _runner, authority = await _restart(tmp_path, monkeypatch, authority)
    for actor in (ACTOR, OPERATOR):
        await authority.attach(actor, ref, history=False)
    return authority, ref, generation


@pytest.mark.asyncio
async def test_a_restored_answer_admitted_before_submit_failed_is_never_given_twice(owner, tmp_path, monkeypatch):
    authority, ref, generation = await _restored_question(owner, tmp_path, monkeypatch, 'q-commit')
    publish, failed = authority._publish_pending, []

    def fail_after_commit(target):  # submit's follow-up read fails once the admission committed
        if not failed:
            failed.append(target)
            raise OSError('pending read failed')
        return publish(target)
    monkeypatch.setattr(authority, '_publish_pending', fail_after_commit)
    with pytest.raises(OSError):
        await authority.respond(ACTOR, ref, generation, 'q-commit', {'answer': 'staging'}, kind='clarify')
    assert (await authority.attach(OPERATOR, ref, history=False)).prompts == (), 'the committed answer stands'
    second = await authority.respond(OPERATOR, ref, generation, 'q-commit', {'answer': 'prod'}, kind='clarify')
    assert second['status'] == 'already_resolved'
    [admitted] = _restored_admissions(authority, ref)
    assert admitted.principal_id == 'test-owner' and admitted.payload['text'].endswith('\nstaging')


@pytest.mark.asyncio
async def test_a_failed_answer_racing_its_own_retry_never_lets_a_second_person_in(owner, tmp_path, monkeypatch):
    from gateway import session_prompt_ledger as ledger
    authority, ref, generation = await _restored_question(owner, tmp_path, monkeypatch, 'q-race')
    submit, release, calls = authority.submit, ledger.release, []
    first_in_submit, retry_reached_submit, reopened = asyncio.Event(), asyncio.Event(), threading.Event()

    async def fails_while_the_retry_runs(actor, submission):
        calls.append(submission.request_id)
        if len(calls) == 1:  # the first answer fails before its commit while the retry is in flight
            first_in_submit.set()
            with contextlib.suppress(asyncio.TimeoutError):  # one answer at a time never lets the retry in
                await asyncio.wait_for(retry_reached_submit.wait(), 1)
            raise AuthorityRefusal('runtime_draining')
        retry_reached_submit.set()
        await asyncio.to_thread(reopened.wait, 1)  # the retry commits only after the failed one reopened
        return await submit(actor, submission)

    def reopen(*args, **kwargs):
        release(*args, **kwargs)
        reopened.set()
    monkeypatch.setattr(authority, 'submit', fails_while_the_retry_runs)
    monkeypatch.setattr(ledger, 'release', reopen)
    first = asyncio.create_task(authority.respond(ACTOR, ref, generation, 'q-race', {'answer': 'staging'},
                                                  kind='clarify'))
    await first_in_submit.wait()
    retry = await authority.respond(ACTOR, ref, generation, 'q-race', {'answer': 'staging'}, kind='clarify')
    with pytest.raises(AuthorityRefusal, match='runtime_draining'):
        await first
    assert retry['status'] == 'resolved'
    other = await authority.respond(OPERATOR, ref, generation, 'q-race', {'answer': 'prod'}, kind='clarify')
    assert other['status'] == 'already_resolved'
    [admitted] = _restored_admissions(authority, ref)
    assert admitted.principal_id == 'test-owner' and admitted.payload['text'].endswith('\nstaging')


@pytest.mark.asyncio
async def test_a_skipped_restored_question_never_becomes_input(owner, tmp_path, monkeypatch):
    authority, ref, generation = await _restored_question(owner, tmp_path, monkeypatch, 'q-skip')
    skipped = await authority.respond(ACTOR, ref, generation, 'q-skip', {'answer': '  '}, kind='clarify')
    later = await authority.respond(ACTOR, ref, generation, 'q-skip', {'answer': 'prod'}, kind='clarify')
    assert (skipped['status'], later['status']) == ('resolved', 'already_resolved')
    assert _restored_admissions(authority, ref) == [], 'the skip is final'


@pytest.mark.asyncio
async def test_a_restored_answer_refused_by_another_conflict_reopens_the_question(owner, tmp_path, monkeypatch):
    authority, ref, generation = await _restored_question(owner, tmp_path, monkeypatch, 'q-conflict')
    submit, refused = authority.submit, []

    async def conflict_once(actor, submission):
        if not refused:  # a conflict that is not this request id proves nothing was admitted
            refused.append(submission.request_id)
            raise AuthorityRefusal('admission_conflict', field='api_target')
        return await submit(actor, submission)
    monkeypatch.setattr(authority, 'submit', conflict_once)
    with pytest.raises(AuthorityRefusal, match='admission_conflict'):
        await authority.respond(ACTOR, ref, generation, 'q-conflict', {'answer': 'staging'}, kind='clarify')
    [again] = (await authority.attach(ACTOR, ref, history=False)).prompts
    assert again['prompt_id'] == 'q-conflict', 'the answer was not taken, so the question is open again'


@pytest.mark.asyncio
async def test_a_clarify_opened_on_the_loop_is_shown_when_its_profile_scope_fails(owner, monkeypatch):
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)

    def unreadable(_authority):
        raise OSError('profile scope unreadable')
    monkeypatch.setattr('gateway.session_authorities.owner_scope', unreadable)
    route = authority.sessions[ref.session_id].route
    entry = clarify_gateway.register('q-scope', route, 'Deploy where?', ['staging', 'prod'])
    authority.register_clarify(ref.session_id, generation, entry, timeout_s=None)  # a messaging card, on the loop
    prompts = (await authority.attach(ACTOR, ref, history=False)).prompts
    assert [p['prompt_id'] for p in prompts] == ['q-scope'], 'the ledger never breaks a live prompt'


@pytest.mark.asyncio
async def test_a_cancelled_failed_answer_reopens_before_its_retry_commits(owner, tmp_path, monkeypatch):
    from gateway import session_prompt_ledger as ledger
    authority, ref, generation = await _restored_question(owner, tmp_path, monkeypatch, 'q-cancel')
    submit, release, reopened_at_submit = authority.submit, ledger.release, []
    releasing, reopen, reopened = threading.Event(), threading.Event(), threading.Event()
    retry_in_submit = asyncio.Event()

    async def refuses_first(actor, submission):
        reopened_at_submit.append(reopened.is_set())
        if len(reopened_at_submit) == 1:
            raise AuthorityRefusal('runtime_draining')  # before its commit
        retry_in_submit.set()
        return await submit(actor, submission)

    def paused_release(*args, **kwargs):  # the reopen is still in its worker when the caller gives up
        releasing.set()
        reopen.wait(5)
        release(*args, **kwargs)
        reopened.set()
    monkeypatch.setattr(authority, 'submit', refuses_first)
    monkeypatch.setattr(ledger, 'release', paused_release)
    first = asyncio.create_task(authority.respond(ACTOR, ref, generation, 'q-cancel', {'answer': 'staging'},
                                                  kind='clarify'))
    await asyncio.to_thread(releasing.wait, 5)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    retry = asyncio.create_task(authority.respond(ACTOR, ref, generation, 'q-cancel', {'answer': 'staging'},
                                                  kind='clarify'))
    with contextlib.suppress(asyncio.TimeoutError):  # the retry must not reach submit while the reopen is paused
        await asyncio.wait_for(retry_in_submit.wait(), 0.5)
    reopen.set()
    assert (await retry)['status'] == 'resolved'
    assert reopened_at_submit == [False, True], 'the retry commits only after the failed answer reopened'
    other = await authority.respond(OPERATOR, ref, generation, 'q-cancel', {'answer': 'prod'}, kind='clarify')
    assert other['status'] == 'already_resolved'
    [admitted] = _restored_admissions(authority, ref)
    assert admitted.payload['text'].endswith('\nstaging')


async def _answered_but_never_admitted(owner, tmp_path, monkeypatch, clarify_id):
    """The ledger took test-owner's answer, then that owner died before admitting it."""
    from gateway import session_prompt_restore as restore
    authority, ref, generation = await _restored_question(owner, tmp_path, monkeypatch, clarify_id)
    verdict, _ = await asyncio.to_thread(restore._restored_answer, authority, ref.session_id, clarify_id,
                                         kind='clarify', generation=generation, principal='test-owner',
                                         skipped=False)
    assert verdict == 'accepted'
    _runner, authority = await _restart(tmp_path, monkeypatch, authority)
    for actor in (ACTOR, OPERATOR):
        await authority.attach(actor, ref, history=False)
    return authority, ref, generation


@pytest.mark.asyncio
async def test_a_retry_admits_a_lost_answer_only_while_its_turn_is_unresolved(owner, tmp_path, monkeypatch):
    authority, ref, generation = await _answered_but_never_admitted(owner, tmp_path, monkeypatch, 'q-lost')
    lost = _lost_admission(authority, ref)
    await authority.resolve_unknown(ACTOR, ref, lost.admission_id, lost.generation)  # Discard
    retry = await authority.respond(ACTOR, ref, generation, 'q-lost', {'answer': 'prod'}, kind='clarify')
    assert retry['status'] == 'already_resolved' and _restored_admissions(authority, ref) == []


@pytest.mark.asyncio
async def test_a_retry_repairs_a_lost_answer_as_resolved(owner, tmp_path, monkeypatch):
    authority, ref, generation = await _answered_but_never_admitted(owner, tmp_path, monkeypatch, 'q-repair')
    other = await authority.respond(OPERATOR, ref, generation, 'q-repair', {'answer': 'prod'}, kind='clarify')
    retry = await authority.respond(ACTOR, ref, generation, 'q-repair', {'answer': 'staging'}, kind='clarify')
    assert (other['status'], retry['status']) == ('already_resolved', 'resolved')
    [admitted] = _restored_admissions(authority, ref)
    assert admitted.principal_id == 'test-owner' and admitted.payload['text'].endswith('\nstaging')


@pytest.mark.asyncio
async def test_a_retry_of_an_admitted_answer_is_already_resolved_while_draining(owner, tmp_path, monkeypatch):
    authority, ref, generation = await _restored_question(owner, tmp_path, monkeypatch, 'q-drain')
    await authority.respond(ACTOR, ref, generation, 'q-drain', {'answer': 'staging'}, kind='clarify')

    async def draining(actor, submission):
        raise AuthorityRefusal('runtime_draining')
    monkeypatch.setattr(authority, 'submit', draining)
    retry = await authority.respond(ACTOR, ref, generation, 'q-drain', {'answer': 'staging'}, kind='clarify')
    assert retry['status'] == 'already_resolved' and len(_restored_admissions(authority, ref)) == 1


def _settled(authority, ref, monkeypatch):
    events, seen = authority.sessions[ref.session_id].event_stream, []
    publish = events.publish

    def recording(session_id, payload, *, event_type='message.complete', execution=None):
        if event_type == 'clarify.settled':
            seen.append(payload['prompt_id'])
        return publish(session_id, payload, event_type=event_type, execution=execution)
    monkeypatch.setattr(events, 'publish', recording)
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize('decision', ['staging', '  ', 'discard'])
async def test_attached_viewers_drop_a_restored_question_once_it_is_decided(owner, tmp_path, monkeypatch, decision):
    authority, ref, generation = await _restored_question(owner, tmp_path, monkeypatch, 'q-viewers')
    seen = _settled(authority, ref, monkeypatch)
    if decision == 'discard':
        lost = _lost_admission(authority, ref)
        await authority.resolve_unknown(ACTOR, ref, lost.admission_id, lost.generation)
    else:
        await authority.respond(ACTOR, ref, generation, 'q-viewers', {'answer': decision}, kind='clarify')
    assert seen == ['q-viewers'], 'every attached viewer is told, exactly once'


@pytest.mark.asyncio
@pytest.mark.parametrize('discard_while_admitting', [True, False])
async def test_a_discard_overlapping_an_admitted_answer_settles_the_question_once(owner, tmp_path, monkeypatch,
                                                                                   discard_while_admitting):
    authority, ref, generation = await _restored_question(owner, tmp_path, monkeypatch, 'q-overlap')
    seen, lost = _settled(authority, ref, monkeypatch), _lost_admission(authority, ref)
    submit, committed, resume = authority.submit, asyncio.Event(), asyncio.Event()

    async def paused_after_commit(actor, submission):
        receipt = await submit(actor, submission)
        committed.set()
        await resume.wait()
        return receipt
    monkeypatch.setattr(authority, 'submit', paused_after_commit)
    answer = asyncio.create_task(authority.respond(ACTOR, ref, generation, 'q-overlap', {'answer': 'staging'},
                                                   kind='clarify'))
    await committed.wait()
    if not discard_while_admitting:
        resume.set()
        await answer
    await authority.resolve_unknown(OPERATOR, ref, lost.admission_id, lost.generation)  # Discard
    resume.set()
    assert (await answer)['status'] == 'resolved'
    assert seen == ['q-overlap'], 'viewers drop the question once, whichever decision lands first'
    assert len(_restored_admissions(authority, ref)) == 1


@pytest.mark.asyncio
async def test_a_refused_restored_answer_settles_nothing_for_viewers(owner, tmp_path, monkeypatch):
    authority, ref, generation = await _restored_question(owner, tmp_path, monkeypatch, 'q-open')
    seen = _settled(authority, ref, monkeypatch)

    async def draining(actor, submission):
        raise AuthorityRefusal('runtime_draining')
    monkeypatch.setattr(authority, 'submit', draining)
    with pytest.raises(AuthorityRefusal):
        await authority.respond(ACTOR, ref, generation, 'q-open', {'answer': 'staging'}, kind='clarify')
    assert seen == [], 'the question reopened: viewers keep it'


@pytest.mark.asyncio
async def test_an_attach_racing_a_skip_never_shows_the_skipped_question(owner, tmp_path, monkeypatch):
    authority, ref, generation = await _restored_question(owner, tmp_path, monkeypatch, 'q-racing')
    read, reads, read_done, resume = authority._read_attach, [], threading.Event(), threading.Event()

    def paused_read(*args):
        facts = read(*args)
        reads.append(facts)
        if len(reads) == 1:  # the joining viewer's storage read already saw the question
            read_done.set()
            resume.wait(5)
        return facts
    monkeypatch.setattr(authority, '_read_attach', paused_read)
    joining = asyncio.create_task(authority.attach(OPERATOR, ref, history=False))
    await asyncio.to_thread(read_done.wait, 5)
    await authority.respond(ACTOR, ref, generation, 'q-racing', {'answer': ''}, kind='clarify')  # skip
    resume.set()
    assert (await joining).prompts == ()


def _waiting(clarify_id, route, timeout):
    """A clarify waiter already counting down before its send is acknowledged."""
    entry = clarify_gateway.register(clarify_id, route, 'Deploy where?', ['staging', 'prod'])
    waiter = threading.Thread(target=clarify_gateway.wait_for_response, args=(clarify_id, timeout), daemon=True)
    waiter.start()
    wait_until(lambda: entry.wait_window is not None, what='the wait started')
    return entry, waiter


@pytest.mark.asyncio
async def test_a_late_acknowledged_question_keeps_its_wait_deadline_across_a_restart(owner, tmp_path, monkeypatch):
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    entry, waiter = _waiting('q-late-ack', authority.sessions[ref.session_id].route, 600)
    # The numbered-text send acknowledges after the wait began.
    await async_wait_until(lambda: time.time() > entry.wait_window[0] + 0.01, what='the acknowledgement is late')
    await asyncio.to_thread(authority.register_clarify, ref.session_id, generation, entry, timeout_s=None)
    wait_deadline = entry.wait_window[1]
    assert _record(authority, ref, 'q-late-ack')['deadline_at'] == wait_deadline

    _runner, authority = await _restart(tmp_path, monkeypatch, authority)
    monkeypatch.setattr('gateway.session_prompt_restore.time', SimpleNamespace(time=lambda: wait_deadline + 0.001))
    assert (await authority.attach(ACTOR, ref, history=False)).prompts == (), 'the original wait is over'
    with pytest.raises(AuthorityRefusal) as late:
        await authority.respond(ACTOR, ref, generation, 'q-late-ack', {'answer': 'staging'}, kind='clarify')
    assert (late.value.reason, late.value.field) == ('stale_generation', 'deadline_at')
    assert _restored_admissions(authority, ref) == []
    clarify_gateway.resolve_gateway_clarify('q-late-ack', 'staging')
    waiter.join(5)


@pytest.mark.asyncio
@pytest.mark.parametrize('close', ['answered', 'cleared'])
async def test_a_question_acknowledged_after_its_wait_ended_is_never_shown(owner, monkeypatch, close):
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    route = authority.sessions[ref.session_id].route
    entry, waiter = _waiting('q-closed', route, 600)
    if close == 'answered':
        clarify_gateway.resolve_gateway_clarify('q-closed', 'prod')
    else:
        clarify_gateway.clear_session(route)
    waiter.join(5)
    events, requests = authority.sessions[ref.session_id].event_stream, []
    publish = events.publish

    def recording(session_id, payload, *, event_type='message.complete', execution=None):
        if event_type == 'clarify.request':
            requests.append(payload['prompt_id'])
        return publish(session_id, payload, event_type=event_type, execution=execution)
    monkeypatch.setattr(events, 'publish', recording)
    await asyncio.to_thread(authority.register_clarify, ref.session_id, generation, entry, timeout_s=None)
    assert requests == [] and (await authority.attach(ACTOR, ref, history=False)).prompts == ()
    assert _record(authority, ref, 'q-closed') is None, 'nothing a later owner could restore'


_JOBS_CARD = {'command': '<cronjob_manage>', 'description': 'Schedule 3 jobs', 'kind': 'schedule', 'timeout_s': 600,
              'jobs': [{'index': i, 'name': f'job {i}', 'summary': 'daily'} for i in (1, 2, 3)]}


async def _worker_card(authority, ref, generation, request_id):
    """The batched card a managed worker sends its owner; returns the worker's queued controls."""
    from gateway.session_managed_worker import ManagedWorker, _prompt_frame
    worker, data = ManagedWorker(SimpleNamespace()), {k: v for k, v in _JOBS_CARD.items() if k != 'timeout_s'}
    authority.sessions[ref.session_id].subscribers.setdefault('viewer', ACTOR)  # somebody can answer it
    frame = {'type': 'approval', 'data': {**data, 'request_id': request_id}}
    row = {'generation': generation, 'request_id': 'turn', 'payload': {'text': 'plan my week'}}
    assert await asyncio.to_thread(_prompt_frame, authority, ref, row, worker, frame)
    return worker.commands


@pytest.mark.asyncio
@pytest.mark.parametrize('runs_in', ['gateway', 'worker'])
async def test_a_batched_answer_keeps_its_jobs_and_obeys_the_cards_deadline(owner, tmp_path, monkeypatch, runs_in):
    from gateway import session_prompt_ledger as ledger
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    await authority.attach(ACTOR, ref, history=False)
    route = authority.sessions[ref.session_id].route
    if runs_in == 'gateway':
        entry = _ApprovalEntry(dict(_JOBS_CARD))
        approval._gateway_queues.setdefault(route, []).append(entry)
        await asyncio.to_thread(authority.register_approval, ref.session_id, generation, route, entry.data)
        card = entry.data['request_id']
        taken = lambda: [(entry.result, entry.include)] if entry.event.is_set() else []
    else:
        card, controls = 'card-worker', await _worker_card(authority, ref, generation, 'card-worker')
        # A worker's card has no viewer timeout: give its record the deadline the gate must hold.
        await asyncio.to_thread(ledger._update, authority.persistence.state_meta, ref.session_id, lambda records: (
            [{**r, 'deadline_at': r['created_at'] + 600} if r['prompt_id'] == card else r for r in records], None))
        taken = lambda: [(c['value'], c['include']) for c in list(controls.queue)]
    answer = {'choice': 'once', 'include': [3, 1]}
    deadline = _record(authority, ref, card)['deadline_at']
    with monkeypatch.context() as late:
        late.setattr('gateway.session_prompt_restore.time', SimpleNamespace(time=lambda: deadline + 1))
        with pytest.raises(AuthorityRefusal) as refused:
            await authority.respond(ACTOR, ref, generation, card, answer)
    assert (refused.value.reason, refused.value.field) == ('stale_generation', 'deadline_at')
    for selection in ([], [4], [True]):  # still the card's own rows only, and a refusal takes nothing
        with pytest.raises(AuthorityRefusal, match='invalid_params'):
            await authority.respond(ACTOR, ref, generation, card, {'choice': 'once', 'include': selection})
    assert taken() == [] and _record(authority, ref, card)['state'] == ledger.OPEN

    assert (await authority.respond(ACTOR, ref, generation, card, answer))['status'] == 'resolved'
    assert taken() == [('once', [1, 3])], 'exactly the jobs the person kept'
    assert _record(authority, ref, card)['state'] == ledger.ANSWERED
    _runner, authority = await _restart(tmp_path, monkeypatch, authority)
    await authority.attach(ACTOR, ref, history=False)
    retry = await authority.respond(ACTOR, ref, generation, card, {'choice': 'once', 'include': [2]})
    assert retry['status'] == 'already_resolved' and taken() == [('once', [1, 3])]


@pytest.mark.asyncio
@pytest.mark.parametrize('reattached', [True, False])
async def test_a_batched_answer_never_approves_an_earlier_owners_card(owner, tmp_path, monkeypatch, reattached):
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    await authority.attach(ACTOR, ref, history=False)
    await _worker_card(authority, ref, generation, 'card-old')
    _runner, authority = await _restart(tmp_path, monkeypatch, authority)
    await authority.attach(ACTOR, ref, history=False)
    controls = None
    if reattached:  # the turn's worker outlived its owner and shows the same card to the next one
        authority.executing[ref.session_id] = generation
        controls = await _worker_card(authority, ref, generation, 'card-old')
    with pytest.raises(FenceStale) as stale:
        await authority.respond(ACTOR, ref, generation, 'card-old', {'choice': 'once', 'include': [2]})
    assert stale.value.reason == 'stale_epoch'
    assert controls is None or controls.empty(), 'the worker hears no approval'
