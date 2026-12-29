"""An unviewed local completion becomes a note through the gateway FIFO, never a lost or early one.

Regression for the #134889 LC-7 review. The completion is admitted durably like any producer input (a
coalesced batch is one admission, found by any of its identities); when that admission comes up for
execution with no viewer attached, the executor writes the note (no model call) and settles the
admission. Busy sessions, queue order, owner restarts and lost acknowledgements are the admission
contract's, not a retry budget's.
"""
import pytest

from tests.gateway.test_completion_admission import pending
from tests.gateway.test_session_end_delegations import _PROCESS, _admissions, _deliver, _local, _notes
from agent.subagents import background as delegation
from gateway.session_authority import admission_row
from persistence_assembly import close_stores_under
from tests.fixtures.storage_read import session_row, transcript_rows
from tests.fixtures.storage_seed import seed_session


@pytest.fixture(autouse=True)
def _no_delegations():
    delegation._reset_for_tests()
    yield
    delegation._reset_for_tests()


@pytest.mark.asyncio
async def test_budgeted_job_records_background_completion_without_another_turn(tmp_path, monkeypatch):
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch, budgeted_job=True, run_budget=60)
    try:
        target = _target(runner, authority, ref)
        authority.sessions[ref.session_id].subscribers["viewer"] = object()
        seen = _turns(runner, authority, target)
        await _deliver(runner, authority, ref, _PROCESS)
        await authority._drain(ref)
        assert seen == []
        assert len(_notes(authority, target)) == 1
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_budgeted_job_interactive_resume_restores_normal_followups(tmp_path, monkeypatch):
    """P2: work from the original budgeted job is a note, while work after interactive resume runs normally."""
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch, budgeted_job=True, run_budget=60)
    try:
        target = _target(runner, authority, ref)
        authority.sessions[ref.session_id].subscribers["viewer"] = object()
        seen = _turns(runner, authority, target)
        # 1. Completion from the original budgeted job becomes a note.
        await _deliver(runner, authority, ref, _PROCESS)
        await authority._drain(ref)
        assert seen == [] and len(_notes(authority, target)) == 1
        # 2. User resumes the session interactively (non-finite human turn).
        _human(authority, ref, "resume-1", "continue interactively")
        await authority._drain(ref)
        assert len(seen) == 1
        # 3. Subsequent background completion runs as a normal follow-up turn.
        await _deliver(runner, authority, ref, ('completion', 'proc_lc7_after_resume', 1700000001.0))
        await authority._drain(ref)
        assert len(seen) == 2 and len(_notes(authority, target)) == 1
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_budgeted_job_finite_resume_does_not_rearm_deadline_or_suppress_followups(tmp_path, monkeypatch):
    """P2: --resume <id> -q submits a second finite turn, which must NOT re-arm the job deadline."""
    from gateway.session_finite import budgeted_job_turn

    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch, budgeted_job=True, run_budget=60)
    try:
        target = _target(runner, authority, ref)
        authority.sessions[ref.session_id].subscribers["viewer"] = object()
        armed_flags = []

        async def _capture(event):
            armed_flags.append(budgeted_job_turn())
            return "ok"

        runner._handle_message = _capture
        # 1. Original one-shot budgeted launch turn (finite=True) owns the job.
        authority.persistence.admissions.admit(
            epoch=authority.epoch, principal_id="test-owner", session_id=ref.session_id,
            request_id="launch-1", payload={"text": "run job", "finite": True},
        )
        await authority._drain(ref)
        assert armed_flags == [True]
        # 2. Resuming with ``-q`` (a second finite=True turn) consumes/ends the job and does NOT re-arm.
        authority.persistence.admissions.admit(
            epoch=authority.epoch, principal_id="test-owner", session_id=ref.session_id,
            request_id="resume-q-2", payload={"text": "finish this", "finite": True},
        )
        await authority._drain(ref)
        assert armed_flags == [True, False]
        # 3. Background completion after the resumed -q turn runs normally instead of becoming a note.
        await _deliver(runner, authority, ref, ('completion', 'proc_after_q_resume', 1700000002.0))
        await authority._drain(ref)
        assert len(armed_flags) == 3 and len(_notes(authority, target)) == 0
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize("reopened", [True, False])
async def test_settled_budgeted_job_follows_up_only_for_a_viewer_that_reopened_it(tmp_path, monkeypatch, reopened):
    """The launching client may linger while it exits; a client attached after the launch is watching."""
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch, budgeted_job=True, run_budget=60)
    try:
        target = _target(runner, authority, ref)
        live = authority.sessions[ref.session_id]
        live.subscribers["launcher"] = object()
        seen = _turns(runner, authority, target)
        authority.persistence.admissions.admit(
            epoch=authority.epoch, principal_id="test-owner", session_id=ref.session_id,
            request_id="launch-1", payload={"text": "run job", "finite": True},
        )
        await authority._drain(ref)
        assert len(seen) == 1
        if reopened:
            del live.subscribers["launcher"]
            live.subscribers["reopened"] = object()
        await _deliver(runner, authority, ref, _PROCESS)
        await authority._drain(ref)
        assert (len(seen), len(_notes(authority, target))) == ((2, 0) if reopened else (1, 1))
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


def _human(authority, ref, request_id, text):
    return admission_row(authority.persistence.admissions.admit(
        epoch=authority.epoch, principal_id='test-owner', session_id=ref.session_id, request_id=request_id,
        payload={'text': text})[0])


def _turns(runner, authority, target, marker='RESULT_'):
    """Record every turn the drain runs, with the notes the transcript held when it started."""
    seen = []

    async def handle(event):
        seen.append((event.text, len(_texts(authority, target, marker))))
        return 'ok'
    runner._handle_message = handle
    return seen


def _texts(authority, target, marker):
    return [m for m in transcript_rows(authority.persistence, target) if marker in str(m.get('content'))]


def _target(runner, authority, ref):
    return runner.session_store.lookup_by_session_key(authority.sessions[ref.session_id].route).session_id


def _process_event(authority, ref, target, name='proc_busy'):
    """What the process watcher hands ``_deliver_completion_notification`` for a pinned completion."""
    return {'type': 'completion', 'session_id': name, 'started_at': 1700000000.0, 'command': 'make',
            'exit_code': 0, 'output': f'RESULT_{name}', 'session_key': authority.sessions[ref.session_id].route,
            'parent_session_id': target}


@pytest.mark.asyncio
async def test_one_claim_drains_the_ready_snapshot_in_order(tmp_path, monkeypatch):
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        authority.sessions[ref.session_id].subscribers['watching'] = actor
        for i in range(10):
            if i in (3, 7):
                _human(authority, ref, f'human-{i}', f'item-{i}')
            else:
                kind = 'async_delegation' if i % 2 else 'completion'
                await _deliver(runner, authority, ref, (kind, f'item-{i}', i))
        live = authority.sessions[ref.session_id]
        claimed, _ = await authority._claim_next(ref, live)
        text = claimed['payload']['text']
        assert claimed['submission_ids'] == ['human-3', 'human-7']
        assert [text.count(f'item-{i}') for i in range(10)] == [1] * 10
        assert [text.index(f'item-{i}') for i in range(10)] == sorted(text.index(f'item-{i}') for i in range(10))
        _human(authority, ref, 'late', 'next turn')
        rows = authority.persistence.admissions.list(session_id=ref.session_id)
        assert [r.request_id for r in rows if r.status == 'queued'] == ['late']
        # The answer survived in this owner, but settlement failed. Discard through
        # a follower must recover that exact answer, not silently interrupt the group.
        store = authority.persistence.admissions
        authority.pending_results[claimed['admission_id']] = {'result': {'final_response': 'done'}, 'usage': {}}
        store.mark_unknown(epoch=authority.epoch, admission_id=claimed['admission_id'], generation=claimed['generation'])
        await authority.resolve_unknown_as_owner(ref, rows[3].admission_id, claimed['generation'])
        assert store.settled_result(admission_id=rows[3].admission_id).result['result']['final_response'] == 'done'
        assert claimed['admission_id'] not in authority.pending_results
        assert [r.request_id for r in authority.persistence.admissions.list(session_id=ref.session_id)] == ['late']
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_successful_result_still_resumes_at_failed_wake_limit(tmp_path, monkeypatch):
    from gateway.platforms.event import MessageEvent
    from gateway.session_completion_notes import UNATTENDED_WAKE_LIMIT
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        live = authority.sessions[ref.session_id]
        live.unattended_wakes = UNATTENDED_WAKE_LIMIT
        target = _target(runner, authority, ref)
        seen = _turns(runner, authority, target)
        for kind in ('async_delegation', 'completion'):
            event = MessageEvent(text=kind, source=live.source, internal=True, metadata={
                'gateway_session_key': live.route, 'gateway_session_id': target, 'completion_resumes_parent': True,
                **({'completion_wakes_parent': True} if kind == 'async_delegation' else {})})
            await authority.admit_automation(runner._adapter_for_source(live.source), event, f'["{kind}","a",1]')
        await authority._drain(ref)
        assert seen == [('async_delegation\n\ncompletion', 0)]
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_separately_admitted_results_run_as_one_turn(tmp_path, monkeypatch):
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        authority.sessions[ref.session_id].subscribers['watching'] = actor
        target = _target(runner, authority, ref)
        seen = _turns(runner, authority, target)
        for i in range(10):
            kind = 'async_delegation' if i % 2 else 'completion'
            await _deliver(runner, authority, ref, (kind, f'job-{i}', i))
        await authority._drain(ref)
        assert seen == [('\n\n'.join(f'[finished] RESULT_job-{i}' for i in range(10)), 0)]
        assert [r['outcome'] for r in _admissions(authority, ref)] == ['completed'] * 10
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_busy_session_keeps_the_completion_durably_until_its_turn(tmp_path, monkeypatch):
    """No ``session_busy`` refusal (so no delivery-failure budget): the completion is committed behind
    the running input and runs when it reaches the head, as the turn a process exit resumes."""
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        _human(authority, ref, 'human', 'FIRST')
        await _deliver(runner, authority, ref, _PROCESS)
        evt = _process_event(authority, ref, target)
        assert await runner._deliver_completion_notification(f'[finished] RESULT_{evt["session_id"]}', evt) is True
        # The second completion folds into the one still waiting at the FIFO tail: one turn for both.
        assert [r['status'] for r in _admissions(authority, ref)] == ['terminal', 'queued']
        assert _notes(authority, target) == []

        seen = _turns(runner, authority, target)
        await authority._drain(ref)
        text, _ = seen[0]
        assert len(seen) == 1 and text.index('FIRST') < text.index('RESULT_')
        assert all(f'RESULT_{name}' in text for name in (_PROCESS[1], evt['session_id']))
        assert _notes(authority, target) == []
        assert [r['outcome'] for r in _admissions(authority, ref)] == ['cancelled', 'completed']
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('watching', [True, False])
@pytest.mark.parametrize('second_read', [True, False])
async def test_results_the_agent_already_read_do_not_come_back(tmp_path, monkeypatch, watching, second_read):
    from terminal_backends.process_registry import ProcessRegistry, ProcessSession
    registry = ProcessRegistry()
    monkeypatch.setattr('terminal_backends.process_registry.process_registry', registry)
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        if watching:
            authority.sessions[ref.session_id].subscribers['watching'] = actor
        target = _target(runner, authority, ref)
        for name in ('proc_first', 'proc_second'):
            evt = _process_event(authority, ref, target, name)
            assert await runner._deliver_completion_notification(f'[finished] RESULT_{name}', evt) is True
            registry._finished[name] = ProcessSession(id=name, command='make', exited=True, exit_code=0)
        _human(authority, ref, 'next', 'NEXT')
        # The running turn reads the results after the watcher queued them. A plain poll is not a read.
        registry.poll('proc_first', acknowledge=True)
        registry.poll('proc_second', acknowledge=second_read)
        seen = _turns(runner, authority, target)
        await authority._drain(ref)
        said = '\n'.join([text for text, _ in seen] + [str(m['content']) for m in _texts(authority, target, 'RESULT_')])
        assert 'NEXT' in said
        assert ('RESULT_proc_second' in said) is not second_read
        if second_read:
            assert [text for text, _ in seen] == ['NEXT']
        assert not [r for r in authority.persistence.admissions.list(session_id=ref.session_id) if r.status == 'queued']
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_input_admitted_after_the_completion_sees_its_note(tmp_path, monkeypatch):
    """The idle decision is the FIFO's: a human input committed after the completion runs after its note."""
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        await _deliver(runner, authority, ref, _PROCESS)
        _human(authority, ref, 'human', 'AFTER')
        seen = _turns(runner, authority, target)
        await authority._drain(ref)
        assert seen == [('AFTER', 1)]
        assert len(_notes(authority, target)) == 1
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_viewer_back_before_execution_gets_the_turn(tmp_path, monkeypatch):
    """Whether it is a note is decided when the admission runs, not when it was committed."""
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        await _deliver(runner, authority, ref, _PROCESS)
        authority.sessions[ref.session_id].subscribers['back'] = actor
        seen = _turns(runner, authority, target)
        await authority._drain(ref)
        assert [text for text, _ in seen] == [f'[finished] RESULT_{_PROCESS[1]}']
        assert [r['outcome'] for r in _admissions(authority, ref)] == ['completed']
        assert _notes(authority, target) == []
        assert not [m for m in transcript_rows(authority.persistence, target)
                    if (m.get('display_metadata') or {}).get('completion_admission')]
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_note_keeps_the_cached_agent(tmp_path, monkeypatch):
    """A plain disconnect keeps the cached agent; the owner's own note re-baselines its message count,
    so the next turn reuses it instead of reading the note as an outside write and rebuilding."""
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        target, route = _target(runner, authority, ref), authority.sessions[ref.session_id].route
        agent, before = object(), session_row(authority.persistence, target)['message_count']
        runner._agent_cache[route] = (agent, 'sig', before, target)
        await _deliver(runner, authority, ref, _PROCESS)
        await authority._drain(ref)
        assert len(_notes(authority, target)) == 1
        after = session_row(authority.persistence, target)['message_count']
        assert after == before + 1
        assert runner._agent_cache[route] == (agent, 'sig', after, target), 'the next turn would rebuild the agent'
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_watch_notice_without_a_viewer_is_a_note(tmp_path, monkeypatch):
    from gateway.platforms.event import MessageEvent
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        live = authority.sessions[ref.session_id]
        for kind in ('watch_match', 'watch_disabled'):
            identity = f'["{kind}","proc_watch","evt-1"]'
            event = MessageEvent(text=f'[watch] RESULT_{kind}', source=live.source, internal=True, metadata={
                'gateway_session_key': live.route, 'gateway_session_id': target})
            await authority.admit_automation(runner._adapter_for_source(live.source), event, identity)
        seen = _turns(runner, authority, target)
        await authority._drain(ref)
        assert seen == []
        assert [m['content'] for m in _notes(authority, target)] == ['[watch] RESULT_watch_match',
                                                                    '[watch] RESULT_watch_disabled']
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


async def _restart(tmp_path, monkeypatch, old):
    """A real owner restart over the same state.db: new runner, new epoch, local sessions recovered."""
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from persistence_assembly import open_persistence, profile_scope
    home = old.persistence.scope.profile_dir
    close_stores_under(home)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    persistence = open_persistence(profile_scope(home=home))
    runner._session_db = persistence
    monkeypatch.setattr(GatewayRunner, 'persistence', persistence)
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='lc7-restarted',
                                                   persistence=persistence)
    assert authority.epoch > old.epoch
    return runner, authority


def _delegation_note(authority, target, name):
    return [m for m in transcript_rows(authority.persistence, target) if name in str(m.get('content'))]


@pytest.mark.asyncio
async def test_lost_ack_restart_and_regrouped_batch_note_each_result_once(tmp_path, monkeypatch):
    """A is noted but its producer claim is never acknowledged; after a real owner restart A is offered
    again grouped with a fresh B. A resolves to its committed admission, B is noted, each once. Manual
    cron runs, so both stay notes with no viewer (a finished delegation resumes its parent instead)."""
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    route = authority.sessions[ref.session_id].route
    target = _target(runner, authority, ref)
    first = dict(pending(route, 'deleg_alpha'), parent_session_id=target, role='cron_run')
    lost = []
    monkeypatch.setattr(type(runner), '_settle_durable_claim', staticmethod(lambda *args: lost.append(args)))
    assert await runner._deliver_async_delegation_group([first]) is True
    await authority._drain(ref)
    assert len(_delegation_note(authority, target, 'deleg_alpha')) == 1
    assert lost and lost[0][0] == 'complete', 'the acknowledgement was the step that got lost'
    monkeypatch.undo()

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr('persistence.sqlite.authority.coordination.DELEGATION_CLAIM_STALE_SECONDS', -1.0)  # the dead owner's claim is reclaimable
    runner, authority = await _restart(tmp_path, monkeypatch, authority)
    from gateway.session_authority import SessionAuthority
    monkeypatch.setattr(SessionAuthority, '_schedule', lambda self, ref: None)
    try:
        second = dict(pending(route, 'deleg_bravo'), parent_session_id=target, role='cron_run')
        assert await runner._deliver_async_delegation_group([dict(first), second]) is True
        await authority._drain(ref)
        assert len(_delegation_note(authority, target, 'deleg_alpha')) == 1
        assert len(_delegation_note(authority, target, 'deleg_bravo')) == 1, 'a fresh sibling was dropped'
        assert [r['outcome'] for r in _admissions(authority, ref)] == ['completed', 'completed']
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('producer', ['delegation', 'process'])
async def test_executed_turn_stays_a_turn_after_lost_ack_detach_and_restart(tmp_path, monkeypatch, producer):
    """A watched completion ran as its turn, but the producer never saw the acknowledgement. The viewer
    leaves, the owner restarts, and the producer offers it again through its real path: it resolves to
    the executed admission, so there is no second turn and no note."""
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    route, target = authority.sessions[ref.session_id].route, _target(runner, authority, ref)
    name = f'{producer}_ran'
    evt = (dict(pending(route, name), parent_session_id=target) if producer == 'delegation'
           else _process_event(authority, ref, target, name))

    async def offer(runner):
        if producer == 'delegation':
            return await runner._deliver_async_delegation_group([dict(evt)])
        return await runner._deliver_completion_notification(f'[finished] RESULT_{name}', dict(evt))
    authority.sessions[ref.session_id].subscribers['watching'] = actor
    with monkeypatch.context() as lost_ack:
        settled = []
        lost_ack.setattr(type(runner), '_settle_durable_claim', staticmethod(lambda *args: settled.append(args)))
        assert await offer(runner) is True
    seen = _turns(runner, authority, target, name)
    await authority._drain(ref)
    assert [text for text, _ in seen] == [_admissions(authority, ref)[0]['payload']['text']]
    assert name in seen[0][0] and seen[0][1] == 0, 'the watched completion ran as a turn'
    assert [r['outcome'] for r in _admissions(authority, ref)] == ['completed']
    if producer == 'delegation':
        assert settled and settled[0][0] == 'complete', 'the acknowledgement was the step that got lost'
        monkeypatch.setattr('persistence.sqlite.authority.coordination.DELEGATION_CLAIM_STALE_SECONDS', -1.0)  # the dead owner's claim is reclaimable

    authority.sessions[ref.session_id].subscribers.clear()  # the viewer leaves
    runner, authority = await _restart(tmp_path, monkeypatch, authority)
    try:
        assert not authority.sessions[ref.session_id].subscribers
        seen = _turns(runner, authority, target, name)
        assert await offer(runner) is True, 'the retry resolves to the executed admission'
        await authority._drain(ref)
        assert seen == [], 'never a second turn'
        assert not [m for m in transcript_rows(authority.persistence, target)
                    if (m.get('display_metadata') or {}).get('completion_admission')], 'never also a note'
        assert _texts(authority, target, name) == []
        assert [r['outcome'] for r in _admissions(authority, ref)] == ['completed']
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_queued_completion_survives_owner_restart_as_one_note(tmp_path, monkeypatch):
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    target = _target(runner, authority, ref)
    _human(authority, ref, 'human', 'FIRST')
    await _deliver(runner, authority, ref, _PROCESS)
    runner, authority = await _restart(tmp_path, monkeypatch, authority)
    try:
        seen = _turns(runner, authority, target)
        await authority._drain(ref)
        await authority._drain(ref)
        assert seen == [('FIRST', 0)]
        assert len(_notes(authority, target)) == 1
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


# Every last-viewer close a local client sends (``session.detach {end_reason}``): the classic CLI's exit,
# /new, /resume and /branch; Ink's /new or resume switch and its exit.
_CLOSES = ['cli_close', 'new_session', 'resumed_other', 'branched', 'tui_close', 'tui_shutdown']


@pytest.mark.asyncio
@pytest.mark.parametrize('reason', _CLOSES)
@pytest.mark.parametrize('producer', ['delegation', 'process'])
async def test_completion_after_new_is_noted_on_the_closed_session(tmp_path, monkeypatch, producer, reason):
    """The viewer closed the session (exit, /new): work finishing afterwards is a note on that original
    session, never dropped and never delivered into the session opened next."""
    from gateway.session_local import create_local_session
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        assert authority.persistence.bindings.end_idle(epoch=authority.epoch, session_id=ref.session_id,
                                                       target_id=target, reason=reason)
        fresh = create_local_session(authority, actor, dict(request_id='lc7-next', source='cli', model='fixture',
                                                            toolsets=[]))
        route = authority.sessions[ref.session_id].route
        if producer == 'delegation':
            evt = dict(pending(route, 'deleg_after_new'), parent_session_id=target)
            assert await runner._deliver_async_delegation_group([evt]) is True
            name = 'deleg_after_new'
        else:
            evt = _process_event(authority, ref, target, 'proc_after_new')
            assert await runner._deliver_completion_notification('[finished] RESULT_proc_after_new', evt) is True
            name = 'proc_after_new'
        await authority._drain(ref)
        assert len(_delegation_note(authority, target, name)) == 1
        row = session_row(authority.persistence, target)
        assert row['ended_at'] and row['end_reason'] == reason, 'the note must not reopen the closed session'
        fresh_target = _target(runner, authority, fresh)
        assert not _delegation_note(authority, fresh_target, name)
        assert _admissions(authority, fresh) == []
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


def _compress(runner, authority, ref, parent, child):
    """A real compression rotation of the local conversation's physical transcript, route included."""
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    db = authority.persistence
    assert db.coordination.try_acquire_compression_lock(session_id=parent, holder='lc7')
    try:
        db.lineage.publish_compression_child(parent, CompressionChild(session_id=child, source='cli'),
                                             [NewMessage.from_live({'role': 'user', 'content': 'SUMMARY'})],
                                             compression_lock_holder='lc7')
    finally:
        db.coordination.release_compression_lock(session_id=parent, holder='lc7')
    assert runner.session_store.advance_compression_session(authority.sessions[ref.session_id].route, parent, child)


@pytest.mark.asyncio
@pytest.mark.parametrize('producer', ['delegation', 'process'])
async def test_compressed_then_closed_completion_is_noted_on_the_closed_tip(tmp_path, monkeypatch, producer):
    """Work started before compression stays pinned to the ancestor; the user then closed the compressed
    continuation (exit, /new). The result is a note on that closed tip, not the ancestor, not the replacement."""
    from gateway.session_local import create_local_session
    reason = 'new_session'
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        ancestor = _target(runner, authority, ref)
        _compress(runner, authority, ref, ancestor, 'lc7-tip')
        assert _target(runner, authority, ref) == 'lc7-tip'
        assert authority.persistence.bindings.end_idle(epoch=authority.epoch, session_id=ref.session_id,
                                                       target_id='lc7-tip', reason=reason)
        fresh = create_local_session(authority, actor, dict(request_id='lc7-next', source='cli', model='fixture',
                                                            toolsets=[]))
        route, name = authority.sessions[ref.session_id].route, f'{producer}_compressed'
        if producer == 'delegation':
            evt = dict(pending(route, name), parent_session_id=ancestor)
            assert await runner._deliver_async_delegation_group([evt]) is True
        else:
            evt = _process_event(authority, ref, ancestor, name)
            assert await runner._deliver_completion_notification(f'[finished] RESULT_{name}', evt) is True
        seen = _turns(runner, authority, 'lc7-tip')
        await authority._drain(ref)
        assert seen == []
        assert len(_delegation_note(authority, 'lc7-tip', name)) == 1
        assert not _delegation_note(authority, ancestor, name)
        row = session_row(authority.persistence, 'lc7-tip')
        assert row['ended_at'] and row['end_reason'] == reason, 'the note must not reopen the closed tip'
        assert [r['outcome'] for r in _admissions(authority, ref)] == ['completed']
        assert not _delegation_note(authority, _target(runner, authority, fresh), name)
        assert _admissions(authority, fresh) == []
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_closed_tip_note_needs_the_route_to_name_it(tmp_path, monkeypatch):
    """Only the conversation's own continuation qualifies: a local route that names another session is
    never retargeted onto the closed lineage."""
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        ancestor = _target(runner, authority, ref)
        _compress(runner, authority, ref, ancestor, 'lc7-tip')
        assert authority.persistence.bindings.end_idle(epoch=authority.epoch, session_id=ref.session_id,
                                                       target_id='lc7-tip', reason='new_session')
        route = authority.sessions[ref.session_id].route
        assert await runner._classify_completion_owner(ancestor, route) == ('deliver', ancestor, 'lc7-tip')
        seed_session(authority.persistence, 'lc7-other', 'cli')
        runner.session_store._entries[route].session_id = 'lc7-other'
        assert (await runner._classify_completion_owner(ancestor, route))[0] != 'deliver'
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_closed_tip_lookup_defers_only_a_failed_read():
    """A state read that fails leaves the completion to the compression path, which defers it; any
    other error is a bug and surfaces instead of being logged at debug."""
    from types import SimpleNamespace
    from typing import Any
    from gateway.config import Platform
    from gateway.run_notifications_ownership import GatewayNotificationOwnershipMixin
    from persistence import StoreContention, StoreReplaced
    entry: Any = SimpleNamespace(platform=Platform.LOCAL, session_id='lc7-tip')
    pinned = SimpleNamespace(end_reason='compression', ended_at=None)

    def db(error):
        async def tip(_session_id):
            raise error
        return SimpleNamespace(lineage=SimpleNamespace(tip=tip))

    lookup = GatewayNotificationOwnershipMixin()._closed_local_target
    for error in (StoreContention('database is locked'), StoreReplaced('replaced')):
        assert await lookup(db(error), entry, 'lc7-root', pinned) == ''
    with pytest.raises(AttributeError):
        await lookup(db(AttributeError('bug')), entry, 'lc7-root', pinned)
