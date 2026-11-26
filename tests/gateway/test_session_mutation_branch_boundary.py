"""A selected-message branch copies exactly the requested prefix (helix4u #5).

Desktop branches from a chosen message; the canonical branch used to clone every active parent
row, so later instructions and answers the user meant to leave behind rode into the child. The
boundary is a physical row id (``through_message_id``), validated against the parent's active
transcript inside the receipt transaction and part of the retry identity.
"""
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from gateway.session_authority import SessionAuthority
from gateway.session_controls import AuthorityConnection
from gateway.session_local import create_local_session
from tests.fixtures.storage_read import conversation, session_row
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


@pytest.mark.asyncio
async def test_branch_through_a_middle_message_excludes_later_and_concurrent_rows(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore

    monkeypatch.setattr(run, '_load_gateway_config', dict)
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None,
                             _adapter_for_source=lambda source: None)
    authority = SessionAuthority(runner, profile_id='owned', instance_id='owner', persistence=storage_handle(db.scope.profile_dir),
                                 epoch=db.runtime.begin_epoch(instance_id='owner'))
    owner = AuthorityConnection(authority, object(), {'user_id': 'human'})
    ref = create_local_session(authority, owner.actor, dict(request_id='branch-boundary', source='cli',
                                                              cwd=str(tmp_path), model='m', toolsets=[]))
    sid = ref.session_id
    seed_messages(db, sid, {'role': 'user', 'content': 'KEEP question'})
    call = [{'id': 'c1', 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{}'}}]
    boundary, = seed_messages(db, sid, {'role': 'assistant', 'content': 'KEEP reading', 'tool_calls': call})
    seed_messages(db, sid, {'role': 'tool', 'content': 'KEEP tool result', 'tool_call_id': 'c1'})
    seed_messages(db, sid, {'role': 'user', 'content': 'DROP later instruction'})
    seed_messages(db, sid, {'role': 'assistant', 'content': 'DROP later answer'})
    session = session_row(db, sid)

    async def mutate(request_id, payload):
        return await owner.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
            'session_id': sid, 'request_id': request_id, 'expected_revision': session['runtime_revision'],
            'expected_generation': session['runtime_generation'], 'operation': 'branch', 'payload': payload}})

    try:
        # A message that lands between the click and the commit (a concurrent turn) is later too.
        seed_messages(db, sid, {'role': 'user', 'content': 'DROP concurrent message'})
        reply = await mutate('pick', {'through_message_id': boundary})
        receipt = reply['result']
        child = receipt['branched_session_id']
        # The assistant boundary keeps the tool result that answers its call, nothing after it.
        assert [m['content'] for m in conversation(db, child)] == [
            'KEEP question', 'KEEP reading', 'KEEP tool result']
        assert receipt['copied_messages'] == 3
        # Exact retry: the same child, even though the parent kept growing.
        seed_messages(db, sid, {'role': 'assistant', 'content': 'DROP after commit'})
        assert (await mutate('pick', {'through_message_id': boundary}))['result'] == receipt
        # The boundary is retry identity: the same request id with another boundary is a conflict.
        conflict = await mutate('pick', {'through_message_id': boundary + 1})
        assert conflict['error']['message'] == 'admission_conflict'
        # A row that is not in this session's active transcript is refused, not silently widened.
        foreign, = seed_messages(db, child, {'role': 'user', 'content': 'child row'})
        session = session_row(db, sid)
        refused = await mutate('foreign', {'through_message_id': foreign})
        assert refused['error']['message'] == 'invalid_params', refused
    finally:
        await owner.close()


@asynccontextmanager
async def _branch_owner(tmp_path, monkeypatch, request_id):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore

    monkeypatch.setattr(run, '_load_gateway_config', dict)
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None,
                             _adapter_for_source=lambda source: None)
    authority = SessionAuthority(runner, profile_id='owned', instance_id='owner',
                                 persistence=storage_handle(db.scope.profile_dir),
                                 epoch=db.runtime.begin_epoch(instance_id='owner'))
    connection = AuthorityConnection(authority, object(), {'user_id': 'human'})
    ref = create_local_session(authority, connection.actor, dict(request_id=request_id, source='cli',
                                                                cwd=str(tmp_path), model='m', toolsets=[]))
    try:
        yield authority, db, connection, ref.session_id
    finally:
        await connection.close()


async def _branch_now(connection, db, sid, request_id, payload):
    session = session_row(db, sid)
    return await connection.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
        'session_id': sid, 'request_id': request_id, 'expected_revision': session['runtime_revision'],
        'expected_generation': session['runtime_generation'], 'operation': 'branch', 'payload': payload}})


def _start_turn(authority, sid, request_id):
    admitted, _created = authority.persistence.admissions.admit(
        epoch=authority.epoch, principal_id='human', session_id=sid, request_id=request_id,
        payload={'text': request_id})
    assert authority.persistence.admissions.claim(epoch=authority.epoch, session_id=sid)
    return admitted.admission_id


@pytest.mark.asyncio
async def test_started_turn_whole_branch_rolls_back_to_the_last_completed_turn(tmp_path, monkeypatch):
    """HADESK-1042: an in-flight turn is copied out, not waited for — and the parent keeps running."""
    async with _branch_owner(tmp_path, monkeypatch, 'active-turn') as (authority, db, connection, sid):
        seed_messages(db, sid, {'role': 'user', 'content': 'question one'})
        seed_messages(db, sid, {'role': 'assistant', 'content': 'answer one'})
        started = _start_turn(authority, sid, 'turn')
        authority.persistence.admissions.admit(epoch=authority.epoch, principal_id='human', session_id=sid,
                                               request_id='follow-up', payload={'text': 'queued'})
        # What the running turn writes after its claim: its prompt, its tool scaffolding, and the
        # mid-turn rows the stop gates flush (a held answer, an interim answer).
        seed_messages(db, sid, {'role': 'user', 'content': 'question while running'})
        call = [{'id': 'c1', 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{}'}}]
        seed_messages(db, sid, {'role': 'assistant', 'content': 'reading', 'tool_calls': call})
        seed_messages(db, sid, {'role': 'tool', 'content': 'partial result', 'tool_call_id': 'c1'})
        seed_messages(db, sid, {'role': 'assistant', 'content': 'held answer', 'display_kind': 'hidden'})
        seed_messages(db, sid, {'role': 'assistant', 'content': 'interim answer',
                                'finish_reason': 'verification_required'})
        before = session_row(db, sid)

        receipt = (await _branch_now(connection, db, sid, 'live', {}))['result']
        child = receipt['branched_session_id']

        assert [message['content'] for message in conversation(db, child)] == ['question one', 'answer one']
        assert receipt['copied_messages'] == 2
        # The running turn and its queued follow-up are the parent's: untouched by the branch.
        assert session_row(db, sid)['runtime_generation'] == before['runtime_generation']
        assert authority.persistence.admissions.get(admission_id=started).status == 'started'
        assert [admission.status for admission in authority.persistence.admissions.list(session_id=sid)] == [
            'started', 'queued']


@pytest.mark.asyncio
async def test_started_first_turn_whole_branch_copies_nothing(tmp_path, monkeypatch):
    async with _branch_owner(tmp_path, monkeypatch, 'first-turn') as (authority, db, connection, sid):
        _start_turn(authority, sid, 'turn')
        seed_messages(db, sid, {'role': 'user', 'content': 'first question'})
        call = [{'id': 'c1', 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{}'}}]
        seed_messages(db, sid, {'role': 'assistant', 'content': 'reading', 'tool_calls': call})

        receipt = (await _branch_now(connection, db, sid, 'live', {}))['result']

        assert conversation(db, receipt['branched_session_id']) == []
        assert receipt['copied_messages'] == 0


def _publish_summary_continuation(db, sid, *, summary='SUMMARY of the earlier conversation'):
    """The canonical compression continuation: the parent ends by compression and the child carries
    the standalone summary the continuation starts with (``display_kind='hidden'``, no live user turn)."""
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    child = sid + '-summary'
    assert db.coordination.try_acquire_compression_lock(session_id=sid, holder='compactor')
    try:
        db.lineage.publish_compression_child(
            sid, CompressionChild(child, 'local'),
            [NewMessage.from_live({'role': 'user', 'content': summary, '_compressed_summary': True,
                                   'display_kind': 'hidden'})],
            compression_lock_holder='compactor')
    finally:
        db.coordination.release_compression_lock(session_id=sid, holder='compactor')
    return child


@pytest.mark.asyncio
async def test_compressed_continuation_keeps_its_summary_when_the_first_turn_runs(tmp_path, monkeypatch):
    """A branch of a just-compressed continuation is not empty and does not carry the running prompt:
    the summary row is the whole pre-turn transcript, and the claim's mark bounds it."""
    async with _branch_owner(tmp_path, monkeypatch, 'summary-turn') as (authority, db, connection, sid):
        target = _publish_summary_continuation(db, sid)
        _start_turn(authority, sid, 'turn')
        seed_messages(db, target, {'role': 'user', 'content': 'question while running'})
        seed_messages(db, target, {'role': 'assistant', 'content': 'held answer', 'display_kind': 'hidden'})
        seed_messages(db, target, {'role': 'assistant', 'content': 'interim answer',
                                   'finish_reason': 'verification_required'})
        seed_messages(db, target, {'role': 'user', 'content': 'summary after the claim',
                                   '_compressed_summary': True, 'display_kind': 'hidden'})

        receipt = (await _branch_now(connection, db, sid, 'live', {}))['result']

        assert [message['content'] for message in conversation(db, receipt['branched_session_id'])] == [
            'SUMMARY of the earlier conversation']
        assert receipt['copied_messages'] == 1


@pytest.mark.asyncio
async def test_mid_turn_compression_keeps_its_summary_instead_of_copying_nothing(tmp_path, monkeypatch):
    """A compression that lands WHILE the turn runs archives every pre-turn row, so the claim's mark
    has no active row at or below it. The summary it inserted IS the continuation's whole pre-turn
    transcript: the branch keeps it instead of copying an empty turn."""
    from persistence.conversation.messages import NewMessage
    async with _branch_owner(tmp_path, monkeypatch, 'mid-turn-compress') as (authority, db, connection, sid):
        seed_messages(db, sid, {'role': 'user', 'content': 'question one'})
        seed_messages(db, sid, {'role': 'assistant', 'content': 'answer one'})
        _start_turn(authority, sid, 'turn')
        # In-place compression: the pre-turn rows are archived above the claim's mark and the
        # continuation starts with a summary row that is above it too.
        db.messages.compact(sid, [NewMessage.from_live({
            'role': 'user', 'content': 'SUMMARY of the earlier conversation',
            '_compressed_summary': True, 'display_kind': 'hidden'})])
        seed_messages(db, sid, {'role': 'user', 'content': 'question while running'})
        seed_messages(db, sid, {'role': 'assistant', 'content': 'interim answer',
                                'finish_reason': 'verification_required'})

        receipt = (await _branch_now(connection, db, sid, 'live', {}))['result']

        assert [message['content'] for message in conversation(db, receipt['branched_session_id'])] == [
            'SUMMARY of the earlier conversation']
        assert receipt['copied_messages'] == 1


@pytest.mark.asyncio
async def test_an_explicit_boundary_stays_inside_the_pre_turn_transcript(tmp_path, monkeypatch):
    """An explicit boundary is bounded by the running turn's ceiling: a completed earlier row succeeds
    and never drags in tool rows the turn wrote above it, while an in-flight row is refused outright."""
    async with _branch_owner(tmp_path, monkeypatch, 'picked-ceiling') as (authority, db, connection, sid):
        seed_messages(db, sid, {'role': 'user', 'content': 'question one'})
        call = [{'id': 'c1', 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{}'}}]
        boundary, = seed_messages(db, sid, {'role': 'assistant', 'content': 'reading', 'tool_calls': call})
        _start_turn(authority, sid, 'turn')
        # Everything below is the running turn's: the tool result that answers the pre-turn call, its
        # prompt, and its own unanswered tool_calls row.
        seed_messages(db, sid, {'role': 'tool', 'content': 'partial tool result', 'tool_call_id': 'c1'})
        seed_messages(db, sid, {'role': 'user', 'content': 'question while running'})
        inflight = seed_messages(db, sid, {'role': 'assistant', 'content': 'running answer', 'tool_calls': call})[0]

        receipt = (await _branch_now(connection, db, sid, 'pick', {'through_message_id': boundary}))['result']

        assert [message['content'] for message in conversation(db, receipt['branched_session_id'])] == [
            'question one', 'reading']
        assert receipt['copied_messages'] == 2
        refused = await _branch_now(connection, db, sid, 'inflight', {'through_message_id': inflight})
        assert refused['error']['message'] == 'session_busy', refused


@pytest.mark.asyncio
async def test_bare_turn_lease_stops_before_the_running_turn_even_after_mid_turn_flushes(tmp_path, monkeypatch):
    """A turn that holds only a lease (no admission: the legacy TUI/CLI path) has no recorded mark, so
    the boundary is the last row that completed a turn — never a held, interim or tool scaffolding row."""
    async with _branch_owner(tmp_path, monkeypatch, 'leased') as (_authority, db, connection, sid):
        seed_messages(db, sid, {'role': 'user', 'content': 'question one'})
        seed_messages(db, sid, {'role': 'assistant', 'content': 'answer one'})
        assert db.coordination.try_acquire_turn_lease(session_id=sid, holder='process-a')
        seed_messages(db, sid, {'role': 'user', 'content': 'question while running'})
        seed_messages(db, sid, {'role': 'assistant', 'content': 'held answer', 'display_kind': 'hidden'})
        seed_messages(db, sid, {'role': 'assistant', 'content': 'interim answer',
                                'finish_reason': 'verification_required'})
        call = [{'id': 'c1', 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{}'}}]
        seed_messages(db, sid, {'role': 'assistant', 'content': 'reading', 'tool_calls': call})
        seed_messages(db, sid, {'role': 'tool', 'content': 'partial result', 'tool_call_id': 'c1'})

        receipt = (await _branch_now(connection, db, sid, 'live', {}))['result']

        assert [message['content'] for message in conversation(db, receipt['branched_session_id'])] == [
            'question one', 'answer one']
        assert receipt['copied_messages'] == 2


@pytest.mark.asyncio
async def test_queued_follower_alone_keeps_the_whole_transcript(tmp_path, monkeypatch):
    """A queued admission has written no row: the branch copies everything and leaves it queued."""
    async with _branch_owner(tmp_path, monkeypatch, 'queued-only') as (authority, db, connection, sid):
        seed_messages(db, sid, {'role': 'user', 'content': 'question one'})
        seed_messages(db, sid, {'role': 'assistant', 'content': 'answer one'})
        admitted, _created = authority.persistence.admissions.admit(
            epoch=authority.epoch, principal_id='human', session_id=sid, request_id='queued',
            payload={'text': 'queued'})

        receipt = (await _branch_now(connection, db, sid, 'live', {}))['result']

        assert [message['content'] for message in conversation(db, receipt['branched_session_id'])] == [
            'question one', 'answer one']
        assert receipt['copied_messages'] == 2
        assert authority.persistence.admissions.get(admission_id=admitted.admission_id).status == 'queued'


@pytest.mark.asyncio
async def test_explicit_boundary_copies_exactly_through_it_while_a_later_turn_runs(tmp_path, monkeypatch):
    async with _branch_owner(tmp_path, monkeypatch, 'picked') as (authority, db, connection, sid):
        seed_messages(db, sid, {'role': 'user', 'content': 'question one'})
        boundary, = seed_messages(db, sid, {'role': 'assistant', 'content': 'answer one'})
        seed_messages(db, sid, {'role': 'user', 'content': 'later question'})
        seed_messages(db, sid, {'role': 'assistant', 'content': 'later answer'})
        _start_turn(authority, sid, 'turn')

        receipt = (await _branch_now(connection, db, sid, 'pick', {'through_message_id': boundary}))['result']

        assert [message['content'] for message in conversation(db, receipt['branched_session_id'])] == [
            'question one', 'answer one']
        assert receipt['copied_messages'] == 2


@pytest.mark.asyncio
async def test_live_compression_lock_refuses_the_branch(tmp_path, monkeypatch):
    async with _branch_owner(tmp_path, monkeypatch, 'locked') as (_authority, db, connection, sid):
        seed_messages(db, sid, {'role': 'user', 'content': 'question'})
        seed_messages(db, sid, {'role': 'assistant', 'content': 'answer'})
        assert db.coordination.try_acquire_compression_lock(session_id=sid, holder='compressor')

        refused = await _branch_now(connection, db, sid, 'live', {})

        assert refused['error']['message'] == 'session_busy', refused


@pytest.mark.asyncio
async def test_unknown_turn_refuses_the_branch(tmp_path, monkeypatch):
    async with _branch_owner(tmp_path, monkeypatch, 'unknown') as (authority, db, connection, sid):
        from tests.fixtures.storage_holder import raw_holder
        seed_messages(db, sid, {'role': 'user', 'content': 'question'})
        seed_messages(db, sid, {'role': 'assistant', 'content': 'answer'})
        lost = _start_turn(authority, sid, 'turn')
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            "UPDATE session_admissions SET status='unknown' WHERE admission_id=?", (lost,)))

        refused = await _branch_now(connection, db, sid, 'live', {})

        assert refused['error']['message'] == 'unknown_execution', refused


@pytest.mark.asyncio
@pytest.mark.parametrize('pick, copied', [(None, ['ping', 'alpha', 'bravo']), ('alpha', ['ping', 'alpha']),
                                          ('bravo', ['ping', 'alpha', 'bravo'])])
async def test_branch_after_compaction_keeps_the_separate_replies(tmp_path, monkeypatch, pick, copied):
    """Compaction joins two adjacent replies for the model and shows the originals (#172286). A branch copies
    what the chat shows, and either reply can be picked as its last message."""
    from agent.compaction.persistence.store import commit_compaction, held_archive_coverage
    from persistence.conversation.messages import ConversationRequest, TranscriptRead, TranscriptView
    from persistence.core.conventions import RowVisibility

    def shown(db, sid):
        rows = db.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.DISPLAY))
        # The Desktop offers Branch only on a live row.
        assert {row.visibility for row in rows} == {RowVisibility.ACTIVE}
        return {row.content: row.id for row in rows}

    async with _branch_owner(tmp_path, monkeypatch, 'joined') as (_authority, db, connection, sid):
        seed_messages(db, sid, {'role': 'user', 'content': 'ping', 'timestamp': 100.0},
                      {'role': 'assistant', 'content': 'alpha', 'timestamp': 101.0},
                      {'role': 'assistant', 'content': 'bravo', 'timestamp': 3701.0})
        live = conversation(db, sid, ConversationRequest(repair_alternation=True, include_row_ids=True))
        covered, unresolved = held_archive_coverage(live)
        commit_compaction(None, db, sid, live, tail_count=3, watermark=max(covered),
                          covered_ids=covered, unresolved_held=unresolved)
        # Readers of the live rows alone still get the reply.
        assert [m.get('display_kind') for m in conversation(db, sid)] == [None, None]
        payload = {} if pick is None else {'through_message_id': shown(db, sid)[pick]}
        reply = await _branch_now(connection, db, sid, 'joined-branch', payload)
        assert 'result' in reply, reply
        child = reply['result']['branched_session_id']
        assert list(shown(db, child)) == copied
        assert [m['content'] for m in conversation(db, child, ConversationRequest(repair_alternation=True))] == [
            'ping', '\n'.join(copied[1:])]


@pytest.mark.asyncio
@pytest.mark.parametrize('pick', [None, 'charlie'])
async def test_branch_keeps_a_reply_merged_by_an_older_version_and_the_new_one(tmp_path, monkeypatch, pick):
    """Older versions stored two joined replies as one visible row. A reply that arrives after the upgrade
    stays separate from that row, and a branch holds both, however often the chat is compacted."""
    from agent.compaction.persistence.store import commit_compaction, held_archive_coverage
    from persistence.conversation.messages import (
        ConversationRequest, NewMessage, ReplaceMode, TranscriptRead, TranscriptView,
    )
    from persistence.core.conventions import RowVisibility

    def shown(db, sid):
        rows = db.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.DISPLAY))
        # The Desktop offers Branch only on a live row.
        assert {row.visibility for row in rows} == {RowVisibility.ACTIVE}
        return {row.content: row.id for row in rows}

    expected = ['ping', 'alpha\nbravo', 'charlie']
    async with _branch_owner(tmp_path, monkeypatch, 'legacy') as (_authority, db, connection, sid):
        # The row an older version's compaction leaves: both uids, visible, no model-only mark.
        db.messages.replace_transcript(sid, [
            NewMessage('user', 'ping', timestamp=100.0),
            NewMessage('assistant', 'alpha\nbravo', timestamp=101.0, message_uid='uid-alpha',
                       absorbed_message_uids=('uid-bravo',))], ReplaceMode.DESTRUCTIVE)
        seed_messages(db, sid, {'role': 'assistant', 'content': 'charlie', 'timestamp': 7301.0})
        for _ in range(2):
            live = conversation(db, sid, ConversationRequest(repair_alternation=True, include_row_ids=True))
            covered, unresolved = held_archive_coverage(live)
            commit_compaction(None, db, sid, live, tail_count=len(live) + 1, watermark=max(covered),
                              covered_ids=covered, unresolved_held=unresolved)
            assert list(shown(db, sid)) == expected
        seed_messages(db, sid, {'role': 'user', 'content': 'next'}, {'role': 'assistant', 'content': 'delta'})
        payload = {} if pick is None else {'through_message_id': shown(db, sid)[pick]}
        reply = await _branch_now(connection, db, sid, 'legacy-branch', payload)
        assert 'result' in reply, reply
        assert list(shown(db, reply['result']['branched_session_id'])) == (
            expected if pick else [*expected, 'next', 'delta'])


@pytest.mark.asyncio
@pytest.mark.parametrize('title, message', [
    ('Held Name', "Title 'Held Name' is already in use by session holder"),
    ('x' * 101, 'Title too long (101 chars, max 100)'),
])
async def test_branch_onto_a_refused_title_is_a_readable_refusal(tmp_path, monkeypatch, title, message):
    """#160463: `/branch <name>` wrote the user's title without the title refusals, so a held name
    or one past MAX_TITLE_LENGTH crashed the dispatch (`-32603 internal error`). It is an
    `invalid_title` refusal, and no child is created."""
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_seed import seed_session
    async with _branch_owner(tmp_path, monkeypatch, 'branch-title') as (_authority, db, connection, sid):
        seed_messages(db, sid, {'role': 'user', 'content': 'question'})
        seed_session(db, 'holder', 'desktop', title='Held Name')
        seed_messages(db, 'holder', {'role': 'user', 'content': 'a real chat, not an empty ghost that yields its name'})
        revision = session_row(db, sid)['runtime_revision']

        def session_count():
            with raw_holder(db)._read_ctx() as conn:
                return conn.execute('SELECT COUNT(*) FROM sessions').fetchone()[0]
        before = session_count()

        refused = await _branch_now(connection, db, sid, 'branch-held', {'title': title})
        error = refused['error']
        assert error['message'] == message, refused
        assert error['data']['reason'] == 'invalid_title', refused
        assert session_row(db, sid)['runtime_revision'] == revision
        assert session_count() == before  # no branch child was created
