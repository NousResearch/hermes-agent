"""Desktop/TUI/mobile /compress on attached and detached messaging chats (#144422).

``session.mutate`` ``compress`` on a messaging chat (attached or detached after ``/new`` /
``/handoff``) was refused with ``runtime_coordination_required`` because only LOCAL sessions hold a
frozen policy receipt. This tests the messaging compress path end to end on a real GatewayRunner,
SessionAuthority, and SQLite store.
"""
import json
from types import SimpleNamespace

import pytest

from gateway.run import GatewayRunner
from gateway.slash_commands_session import ManualCompressionOutcome
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))


def _replace_messages(db, sid, msgs):
    raw_holder(db)._execute_write(lambda conn: conn.execute('DELETE FROM messages WHERE session_id=?', (sid,)))
    seed_messages(db, sid, *msgs)


def _seed_long_chat(db, sid, count=6):
    msgs = [
        {'role': 'user' if i % 2 == 0 else 'assistant', 'content': f'turn {i} ' + ('x' * 40)}
        for i in range(count)
    ]
    seed_messages(db, sid, *msgs)


async def _setup_messaging_chat(tmp_path, *, compressed_segment=False, detach_after=False):
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionSource
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_detached import detach

    runner = GatewayRunner(GatewayConfig())
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='owner')
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='5150', user_id='u-5150', chat_type='dm')
    root = authority.register(source).session_id
    route = runner.session_store._generate_session_key(source)
    db = authority.persistence
    _seed_long_chat(db, root, count=6)

    resume_id = root
    if compressed_segment:
        db.lineage.publish_compression_child(
            root, CompressionChild(session_id='seg-1', source='telegram'),
            [NewMessage.from_live({'role': 'user' if i % 2 == 0 else 'assistant', 'content': f'seg {i}'})
             for i in range(6)],
            require_compression_lease=False,
        )
        assert runner.session_store.advance_compression_session(route, root, 'seg-1') is not None
        db.routing.record_session_peer('seg-1', source='telegram', user_id=source.user_id, session_key=route,
                                       chat_id=source.chat_id, chat_type='dm', origin_json=json.dumps(source.to_dict()))
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            "UPDATE sessions SET runtime_revision=7, runtime_generation=3 WHERE id='seg-1'"))
        resume_id = 'seg-1'

    if detach_after:
        # Simulate the chat moving on to a newer conversation via /new while the viewer still holds root
        # and continues using it in Desktop (reopening the detached row).
        live = authority.sessions[root]
        detach(authority, live, root)
        new_entry = runner.session_store.reset_session(route)
        assert new_entry is not None and new_entry.session_id != root
        raw_holder(db)._execute_write(
            lambda conn: conn.execute('UPDATE sessions SET ended_at=NULL, end_reason=NULL WHERE id=?', (root,)))

    viewer = AuthorityConnection(authority, object(), {
        'provider': 'local', 'user_id': 'viewer', 'profile_id': 'default', 'instance_id': 'owner',
        'capabilities': ['session:read', 'session:control']})
    resumed = await viewer.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': resume_id}})
    assert resumed.get('result', {}).get('session_id') == root, resumed
    return runner, authority, source, route, viewer, root, resumed['result']


def _mutate_compress(sid, fences, payload, request_id):
    return {'id': request_id, 'method': 'session.mutate', 'params': {
        'session_id': sid, 'request_id': request_id, 'operation': 'compress', 'payload': payload,
        'expected_revision': fences['revision'], 'expected_generation': fences['execution_generation']}}


@pytest.mark.asyncio
async def test_viewer_compress_on_attached_messaging_chat_and_segment(tmp_path, monkeypatch):
    runner, authority, _source, route, viewer, _root, fences = await _setup_messaging_chat(
        tmp_path, compressed_segment=True)
    calls = []

    async def fake_run(source, session_entry, history, request, *, trigger=None, session_agent=None):
        calls.append((source.platform.value, session_entry.session_id, len(history), request.focus_topic))
        # Simulate in-place compaction leaving 2 messages.
        _replace_messages(
            authority.persistence, session_entry.session_id,
            [{'role': 'user', 'content': 'summary'}, {'role': 'assistant', 'content': 'ok'}],
        )
        return ManualCompressionOutcome('Compressed: 6 -> 2 messages', 'compressed', message_count=2)

    monkeypatch.setattr(runner, '_run_manual_compression_outcome', fake_run)
    events = []
    live_mount = authority.sessions[authority.logical_owner('seg-1')]
    orig_publish = live_mount.event_stream.publish

    def _spy_publish(sid, payload, **kw):
        events.append((sid, kw.get('event_type'), payload))
        return orig_publish(sid, payload, **kw)

    monkeypatch.setattr(live_mount.event_stream, 'publish', _spy_publish)
    try:
        res = await viewer.dispatch(_mutate_compress('seg-1', fences, {'focus': 'deploy steps'}, 'cmp-1'))
        result = res.get('result')
        assert result is not None, res
        assert result['status'] == 'compressed'
        assert result['session_id'] == 'seg-1'
        assert result['target_session_id'] == 'seg-1'
        assert result['previous_target_session_id'] == 'seg-1'
        assert result['message_count'] == 2
        assert result['revision'] == fences['revision'] + 1
        assert result['lines'] == ['Compressed: 6 -> 2 messages']
        assert calls == [('telegram', 'seg-1', 6, 'deploy steps')]
        assert any(ev_type == 'session.updated' and payload == result for _, ev_type, payload in events)

        # Exact retry returns the stored receipt without running compression a second time.
        retry = await viewer.dispatch(_mutate_compress('seg-1', fences, {'focus': 'deploy steps'}, 'cmp-1'))
        assert retry.get('result') == result, retry
        assert len(calls) == 1

        # Reused request_id with different payload -> admission_conflict.
        conflict = await viewer.dispatch(_mutate_compress('seg-1', fences, {'focus': 'other'}, 'cmp-1'))
        assert conflict.get('error', {}).get('data', {}).get('reason') == 'admission_conflict', conflict

        # Stale revision -> revision_conflict.
        stale = await viewer.dispatch(_mutate_compress('seg-1', fences, {'focus': 'other'}, 'cmp-2'))
        assert stale.get('error', {}).get('data', {}).get('reason') == 'revision_conflict', stale
        assert len(calls) == 1
        assert runner.session_store.lookup_by_session_key(route).session_id == 'seg-1'
    finally:
        await viewer.close()
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_viewer_compress_on_detached_telegram_session_with_rotation(tmp_path, monkeypatch):
    """A detached Telegram conversation rotates cleanly via persist_manual_compression without
    touching the chat's newer route or Telegram topic bindings."""
    runner, authority, _source, route, viewer, root, fences = await _setup_messaging_chat(
        tmp_path, detach_after=True)
    newer_chat_sid = runner.session_store.lookup_by_session_key(route).session_id
    assert newer_chat_sid != root
    topic_syncs = []
    monkeypatch.setattr(runner, '_sync_telegram_topic_binding', lambda *a, **k: topic_syncs.append((a, k)))

    async def fake_run(src, session_entry, history, request, *, trigger=None, session_agent=None):
        assert getattr(src, 'detached_route', None) == f'agent:main:detached:{root}'
        assert session_entry.session_id == root
        rotated_id = f'{root}-rot1'
        compressed = [{'role': 'user', 'content': 'detached summary'}, {'role': 'assistant', 'content': 'done'}]
        authority.persistence.lineage.publish_compression_child(
            root, CompressionChild(session_id=rotated_id, source='telegram'),
            [NewMessage.from_live(m) for m in compressed],
            require_compression_lease=False,
        )
        tmp_agent = SimpleNamespace(session_id=rotated_id, _last_compaction_in_place=False)
        adopted = await runner._persist_manual_compression(tmp_agent, session_entry, src, compressed)
        assert adopted is True
        return ManualCompressionOutcome('Compressed: 6 -> 2 messages (rotated)', 'compressed', message_count=2)

    monkeypatch.setattr(runner, '_run_manual_compression_outcome', fake_run)
    try:
        res = await viewer.dispatch(_mutate_compress(root, fences, {}, 'cmp-detached'))
        result = res.get('result')
        assert result is not None, res
        assert result['status'] == 'compressed'
        assert result['previous_target_session_id'] == root
        assert result['target_session_id'] == f'{root}-rot1'
        assert result['message_count'] == 2
        assert result['revision'] == fences['revision'] + 1
        # Owner hint is registered on the detached key so multiplexed secondary profiles resolve the child.
        assert runner.session_store._session_owner_hints.get(f'{root}-rot1') == f'agent:main:detached:{root}'
        # The chat's newer route and Telegram topic bindings were completely untouched.
        assert runner.session_store.lookup_by_session_key(route).session_id == newer_chat_sid
        assert topic_syncs == []
        # Detached lookup now resolves to the rotated tip.
        detached_entry = await runner.async_session_store.get_or_create_session(authority.sessions[root].source)
        assert detached_entry.session_id == f'{root}-rot1'
    finally:
        await viewer.close()
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_viewer_compress_preview_aggressive_short_and_busy(tmp_path):
    runner, authority, _source, route, viewer, root, fences = await _setup_messaging_chat(tmp_path)
    try:
        # Preview is read-only: no revision bump, transcript untouched.
        prev = await viewer.dispatch(_mutate_compress(root, fences, {'focus': '--preview'}, 'cmp-preview'))
        assert prev.get('result', {}).get('status') == 'preview', prev
        assert prev['result']['message_count'] == 6
        assert authority.persistence.sessions.get(root).runtime_revision == fences['revision']

        # --aggressive is refused before any write.
        agg = await viewer.dispatch(_mutate_compress(root, fences, {'focus': '--aggressive'}, 'cmp-agg'))
        assert agg.get('error', {}).get('data', {}).get('reason') == 'unsupported_compress_options', agg

        # Running turn on the route -> session_busy.
        state = runner._session_state(route)
        state.turn.agent = object()
        try:
            busy = await viewer.dispatch(_mutate_compress(root, fences, {}, 'cmp-busy'))
            assert busy.get('error', {}).get('data', {}).get('reason') == 'session_busy', busy
        finally:
            state.turn.agent = None

        # Settling turn on the mount -> session_busy.
        live_mount = authority.sessions[root]
        live_mount.settling['adm-1'] = object()
        try:
            settling = await viewer.dispatch(_mutate_compress(root, fences, {}, 'cmp-settling'))
            assert settling.get('error', {}).get('data', {}).get('reason') == 'session_busy', settling
        finally:
            live_mount.settling.pop('adm-1', None)

        # Unsettled post-restart unknown execution in the durable ledger -> unknown_execution.
        orig_pending = authority.persistence.runtime.pending_ledger_status
        authority.persistence.runtime.pending_ledger_status = lambda key: 'unknown' if key == root else None
        try:
            unk = await viewer.dispatch(_mutate_compress(root, fences, {}, 'cmp-unknown'))
            assert unk.get('error', {}).get('data', {}).get('reason') == 'unknown_execution', unk
        finally:
            authority.persistence.runtime.pending_ledger_status = orig_pending

        # Short transcript -> read-only noop.
        _replace_messages(authority.persistence, root, [{'role': 'user', 'content': 'hi'}])
        short = await viewer.dispatch(_mutate_compress(root, fences, {}, 'cmp-short'))
        assert short.get('result', {}).get('status') == 'noop', short
        assert authority.persistence.sessions.get(root).runtime_revision == fences['revision']
    finally:
        await viewer.close()
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_viewer_compress_surfaces_provider_failure_and_preserves_str_wrapper(tmp_path, monkeypatch):
    runner, _authority, source, _route, viewer, root, fences = await _setup_messaging_chat(tmp_path)

    async def fake_no_provider(*a, **k):
        return ManualCompressionOutcome('No provider configured', 'no_provider')

    monkeypatch.setattr(runner, '_run_manual_compression_outcome', fake_no_provider)
    try:
        failed = await viewer.dispatch(_mutate_compress(root, fences, {}, 'cmp-fail'))
        assert failed.get('error', {}).get('data', {}).get('reason') == 'compression_failed', failed
        # Existing callers (gateway/run_watchers.py, /compress slash command) still receive str.
        entry = await runner.async_session_store.get_or_create_session(source)
        text = await runner._run_manual_compression(source, entry, [], SimpleNamespace())
        assert text == 'No provider configured'

        # Unexpected exception from the compression pipeline maps to compression_failed.
        async def fake_boom(*a, **k):
            raise RuntimeError('summarizer exploded')

        monkeypatch.setattr(runner, '_run_manual_compression_outcome', fake_boom)
        boom = await viewer.dispatch(_mutate_compress(root, fences, {}, 'cmp-boom'))
        assert boom.get('error', {}).get('data', {}).get('reason') == 'compression_failed', boom
    finally:
        await viewer.close()
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_viewer_compress_refuses_stale_route_and_handles_unadopted_rotation(tmp_path, monkeypatch):
    """If the attached route moved on without detaching, lookup refuses stale_generation instead of
    resetting/compressing another conversation; an unadopted rotation returns False."""
    runner, authority, source, route, viewer, root, fences = await _setup_messaging_chat(tmp_path)
    try:
        # Unadopted rotation: route already moved to another session while persist runs.
        entry = await runner.async_session_store.lookup_by_session_key(route)
        assert entry is not None
        runner.session_store.reset_session(route)
        tmp_agent = SimpleNamespace(session_id=f'{root}-orphan', _last_compaction_in_place=False)
        monkeypatch.setattr(
            runner.session_store, 'persist_rotated_compression_child', lambda *a, **k: True)
        adopted = await runner._persist_manual_compression(tmp_agent, entry, source, [])
        assert adopted is False

        # Viewer compress against a stale attached route (route points elsewhere without detaching)
        # refuses stale_generation rather than resetting or compressing another conversation.
        runner.session_store._entries[route].session_id = 'other-session-id'
        authority.sessions[root].source = source
        authority.sessions[root].route = route
        stale = await viewer.dispatch(_mutate_compress(root, fences, {}, 'cmp-stale-route'))
        assert stale.get('error', {}).get('data', {}).get('reason') == 'stale_generation', stale
        assert authority.persistence.sessions.get(root).runtime_revision == fences['revision']
    finally:
        await viewer.close()
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_aborted_summary_does_not_commit_or_bump_revision(tmp_path, monkeypatch):
    """When ``compress_now`` returns status='compressed' with ``summary={'aborted': True}``
    (``result.committed is False``), ``_run_manual_compression_outcome`` returns status='failed'
    and viewer ``/compress`` refuses ``compression_failed`` without bumping revision."""
    from agent.compaction.conversation_compression_manual import CompressRequest, CompressResult

    runner, authority, _source, _route, viewer, root, fences = await _setup_messaging_chat(tmp_path)
    monkeypatch.setattr(
        runner, '_resolve_session_agent_runtime',
        lambda **k: ('test-model', {'api_key': 'sk-test', 'api_mode': 'chat_completions'}),
    )
    monkeypatch.setattr(runner, '_resolve_session_reasoning_config', lambda **k: None)

    async def fake_build_agent(sid, model, kwargs):
        return SimpleNamespace(
            session_id=sid,
            context_compressor=SimpleNamespace(context_length=128000, summary_model='test-model'),
            _context_engine=None,
        )

    monkeypatch.setattr(runner, '_build_manual_compression_agent', fake_build_agent)
    monkeypatch.setattr(runner, '_cleanup_agent_resources_off_loop', lambda *a, **k: _noop_coro())
    persisted = []
    monkeypatch.setattr(runner, '_persist_manual_compression', lambda *a, **k: _record_coro(persisted))

    import agent.compaction.conversation_compression_manual as ccm
    monkeypatch.setattr(
        ccm, 'compress_now',
        lambda agent, msgs, req, **kw: CompressResult(
            status='compressed', before_messages=msgs, after_messages=msgs,
            before_tokens=500, after_tokens=500, request=CompressRequest(),
            summary={'aborted': True, 'before_messages': len(msgs), 'after_messages': len(msgs),
                     'before_tokens': 500, 'after_tokens': 500},
        ),
    )
    try:
        res = await viewer.dispatch(_mutate_compress(root, fences, {}, 'cmp-aborted'))
        assert res.get('error', {}).get('data', {}).get('reason') == 'compression_failed', res
        assert persisted == []
        assert authority.persistence.sessions.get(root).runtime_revision == fences['revision']
    finally:
        await viewer.close()
        runner.session_store.close_all_db_handles()


async def _noop_coro():
    return None


async def _record_coro(buf):
    buf.append(True)
    return True
