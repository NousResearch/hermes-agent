"""Process completions that pile up behind a busy turn run as ONE queued turn, not one turn each."""
import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session_authority import SessionAuthority, admission_row, initialize_session_authority


async def _discord_session(tmp_path, monkeypatch):
    from gateway.session_ingress_context import native_callback, register_transport_home
    from persistence_assembly import open_persistence, profile_scope
    from plugins.platforms.discord.adapter import DiscordAdapter
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('DISCORD_ALLOWED_USERS', '42')
    monkeypatch.setattr(SessionAuthority, '_schedule', lambda self, ref: None)  # nothing claims: all stay queued
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    db = open_persistence(profile_scope(home=tmp_path))
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='fold', persistence=db)
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token='fixture-token', typing_indicator=False))
    runner.adapters = {Platform.DISCORD: adapter}
    runner._wire_adapter_handlers(adapter)
    register_transport_home(runner, None, tmp_path)
    source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42')

    async def human(text):
        event = MessageEvent(text=text, source=source, message_id=text)
        with native_callback(runner, event, tmp_path):
            await authority.admit_native(event)
    await human('running turn')
    route = runner.session_store._generate_session_key(source)
    sid = runner.session_store.peek_session_id(route)
    owner = authority.logical_owner(sid)

    async def complete(name):
        evt = {'type': 'completion', 'session_id': name, 'started_at': 1.0, 'session_key': route, 'parent_session_id': sid,
               'platform': 'discord', 'chat_type': 'dm', 'chat_id': '42', 'user_id': '42',
               'exit_code': 0, 'output': f'{name} output'}
        assert await runner._inject_watch_notification(f'[IMPORTANT: {name} finished]', evt) is True

    async def tick(name):
        evt = {'type': 'heartbeat', 'session_id': name, 'event_id': f'{name}-tick', 'started_at': 1.0,
               'session_key': route, 'parent_session_id': sid, 'platform': 'discord', 'chat_type': 'dm',
               'chat_id': '42', 'user_id': '42', 'output': f'{name} still running', 'omitted': 0}
        assert await runner._inject_watch_notification(f'[IMPORTANT: {name} still running]', evt) is True
    complete.tick = tick

    def queued():
        return [row for row in authority.persistence.admissions.list(session_id=owner) if row.status == 'queued']
    def history():
        return authority.persistence.admissions.list(session_id=owner, pending_only=False)
    complete.history = history
    return authority, human, complete, queued


@pytest.mark.asyncio
async def test_completions_queued_behind_a_turn_fold_into_one_turn(tmp_path, monkeypatch):
    authority, _human, complete, queued = await _discord_session(tmp_path, monkeypatch)
    try:
        await complete('proc_a')
        await complete.tick('proc_b')  # the finishing process's own tick never blocks the fold
        await complete('proc_b')
        await complete('proc_c')
        rows = queued()
        assert [row.principal_id.split(':')[0] for row in rows] == ['messaging', 'automation']
        text = rows[-1].payload['text']
        assert text.startswith('[IMPORTANT: 3 background process results arrived')
        assert text.count('background process results arrived') == 1  # re-folding replaces the header
        assert all(f'{name} finished' in text for name in ('proc_a', 'proc_b', 'proc_c'))
        assert text.count('INTERNAL NOTIFICATION') == 1
        assert len(rows[-1].payload['native_text_v1']['automation']['identities']) == 3
        # Each replaced row keeps only its own identity (the batch carries text and identities):
        # storage grows with N, not N^2.
        folded = [row for row in complete.history() if row.outcome == 'cancelled'
                  and row.request_id.startswith('["completion"')]
        assert [row.payload['text'] for row in folded] == ['[folded into a later completion batch]'] * 2
        assert not [row for row in folded if 'identities' in row.payload['native_text_v1']['automation']]
    finally:
        authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('stale_read', [False, True])
async def test_a_prompt_queued_between_completions_keeps_them_apart(tmp_path, monkeypatch, stale_read):
    """``stale_read``: the prompt commits after the tail was read but before the fold is written."""
    from gateway import session_automation
    authority, human, complete, queued = await _discord_session(tmp_path, monkeypatch)
    try:
        await complete('proc_a')
        if stale_read:
            tail = queued()[-1]
            monkeypatch.setattr(session_automation, '_waiting_completion', lambda *args: {**admission_row(tail), '_skip': []})
        await human('queued follow-up')
        await complete('proc_b')
        rows = queued()
        assert [row.payload['text'].split('\n')[0] for row in rows] == [
            'running turn', '[IMPORTANT: proc_a finished]', 'queued follow-up', '[IMPORTANT: proc_b finished]']
    finally:
        authority.persistence.close()


@pytest.mark.asyncio
async def test_a_messaging_chat_drops_a_batch_only_once_every_result_was_read(tmp_path, monkeypatch):
    from gateway.session_automation import withdraw_read_completions
    from terminal_backends.process_registry import ProcessRegistry, ProcessSession
    registry = ProcessRegistry()
    monkeypatch.setattr('terminal_backends.process_registry.process_registry', registry)
    authority, _human, complete, queued = await _discord_session(tmp_path, monkeypatch)
    try:
        for name in ('proc_a', 'proc_b'):
            registry._finished[name] = ProcessSession(id=name, command='make', started_at=1.0, exited=True, exit_code=0)
            await complete(name)
        registry.read_log('proc_a')
        registry.poll('proc_b')
        assert await withdraw_read_completions(authority, queued()) is False
        registry.poll('proc_b', acknowledge=True)
        assert await withdraw_read_completions(authority, queued()) is True
        assert [row.payload['text'] for row in queued()] == ['running turn']
    finally:
        authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('action, expect_notice', [
    ('wait', False), ('log', False), ('ack', False), ('poll', True), ('partial', True), ('unread', True),
    ('reused', True), ('mixed', True),
])
async def test_queue_remembers_reads_after_finished_processes_are_pruned(tmp_path, monkeypatch, action, expect_notice):
    """#157901: another spawn can prune a long job between reading its output and draining its admission."""
    from gateway.session_contract import SessionRef
    from terminal_backends.process_registry import ProcessRegistry, ProcessSession

    registry = ProcessRegistry()
    monkeypatch.setattr('terminal_backends.process_registry.process_registry', registry)
    authority, human, complete, queued = await _discord_session(tmp_path, monkeypatch)
    ref = SessionRef(authority.profile_id, queued()[0].target_session_id)
    executed = []

    async def execute(_authority, _ref, row):
        text = row['payload']['text']
        executed.append(text)
        if text != 'running turn':
            return
        for name in (('proc_a', 'proc_b') if action == 'mixed' else ('proc_a',)):
            await complete(name)  # The durable queue already holds the exit from started_at=1.0.
            registry._finished[name] = ProcessSession(
                id=name, command='make', started_at=2.0 if action == 'reused' else 1.0,
                exited=True, exit_code=0, output_buffer='first\nlast')
        assert len(queued()) == 1
        if action in ('poll', 'ack'):
            registry.poll('proc_a', acknowledge=action == 'ack')
        elif action in ('log', 'partial'):
            registry.read_log('proc_a', offset=0, limit=1 if action == 'partial' else 2)
        elif action != 'unread':
            assert registry.wait('proc_a', timeout=1)['status'] == 'exited'
        with registry._lock:
            registry._prune_if_needed()
        assert not registry._finished
        await human('next prompt')

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    try:
        await authority._drain(ref)
        assert executed[0] == 'running turn' and executed[-1] == 'next prompt'
        assert len(executed) == (3 if expect_notice else 2)
        if expect_notice:
            assert ('proc_b finished' if action == 'mixed' else 'proc_a finished') in executed[1]
        assert not queued()
    finally:
        authority.persistence.close()
