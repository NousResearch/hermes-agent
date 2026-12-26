"""Bind reads and compression to the exact session created by a hosted turn."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway import hosted_rooms, session_mutations, session_tui_reads, session_usage
from gateway.session_hosted_service import CanonicalHostedRoomService
from gateway.session_group_usage import member_target, run_member_control
from persistence.core.errors import AuthorityRefusal
from tui_gateway.hosted_room_driver import HostedRoomBinding


def test_member_context_uses_existing_group_binding(hosted_owner, tmp_path, monkeypatch):
    authority, loop, _, _ = hosted_owner
    service, profile = CanonicalHostedRoomService(authority, loop), 'default'
    homes = {profile: Path(authority.profile_id), 'other': tmp_path / 'profiles' / 'other'}
    monkeypatch.setattr(service, 'profile_homes', lambda: homes)
    status = dict(working=False, blocked=False, pending_actions=[])
    monkeypatch.setattr(service, 'status', lambda _: status)
    service.insert_room(room_id='room', name='Room', owner='alice', members=[
        {'member_id': 'seat-' + name, 'profile': name, 'handle': name} for name in homes])
    member = 'seat-' + profile
    params = dict(room_id='room', member_id=member, member_profile=profile)
    category = dict(id='conversation', color='var(--context-usage-conversation)', label='Conversation', tokens=12000)
    read = AsyncMock(return_value=dict(context_used=12345, context_max=272000, context_estimated=False,
                                       categories=[dict(category, private_metadata='do not forward')],
                                       context_files=['must never be exposed']))
    write = AsyncMock(return_value={'status': 'noop'})
    monkeypatch.setattr(session_tui_reads, 'context_breakdown', read)
    monkeypatch.setattr(session_usage, 'snapshot_usage', lambda owner, ref, agent: {
        'cache_hit_pct': 78, 'plan_gauge': 'do not expose'
    })
    monkeypatch.setattr(session_mutations, 'mutate_session', write)

    def call(method='groups.member.context', **extra):
        target = member_target(service, method, {**params, **extra})
        return asyncio.run_coroutine_threadsafe(run_member_control(target, extra.get('version')), loop).result(10)

    assert call() == {'usage': None}
    read.assert_not_called()
    binding = HostedRoomBinding('room', hosted_rooms.local_authority_gateway_id(), 1)
    rpc = service._resolve_member_transport(binding, {'payload': dict(target_member_id=member, target_profile=profile)})
    sid = rpc.create(profile=profile, source='bot_room', title='Group: room')['session_id']
    usage = call()['usage']
    assert usage.pop('context_estimated') is False
    assert usage.pop('categories') == [category]
    version = usage.pop('version')
    assert usage == {'context_used': 12345, 'context_max': 272000, 'cache_hit_pct': 78}
    assert read.await_args.args[1].session_id == sid

    with pytest.raises(AuthorityRefusal, match='permission_denied'):
        call(member_id='seat-other')
    with pytest.raises(AuthorityRefusal, match='invalid_params'):
        call('groups.member.compress')
    with pytest.raises(AuthorityRefusal, match='revision_conflict'):
        call('groups.member.compress', version='another-session')
    status['working'] = True
    with pytest.raises(AuthorityRefusal, match='session_busy'):
        call('groups.member.compress', version=version)
    write.assert_not_called()
    status['working'] = False
    target = member_target(service, 'groups.member.context', params)
    with monkeypatch.context() as retiring:
        retiring.setattr(authority, 'retiring', True, raising=False)
        with pytest.raises(AuthorityRefusal, match='runtime_coordination_required'):
            call()
        with pytest.raises(AuthorityRefusal, match='runtime_coordination_required'):
            asyncio.run_coroutine_threadsafe(run_member_control(target, version), loop).result(10)
    write.assert_not_called()
    assert call('groups.member.compress', version=version) == {'changed': False}
    write.assert_awaited_once()
    target, actor, ref, mutation = write.await_args.args
    assert target is authority and ref.session_id == mutation['session_id'] == sid
    assert actor == read.await_args.args[0].actor
    assert mutation['operation'] == 'compress' and mutation['payload'] == {}


def test_group_compaction_only_reserves_its_own_room():
    from gateway.session_group_controls import _room_operation
    owner = SimpleNamespace(profile_id='owner')
    sibling = SimpleNamespace(profile_id='other-owner')
    params = {'room_id': 'crew'}
    with _room_operation(owner, 'groups.send', params):
        with pytest.raises(AuthorityRefusal, match='session_busy'):
            with _room_operation(owner, 'groups.member.compress', params):
                pytest.fail('send in progress')
    with _room_operation(owner, 'groups.member.compress', params):
        with _room_operation(sibling, 'groups.send', params):
            with _room_operation(owner, 'groups.send', {'room_id': 'other-room'}):
                pass
    with _room_operation(owner, 'groups.send', params):
        pass


def test_room_ownership_is_checked_before_reporting_compaction(tmp_path, monkeypatch):
    from gateway.session_controls import AuthorityConnection
    from gateway.session_group_controls import _room_operation
    from tests.gateway.test_hosted_group_members import _desktop, _gateway, _members

    with _gateway(tmp_path, monkeypatch, served=('alpha',)) as (runner, _, call):
        desktop = _desktop(runner, call)
        assert 'result' in desktop('default', 'groups.create', room_id='crew', name='Crew',
                                   members=_members('default', 'alpha'))
        owner = runner.session_authority
        other = AuthorityConnection(owner, object(), {'provider': 'local', 'user_id': 'uid:999999999'})
        with _room_operation(owner, 'groups.member.compress', {'room_id': 'crew'}):
            for method, body in [
                ('groups.send', dict(event_id='send', payload={'text': 'hello', 'thread_id': 'one'})),
                ('groups.member.compress', dict(member_id='alpha', member_profile='alpha', version='old')),
            ]:
                result = call(other.dispatch({'id': 1, 'method': method, 'params': dict(room_id='crew', **body)}))
                assert result['error']['message'] == 'permission_denied', result


def test_desktop_compacts_only_the_selected_room_member(tmp_path, monkeypatch):
    """Real multiplexed owner, room driver, context calculation and mutation; fake inference only."""
    from agent.context_compressor import ContextCompressor
    from gateway import session_finite
    from persistence.conversation.usage import TokenCounts, UsageDelta
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tests.gateway.test_hosted_group_members import _desktop, _gateway, _members
    from tests.waiting import wait_until

    ran = {}
    summarizing = threading.Event()
    finish = threading.Event()

    async def execute(authority, ref, row):
        ran[authority.profile_id] = ref.session_id
        return 'member reply'

    def summarize(self, messages, **kwargs):
        assert kwargs['force']
        summarizing.set()
        assert finish.wait(10)
        return [{'role': 'user', 'content': 'short summary', '_compressed_summary': True}, *messages[-2:]]

    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    monkeypatch.setattr(ContextCompressor, 'compress', summarize)
    with _gateway(tmp_path, monkeypatch, served=('alpha',)) as (runner, homes, call):
        desktop = _desktop(runner, call)
        monkeypatch.setattr(runner, '_resolve_session_agent_runtime', lambda **kwargs: ('fixture', {}))
        assert 'result' in desktop('default', 'groups.create', room_id='crew', name='Crew',
                                   members=_members('default', 'alpha'))
        store = runner.session_authority.persistence
        for index, profile in enumerate(('default', 'alpha')):
            assert 'result' in desktop('default', 'groups.send', room_id='crew', event_id='turn-' + profile,
                                       payload={'text': '@' + profile + ' hello', 'thread_id': 'thread-' + profile})
            wait_until(lambda: sum(e['kind'] == 'room.activity' and e['payload'].get('status') == 'settled'
                                   for e in hosted_rooms.read_events(store, placement='profile', room_id='crew')['events'])
                       >= index + 1, what='member settled')
            db = runner.session_authorities.for_home(homes[profile]).persistence
            sid = ran[str(homes[profile])]
            db.sessions.update_system_prompt(sid, 'You are a member of this group.')
            # The same room has distinct member histories, including cache accounting.
            hits = {'default': 20, 'alpha': 75}[profile]
            counts = TokenCounts(input_tokens=100 - hits, cache_read_tokens=hits)
            db.usage.queue_usage(sid, UsageDelta(tokens=counts, api_call_count=1, source='bot_room'))
            db.usage.flush_usage()
            seed_messages(db, sid, *[{'role': role, 'content': profile * 300} for _ in range(15)
                                     for role in ('user', 'assistant')])
        seed_session(db, 'private', 'local', title='Private')
        seed_messages(db, 'private', {'role': 'user', 'content': 'private details'})

        def request(profile, method='groups.member.context', **extra):
            return desktop('default', method, room_id='crew', member_id=profile, member_profile=profile, **extra)

        private = db.messages.conversation_revision('private')
        before = request('default')['result']['usage']
        selected = request('alpha')['result']['usage']
        assert before['context_used'] > 0 and selected['context_used'] > 0
        assert (before['cache_hit_pct'], selected['cache_hit_pct']) == (20, 75)
        assert any(c['id'] == 'conversation' and c['tokens'] > 0 for c in selected['categories'])
        assert 'error' in request('default', 'groups.member.compress', version=selected['version'])
        # Appending history need not rotate the logical owner or policy revision.
        seed_messages(db, sid, {'role': 'user', 'content': 'another turn'})
        assert 'error' in request('alpha', 'groups.member.compress', version=selected['version'])
        selected = request('alpha')['result']['usage']
        other = _desktop(runner, call)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(request, 'alpha', 'groups.member.compress', version=selected['version'])
            try:
                assert summarizing.wait(6)
                state = other('default', 'groups.state', room_id='crew')['result']
                for method, params in [
                    ('groups.send', dict(event_id='new', payload={'text': 'hello', 'thread_id': 'new'})),
                    ('groups.members.update', dict(event_id='edit', members=_members('default', 'alpha'),
                                                   expected_revision=state['room']['revision'])),
                    ('groups.disband', dict(cancel_id='disband')),
                    ('groups.member.compress', dict(member_id='default', member_profile='default',
                                                     version=before['version'])),
                ]:
                    refused = other('default', method, room_id='crew', **params)
                    assert refused['error']['data']['reason'] == 'session_busy', refused
                    if method == 'groups.send':
                        assert refused['error']['data']['admitted'] is False
            finally:
                finish.set()
            result = future.result()
        assert result.get('result') == {'changed': True}, result
        assert db.messages.conversation_revision('private') == private
        assert request('default')['result']['usage'] == before
        after = request('alpha')['result']['usage']
        assert after['context_used'] < selected['context_used']
        assert after['categories'] != selected['categories']
        assert 'error' in request('alpha', 'groups.member.compress', version=selected['version'])
        assert 'result' in desktop('default', 'groups.rename', room_id='crew', event_id='rename', name='Still here')
