"""A viewer resuming a session an API client created (``/v1/runs``) gets the banner inventory too, not
only the protocol marker: without it the TUI's banner reads "0 tools · 0 skills" for a session whose
agent has both. Between turns, with no resident agent, the tools come from the session's pin, which is
what its next turn sends. Messaging sessions keep answering the marker alone.
"""
from types import SimpleNamespace

import pytest

from gateway.config import Platform

pytestmark = [pytest.mark.usefixtures("authority_cwd_in_tmp"), pytest.mark.asyncio]  # symbolic profile ids are relative homes

PINNED = [{'type': 'function', 'function': {'name': 'mcp_aipg_media', 'description': 'd', 'parameters': {}}}]


async def _local_session(tmp_path, monkeypatch):
    from gateway import run, session_local
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    monkeypatch.setattr(run, '_load_gateway_config', dict)
    monkeypatch.setattr(session_local, 'local_session_info', lambda *a: {})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda *a, **k: None, _evict_cached_agent=lambda *a, **k: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id='fixture', instance_id='first')
    actor = SessionActor('owner', 'fixture', frozenset({'session:create', 'session:read', 'session:control'}), 'sock')
    ref = session_local.create_local_session(authority, actor, dict(
        request_id='resume', source='gui', cwd=str(tmp_path), model='frozen', toolsets=[]))
    return authority, ref, authority.persistence.bindings.receipt(ref.session_id).entry['session_id']


async def test_a_non_local_session_resumes_with_its_inventory(tmp_path, monkeypatch):
    from gateway import session_local_inventory, session_policy
    from gateway.session_controls import AuthorityConnection

    async def inventory(authority, ref, *, live_reconnect=False, resume=False):
        return {'desktop_protocol': 'hermes-gateway-v1', 'tools': {'mcp-aipg': ['mcp_aipg_media']}, 'skills': {}}

    def no_local_policy(*_args):
        raise AssertionError('a non-local session has no frozen local policy to refresh')
    monkeypatch.setattr(session_local_inventory, 'snapshot_info', inventory)
    monkeypatch.setattr(session_policy, 'refresh_profile_hooks', no_local_policy)
    authority, _ref, _physical = await _local_session(tmp_path, monkeypatch)
    conn = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    live = SimpleNamespace(source=SimpleNamespace(platform=Platform.API_SERVER), route='r')

    info = await conn._resume_local_info(SimpleNamespace(session_id='api'), live, None, live_reconnect=False)

    assert info['tools'] == {'mcp-aipg': ['mcp_aipg_media']}


async def test_a_messaging_session_still_answers_the_protocol_marker_alone(tmp_path, monkeypatch):
    from gateway.session_controls import AuthorityConnection
    authority, _ref, _physical = await _local_session(tmp_path, monkeypatch)
    conn = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    live = SimpleNamespace(source=SimpleNamespace(platform=Platform.TELEGRAM), route='r')

    info = await conn._resume_local_info(SimpleNamespace(session_id='tg'), live, None, live_reconnect=False)

    assert info == {'desktop_protocol': 'hermes-gateway-v1'}


async def test_a_history_mount_still_answers_the_protocol_marker_alone(tmp_path, monkeypatch):
    from gateway.session_controls import AuthorityConnection
    authority, _ref, _physical = await _local_session(tmp_path, monkeypatch)
    conn = AuthorityConnection(authority, object(), {'user_id': 'owner'})

    info = await conn._resume_local_info(SimpleNamespace(session_id='h'), SimpleNamespace(source=None), None,
                                         live_reconnect=False)

    assert info == {'desktop_protocol': 'hermes-gateway-v1'}


async def test_an_agentless_session_reports_its_pinned_tools(tmp_path, monkeypatch):
    from gateway.session_local_inventory import snapshot_info
    authority, ref, physical = await _local_session(tmp_path, monkeypatch)
    authority.persistence.sessions.update_tool_pin(physical, {'version': 'test', 'tools': PINNED})

    info = await snapshot_info(authority, ref)

    assert [name for names in info['tools'].values() for name in names] == ['mcp_aipg_media']
    assert info['tool_count'] == 1


async def test_without_a_pin_an_agentless_session_still_reports_no_tools(tmp_path, monkeypatch):
    from gateway.session_local_inventory import snapshot_info
    authority, ref, _physical = await _local_session(tmp_path, monkeypatch)

    info = await snapshot_info(authority, ref)

    assert info['tools'] == {} and info['tool_count'] == 0
