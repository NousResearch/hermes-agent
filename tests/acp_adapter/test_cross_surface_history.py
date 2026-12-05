"""ACP imports the same owner's interactive history without starting a model turn."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from acp_adapter.catalog import catalog_sessions
from acp_adapter.gateway_server import GatewayACPAgent
from gateway.owner_identity import host_owner_subject
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session


class _Bridge:
    def __init__(self, connection):
        self.connection, self.events = connection, asyncio.Queue()

    async def rpc(self, method, _timeout=None, **params):
        from hermes_cli.gateway_client import GatewayRPCError
        reply = await self.connection.dispatch({'id': 1, 'method': method, 'params': params})
        if 'error' in reply:
            raise GatewayRPCError(reply['error']['message'])
        return reply['result']


@pytest.mark.asyncio
@pytest.mark.parametrize('surface', ['cli', 'tui', 'gui', 'desktop', 'acp'])
@pytest.mark.parametrize('canonical', [False, True])
async def test_interactive_history_lists_and_loads_through_the_owner(tmp_path, monkeypatch, surface, canonical):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {
        'model': {'provider': 'custom', 'default': 'fixture', 'base_url': 'http://127.0.0.1:9/v1'},
        'platform_toolsets': {surface: []},
    })
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    sid = 'saved-chat'
    if not canonical:
        seed_session(store.persistence, sid, surface, model='fixture', cwd=str(tmp_path),
                     model_config={'provider': 'custom', 'base_url': 'http://127.0.0.1:9/v1'})
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='owner')
    connection = AuthorityConnection(authority, object(), {
        'provider': 'local', 'user_id': host_owner_subject(), 'profile_id': str(tmp_path),
        'instance_id': 'owner', 'capabilities': ['session:create', 'session:read', 'session:submit', 'session:control'],
    })

    if canonical:
        from gateway.session_local import create_local_session
        ref = create_local_session(authority, connection.actor, {
            'request_id': 'fixture', 'source': 'gui' if surface == 'desktop' else surface,
            'model': 'fixture', 'provider': 'custom', 'base_url': 'http://127.0.0.1:9/v1',
            'cwd': str(tmp_path), 'toolsets': [],
        })
        sid = ref.session_id
    seed_messages(store.persistence, sid, {'role': 'user', 'content': 'saved question'},
                  {'role': 'assistant', 'content': 'saved answer'})
    bindings_before = store.persistence.bindings.list_lineages()

    class Editor:
        def __init__(self):
            self.updates = []

        async def session_update(self, session_id, update, **kwargs):
            self.updates.append(update.model_dump())

    agent = GatewayACPAgent()
    agent._home, agent._gateway, agent._conn = tmp_path, _Bridge(connection), Editor()
    try:
        listed = await agent.list_sessions(cwd=str(tmp_path))
        assert [row.session_id for row in listed.sessions] == [sid]
        assert (await agent.list_sessions(cwd=str(tmp_path / 'other'))).sessions == []
        assert store.persistence.bindings.list_lineages() == bindings_before, 'listing must not adopt history'
        await agent.load_session(cwd=str(tmp_path), session_id=sid, mcp_servers=[])
        replay = [row.get('content', {}).get('text') for row in agent._conn.updates]
        assert 'saved question' in replay and 'saved answer' in replay
        snapshot = agent._snapshots[sid]
        assert [row['content'] for row in snapshot['messages']] == ['saved question', 'saved answer']
        assert authority.sessions[sid].source.platform.value == 'local'
        assert not store.persistence.admissions.list(session_id=sid), 'loading history must not submit a turn'
    finally:
        await agent.aclose()
        store.close_all_db_handles()


def test_catalog_keeps_profile_owner_visibility_and_workspace_boundaries(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        rows = [('visible', 'gui', {}), ('other-folder', 'cli', {'cwd': str(tmp_path / 'other')}),
                ('foreign-profile', 'desktop', {'profile_name': 'unrelated'}),
                ('foreign-owner', 'cli', {'user_id': 'uid:foreign'}),
                ('hidden', 'tui', {'hidden': 1}), ('archived', 'gui', {'archived': 1}),
                ('delegate', 'subagent', {}), ('tool-run', 'tool', {}), ('worker', 'kanban', {}),
                ('single-turn', 'oneshot', {}), ('scheduled', 'cron', {}), ('api', 'api_server', {})]
        for sid, source, fields in rows:
            seed_session(db, sid, source, cwd=str(tmp_path))
            if fields:
                columns = ', '.join(f'{key} = ?' for key in fields)
                raw_holder(db)._execute_write(lambda conn, sid=sid, fields=fields, columns=columns: conn.execute(
                    f'UPDATE sessions SET {columns} WHERE id = ?', (*fields.values(), sid)))
            seed_messages(db, sid, {'role': 'user', 'content': 'saved turn'})
    assert [row['session_id'] for row in catalog_sessions(tmp_path, str(tmp_path))] == ['visible']
    # Listing is shared by injected in-process servers as well as the gateway viewer.
    assert catalog_sessions(tmp_path / 'separate-profile') == []


@pytest.mark.platforms('linux')
@pytest.mark.asyncio
async def test_stdio_imports_desktop_history_without_inference(daemon, tmp_path, model_peer):
    from tests.acp_adapter.test_gateway_sessions import editor, viewer
    home = daemon[0]
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, 'desktop-history', 'desktop', cwd=str(tmp_path), model='local-wire-stub',
                     model_config={'provider': 'custom', 'base_url': f'http://127.0.0.1:{model_peer.server_port}/v1'})
        seed_messages(db, 'desktop-history', {'role': 'user', 'content': 'desktop question'},
                      {'role': 'assistant', 'content': 'desktop answer'})
    async with editor(daemon, tmp_path) as peer:
        assert 'result' in await peer.rpc('initialize', protocolVersion=1, clientCapabilities={})
        listed = await peer.rpc('session/list', cwd=str(tmp_path))
        assert [row['sessionId'] for row in listed['result']['sessions']] == ['desktop-history']
        loaded = await peer.rpc('session/load', cwd=str(tmp_path), sessionId='desktop-history', mcpServers=[])
        assert 'result' in loaded, loaded
        assert 'desktop question' in json.dumps(peer.frames)
        assert 'desktop answer' in json.dumps(peer.frames)
        async with viewer(daemon) as client:
            snapshot = await client.rpc('session.resume', session_id='desktop-history')
            assert [row['content'] for row in snapshot['messages']] == ['desktop question', 'desktop answer']
    assert model_peer.requests == []
