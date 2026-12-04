"""Adopting a legacy Bot Chat must not re-feed a saved cwd this host cannot use.

A pre-authority Desktop row stored whatever folder the old surface was using. That stamp outlives
the folder: another host's home, a deleted worktree, a container-only ``/workspace``. Adoption
copied it verbatim into the create params, so ``build_policy`` refused every attempt with
``invalid_params field=cwd`` and the Desktop roster click could never open the bot
(#145332, #163616). A cwd that is not an absolute existing directory here now falls back to the
profile's resolved cwd, exactly like a row that saved none.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.fixtures.storage_seed import seed_session


async def _authority(tmp_path, monkeypatch, *, cwd=None):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {
        'model': {'default': 'profile-model', 'provider': 'custom', 'base_url': 'http://127.0.0.1:9/v1'},
        'platform_toolsets': {'cli': [], 'gui': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None,
                             _adapter_for_source=lambda source: None)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='fixture')
    authority._native_legacy_transports = {}
    seed_fields = {'title': 'Bot Chat', 'hidden': True, 'model': 'saved-model'}
    if cwd is not None:
        seed_fields['cwd'] = cwd
    seed_session(authority.persistence, 'bot-chat', 'desktop', **seed_fields)
    return store, authority


def _connection(authority):
    from gateway.session_controls import AuthorityConnection
    connection = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    authority._native_legacy_transports = {connection.actor.transport_id: connection.actor}
    return connection


@pytest.mark.asyncio
async def test_a_bot_chat_with_a_deleted_cwd_still_opens_from_the_roster(tmp_path, monkeypatch):
    """The Desktop's registry lookup (``session.list title="Bot Chat"``) answers the row, not a refusal."""
    gone = tmp_path / 'deleted-worktree'
    gone.mkdir()
    (store, authority) = await _authority(tmp_path, monkeypatch, cwd=str(gone))
    gone.rmdir()
    connection = _connection(authority)
    try:
        reply = await connection.dispatch({'id': 1, 'method': 'session.list',
                                           'params': {'title': 'Bot Chat', 'include_hidden': True}})
        assert 'result' in reply, reply
        assert [row['id'] for row in reply['result']['sessions']] == ['bot-chat']
        policy = authority.persistence.bindings.receipt('bot-chat').policy
        assert Path(policy['cwd']).is_dir() and policy['cwd'] != str(gone)
    finally:
        await connection.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_bot_chat_saved_on_a_container_only_path_adopts_on_the_profile_cwd(tmp_path, monkeypatch):
    """A docker profile's ``terminal.cwd`` lives in the sandbox; the host has no such folder."""
    container_only = '/nonexistent/hermes-container-workspace'
    (store, authority) = await _authority(tmp_path, monkeypatch, cwd=container_only)
    connection = _connection(authority)
    try:
        from gateway.session_local_migration import resolve_local_target
        ref = resolve_local_target(authority, connection.actor, 'bot-chat')
        policy = authority.persistence.bindings.receipt(ref.session_id).policy
        assert Path(policy['cwd']).is_dir() and policy['cwd'] != container_only
    finally:
        await connection.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('error', [PermissionError(13, 'Permission denied'), OSError(5, 'Input/output error')])
async def test_a_saved_cwd_whose_stat_raises_adopts_on_the_profile_cwd(tmp_path, monkeypatch, error):
    """A stale mount or permission-denied path raises from ``is_dir``; adoption must fall back, not crash."""
    blocked = tmp_path / 'unreadable'
    blocked.mkdir()
    (store, authority) = await _authority(tmp_path, monkeypatch, cwd=str(blocked))
    real_is_dir = Path.is_dir

    def is_dir_raising(self):
        if str(self) == str(blocked):
            raise error
        return real_is_dir(self)

    monkeypatch.setattr(Path, 'is_dir', is_dir_raising)
    connection = _connection(authority)
    try:
        from gateway.session_local_migration import resolve_local_target
        ref = resolve_local_target(authority, connection.actor, 'bot-chat')
        policy = authority.persistence.bindings.receipt(ref.session_id).policy
        assert Path(policy['cwd']).is_dir() and policy['cwd'] != str(blocked)
    finally:
        await connection.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_an_existing_saved_cwd_is_still_carried_through(tmp_path, monkeypatch):
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (store, authority) = await _authority(tmp_path, monkeypatch, cwd=str(workspace))
    connection = _connection(authority)
    try:
        from gateway.session_local_migration import resolve_local_target
        ref = resolve_local_target(authority, connection.actor, 'bot-chat')
        policy = authority.persistence.bindings.receipt(ref.session_id).policy
        assert policy['cwd'] == str(workspace)
    finally:
        await connection.close()
        store.close_all_db_handles()
