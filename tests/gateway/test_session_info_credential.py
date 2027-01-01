"""``session.info`` names the credential-pool entry the session's agent is bound to (id, label, source;
never key material), so a client can tell which account of a pooled provider a chat runs on."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from agent.credential_pool.entries import PooledCredential
from agent.credential_pool.pool import CredentialPool


def _entry(entry_id, label, source, token):
    return PooledCredential(provider='anthropic', id=entry_id, label=label, auth_type='oauth', priority=0,
                            source=source, access_token=token)


def _Pool(*entries):
    """A real pool whose cursor points at its FIRST entry on purpose."""
    pool = CredentialPool('anthropic', list(entries))
    pool._current_id = entries[0].id
    return pool


FIRST = _entry('aaa111', 'first@example.com', 'manual', 'sk-ant-oat-first-secret-token')
SECOND = _entry('bbb222', 'second@example.com', 'claude_code', 'sk-ant-oat-second-secret-token')


def _agent(**fields):
    return SimpleNamespace(model='m', provider='anthropic', api_mode='anthropic_messages',
                           api_key='sk-ant-oat-second-secret-token', tools=[], **fields)


@pytest.mark.asyncio
async def test_session_info_names_the_bound_pool_entry_not_the_pool_cursor(tmp_path, monkeypatch):
    from gateway.session_contract import SessionRef
    from gateway.session_local import local_session_info
    from tests.gateway.test_surface_admission import _authority

    async def answer(event):
        return 'ok'
    authority = await _authority(tmp_path, monkeypatch, answer)
    agent = _agent(_credential_pool=_Pool(FIRST, SECOND), _credential_pool_entry_id='bbb222')
    authority.runner._cached_agent_for = lambda route: agent
    info = local_session_info(authority, SessionRef('p', 's'))
    assert info['credential'] == {'id': 'bbb222', 'label': 'second@example.com', 'source': 'claude_code'}
    assert 'secret-token' not in str(info)
    from tui_gateway.contracts.registry import CANONICAL_METHODS
    CANONICAL_METHODS['session.info'].result.model_validate(
        {**info, 'profile_name': 'default', 'desktop_protocol': 'hermes-gateway-v1', 'lazy': False})


@pytest.mark.asyncio
async def test_session_info_leaves_credential_out_without_a_bound_entry(tmp_path, monkeypatch):
    from gateway.session_contract import SessionRef
    from gateway.session_local import local_session_info
    from tests.gateway.test_surface_admission import _authority

    async def answer(event):
        return 'ok'
    authority = await _authority(tmp_path, monkeypatch, answer)
    agent = _agent(_credential_pool=_Pool(FIRST, SECOND), _credential_pool_entry_id=None)
    authority.runner._cached_agent_for = lambda route: agent
    assert 'credential' not in local_session_info(authority, SessionRef('p', 's'))


@pytest.mark.parametrize('agent', [
    None,
    _agent(),  # no pool bound (a plain env key)
    _agent(_credential_pool=None, _credential_pool_entry_id='bbb222'),
    _agent(_credential_pool=_Pool(FIRST, SECOND), _credential_pool_entry_id=''),
    _agent(_credential_pool=_Pool(FIRST, SECOND), _credential_pool_entry_id='gone'),  # removed since it was bound
    _agent(_credential_pool=_Pool(FIRST), _credential_pool_entry_id=123),
], ids=['no-agent', 'no-pool', 'pool-none', 'empty-id', 'unknown-id', 'non-string-id'])
def test_no_entry_is_guessed(agent):
    from gateway.session_local import _credential_ref
    assert _credential_ref(agent) is None


def test_an_unreadable_pool_reports_no_entry():
    from gateway.session_local import _credential_ref

    class Broken:
        def peek_entry(self, entry_id):
            raise RuntimeError('unreadable pool')
    assert _credential_ref(_agent(_credential_pool=Broken(), _credential_pool_entry_id='aaa111')) is None


def test_the_lookup_never_waits_for_the_pool_lock():
    """A token refresh holds the pool lock across its network call and ``session.info`` is published on the
    gateway loop: waiting here would freeze every session."""
    from gateway.session_local import _credential_ref
    pool = _Pool(FIRST, SECOND)
    agent = _agent(_credential_pool=pool, _credential_pool_entry_id='bbb222')
    got = []
    reader = threading.Thread(target=lambda: got.append(_credential_ref(agent)), daemon=True)
    with pool._lock:  # reentrant, so the read must come from another thread
        reader.start()
        reader.join(5)
        finished = not reader.is_alive()
    reader.join(5)
    assert finished, 'the lookup waited for the pool lock'
    assert got == [{'id': 'bbb222', 'label': 'second@example.com', 'source': 'claude_code'}]


@pytest.mark.asyncio
async def test_the_settled_frame_carries_the_entry_except_after_a_one_turn_override(tmp_path, monkeypatch):
    """The end-of-turn frame reports the policy's route after a one-turn model override, so the one-turn
    agent's account must not be paired with it."""
    from gateway.session_cli_turn import cli_turn_scope
    from gateway.session_local_inventory import publish_settled_info
    from tests.gateway.test_session_create_tier_cwd import _owner

    monkeypatch.chdir(tmp_path)
    store, runner, authority, owner = _owner(
        tmp_path / 'owner', monkeypatch, {'model': {'default': 'session-model', 'provider': 'openrouter'}})
    try:
        created = await owner.dispatch({'id': 'c1', 'method': 'session.create', 'params': {
            'request_id': 'c1', 'source': 'gui', 'cwd': str(tmp_path), 'toolsets': []}})
        agent = _agent(_credential_pool=_Pool(FIRST, SECOND), _credential_pool_entry_id='bbb222',
                       _cached_system_prompt='', context_compressor=None)
        monkeypatch.setattr(runner, '_resident_agent_for', lambda key: agent, raising=False)
        monkeypatch.setattr(runner, '_evict_cached_agent', lambda key, **kw: None, raising=False)
        frames = []
        turn = SimpleNamespace(_ctx=SimpleNamespace(inbound_message_id='adm'), _runner=runner,
                               _approval_owner=(authority, created['result']['session_id'], 1),
                               _publish_execution=lambda kind, payload: frames.append(payload))
        publish_settled_info(turn, agent)
        with cli_turn_scope('adm', {'model_override': {'model': 'once', 'provider': 'x'}}):
            publish_settled_info(turn, agent)
        ordinary, one_turn = frames
        assert ordinary['provider'] == 'anthropic' and ordinary['credential']['id'] == 'bbb222'
        assert one_turn['provider'] == 'openrouter' and 'credential' not in one_turn
    finally:
        await owner.close()
        store.close_all_db_handles()


def test_a_voice_turn_reports_the_sessions_own_entry():
    """Mid voice turn the agent runs on the voice route's pool; ``provider`` reports the session's own route
    (``session_runtime_view``), so the credential does too."""
    from gateway.session_local import _credential_ref
    voice_pool = _Pool(_entry('vvv333', 'voice-key', 'env:VOICE_API_KEY', 'voice-secret'))
    agent = _agent(_credential_pool=voice_pool, _credential_pool_entry_id='vvv333',
                   _voice_route_state={'_credential_pool': _Pool(FIRST, SECOND), '_credential_pool_entry_id': 'aaa111'})
    assert _credential_ref(agent) == {'id': 'aaa111', 'label': 'first@example.com', 'source': 'manual'}
    # A voice turn that kept the session's route stores no pool: the live one is the session's.
    agent._voice_route_state = {'reasoning_config': None}
    assert _credential_ref(agent)['id'] == 'vvv333'


def test_snapshot_info_accepts_the_field_and_the_ref_refuses_extra_keys():
    from pydantic import ValidationError

    from tui_gateway.contracts.canonical import CanonicalCredentialRef
    from tui_gateway.contracts.canonical_sessions import CanonicalSnapshotInfo
    ref = {'id': 'aaa111', 'label': 'first@example.com', 'source': 'manual'}
    info = CanonicalSnapshotInfo.model_validate({'desktop_protocol': 'hermes-gateway-v1', 'credential': ref})
    assert info.credential.source == 'manual'
    with pytest.raises(ValidationError):
        CanonicalCredentialRef.model_validate({**ref, 'access_token': 'x'})
