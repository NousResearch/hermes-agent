"""P2 follow-ups on the editor MCP cold-start budget (#166580 / #166967)."""
import asyncio
import contextlib
import json
from types import SimpleNamespace

import pytest

from gateway import session_input_cancel, session_local_mcp as slm


@contextlib.contextmanager
def _yield(value):
    yield value


def _policy(cwd):
    return SimpleNamespace(
        cwd=cwd,
        editor_mcp_json=json.dumps({
            'scope': 'scope', 'fingerprint': 'fp', 'schemas': {'old': {'description': 'v1'}},
            'names': {'0': 'n0'},
        }),
    )


def test_discover_resets_stale_retry_backoff(monkeypatch):
    held = slm._Held()
    held.retry_failed('fp')
    assert not held.retry_due('fp')
    seen = {}
    monkeypatch.setattr(slm, '_held', lambda authority, scope: held)
    monkeypatch.setattr(slm, '_disconnect', lambda h, scope: None)

    @contextlib.contextmanager
    def borrowed(authority, scope, servers, names, cwd, **kwargs):
        seen.update(kwargs)
        yield ({}, [])

    monkeypatch.setattr(slm, '_borrowed', borrowed)
    assert slm._discover(object(), 'sid', 'scope', [{'name': 'n0'}], {0: 'n0'}, '.',
                         connect_timeout=15, retry=True) == ({}, [])
    assert seen == {'partial': True, 'retry': True, 'connect_timeout': 15}
    assert held.retry_due('fp')


def test_borrowed_selection_change_resets_stale_retry_backoff(monkeypatch):
    import sys
    from tools import registry as tool_registry
    from tools.mcp import manager as mcp_manager, models as mcp_models

    held = slm._Held()
    held.fingerprint = 'old-fp'
    held.retry_failed('fp')
    assert not held.retry_due('fp')
    monkeypatch.setattr(slm, '_held', lambda authority, scope: held)
    monkeypatch.setattr(slm, '_connected', lambda scope, names: list(names))
    monkeypatch.setattr(slm, '_viewed', lambda authority, scope: False)
    monkeypatch.setattr(sys.modules['tools.registry'], 'session_tool_scope', lambda scope: contextlib.nullcontext())
    monkeypatch.setattr(sys.modules['tools.registry'].registry, 'get_all_tool_names', list)
    monkeypatch.setattr(mcp_manager, 'register_mcp_servers', lambda configs: None)
    monkeypatch.setattr(mcp_manager, 'retry_mcp_connections_now', lambda names=None: None)
    monkeypatch.setattr(mcp_models, 'session_owned_registration', lambda: contextlib.nullcontext())
    with slm._borrowed(object(), 'scope', [{'name': 'n0'}], {0: 'n0'}, '/new-cwd'):
        pass
    assert held.retry_due('fp')


def _refreeze_setup(monkeypatch, *, drifted, refresh_connected):
    policy = _policy('.')
    servers = [{'name': 'n0'}, {'name': 'n1'}]
    authority = SimpleNamespace(_local_editor_mcp={'scope': servers})
    ref = SimpleNamespace(session_id='sid')
    receipt = SimpleNamespace(policy='receipt-policy', principal_id='owner')
    monkeypatch.setattr(slm, 'authority_persistence', lambda a: SimpleNamespace(
        bindings=SimpleNamespace(receipt=lambda sid: receipt)))
    from gateway import session_policy
    monkeypatch.setattr(session_policy, 'restore_policy', lambda raw: policy)
    monkeypatch.setattr(slm, '_frozen_names', lambda data, srvs: {0: 'n0'})
    monkeypatch.setattr(slm, '_server_names', lambda scope, srvs: {0: 'n0', 1: 'n1'})
    monkeypatch.setattr(slm, '_held', lambda authority, scope: slm._Held())
    monkeypatch.setattr(slm, '_borrowed', lambda *a, **kw: _yield(
        ({'old': {'description': 'v1'}}, [0, 1])))
    monkeypatch.setattr(slm, '_live_tools_changed', lambda scope, names: drifted)

    discovered = {}

    def discover(authority, sid, scope, srvs, names, cwd, **kwargs):
        discovered['names'] = names
        discovered['kwargs'] = kwargs
        return {'new': {'description': 'v2'}}, refresh_connected

    monkeypatch.setattr(slm, '_discover', discover)
    committed = []

    async def commit(authority, ref, srvs, found):
        committed.append(found)

    monkeypatch.setattr(slm, '_commit_refreeze', commit)
    return authority, ref, discovered, committed


@pytest.mark.asyncio
async def test_refreeze_drift_redisovers_on_the_turn_budget_and_requires_all_connected(monkeypatch):
    authority, ref, discovered, committed = _refreeze_setup(
        monkeypatch, drifted=True, refresh_connected=[0, 1])
    await slm._refreeze(authority, ref)
    assert discovered['names'] == {0: 'n0', 1: 'n1'}
    assert discovered['kwargs'] == {'connect_timeout': 15, 'retry': True}
    assert committed == [({'new': {'description': 'v2'}}, [0, 1])]


@pytest.mark.asyncio
async def test_refreeze_drift_keeps_manifest_when_rediscovery_drops_a_server(monkeypatch):
    authority, ref, _discovered, committed = _refreeze_setup(
        monkeypatch, drifted=True, refresh_connected=[0])
    await slm._refreeze(authority, ref)
    assert committed == []


@pytest.mark.asyncio
async def test_refreeze_without_drift_keeps_probe_schemas(monkeypatch):
    authority, ref, discovered, committed = _refreeze_setup(
        monkeypatch, drifted=False, refresh_connected=[0, 1])
    await slm._refreeze(authority, ref)
    assert discovered == {}
    assert committed == [({'old': {'description': 'v1'}}, [0, 1])]


@pytest.mark.asyncio
async def test_refreeze_clears_backoff_once_every_left_out_server_connects(monkeypatch):
    held = slm._Held()
    held.retry_failed('fp')
    assert not held.retry_due('fp')
    policy = _policy('.')
    authority = SimpleNamespace(_local_editor_mcp={'scope': [{'name': 'n0'}, {'name': 'n1'}]})
    ref = SimpleNamespace(session_id='sid')
    monkeypatch.setattr(slm, 'authority_persistence', lambda a: SimpleNamespace(
        bindings=SimpleNamespace(receipt=lambda sid: SimpleNamespace(policy='receipt-policy'))))
    from gateway import session_policy
    monkeypatch.setattr(session_policy, 'restore_policy', lambda raw: policy)
    monkeypatch.setattr(slm, '_frozen_names', lambda data, srvs: {0: 'n0'})
    monkeypatch.setattr(slm, '_server_names', lambda scope, srvs: {0: 'n0', 1: 'n1'})
    monkeypatch.setattr(slm, '_held', lambda authority, scope: held)
    monkeypatch.setattr(slm, '_borrowed', lambda *a, **kw: _yield(({}, [0, 1])))
    monkeypatch.setattr(slm, '_live_tools_changed', lambda scope, names: False)
    async def commit(*a, **kw):
        pass

    monkeypatch.setattr(slm, '_commit_refreeze', commit)
    await slm._refreeze(authority, ref)
    assert held.retry_due('fp')


@pytest.mark.asyncio
async def test_admission_only_stop_does_not_wait_on_mutation_lock():
    live = SimpleNamespace(mutation_lock=asyncio.Lock(), cancelled_requests={})
    authority = SimpleNamespace(sessions={'sid': live})
    await live.mutation_lock.acquire()
    try:
        result = await asyncio.wait_for(session_input_cancel._resolve_batch_targets(
            authority, None, SimpleNamespace(session_id='sid'), [], ['a1', 'a1', 'a2']), timeout=.2)
    finally:
        live.mutation_lock.release()
    assert result == (['a1', 'a2'], {}, [], [])
