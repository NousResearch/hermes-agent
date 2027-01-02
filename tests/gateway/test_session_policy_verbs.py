"""Desktop's typed /reasoning and Move to project on the shared owner (B14, B21 / C-hx-2).

Main applied both to the live sidecar session. On the owner the next turn runs under the frozen
LocalSessionPolicy, so each is a revision-fenced ``session.mutate`` that rewrites that policy.
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

from tests.waiting import async_wait_until
from tests.fixtures.storage_read import session_row
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _owner(tmp_path, monkeypatch, handle):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import SessionAuthority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    monkeypatch.setattr(run, '_load_gateway_config', lambda *a: {})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None,
                             _set_session_reasoning_override=lambda route, value: None,
                             _handle_message=handle, _resolve_session_agent_runtime=lambda **k: ('frozen', {}))
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = SessionAuthority(runner, profile_id='owned', instance_id='owner', persistence=storage_handle(db.scope.profile_dir),
                                 epoch=db.runtime.begin_epoch(instance_id='owner'))
    owner = AuthorityConnection(authority, object(), {'user_id': 'human'})
    start = tmp_path / 'project-a'
    start.mkdir()
    ref = create_local_session(authority, owner.actor, dict(request_id='m', source='gui', cwd=str(start),
                                                            model='frozen', toolsets=[], reasoning='low'))
    return store, db, authority, owner, ref


def _mutation(db, ref, request_id, operation, payload):
    snap = session_row(db, ref.session_id)
    return {'id': request_id, 'method': 'session.mutate', 'params': {
        'session_id': ref.session_id, 'request_id': request_id, 'operation': operation, 'payload': payload,
        'expected_revision': snap['runtime_revision'], 'expected_generation': snap['runtime_generation']}}


@pytest.mark.asyncio
async def test_session_reasoning_mutation_is_the_next_turns_reasoning(tmp_path, monkeypatch):
    from gateway.session_policy import policy_for_source
    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, None)
    live = authority.sessions[ref.session_id]
    try:
        before = session_row(db, ref.session_id)
        frozen_prompt = before['system_prompt']
        response = await owner.dispatch(_mutation(db, ref, 'r1', 'reasoning', {'effort': 'high'}))
        assert 'result' in response, response
        assert response['result']['effort'] == 'high'
        # The policy the next turn executes under, and what every viewer's session.info reports.
        assert policy_for_source(authority.runner, live.source).reasoning_config == {'enabled': True, 'effort': 'high'}
        info = await owner.dispatch({'id': 2, 'method': 'session.info', 'params': {'session_id': ref.session_id}})
        assert info['result']['reasoning_effort'] == 'high'
        after = session_row(db, ref.session_id)
        assert after['runtime_revision'] > before['runtime_revision']
        assert after['runtime_generation'] == before['runtime_generation'] + 1
        assert after['system_prompt'] == frozen_prompt
        # Durable: a restarted owner restores the new level from the receipt.
        assert json.loads(db.bindings.receipt(ref.session_id).policy['config_json'])['agent']['reasoning_effort'] == 'high'
        bad = await owner.dispatch(_mutation(db, ref, 'r2', 'reasoning', {'effort': 'hgih'}))
        assert bad['error']['data']['reason'] == 'invalid_params'
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_move_to_project_rehomes_the_policy_and_row_and_refuses_mid_turn(tmp_path, monkeypatch):
    from gateway.session_contract import Submission
    from gateway.session_policy import policy_for_source
    started, release, seen = asyncio.Event(), asyncio.Event(), []

    async def handle(event):
        seen.append(policy_for_source(authority.runner, event.source).cwd)
        started.set()
        await release.wait()
        return 'ok'
    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    target = tmp_path / 'project-b'
    target.mkdir()
    try:
        queued = await authority.submit(owner.actor, Submission('turn-1', ref, {'text': 'one'}, 'queue'))
        await asyncio.wait_for(started.wait(), 10)
        busy = await owner.dispatch(_mutation(db, ref, 'mv-busy', 'workspace', {'cwd': str(target)}))
        assert busy['error']['data']['reason'] == 'session_busy', busy
        assert session_row(db, ref.session_id)['cwd'] == str(tmp_path / 'project-a')
        release.set()
        await async_wait_until(lambda: db.admissions.get(admission_id=queued.admission_id).status == 'terminal',
                               what='turn-1 to settle')
        moved = await owner.dispatch(_mutation(db, ref, 'mv', 'workspace', {'cwd': str(target)}))
        assert moved['result']['cwd'] == str(target), moved
        policy = db.bindings.receipt(ref.session_id).policy
        assert policy['cwd'] == str(target) and json.loads(policy['terminal_json'])['TERMINAL_CWD'] == str(target)
        assert session_row(db, ref.session_id)['cwd'] == str(target)
        info = await owner.dispatch({'id': 3, 'method': 'session.info', 'params': {'session_id': ref.session_id}})
        assert info['result']['cwd'] == str(target)
        started.clear()
        second = await authority.submit(owner.actor, Submission('turn-2', ref, {'text': 'two'}, 'queue'))
        await asyncio.wait_for(started.wait(), 10)
        await async_wait_until(lambda: db.admissions.get(admission_id=second.admission_id).status == 'terminal',
                               what='turn-2 to settle')
        assert seen == [str(tmp_path / 'project-a'), str(target)]
        missing = await owner.dispatch(_mutation(db, ref, 'mv-missing', 'workspace', {'cwd': str(tmp_path / 'nope')}))
        assert missing['error']['data']['reason'] == 'invalid_params'
    finally:
        release.set()
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('bad_terminal', ['{bad', '', '[]', 'null', '"local"', None])
async def test_prepare_workspace_and_rollback_refuse_corrupt_frozen_terminal_policy(
        tmp_path, monkeypatch, bad_terminal):
    """Regressions for #181489 and #181734: a corrupt or non-object frozen ``terminal_json`` must
    raise a structured ``AuthorityRefusal`` from ``prepare_workspace`` / ``workspace_terminal`` and
    ``rollback`` / ``checkpoint_access`` instead of leaking ``JSONDecodeError``."""
    from dataclasses import replace
    from gateway.config import Platform
    from gateway.session_local_recovery import local_adapter_map
    from gateway.session_mutation_policy import prepare_workspace, workspace_terminal
    from gateway.session_policy import policy_for_source
    from gateway.session_tui_ops import rollback
    from persistence.core.errors import AuthorityRefusal

    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, None)
    target = tmp_path / 'project-b'
    target.mkdir()
    try:
        live = authority.sessions[ref.session_id]
        valid_policy = policy_for_source(authority.runner, live.source)

        # Controls: valid local terminal policy succeeds on both paths.
        assert workspace_terminal(valid_policy, str(target), tmp_path)['TERMINAL_CWD'] == str(target)
        ok_list = await rollback(owner, ref, {'session_id': ref.session_id}, kind='list')
        assert ok_list == {'enabled': False, 'checkpoints': []}

        corrupt_policy = replace(valid_policy, terminal_json=bad_terminal)

        # #181489: workspace_terminal and prepare_workspace refuse corrupt terminal_json.
        with pytest.raises(AuthorityRefusal) as ws_err:
            workspace_terminal(corrupt_policy, str(target), tmp_path)
        assert ws_err.value.reason == 'invalid_params'

        receipt = db.bindings.receipt(ref.session_id)
        prepared = {
            'snapshot': {
                'receipt': {
                    'session_id': ref.session_id,
                    'policy': {**receipt.policy, 'terminal_json': bad_terminal},
                },
            }
        }
        with pytest.raises(AuthorityRefusal) as prep_err:
            await prepare_workspace(authority, live, {'cwd': str(target)}, prepared)
        # On a stored receipt, restore_policy refuses corrupt terminal_json as storage_unavailable.
        assert prep_err.value.reason == 'storage_unavailable'

        # #181734: rollback refuses corrupt terminal_json with unsupported_terminal_backend.
        local_adapter_map(authority)[Platform.LOCAL].policies[live.source.chat_id] = corrupt_policy
        with pytest.raises(AuthorityRefusal) as rb_err:
            await rollback(owner, ref, {'session_id': ref.session_id}, kind='list')
        assert rb_err.value.reason == 'unsupported_terminal_backend'
    finally:
        await owner.close()
        store.close_all_db_handles()
