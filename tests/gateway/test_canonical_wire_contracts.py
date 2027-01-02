"""Canonical RPC validation must not reuse the independently shipped serve wire."""
from types import SimpleNamespace

import pytest

from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_controls import AuthorityConnection
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tui_gateway.contracts.registry import CANONICAL_METHODS, METHODS, ContractViolation, validate_params


@pytest.mark.asyncio
async def test_canonical_resume_rejects_unknown_keys_and_validates_real_snapshot(tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    viewer = None
    try:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='test')
        authority = SessionAuthority(SimpleNamespace(), profile_id='test', instance_id='test', epoch=epoch,
                                     persistence=db)
        authority.sessions['s'] = LiveSession(None, 'route')
        viewer = AuthorityConnection(authority, object(), {'user_id': 'human'})
        refused = await viewer.dispatch({'id': 1, 'method': 'session.resume', 'params': {
            'session_id': 's', 'execution_generaton': 100}})
        assert refused['error']['data']['reason'] == 'invalid_params'
        malformed = await viewer.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': ['s']}})
        assert malformed['error']['data']['reason'] == 'invalid_params'
        assert viewer.subscriptions == {}
        result = await viewer.dispatch({'id': 2, 'method': 'session.resume', 'params': {'session_id': 's'}})
        snapshot = CANONICAL_METHODS['session.resume'].result.model_validate(result['result'])
        assert snapshot.subscription_id == viewer.subscriptions['s']
        assert snapshot.revision == 0 and snapshot.pending == []
        assert snapshot.info.desktop_protocol == 'hermes-gateway-v1'
    finally:
        if viewer is not None:
            await viewer.close()
        db.close()


def test_canonical_admission_and_creation_models_leave_legacy_wire_unchanged():
    canonical = CANONICAL_METHODS['prompt.submit']
    params = {'session_id': 's', 'input_id': 'input', 'text': 'hello', 'finite': True}
    assert validate_params(canonical, params)[1] is None
    assert validate_params(METHODS['prompt.submit'], params)[1] is not None
    legacy_edit = {'session_id': 's', 'text': 'edit', 'truncate_before_row_id': 3, 'confirm_truncate': True}
    assert validate_params(METHODS['prompt.submit'], legacy_edit)[1] is None
    assert validate_params(canonical, legacy_edit)[1] is not None
    assert 'execution_generation' in CANONICAL_METHODS['approval.respond'].params.model_fields
    assert 'execution_generation' not in METHODS['approval.respond'].params.model_fields
    assert CANONICAL_METHODS['session.create'].params.model_validate({'ignore_rules': True}).ignore_rules


@pytest.mark.asyncio
async def test_canonical_result_validation_catches_a_handler_contract_violation(tmp_path, monkeypatch):
    from tui_gateway.contracts import registry
    monkeypatch.setattr(registry, 'STRICT', True)
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        authority = SessionAuthority(SimpleNamespace(), profile_id='test', instance_id='test', persistence=db,
                                     epoch=db.runtime.begin_epoch(instance_id='test'))
        viewer = AuthorityConnection(authority, object(), {'user_id': 'human'})

        async def broken_ping(ref, params):
            return {'not_pong': True}

        monkeypatch.setattr(viewer, 'ping', broken_ping)
        with pytest.raises(ContractViolation, match='ping'):
            await viewer.dispatch({'id': 1, 'method': 'ping', 'params': {}})
    finally:
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('location', [
    {},
    {'runs_on': 'local'},
    {'runs_on': 'local', 'boundary': {
        'host': 'tool_host', 'availability': 'configured',
        'mounts': {'scope': 'host', 'source': 'configured'},
        'network': {'policy': 'unrestricted', 'source': 'configured'}}},
    {'runs_on': 'device', 'boundary': {
        'host': 'device', 'availability': 'verified',
        'mounts': {'scope': 'device', 'source': 'verified'},
        'network': {'policy': 'unknown', 'source': 'unknown'}}},
], ids=['old-prompt', 'backend-only', 'local-boundary', 'device-boundary'])
async def test_canonical_resume_preserves_pending_approval_location(tmp_path, monkeypatch, location):
    """A reconnect must accept the approval projection that the live producer publishes."""
    from tui_gateway.contracts import registry
    monkeypatch.setattr(registry, 'STRICT', True)
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='test')
        authority = SessionAuthority(SimpleNamespace(), profile_id='test', instance_id='test', epoch=epoch,
                                     persistence=db)
        live = authority.sessions['s'] = LiveSession(None, 'route')
        db.admissions.admit(epoch=epoch, principal_id='human', session_id='s',
                            request_id='input', payload={'text': 'question'})
        claim = db.admissions.claim(epoch=epoch, session_id='s')
        data = {'request_id': 'approval', 'command': 'echo example', 'allow_session': False,
                'allow_permanent': False, **location}
        # No tool is run; model a parked managed-worker approval, which remains live on attach.
        published = live.controls.register('s', live.route, claim.generation, data)
        live.controls.remote_responders['approval'] = lambda *_: pytest.fail('resume must not answer a prompt')
        viewer = AuthorityConnection(authority, object(), {'user_id': 'human'})
        try:
            result = await viewer.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}})
            snapshot = CANONICAL_METHODS['session.resume'].result.model_validate(result['result'])
            assert len(snapshot.prompts) == 1
            prompt = snapshot.prompts[0]
            assert prompt.prompt_id == published['prompt_id']
            assert prompt.execution_generation == claim.generation
            assert prompt.choices == ['once', 'deny']
            wire_prompt = result['result']['prompts'][0]
            assert {key: wire_prompt[key] for key in ('runs_on', 'boundary') if key in wire_prompt} == location
        finally:
            await viewer.close()
