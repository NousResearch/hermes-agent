"""A new chat's paired worker: ``session.create worker=<route>`` binds one configured route for every
subagent that chat starts, without touching the profile's own delegation defaults."""
import json
from types import SimpleNamespace

import pytest

from persistence.core.errors import AuthorityRefusal

PROFILE = {
    'model': {'default': 'cloud-planner', 'provider': 'openrouter'},
    'delegation': {'model': 'profile-default-worker', 'provider': 'openrouter',
                   'fallback_providers': [{'provider': 'openrouter', 'model': 'cloud-fallback'}]},
    'model_aliases': {'local-coder': {'model': 'qwen-local', 'provider': 'custom',
                                      'base_url': 'http://127.0.0.1:18080/v1'}},
}


def _create(params, tmp_path):
    from gateway.session_policy import build_policy
    config = json.loads(json.dumps(PROFILE))
    policy = build_policy({'cwd': str(tmp_path), **params}, config)
    assert config == PROFILE  # the profile's own config is never rewritten
    return policy


def test_worker_binds_the_configured_route_and_missing_route_refuses(tmp_path):
    from agent.subagents.routes import resolve_task_routes
    from gateway.session_policy import _ACTIVE_POLICY

    policy = _create({'worker': 'local-coder'}, tmp_path)
    token = _ACTIVE_POLICY.set(policy)
    try:
        routes, err = resolve_task_routes([{'goal': 'a'}, {'goal': 'b'}], PROFILE['delegation'],
                                          SimpleNamespace(provider='openrouter', model='cloud-planner'))
    finally:
        _ACTIVE_POLICY.reset(token)
    assert err is None and len(routes) == 2
    for route in routes:
        assert route.error is None
        assert (route.creds['model'], route.creds['base_url']) == ('qwen-local', 'http://127.0.0.1:18080/v1')
        assert route.routing_cfg['fallback_providers'] == []  # never falls back to a cloud route
        assert route.report() == {'backend': 'session-worker', 'label': 'local-coder'}

    # A chat created without --worker keeps the profile's delegation defaults.
    plain = json.loads(_create({}, tmp_path).config_json)
    assert 'session_worker' not in plain

    with pytest.raises(AuthorityRefusal) as refused:
        _create({'worker': 'not-installed'}, tmp_path)
    assert 'not-installed' in str(refused.value.detail) and 'model_aliases' in str(refused.value.detail)
