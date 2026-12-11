"""#140290: a header block the profile REMOVED from the session's own route is not a revoked credential.

The route's key is still the frozen one and nothing fills a missing header, so the session keeps running
without that header, as a new session would. A header block whose value CHANGED is still a rotated
credential and still refuses by name. Real build_policy / bind_launch_key / recover over a real config.yaml.
"""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from persistence_assembly import profile_scope

CFG = {'model': {'provider': 'proxy', 'default': 'm1'},
       'providers': {'proxy': {'base_url': 'http://127.0.0.1:9/v1', 'api_key': 'route-token',
                               'extra_headers': {'X-Org': 'org-token'}}}}


def _session(tmp_path, monkeypatch, cfg=CFG):
    from gateway.session_policy import bind_launch_key, build_policy
    home = tmp_path / 'profile'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    (home / 'config.yaml').write_text(json.dumps(cfg))

    def owner():  # a fresh authority per read, like a restarted owner (no in-memory cache)
        return SimpleNamespace(db=SimpleNamespace(db_path=home / 'state.db'), profile_id='owned',
                               persistence=SimpleNamespace(scope=profile_scope(home=home)),
                               instance_id='new', epoch=2)
    private = {}
    policy = build_policy({'cwd': str(home), 'model': 'm1'}, cfg, private_secrets=private)
    assert ('providers', 'proxy', 'extra_headers') in private
    return home, owner, bind_launch_key(owner(), 'session', policy, None, config_secrets=private)


def _edit(home, headers, cfg=CFG):
    cfg = json.loads(json.dumps(cfg))
    if headers is None:
        del cfg['providers']['proxy']['extra_headers']
    else:
        cfg['providers']['proxy']['extra_headers'] = headers
    (home / 'config.yaml').write_text(json.dumps(cfg))


def test_a_route_header_block_the_profile_removed_keeps_the_session(tmp_path, monkeypatch):
    home, owner, policy = _session(tmp_path, monkeypatch)
    _edit(home, None)
    config = policy.config(owner())
    assert config['providers']['proxy']['api_key'] == 'route-token'
    assert not config['providers']['proxy'].get('extra_headers')  # no longer sent, never substituted


def test_a_route_header_block_whose_value_changed_is_still_refused(tmp_path, monkeypatch):
    from persistence.core.errors import AuthorityRefusal
    home, owner, policy = _session(tmp_path, monkeypatch)
    _edit(home, {'X-Org': 'rotated-token'})
    with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable') as refused:
        policy.config(owner())
    assert refused.value.field == 'providers.proxy.extra_headers'


# A second named route at the SAME URL: another account, its own key and account header.
TWO_ROUTES = {'model': CFG['model'],
              'providers': {**CFG['providers'],
                            'other': {'base_url': 'http://127.0.0.1:9/v1', 'api_key': 'other-token',
                                      'extra_headers': {'X-Org': 'other-org'}}}}


def _prepared_client(config):
    """``(api_key, default_headers)`` of the client the session's agent is built with: the recovered
    route resolved as a turn resolves it (``route_runtime``), then a real ``AIAgent`` whose config
    readers see *config*, as a managed worker bound to it does."""
    from gateway.run import _runtime_agent_kwargs
    from gateway.session_worker_construct import route_runtime
    from run_agent import AIAgent
    runtime, _ = route_runtime(SimpleNamespace(request_json='{}'), config, 'm1', None, fallback=False)
    with patch('hermes_cli.config.load_config', return_value=config), \
            patch('agent.process_bootstrap.OpenAI', return_value=MagicMock()):
        agent = AIAgent(model='m1', quiet_mode=True, skip_context_files=True, skip_memory=True,
                        **_runtime_agent_kwargs(runtime))
    return agent._client_kwargs.get('api_key'), dict(agent._client_kwargs.get('default_headers') or {})


def test_a_removed_route_header_is_never_filled_from_another_route_at_the_same_url(tmp_path, monkeypatch):
    """The prepared client pairs the session route's key with that route's headers only: once the
    route's header block is gone, the other account's header at the same URL is not sent with it."""
    home, owner, policy = _session(tmp_path, monkeypatch, TWO_ROUTES)
    key, headers = _prepared_client(policy.config(owner()))
    assert (key, headers.get('X-Org')) == ('route-token', 'org-token')
    _edit(home, None, TWO_ROUTES)
    key, headers = _prepared_client(policy.config(owner()))
    assert key == 'route-token'
    assert 'X-Org' not in headers
