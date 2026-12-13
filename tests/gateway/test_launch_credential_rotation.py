"""A chat whose route credential was rotated in config.yaml continues on the profile's current
credential when the endpoint did not move; a removed credential or a moved endpoint still refuses.
"""
import json
from types import SimpleNamespace

import pytest

from persistence_assembly import profile_scope


def _bound_session(tmp_path, monkeypatch, cfg):
    """A session frozen on *cfg* as the gateway loads it (``${VAR}`` expanded), plus a
    fresh-authority factory (a restarted owner, no secret cache)."""
    from gateway.run import _load_gateway_config
    from gateway.session_policy import build_policy, bind_launch_key
    home = tmp_path / 'profile'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    (home / 'config.yaml').write_text(json.dumps(cfg))
    cfg = _load_gateway_config(home / 'config.yaml')

    def owner():
        return SimpleNamespace(db=SimpleNamespace(db_path=home / 'state.db'),
                               persistence=SimpleNamespace(scope=profile_scope(home=home)),
                               profile_id='owned', instance_id='new', epoch=2)
    private = {}
    policy = build_policy({'cwd': str(home), 'model': 'frozen'}, cfg, private_secrets=private)
    return bind_launch_key(owner(), 'session', policy, None, config_secrets=private), owner, home / 'config.yaml'


def test_a_rotated_route_key_is_adopted(tmp_path, monkeypatch):
    cfg = {'model': {'provider': 'custom', 'api_key': 'launch-token', 'base_url': 'http://127.0.0.1:1234/v1'}}
    policy, owner, config_path = _bound_session(tmp_path, monkeypatch, cfg)
    cfg['model']['api_key'] = 'rotated-token'
    config_path.write_text(json.dumps(cfg))
    assert policy.config(owner())['model']['api_key'] == 'rotated-token'


def test_a_rotated_key_on_a_moved_endpoint_is_still_refused(tmp_path, monkeypatch):
    """The chat is pinned to the endpoint it launched against: a key rotated together with a new
    base_url is never sent to the old endpoint."""
    from persistence.core.errors import AuthorityRefusal
    cfg = {'model': {'provider': 'custom', 'api_key': 'launch-token', 'base_url': 'http://127.0.0.1:1234/v1'}}
    policy, owner, config_path = _bound_session(tmp_path, monkeypatch, cfg)
    cfg['model'].update(api_key='rotated-token', base_url='http://127.0.0.1:9999/v1')
    config_path.write_text(json.dumps(cfg))
    with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable') as refused:
        policy.config(owner())
    assert refused.value.field == 'model.api_key'


def test_a_removed_route_key_is_still_refused(tmp_path, monkeypatch):
    """There is nothing to switch to, and a null key resolves another credential: still refused."""
    from persistence.core.errors import AuthorityRefusal
    cfg = {'model': {'provider': 'custom', 'api_key': 'launch-token', 'base_url': 'http://127.0.0.1:1234/v1'}}
    policy, owner, config_path = _bound_session(tmp_path, monkeypatch, cfg)
    del cfg['model']['api_key']
    config_path.write_text(json.dumps(cfg))
    with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable') as refused:
        policy.config(owner())
    assert refused.value.field == 'model.api_key'


def test_a_provider_entry_rotation_is_adopted(tmp_path, monkeypatch):
    cfg = {'model': {'provider': 'custom:local', 'default': 'm'},
           'custom_providers': [{'name': 'Local', 'base_url': 'http://127.0.0.1:1234/v1', 'api_key': 'entry-token'}]}
    policy, owner, config_path = _bound_session(tmp_path, monkeypatch, cfg)
    cfg['custom_providers'][0]['api_key'] = 'rotated-entry-token'
    config_path.write_text(json.dumps(cfg))
    assert policy.config(owner())['custom_providers'][0]['api_key'] == 'rotated-entry-token'


def test_an_unrelated_secret_is_still_dropped_while_the_route_adopts(tmp_path, monkeypatch):
    """Adoption is scoped to the session's own route: an MCP env token rotated at the same time is
    still not supplied (the frozen tree holds None there, never the profile's new value)."""
    cfg = {'model': {'provider': 'custom', 'api_key': 'launch-token', 'base_url': 'http://127.0.0.1:1234/v1'},
           'mcp_servers': {'docs': {'command': 'docs-mcp', 'env': {'DOCS_TOKEN': 'old-mcp-token'}}}}
    policy, owner, config_path = _bound_session(tmp_path, monkeypatch, cfg)
    cfg['model']['api_key'] = 'rotated-token'
    cfg['mcp_servers']['docs']['env']['DOCS_TOKEN'] = 'rotated-mcp-token'
    config_path.write_text(json.dumps(cfg))
    config = policy.config(owner())
    assert config['model']['api_key'] == 'rotated-token'
    assert config['mcp_servers']['docs']['env'] is None


def test_the_adoption_is_logged_once_per_reference(tmp_path, monkeypatch, caplog):
    cfg = {'model': {'provider': 'custom', 'api_key': 'launch-token', 'base_url': 'http://127.0.0.1:1234/v1'}}
    policy, owner, config_path = _bound_session(tmp_path, monkeypatch, cfg)
    cfg['model']['api_key'] = 'rotated-token'
    config_path.write_text(json.dumps(cfg))
    policy.config(owner())
    policy.config(owner())
    adopted = [r for r in caplog.records if 'rotated in config.yaml' in r.getMessage()]
    assert len(adopted) == 1, [r.getMessage() for r in adopted]
