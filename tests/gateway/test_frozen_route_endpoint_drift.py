"""A frozen route whose endpoint AND credential reference the profile replaced refuses by name.

``session_worker_construct.route_runtime`` resolves a turn inside the session's FROZEN config, so a later
``model.base_url`` edit never carries this route's frozen credential to a new host (R2-M2). While the
profile still declares the entry the route authenticates with, that is protection; once the profile has
replaced both the endpoint and the reference the entry authenticates with (a re-setup rewrites the derived
env name), the frozen route can no longer authenticate where it dials and the turn runs against the retired
endpoint until the provider answers a plain HTTP 401 (#168422, #132640). The refusal replaces that.

The controls pin the two shapes that must keep running: a route whose entry kept its reference (the edit
moved a host, not the credential), and a route naming no such entry (``custom`` at its own URL, which the
existing suite already covers).
"""
import json

import pytest

from tests.gateway.test_config_secret_scope import _bind

OLD, NEW = 'http://old-relay.invalid/v1', 'http://new-relay.invalid/v1'


def _replaced(home, cfg, provider):
    (home / 'config.yaml').write_text(json.dumps(cfg))
    return provider


def _named_route_cfg(reference):
    """The reported shape: a named provider whose key is an env reference, plus one literal elsewhere
    (a legacy entry), so the session owns a durable reference the way a real receipt does."""
    return {'model': {'provider': 'probe', 'default': 'm1', 'base_url': OLD},
            'providers': {'probe': {'base_url': OLD, 'key_env': reference}},
            'custom_providers': [{'name': 'legacy', 'base_url': 'http://legacy.invalid/v1', 'api_key': 'K-legacy'}]}


def test_a_route_whose_endpoint_and_reference_were_replaced_is_refused(tmp_path, monkeypatch):
    from persistence.core.errors import AuthorityRefusal
    owner, policy = _bind(tmp_path, monkeypatch, _named_route_cfg('PROBE_OLD_KEY'))
    home = tmp_path / 'profile'
    edit = _named_route_cfg('PROBE_NEW_KEY')
    edit['providers']['probe']['base_url'] = NEW
    _replaced(home, edit, 'probe')
    with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable') as refused:
        policy.config(owner())
    assert refused.value.field == 'model.base_url'
    assert 'replaced in config.yaml' in refused.value.detail


def test_a_provider_the_profile_no_longer_declares_is_refused(tmp_path, monkeypatch):
    from persistence.core.errors import AuthorityRefusal
    owner, policy = _bind(tmp_path, monkeypatch, _named_route_cfg('PROBE_OLD_KEY'))
    home = tmp_path / 'profile'
    gone = _named_route_cfg('PROBE_OLD_KEY')
    del gone['providers']['probe']
    _replaced(home, gone, 'probe')
    with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable') as refused:
        policy.config(owner())
    assert refused.value.field == 'model.base_url'
    assert 'no longer declares' in refused.value.detail


def test_a_route_whose_entry_kept_its_reference_still_runs(tmp_path, monkeypatch):
    """The edit moved the endpoint, not the credential: the frozen route keeps dialing where its key was
    minted, exactly as ``test_a_non_secret_profile_edit_keeps_the_session_and_its_model_switch['base_url']``
    pins for a literal route."""
    owner, policy = _bind(tmp_path, monkeypatch, _named_route_cfg('PROBE_OLD_KEY'))
    home = tmp_path / 'profile'
    edit = _named_route_cfg('PROBE_OLD_KEY')
    edit['providers']['probe']['base_url'] = NEW
    _replaced(home, edit, 'probe')
    config = policy.config(owner())
    assert config['model']['provider'] == 'probe'
    assert config['model']['base_url'] == OLD


@pytest.mark.parametrize('section', ['providers', 'custom_providers'])
def test_an_inline_key_is_compared_by_value_when_the_endpoint_moves(tmp_path, monkeypatch, section):
    """The frozen config holds None for an inline key, so an unchanged one must not read as replaced."""
    from persistence.core.errors import AuthorityRefusal
    cfg = _named_route_cfg('PROBE_OLD_KEY')
    entry = {'name': 'probe', 'base_url': OLD, 'api_key': 'K-inline'}
    del cfg['providers'], cfg['custom_providers']
    cfg[section] = {'probe': entry} if section == 'providers' else [entry]
    owner, policy = _bind(tmp_path, monkeypatch, cfg)
    home = tmp_path / 'profile'
    entry['base_url'] = NEW
    _replaced(home, cfg, 'probe')
    assert policy.config(owner())['model']['base_url'] == OLD
    entry['api_key'] = 'K-rotated'
    _replaced(home, cfg, 'probe')
    with pytest.raises(AuthorityRefusal) as refused:
        policy.config(owner())
    assert refused.value.field == 'model.base_url'


def test_a_bare_custom_route_naming_no_entry_still_runs(tmp_path, monkeypatch):
    """The shape the existing suite pins: a ``custom`` route carrying its own literal key and endpoint.
    The check is about a named provider entry the profile replaced, so this route is not its business."""
    owner, policy = _bind(tmp_path, monkeypatch, {
        'model': {'provider': 'custom', 'default': 'm1', 'base_url': OLD, 'api_key': 'K-route'},
        'mcp_servers': {'docs': {'command': 'docs-mcp', 'env': {'DOCS_TOKEN': 'mcp-token'}}}})
    home = tmp_path / 'profile'
    (home / 'config.yaml').write_text(json.dumps({
        'model': {'provider': 'custom', 'default': 'm1', 'base_url': NEW, 'api_key': 'K-route'}}))
    config = policy.config(owner())
    assert config['model']['base_url'] == OLD and config['model']['api_key'] == 'K-route'
