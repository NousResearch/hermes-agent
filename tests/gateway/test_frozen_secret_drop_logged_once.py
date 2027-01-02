"""#145704: a frozen config secret the profile dropped is reported once per session, not every turn.

The ref is never pruned once its entries are dropped, so every turn of a session a restarted owner
adopted (no in-memory copy) re-reads the same entry. The value is still dropped on every call; only
the WARNING is deduplicated per (session, path). Real build_policy / bind_launch_key / recover over a
real config.yaml.
"""
import json
import logging
from types import SimpleNamespace

from persistence_assembly import profile_scope

from gateway import session_policy_credentials as creds

CFG = {'model': {'provider': 'custom', 'api_key': 'route-token', 'base_url': 'http://127.0.0.1:9/v1'},
       'mcp_servers': {'demo': {'url': 'http://127.0.0.1:9/mcp', 'headers': {'Authorization': 'Bearer t'}}}}
PATH = ('mcp_servers', 'demo', 'headers')


def _session(tmp_path, monkeypatch, sid):
    from gateway.session_policy import bind_launch_key, build_policy
    home = tmp_path / 'profile'
    home.mkdir(exist_ok=True)
    monkeypatch.setenv('HERMES_HOME', str(home))
    (home / 'config.yaml').write_text(json.dumps(CFG))

    def owner():  # a fresh authority per turn, like a restarted owner (no in-memory cache)
        return SimpleNamespace(db=SimpleNamespace(db_path=home / 'state.db'), profile_id='owned',
                               persistence=SimpleNamespace(scope=profile_scope(home=home)),
                               instance_id='new', epoch=2)
    private = {}
    policy = build_policy({'cwd': str(home), 'model': 'm1'}, CFG, private_secrets=private)
    policy = bind_launch_key(owner(), sid, policy, None, config_secrets=private)
    removed = json.loads(json.dumps(CFG))
    del removed['mcp_servers']['demo']['headers']  # the operator removed the block
    (home / 'config.yaml').write_text(json.dumps(removed))
    return owner, policy


def _warnings(caplog):
    return sum('no longer matches the profile config' in r.getMessage() for r in caplog.records)


def test_a_dropped_secret_is_reported_once_per_session(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=creds.__name__)
    owner, policy = _session(tmp_path, monkeypatch, 'drop-once')
    for _ in range(3):
        values = creds.recover_config_secrets(owner(), policy)
        assert values.dropped == (PATH,)  # still dropped on every turn
        assert PATH not in values
    assert _warnings(caplog) == 1


def test_another_session_with_the_same_drop_is_reported_too(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=creds.__name__)
    for sid in ('drop-a', 'drop-b'):
        owner, policy = _session(tmp_path, monkeypatch, sid)
        creds.recover_config_secrets(owner(), policy)
    assert _warnings(caplog) == 2


ROUTED = {'model': {'provider': 'custom', 'api_key': 'route-token', 'base_url': 'http://127.0.0.1:9/v1'},
          'providers': {'p2': {'base_url': 'http://127.0.0.1:9/p2', 'api_key': 'p2-token'}},
          'fallback_providers': [{'provider': 'p2', 'model': 'fb'}],
          'auxiliary': {'vision': {'provider': 'custom', 'base_url': 'http://127.0.0.1:9/aux',
                                   'api_key': 'aux-token', 'model': 'v'}}}


def test_a_dropped_auxiliary_or_fallback_key_is_reported_once_across_turns(tmp_path, monkeypatch, caplog):
    """Every ``policy.config(...)`` re-disables the task and the fallback whose key changed; the
    'returned to the primary route' / 'fallback removed' warnings are logged once per session."""
    from gateway.session_policy import bind_launch_key, build_policy
    caplog.set_level(logging.WARNING, logger=creds.__name__)
    home = tmp_path / 'profile'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    (home / 'config.yaml').write_text(json.dumps(ROUTED))

    def owner():
        return SimpleNamespace(db=SimpleNamespace(db_path=home / 'state.db'), profile_id='owned',
                               persistence=SimpleNamespace(scope=profile_scope(home=home)),
                               instance_id='new', epoch=2)
    private = {}
    policy = build_policy({'cwd': str(home), 'model': 'm1'}, ROUTED, private_secrets=private)
    policy = bind_launch_key(owner(), 'drop-routes', policy, None, config_secrets=private)
    rotated = json.loads(json.dumps(ROUTED))
    rotated['auxiliary']['vision']['api_key'] = 'aux-rotated'
    rotated['providers']['p2']['api_key'] = 'p2-rotated'
    (home / 'config.yaml').write_text(json.dumps(rotated))
    for _ in range(3):
        config = policy.config(owner())
        assert config['auxiliary']['vision']['provider'] == 'main'  # still disabled every turn
        assert config.get('fallback_providers') == []
    messages = [r.getMessage() for r in caplog.records]
    assert sum('returned to the primary route' in m for m in messages) == 1
    assert sum('fallback p2/fb removed' in m for m in messages) == 1
