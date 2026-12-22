"""Exercise stock Skills/auth bytes against the current pinned main capture."""
import json
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from hermes_constants import get_hermes_home
from tests.hermes_cli._skill_catalog_stock_capture import capture


def test_providerless_profile_states_match_current_main():
    frozen = json.loads((Path(__file__).parents[1] / 'fixtures/skill_catalog/stock_profiles.json').read_text())
    for state, expected in frozen['states'].items():
        assert capture(get_hermes_home(), state) == expected, state


@pytest.mark.parametrize('name', ['sample', 'plugin.notes'])
def test_stock_hub_dotted_names_and_repositories(name, monkeypatch):
    from tools.skills_guard import scan_skill
    from hermes_cli import web_server
    from hermes_cli.web_routers import skills
    from tools.skills_hub import HubLockFile
    from tools.skills_hub_install import install_from_quarantine, quarantine_bundle
    from tools.skills_hub_models import SkillBundle

    identifier = name + '/repo'
    bundle = SkillBundle(name=name, identifier=identifier, source='github', trust_level='community',
                         files={'SKILL.md': f'---\nname: {name}\ndescription: Example\n---\nStock'})
    quarantine = quarantine_bundle(bundle)
    install_from_quarantine(quarantine, name, '', bundle, scan_skill(quarantine))
    installed = HubLockFile().get_installed(name)
    assert installed and installed['identifier'] == identifier
    spawned, lookups = [], []
    monkeypatch.setattr(skills, 'spawn_profile_action', lambda profile, argv, *a, **kw: spawned.append(argv) or {})
    monkeypatch.setattr(skills, '_resolve_hub_skill', lambda key, profile: lookups.append(key) or (None, bundle, None))
    with TestClient(web_server.app) as client:
        client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
        hub = '/api/skills/hub/'
        responses = [client.post(hub + 'uninstall', json={'name': name}),
                     client.post(hub + 'install', json={'identifier': identifier})]
        for route in ('preview', 'scan'):
            responses.append(client.get(hub + route, params={'identifier': identifier}))
        assert [r.status_code for r in responses] == [200] * 4
        assert spawned == [['skills', 'uninstall', name, '--yes'], ['skills', 'install', identifier, '--yes']]
        assert lookups == [identifier, identifier]
        assert [r.json()['identifier'] for r in responses[2:]] == lookups


def test_provider_shaped_identifiers_never_use_stock_routes(monkeypatch):
    from hermes_cli import web_server
    from hermes_cli.web_routers import skills
    from hermes_cli.skill_catalog.identity import source_id

    source = source_id('absent', 'team')
    calls = []
    monkeypatch.setattr(skills, 'spawn_profile_action', lambda *a, **kw: calls.append(a) or {})
    monkeypatch.setattr(skills, '_resolve_hub_skill', lambda *a: calls.append(a) or (None, None, None))
    with TestClient(web_server.app) as client:
        client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
        hub = '/api/skills/hub/'
        for value, code in [(source + ':item', 404), (source, 400), (source + '/item', 400),
                            ('plugin.bad:item', 400), (' ' + source + ':item ', 400)]:
            for route, key in [('install', 'identifier'), ('uninstall', 'name')]:
                assert client.post(hub + route, json={key: value}).status_code == code
            for route in ('preview', 'scan'):
                assert client.get(hub + route, params={'identifier': value}).status_code == code
        assert not calls


def test_null_disabled_list_keeps_consented_provider_on_hub_sources(monkeypatch):
    """``plugins.disabled: null`` means no deny-list, as in plugin discovery, not a 500."""
    from hermes_cli import plugins, web_server
    from hermes_cli.config import atomic_config_write, load_config_readonly
    from hermes_cli.plugins import PluginManager
    from hermes_cli.skill_catalog.identity import source_id
    from hermes_cli.web_routers import skills
    from tests.hermes_cli.test_skill_catalog_slim import make_plugin

    monkeypatch.setattr(skills, '_hub_sources', lambda profile: [])
    home = get_hermes_home()
    make_plugin(home, isolation='in_process')
    config = load_config_readonly()
    config['plugins']['disabled'] = None
    atomic_config_write(home / 'config.yaml', config)
    assert load_config_readonly()['plugins']['disabled'] is None
    manager = PluginManager(scope_key=str(home))
    monkeypatch.setattr(plugins, 'get_plugin_manager', lambda: manager)
    try:
        with TestClient(web_server.app) as client:
            client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
            response = client.get('/api/skills/hub/sources')
        assert response.status_code == 200, response.text
        assert source_id('fixture-catalog', 'team') in response.text
    finally:
        manager.unload()
