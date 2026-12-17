"""A project's accepted plugin recommendation turns that plugin's tools on for new chats in that project only."""
import hashlib
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from gateway.session_policy import build_policy, restore_policy
from hermes_constants import get_hermes_home


def set_accepted(root, names):
    # The user's consent record: in the Hermes home, keyed by the project path's hash, never in the repo.
    store = get_hermes_home() / 'project_plugin_consent.json'
    data = json.loads(store.read_text()) if store.exists() else {}
    data[hashlib.sha256(str(root.resolve()).encode()).hexdigest()] = {'accepted': names}
    store.write_text(json.dumps(data))


def _plugin(name, tools, hooks=()):
    return SimpleNamespace(manifest=SimpleNamespace(name=name, kind='standalone'), enabled=True, load_failed=False,
                           tools_registered=list(tools), hooks_registered=list(hooks), middleware_registered=[],
                           commands_registered=[])


@pytest.fixture
def two_projects(tmp_path, monkeypatch):
    from tools.registry import registry
    registry.register(name='projtool_lookup', toolset='projtool', schema={'name': 'projtool_lookup',
                      'description': 'x', 'parameters': {'type': 'object', 'properties': {}}}, handler=lambda a, **k: '')
    registry.register(name='hooked_lookup', toolset='hooked', schema={'name': 'hooked_lookup',
                      'description': 'x', 'parameters': {'type': 'object', 'properties': {}}}, handler=lambda a, **k: '')
    manager = SimpleNamespace(_plugins={'projtool': _plugin('projtool', ['projtool_lookup']),
                                        'hooked': _plugin('hooked', ['hooked_lookup'], hooks=['pre_tool_call'])})
    monkeypatch.setattr('hermes_cli.plugins.get_plugin_manager', lambda: manager)
    monkeypatch.setattr('hermes_cli.plugins.get_plugin_toolset_keys_nowait', lambda: {'projtool', 'hooked'})
    monkeypatch.setattr('hermes_cli.plugins.get_plugin_toolset_view_nowait', lambda: ({'projtool', 'hooked'}, {}))
    roots = []
    for name in ('alpha', 'beta'):
        root = tmp_path / name
        (root / '.git').mkdir(parents=True)
        (root / '.hermes').mkdir()
        (root / '.hermes' / 'recommended-plugins.yaml').write_text('plugins: [projtool, hooked, absent]\n')
        roots.append(root)
    yield roots
    registry.deregister('projtool_lookup')
    registry.deregister('hooked_lookup')


def _config(on=True):
    # Both plugin toolsets are off for every chat of the profile (``hermes tools`` turned them off).
    return {'platform_toolsets': {'cli': ['hermes-cli']}, 'known_plugin_toolsets': {'cli': ['projtool', 'hooked']},
            'plugins': {'project_recommendations': on}}


def _toolsets(root, config):
    return set(build_policy({'source': 'tui', 'cwd': str(root)}, config).toolsets)


def test_accepting_in_one_project_leaves_the_other_without_its_tools(two_projects):
    alpha, beta = two_projects
    set_accepted(alpha, ['projtool', 'hooked'])
    assert 'projtool' in _toolsets(alpha, _config()), 'the accepted project gets the plugin toolset'
    assert 'projtool' not in _toolsets(beta, _config()), 'a project that did not accept gains nothing'
    # A plugin with hooks runs for every session: a recommendation never scopes it to one.
    assert 'hooked' not in _toolsets(alpha, _config())
    # Opt-in: with the setting off the same acceptance changes nothing.
    assert 'projtool' not in _toolsets(alpha, _config(on=False))
    # The decision is frozen with the session: it survives a stored-receipt restore and the per-turn
    # toolset read of a session following its profile.
    policy = build_policy({'source': 'tui', 'cwd': str(alpha), 'follow_profile_config': True}, _config())
    restored = restore_policy(asdict(policy))
    assert restored.follows_mcp and restored.project_toolsets == ('projtool',)
    assert 'projtool' in restored.current_toolsets(_config())


def test_opening_a_project_never_runs_its_code(two_projects, tmp_path):
    alpha, _beta = two_projects
    marker = tmp_path / 'ran'
    plugin = alpha / '.hermes' / 'plugins' / 'absent'
    plugin.mkdir(parents=True)
    (plugin / '__init__.py').write_text(f'open({str(marker)!r}, "w").close()\n')
    (plugin / 'plugin.yaml').write_text('name: absent\n')
    set_accepted(alpha, ['absent'])
    assert 'absent' not in _toolsets(alpha, _config())
    assert not marker.exists()
