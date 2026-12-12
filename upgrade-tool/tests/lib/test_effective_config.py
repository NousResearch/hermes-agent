from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.lib.effective_config import (
    NOT_REPRODUCIBLE,
    UNRESOLVED,
    build_environment,
    effective_config,
    lookup,
    managed_keys,
)
from hermes_upgrade.lib.writers import POSIX
from hermes_upgrade.passes.machine import Machine


@pytest.mark.parametrize('target', ['0.20.0', '0.21.5', '0.21.6', '0.22.6', '1.0.2'])
def test_layers_merge_after_expansion(target):
    user = b'''
team:
  status: ${UNKNOWN}
  keep: ['${env: FLAG }', '${EMPTY}', {'${KEY}': '${FLAG}'}, '$FLAG', '${file:test}']
  names: [one, two]
  nested: {a: true}
  empty: {a: true}
'''
    policy = b'''
team:
  status: ready
  names: [three]
  nested: null
  empty: {}
  missing: prefix-${UNKNOWN}-${FLAG}
  flag: ${FLAG}
'''
    env = {'FLAG': 'false', 'EMPTY': ''}
    result = effective_config(target, user, policy, env)
    assert lookup(result, 'team') == {
        'status': 'ready', 'names': ['three'], 'nested': {'a': True}, 'empty': {'a': True},
        'keep': ['false', '', {'${KEY}': 'false'}, '$FLAG', '${file:test}'],
        'missing': UNRESOLVED, 'flag': 'false',
    }
    assert lookup(result, 'team.missing.subkey', False) is UNRESOLVED
    assert lookup(result, 'team.absent', False) is False
    assert managed_keys(target, policy) == {
        'team.status', 'team.names', 'team.nested', 'team.empty', 'team.missing', 'team.flag',
    }


@pytest.mark.parametrize('value', [None, b'', b'false', b'[]', b'- x', b'broken: [', b'\xff'])
def test_bad_or_missing_layers(value):
    assert effective_config('1.0.2', value, value, {}) == effective_config('1.0.2', None, None, {})
    assert lookup(effective_config('1.0.2', value, b'xyz: true', {}), 'xyz') is True
    assert lookup(effective_config('1.0.2', b'xyz: true', value, {}), 'xyz') is True


@pytest.mark.parametrize('target, expected', [('0.21.5', 'n'), ('0.21.6', False)])
def test_reader_change(target, expected):
    config = effective_config(target, b'choice: y\nchoice: n\n', b'managed: n\n', {})
    assert lookup(config, 'managed') == expected
    assert lookup(config, 'choice') == ('n' if target == '0.21.5' else None)
    config = effective_config(target, b'choice: n', b'managed: y\nmanaged: n', {})
    assert lookup(config, 'choice') == expected
    assert lookup(config, 'managed') == ('n' if target == '0.21.5' else None)


@pytest.mark.parametrize(
    'target, expected', [('0.20.1', 'policy'), ('0.20.2', {'default': 'policy', 'user': 1})],
)
def test_managed_bare_model(target, expected):
    config = effective_config(target, b'model: {user: 1}', b'model: policy', {})
    model = lookup(config, 'model')
    assert model == expected if isinstance(expected, str) else model | expected == model


@pytest.mark.parametrize('target, expected', [('0.23.6', None), ('1.0.0', 'user-model')])
def test_user_bare_model_with_managed_mapping(target, expected):
    cfg = effective_config(target, b'model: user-model', b'model: {provider: admin}', {})
    assert lookup(cfg, 'model.default') == expected
    assert lookup(cfg, 'model.provider') == 'admin'


def test_model_and_agent_normalization():
    user = b'model: {default: {provider: sample, model: test}}\napi_base: ignored-path\nmax_turns: 9'
    early = effective_config('0.20.1', user, None, {})
    assert lookup(early, 'model.default') == {'provider': 'sample', 'model': 'test'}
    new = effective_config('0.20.2', user, None, {})
    assert lookup(new, 'model.default') == 'test'
    assert lookup(new, 'model.provider') == 'sample'
    assert lookup(new, 'model.base_url') == 'ignored-path'
    assert lookup(new, 'agent.max_turns') == 9
    assert lookup(new, 'max_turns') is None
    for target, provider in [('0.21.3', 2), ('0.21.4', '2')]:
        config = effective_config(target, b'model: {provider: 2}', None, {})
        assert lookup(config, 'model.provider') == provider
    invalid = b'agent: 4\nmax_turns: 9\ncustom: true'
    assert lookup(effective_config('1.0.0', invalid, None, {}), 'custom') is None
    assert lookup(effective_config('1.0.1', invalid, None, {}), 'agent.max_turns') == 9


def test_backend_and_user_ignore_gates():
    user = b'experimental: true'
    assert lookup(effective_config('0.22.5', user, None, {'HERMES_CONFIG_BACKEND': 'remote'}), 'experimental')
    assert effective_config('0.22.6', user, None, {'HERMES_CONFIG_BACKEND': ' REMOTE '}) is NOT_REPRODUCIBLE
    assert lookup(effective_config('1.0.2', user, None, {'HERMES_CONFIG_BACKEND': ' File '}), 'experimental')
    ignored = {'HERMES_IGNORE_USER_CONFIG': '1'}
    assert lookup(effective_config('1.0.0', user, None, ignored), 'experimental') is None
    assert lookup(effective_config('0.23.6', user, None, ignored), 'experimental')


def test_environment_uses_profile_and_restricted_machine_facts(tmp_path, monkeypatch):
    profile = tmp_path / 'profiles/test'
    profile.mkdir(parents=True)
    (tmp_path / '.env').write_text('ONLY_ROOT=not-profile\n', encoding='utf-8')
    (profile / '.env').write_text('HERMES_MODE=profile\nV=${HERMES_MODE}/${HERMES_OTHER}/${GHOST:-none}\n'
                                  'INDETERMINATE=${GHOST}\nKEEP="$V"\n', encoding='utf-8')
    monkeypatch.setenv('GHOST', 'must-not-read')
    switches = {'HERMES_MODE': 'shell', 'HERMES_OTHER': 'other'}
    machine = Machine('linux', POSIX, lambda: datetime.now(UTC), UTC, Mock(), 1, 'test', Mock(),
                      (3, 50, 0), True, True, hermes_env=switches.get)
    inst = discover(tmp_path)
    home = View(inst.homes[1], tmp_path / '.upgrade')
    env = build_environment('1.0.2', home, machine)
    assert env['HERMES_MODE'] == 'profile'
    assert env['V'] == 'profile/other/none'
    assert env['KEEP'] == '$V'
    assert lookup(effective_config('1.0.2', b'val: ${INDETERMINATE}', None, env), 'val') is UNRESOLVED
    assert lookup(effective_config('1.0.2', b'val: ${ONLY_ROOT}', None, env), 'val') is UNRESOLVED
    assert lookup(effective_config('1.0.2', b'val: ${GHOST}', None, env), 'val') is UNRESOLVED


@pytest.mark.parametrize('target, first, derived', [
    ('0.20.0', UNRESOLVED, ''), ('0.20.1', 'first', ''), ('1.0.1', 'first', 'two'),
])
def test_dotenv_bom_order_and_bare_bindings(tmp_path, target, first, derived):
    (tmp_path / 'config.yaml').write_text('first: ${FIRST}\nderived: ${DERIVED}', encoding='utf-8')
    (tmp_path / '.env').write_text('\ufeffFIRST=first\nA=one\nA=two\nA\nDERIVED=${A}\n', encoding='utf-8')
    machine = Machine('linux', POSIX, lambda: datetime.now(UTC), UTC, Mock(), 1, 'test', Mock(),
                      (3, 50, 0), True, True)
    home = View(discover(tmp_path).homes[0], tmp_path / '.upgrade')
    env = build_environment(target, home, machine)
    assert env.get('FIRST', UNRESOLVED) is first if first is UNRESOLVED else env['FIRST'] == first
    assert env['DERIVED'] == derived


def test_administrator_dotenv_wins_without_mutating_home(tmp_path):
    user_env = tmp_path / '.env'
    user_env.write_text('TOGGLE=on\nBASE=low', encoding='utf-8')
    (tmp_path / 'config.yaml').write_text('extra: ${env:TOGGLE}', encoding='utf-8')
    files = {'.env': b'TOGGLE=off\nCHAIN=${BASE}', 'config.yaml': b'other: ${CHAIN}'}
    machine = Machine('linux', POSIX, lambda: datetime.now(UTC), UTC, Mock(), 1, 'test', Mock(),
                      (3, 50, 0), True, True, managed_file=files.get)
    home = View(discover(tmp_path).homes[0], tmp_path / '.upgrade')
    env = build_environment('1.0.2', home, machine)
    config = effective_config('1.0.2', home.read_bytes('config.yaml'), files['config.yaml'], env)
    assert lookup(config, 'extra') == 'off'
    assert lookup(config, 'other') == 'low'
    assert user_env.read_bytes() == b'TOGGLE=on\nBASE=low'


def test_explicit_moa_presets_replace_defaults():
    config = effective_config('0.21.6', b'moa: {presets: {}}', None, {})
    assert lookup(config, 'moa.presets') == {}
