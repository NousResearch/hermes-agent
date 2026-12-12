import json
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import Mock

from hermes_upgrade.lib.writers import POSIX
from hermes_upgrade.passes.machine import Machine, _inside_install_tree, _pm_roots


def test_runtime_override_and_missing_evidence(tmp_path):
    runtime = tmp_path / 'runtime'
    assert _pm_roots({'HERMES_RUNTIME_DIR': str(runtime)}.get) == (runtime,)
    assert _pm_roots({'HERMES_RUNTIME_DIR': 'runtime'}.get) is None
    assert _pm_roots({}.get) is None
    assert _inside_install_tree(runtime, {}.get) is None


def test_payload_store_and_writable_fallback(tmp_path):
    payload = tmp_path / 'payload'
    code = payload / 'repo'
    code.mkdir(parents=True)
    (code / 'hermes_constants.py').touch()
    (payload / 'manifest.json').write_text(json.dumps({'repo': 'repo', 'store': 'store'}), encoding='utf-8')
    home = tmp_path / 'data'
    switches = {'HERMES_INSTALL_ROOT': str(code), 'HERMES_HOME': str(home / 'profiles/test')}
    assert _pm_roots(switches.get) == (payload / 'store', home / 'tools')
    assert _inside_install_tree(code / 'subdir', switches.get) is True
    assert _inside_install_tree(payload / 'elsewhere', switches.get) is False


def test_nearest_install_stamp(tmp_path):
    code = tmp_path / 'project' / 'source'
    code.mkdir(parents=True)
    (code / 'hermes_constants.py').touch()
    store = tmp_path / 'runtime'
    (code.parent / 'install-stamp.json').write_text(json.dumps({'runtimeDir': str(store)}), encoding='utf-8')
    switches = {'HERMES_INSTALL_ROOT': str(code)}
    assert _pm_roots(switches.get) == (store,)
    (code / 'install-stamp.json').write_text('{}', encoding='utf-8')
    assert _pm_roots(switches.get) is None


def test_path_facts_are_injectable(tmp_path):
    machine = Machine('linux', POSIX, lambda: datetime.now(UTC), UTC, Mock(), 1, 'test', Mock(),
                      (3, 50, 0), True, True)
    assert machine.expand_user('relative') == 'relative'
    machine = replace(machine, expand_user=lambda path: str(tmp_path / path.removeprefix('~/')),
                      pm_store_roots=lambda: (tmp_path,), inside_install_tree=lambda path: path == tmp_path)
    assert machine.expand_user('~/browser') == str(tmp_path / 'browser')
    assert machine.pm_store_roots() == (tmp_path,)
    assert machine.inside_install_tree(tmp_path) is True
