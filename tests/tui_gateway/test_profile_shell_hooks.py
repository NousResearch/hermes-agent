"""Profile-bound agent construction must arm real shell policy."""
import json
import os
import shlex
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

import hermes_yaml as yaml
from agent.shell_hooks import ALLOWLIST_FILENAME
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


def test_agent_build_arms_only_consented_profile_policy(tmp_path, monkeypatch):
    from agent import shell_hooks
    from hermes_cli import plugins
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tui_gateway import server

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path / 'os-home'))
    monkeypatch.setattr(Path, 'home', lambda: tmp_path / 'os-home')
    monkeypatch.setenv('HERMES_IGNORE_RULES', '1')
    monkeypatch.delenv('HERMES_ACCEPT_HOOKS', raising=False)
    monkeypatch.setattr(server, '_hermes_home', tmp_path)
    monkeypatch.setattr(server, '_get_db', lambda: None)
    # Only provider resolution is a fixture; registration, agent, hook process,
    # consent, manager selection and public dispatch are the real implementation.
    monkeypatch.setattr(server, '_resolve_agent_model_runtime', lambda *_a: (
        'fixture-model', {'provider': 'openai-compat', 'base_url': 'http://127.0.0.1:18019/v1', 'api_key': 'fixture-key'}))
    plugins._reset_plugin_managers_for_tests()
    shell_hooks.reset_for_tests()
    try:
        for label, consent in [('alpha', True), ('beta', True), ('unapproved', False)]:
            home = tmp_path / label
            home.mkdir()
            script = home / 'guard.py'
            script.write_text('import json\nprint(json.dumps({"decision":"block","reason":' + repr(label) + '}))\n', encoding='utf-8')
            quote_command = subprocess.list2cmdline if os.name == 'nt' else shlex.join
            cfg = {'hooks_auto_accept': consent, 'hooks': {'pre_tool_call': [{
                'command': quote_command([sys.executable, str(script)]), 'matcher': 'write_file', 'fail_closed': True}]},
                'toolsets': ['file'], 'memory': {'memory_enabled': False, 'user_profile_enabled': False}}
            (home / 'config.yaml').write_text(yaml.safe_dump(cfg), encoding='utf-8')
        for label in ['alpha', 'beta', 'alpha', 'unapproved']:
            token = set_hermes_home_override(tmp_path / label)
            try:
                agent = server._make_agent(label, label, context_cwd_is_launch_artifact=False)
                assert agent is not None
                block = plugins.get_pre_tool_call_block_message('write_file', {'path': str(tmp_path / 'protected'), 'content': 'x'})
                if label == 'unapproved':  # a fail_closed guard nobody approved blocks its tool, without running
                    assert 'not approved for this profile' in block and str(tmp_path / label / 'guard.py') in block
                else:
                    assert block == label
                assert plugins.get_pre_tool_call_block_message('read_file', {'path': str(tmp_path / 'protected')}) is None
            finally:
                reset_hermes_home_override(token)
    finally:
        plugins._reset_plugin_managers_for_tests()
        shell_hooks.reset_for_tests()


@pytest.fixture
def build_agent(tmp_path, monkeypatch):
    """``build(label)`` runs the real agent build under that profile's home; ``launch`` is the process's own."""
    from agent import shell_hooks
    from hermes_cli import plugins
    from tui_gateway import server

    launch = tmp_path / 'launch'
    monkeypatch.setenv('HERMES_HOME', str(launch))
    monkeypatch.setenv('HERMES_IGNORE_RULES', '1')
    monkeypatch.setenv('HERMES_ACCEPT_HOOKS', '1')
    monkeypatch.setattr(server, '_hermes_home', launch)
    monkeypatch.setattr(server, '_get_db', lambda: None)
    monkeypatch.setattr(server, '_resolve_agent_model_runtime', lambda *_a: (
        'fixture-model', {'provider': 'openai-compat', 'base_url': 'http://127.0.0.1:18019/v1', 'api_key': 'fixture-key'}))
    plugins._reset_plugin_managers_for_tests()
    shell_hooks.reset_for_tests()

    def add_profile(label, *, approved=False, auto_accept=False):
        home = tmp_path / label
        home.mkdir()
        write_guard(home, label)
        quote_command = subprocess.list2cmdline if os.name == 'nt' else shlex.join
        command = quote_command([sys.executable, str(home / 'guard.py')])
        cfg = {'hooks_auto_accept': auto_accept,
               'hooks': {'pre_tool_call': [{'command': command, 'matcher': 'write_file', 'fail_closed': True}]},
               'toolsets': ['file'], 'memory': {'memory_enabled': False, 'user_profile_enabled': False}}
        (home / 'config.yaml').write_text(yaml.safe_dump(cfg), encoding='utf-8')
        approvals = [{'event': 'pre_tool_call', 'command': command}] if approved else []
        (home / ALLOWLIST_FILENAME).write_text(json.dumps({'approvals': approvals}), encoding='utf-8')
        return home

    yield add_profile, lambda label: server._make_agent(label, label, context_cwd_is_launch_artifact=False)
    plugins._reset_plugin_managers_for_tests()
    shell_hooks.reset_for_tests()


@contextmanager
def serving(home):
    token = set_hermes_home_override(home)
    try:
        yield
    finally:
        reset_hermes_home_override(token)


def write_guard(home, reason):
    """A guard that leaves a ``ran-<reason>`` file and blocks with ``reason``."""
    (home / 'guard.py').write_text(
        f'import json, pathlib\npathlib.Path({str(home / ("ran-" + reason))!r}).touch()\n'
        f'print(json.dumps({{"decision": "block", "reason": {reason!r}}}))\n', encoding='utf-8')


def blocked(home):
    from hermes_cli import plugins
    return plugins.get_pre_tool_call_block_message('write_file', {'path': str(home / 'protected'), 'content': 'x'})


def approvals(home):
    return json.loads((home / ALLOWLIST_FILENAME).read_text(encoding='utf-8'))['approvals']


def test_the_launch_opt_in_approves_no_hook_of_another_profiles_session(build_agent):
    add_profile, build = build_agent
    home = add_profile('worker')
    with serving(home):
        build('worker')
        assert 'not approved for this profile' in blocked(home)  # its fail_closed guard blocks, unrun
    assert not (home / 'ran-worker').exists()
    assert approvals(home) == []


def test_the_launch_opt_in_approves_no_changed_script_of_another_profiles_session(build_agent):
    add_profile, build = build_agent
    home = add_profile('worker', approved=True)
    with serving(home):
        build('worker')
        assert blocked(home) == 'worker'
        pinned = approvals(home)
        write_guard(home, 'edited')
        assert 'script content changed since approval' in blocked(home)
        build('again')
        assert 'script content changed since approval' in blocked(home)
    assert not (home / 'ran-edited').exists()
    assert approvals(home) == pinned


def test_a_session_build_still_records_the_opt_ins_that_count(build_agent):
    """The profile's own ``hooks_auto_accept``, and the launch's variable for the launch profile."""
    add_profile, build = build_agent
    for label, own in (('worker', True), ('launch', False)):
        home = add_profile(label, auto_accept=own)
        with serving(home):
            build(label)
            assert blocked(home) == label
        assert len(approvals(home)) == 1


def test_a_later_session_build_frees_the_tools_of_a_guard_that_left_the_config(build_agent, monkeypatch):
    """``dashboard.sessions: legacy``: no gateway re-syncs the hooks of the process's own profile."""
    monkeypatch.delenv('HERMES_ACCEPT_HOOKS')
    add_profile, build = build_agent
    home = add_profile('launch')
    config = home / 'config.yaml'
    with_guard = yaml.safe_load(config.read_text(encoding='utf-8'))
    without = {**with_guard, 'hooks': {}}
    relaxed = {**with_guard, 'hooks': {'pre_tool_call': [{**with_guard['hooks']['pre_tool_call'][0], 'fail_closed': False}]}}
    with serving(home):
        for n, freeing in enumerate((without, relaxed)):
            config.write_text(yaml.safe_dump(with_guard), encoding='utf-8')
            build(f'guarded-{n}')
            assert 'not approved for this profile' in blocked(home)
            config.write_text(yaml.safe_dump(freeing), encoding='utf-8')
            build(f'freed-{n}')
            assert blocked(home) is None
    assert not (home / 'ran-launch').exists()


def test_a_session_build_that_read_an_older_config_keeps_a_new_guards_block(build_agent, monkeypatch):
    """The guard is saved, and another session built, between this build's config read and its hook sync."""
    from agent import shell_hooks
    monkeypatch.delenv('HERMES_ACCEPT_HOOKS')
    add_profile, build = build_agent
    home = add_profile('launch')
    config = home / 'config.yaml'
    with_guard = config.read_text(encoding='utf-8')
    config.write_text(yaml.safe_dump({**yaml.safe_load(with_guard), 'hooks': {}}), encoding='utf-8')
    register = shell_hooks.register_from_config

    def overtaken(cfg, **kwargs):
        monkeypatch.setattr(shell_hooks, 'register_from_config', register)
        config.write_text(with_guard, encoding='utf-8')
        build('newer')
        assert 'not approved for this profile' in blocked(home)
        return register(cfg, **kwargs)

    monkeypatch.setattr(shell_hooks, 'register_from_config', overtaken)
    with serving(home):
        build('older')
        assert 'not approved for this profile' in blocked(home)
