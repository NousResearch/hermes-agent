"""LC-8 / T3 client side: the classic CLI and the Ink TUI launcher send this shell's allowlisted
environment as ``session.create``'s ``client_env``, and only to a gateway that lists the field."""
import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _shell(monkeypatch):
    monkeypatch.setenv('PATH', '/client/venv/bin:/usr/bin')
    monkeypatch.setenv('VIRTUAL_ENV', '/client/venv')
    monkeypatch.setenv('HERMES_EPHEMERAL_SYSTEM_PROMPT', 'mine')
    monkeypatch.setenv('NODE_AUTH_TOKEN', 'npm-secret')
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-secret')


def _expected(env):
    assert env['PATH'] == '/client/venv/bin:/usr/bin'
    assert env['VIRTUAL_ENV'] == '/client/venv'
    assert env['HERMES_EPHEMERAL_SYSTEM_PROMPT'] == 'mine'
    assert 'NODE_AUTH_TOKEN' not in env and 'OPENAI_API_KEY' not in env


class _Connection:
    def __init__(self, parameters):
        self.parameters, self.calls, self.final = parameters, [], False

    def call(self, method, **params):
        self.calls.append((method, params))
        if method == 'runtime.describe':
            return {'session_create': {'sources': ['cli'], 'parameters': self.parameters}}
        return {'stored_session_id': 'sid'}

    def state(self, sid):
        return SimpleNamespace(adopt_snapshot=lambda snapshot: None)


@pytest.mark.parametrize('takes', [True, False])
def test_classic_cli_create_sends_client_env_when_the_gateway_takes_it(monkeypatch, takes):
    from hermes_cli.gateway_session_store import GatewaySessionStore
    _shell(monkeypatch)
    connection = _Connection(['cwd', 'source', 'row_cwd', 'client_env'] if takes else ['cwd', 'source', 'row_cwd'])
    GatewaySessionStore(connection).create({})
    created = [params for method, params in connection.calls if method == 'session.create']
    assert len(created) == 1
    if takes:
        _expected(created[0]['client_env'])
    else:
        assert 'client_env' not in created[0]


def test_classic_cli_new_sends_this_shells_client_env(monkeypatch):
    from hermes_cli import gateway_chat_commands
    _shell(monkeypatch)
    sent = {}

    async def rpc(method, **params):
        if method == 'session.info':
            return {'launch_request': {'source': 'cli'}, 'cwd': '/tmp'}
        if method == 'runtime.describe':
            return {'session_create': {'parameters': ['source', 'cwd', 'client_env']}}
        sent.update(params)
        return {'stored_session_id': 'new'}

    async def adopt(snapshot):
        return None
    view = SimpleNamespace(client=SimpleNamespace(rpc=rpc), session_id='old', adopt=adopt, launch_api_key=None)
    asyncio.run(gateway_chat_commands._new(view, ''))
    _expected(sent['client_env'])


def test_client_env_policy_reads_the_profiles_extra_names(monkeypatch, tmp_path):
    from hermes_cli.gateway_chat import client_env_policy
    _shell(monkeypatch)
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    (tmp_path / 'config.yaml').write_text('terminal: {client_env_passthrough: [MY_TOOLCHAIN_HOME]}\n')
    monkeypatch.setenv('MY_TOOLCHAIN_HOME', '/opt/tc')
    assert client_env_policy(['source']) == {}
    env = client_env_policy(['client_env'])['client_env']
    _expected(env)
    assert env['MY_TOOLCHAIN_HOME'] == '/opt/tc'


def test_client_env_policy_reads_the_effective_config_and_bypass_reads_none(monkeypatch, tmp_path):
    """The gateway takes extra names from the effective config (managed layer included); a bypass launch's
    owner freezes code defaults, so the client then reads no profile either."""
    from hermes_cli.gateway_chat import client_env_policy
    _shell(monkeypatch)
    home, managed = tmp_path / 'home', tmp_path / 'managed'
    home.mkdir()
    managed.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setenv('HERMES_MANAGED_DIR', str(managed))
    (managed / 'config.yaml').write_text('terminal: {client_env_passthrough: [GEM_HOME]}\n')
    monkeypatch.setenv('GEM_HOME', '/gems')
    for name in ('HERMES_SAFE_MODE', 'HERMES_IGNORE_USER_CONFIG'):
        monkeypatch.delenv(name, raising=False)
    env = client_env_policy(['client_env'])['client_env']
    _expected(env)
    assert env['GEM_HOME'] == '/gems'
    (home / 'config.yaml').write_text('terminal: {client_env_passthrough: [MY_TOOLCHAIN_HOME]}\n')
    monkeypatch.setenv('MY_TOOLCHAIN_HOME', '/opt/tc')
    monkeypatch.setenv('HERMES_IGNORE_USER_CONFIG', '1')
    bypass = client_env_policy(['client_env'])['client_env']
    _expected(bypass)
    assert 'GEM_HOME' not in bypass and 'MY_TOOLCHAIN_HOME' not in bypass


def test_tui_launcher_hands_the_shell_env_to_ink(monkeypatch):
    from hermes_cli import main as main_mod, main_tui_launch
    _shell(monkeypatch)
    monkeypatch.setenv('HERMES_PYTHON', sys.executable)
    monkeypatch.setattr(main_mod, '_has_any_provider_configured', lambda: True)
    captured = {}
    monkeypatch.setattr(main_tui_launch, '_make_tui_argv', lambda tui_dir, tui_dev, notices=None: (['node', 'dist/entry.js'], Path('.')))

    def fake_call(argv, cwd=None, env=None):
        captured.update(env)
        return 1
    monkeypatch.setattr(main_mod.subprocess, 'call', fake_call)
    with pytest.raises(SystemExit):
        main_mod._launch_tui()
    _expected(json.loads(captured['HERMES_TUI_CLIENT_ENV']))


def test_tui_bootstrap_keeps_the_client_env_out_of_a_daemon_it_starts(monkeypatch):
    """The daemon Ink's bootstrap starts inherits the bootstrap's environment: the shell's client_env
    (and its behaviour values) are gone from it by the time the gateway is ensured."""
    import importlib.util
    import os
    from hermes_cli import gateway_runtime
    path = Path(__file__).resolve().parents[2] / 'ui-tui' / 'scripts' / 'gateway_bootstrap.py'
    spec = importlib.util.spec_from_file_location('tui_gateway_bootstrap_probe', path)
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    monkeypatch.setenv('HERMES_TUI_CLIENT_ENV', json.dumps({'PATH': '/client/bin', 'HERMES_INFERENCE_PROVIDER': 'x'}))
    monkeypatch.setenv('HERMES_INFERENCE_PROVIDER', 'x')
    started = []

    def ensure(home, **kwargs):
        started.append(dict(os.environ))
        return SimpleNamespace(state='failed', reason_code='probe', endpoint=None, detail=None)
    monkeypatch.setattr(gateway_runtime, 'ensure_gateway_runtime', ensure)
    with pytest.raises(RuntimeError, match='probe'):
        bootstrap.bootstrap(True)
    assert len(started) == 1
    assert 'HERMES_TUI_CLIENT_ENV' not in started[0] and 'HERMES_INFERENCE_PROVIDER' not in started[0]


def test_append_system_prompt_flags_reach_this_launchs_client_env(monkeypatch, tmp_path):
    """Text then file, joined, exported for this launch's ``session.create`` (and stripped from any
    gateway this launch auto-starts, so it never becomes every session's prompt)."""
    from hermes_cli.gateway_chat import shell_client_env
    from hermes_cli.gateway_runtime_start import DAEMON_STRIPPED_ENV
    from hermes_cli.main_launch_env import _apply_append_system_prompt
    monkeypatch.delenv('HERMES_APPEND_SYSTEM_PROMPT', raising=False)
    monkeypatch.setenv('HERMES_SAFE_MODE', '1')  # shell_client_env: no profile read
    extra = tmp_path / 'ci.md'
    extra.write_text('Never push.\n', encoding='utf-8')
    from hermes_cli._parser import build_top_level_parser
    parser, _, _ = build_top_level_parser()
    args = parser.parse_args(['--append-system-prompt', 'Be terse.', 'chat',
                              '--append-system-prompt-file', str(extra)])
    _apply_append_system_prompt(args)
    assert shell_client_env()['HERMES_APPEND_SYSTEM_PROMPT'] == 'Be terse.\n\nNever push.'
    assert 'HERMES_APPEND_SYSTEM_PROMPT' in DAEMON_STRIPPED_ENV
    for content in (None, 'bad\x00text', 'x' * 204800, ' ' * 204800):
        if content is None:
            extra.unlink()
        else:
            extra.write_text(content, encoding='utf-8')
        with pytest.raises(SystemExit) as error:
            _apply_append_system_prompt(parser.parse_args([
                'chat', '-c', 'new', '--create-if-missing', '--append-system-prompt-file', str(extra)]))
        assert error.value.code == 2


def test_append_prompt_requires_gateway_support_only_on_launch(monkeypatch):
    from hermes_cli.gateway_chat import GatewayClientError, client_env_policy
    from hermes_cli.main_launch_env import APPEND_PROMPT_ENV

    monkeypatch.setenv(APPEND_PROMPT_ENV, 'launch only')
    monkeypatch.setenv('HERMES_SAFE_MODE', '1')
    for parameters in ([], ['client_env']):
        with pytest.raises(GatewayClientError, match='--append-system-prompt'):
            client_env_policy(parameters)
    policy = client_env_policy(['client_env'], capabilities=['append-system-prompt-v1'])
    assert policy['client_env'][APPEND_PROMPT_ENV] == 'launch only'
    assert APPEND_PROMPT_ENV not in client_env_policy(['client_env'], initial=False)['client_env']


def test_resuming_does_not_read_unneeded_append_prompt_file(monkeypatch, tmp_path, capsys):
    """A resumed session keeps its frozen prompt even after the launch's prompt file is removed."""
    from hermes_cli.main_launch_env import APPEND_PROMPT_ENV, _apply_append_system_prompt

    monkeypatch.delenv(APPEND_PROMPT_ENV, raising=False)
    missing = str(tmp_path / 'deleted-instructions.md')
    for resume, continue_last in (('existing-id', None), (None, 'existing-title')):
        _apply_append_system_prompt(SimpleNamespace(
            append_system_prompt='new sessions only', append_system_prompt_file=missing,
            resume=resume, continue_last=continue_last))
        assert APPEND_PROMPT_ENV not in os.environ
    assert capsys.readouterr().err.count('resumed session keeps') == 2
