"""The Desktop and Webapp folder picker (``session.mutate``, ``workspace``) for a plugin terminal backend.

The folder is checked on the gateway machine. A chat whose commands run somewhere else must not get it as
its working directory. A plugin that declares it runs on this machine is moved as before, and a chat whose own
folder is gone can still be brought back, without the new folder reaching its terminal.
"""
import asyncio
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import terminal_env_registry
from agent.terminal_env_provider import TerminalEnvironmentProvider
from tests.fixtures.storage_read import session_row
from tests.gateway import test_session_resume_config_refresh as refresh
from tests.gateway.test_desktop_project_move_edges import _chat, _closed, _move
from tests.gateway.test_session_resume_config_refresh import _call, _connect, _owner_authority, _policy

_TERMINAL_HOME = '/srv/agent'


class _Provider(TerminalEnvironmentProvider):
    def is_available(self):
        return True

    def create_environment(self, **kwargs):
        raise NotImplementedError


def _provider(name, remote, container):
    return type('_P', (_Provider,), {'name': name, 'is_remote': remote, 'is_container': container})()


@pytest.fixture(autouse=True)
def _registry():
    terminal_env_registry._reset_for_tests()
    terminal_env_registry.register_provider(_provider('faraway', True, False))
    terminal_env_registry.register_provider(_provider('boxed', False, True))
    terminal_env_registry.register_provider(_provider('hostrunner', False, False))
    yield
    terminal_env_registry._reset_for_tests()


async def _chat_on(tmp_path, monkeypatch, backend):
    monkeypatch.setattr(refresh, 'BEFORE', refresh.BEFORE.replace(
        'terminal: {backend: local}', f'terminal: {{backend: {backend}, cwd: {_TERMINAL_HOME}}}'))
    return await _chat(tmp_path, monkeypatch)


def _params(chat, operation, payload):
    row = session_row(chat.store.persistence, chat.sid)
    return dict(session_id=chat.sid, request_id=f"{operation}-{row['runtime_revision']}", operation=operation,
                payload=payload, expected_revision=row['runtime_revision'],
                expected_generation=row['runtime_generation'])


async def _pick(chat, folder):
    return await chat.owner.dispatch({'id': 1, 'method': 'session.mutate',
                                      'params': _params(chat, 'workspace', {'cwd': str(folder)})})


def _folders(chat):
    policy = _policy(chat.authority, chat.sid)
    return policy.cwd, json.loads(policy.terminal_json).get('TERMINAL_CWD')


@pytest.mark.asyncio
@pytest.mark.parametrize('backend', ['faraway', 'boxed', 'notloaded'])
async def test_a_folder_of_this_machine_is_refused(tmp_path, monkeypatch, backend):
    chat = await _chat_on(tmp_path, monkeypatch, backend)
    try:
        before = _folders(chat)
        reply = await _pick(chat, chat.worktree)
        assert 'error' in reply and backend in json.dumps(reply), reply
        assert _folders(chat) == before == (str(chat.start), _TERMINAL_HOME)
    finally:
        await _closed(chat)


@pytest.mark.asyncio
@pytest.mark.parametrize('backend', ['hostrunner', 'local', 'modal'])
async def test_other_backends_move_as_before(tmp_path, monkeypatch, backend):
    chat = await _chat_on(tmp_path, monkeypatch, backend)
    try:
        assert 'result' in await _pick(chat, chat.worktree)
        assert _folders(chat) == (str(chat.worktree), str(chat.worktree))
    finally:
        await _closed(chat)


@pytest.mark.asyncio
async def test_a_plugin_is_loaded_before_its_backend_is_refused(tmp_path, monkeypatch):
    from hermes_cli import plugins
    chat = await _chat_on(tmp_path, monkeypatch, 'latecomer')
    monkeypatch.setattr(plugins, 'discover_plugins', lambda force=False: terminal_env_registry.register_provider(
        _provider('latecomer', False, False)))
    try:
        assert 'result' in await _pick(chat, chat.worktree)
        assert _folders(chat) == (str(chat.worktree), str(chat.worktree))
    finally:
        await _closed(chat)


@pytest.mark.asyncio
async def test_a_chat_whose_folder_is_gone_comes_back_without_moving_its_terminal(tmp_path, monkeypatch):
    """Move to project is the way out the refused turn names. The new folder stays on the gateway's side, also
    after a restart re-reads the profile's terminal settings."""
    from hermes_cli import projects_db
    chat = await _chat_on(tmp_path, monkeypatch, 'faraway')
    viewer = None
    try:
        home = Path(chat.store.persistence.scope.profile_dir)
        with chat.connect_closing(db_path=home / 'projects.db') as conn:
            project = projects_db.create_project(conn, name='Target', primary_path=str(chat.worktree))
        shutil.rmtree(chat.start)
        await _call(chat.owner, 'session.mutate', **_params(
            chat, 'sidebar', {'project_membership': {'state': 'assigned', 'project_id': project}}))
        assert _folders(chat) == (str(chat.worktree), _TERMINAL_HOME)

        await chat.owner.close()
        chat.store.close_all_db_handles()
        chat.store, chat.authority = await _owner_authority(home)
        chat.owner = viewer = _connect(chat.authority)
        await _call(viewer, 'session.resume', session_id=chat.sid)
        assert _folders(chat) == (str(chat.worktree), _TERMINAL_HOME)
    finally:
        await _closed(chat)


@pytest.mark.asyncio
async def test_a_gone_folder_the_terminal_was_given_is_replaced_by_the_profiles_own(tmp_path, monkeypatch):
    """An earlier build copied the picked folder into the terminal: the recovery takes it out again."""
    chat = await _chat_on(tmp_path, monkeypatch, 'faraway')
    try:
        started = await _call(chat.owner, 'session.create', request_id='explicit', source='gui',
                              cwd=str(chat.start), cwd_explicit=True)
        chat.sid = started['session_id']
        assert _folders(chat) == (str(chat.start), str(chat.start))
        shutil.rmtree(chat.start)
        assert 'result' in await _pick(chat, chat.worktree)
        assert _folders(chat) == (str(chat.worktree), _TERMINAL_HOME)
    finally:
        await _closed(chat)


@pytest.mark.asyncio
async def test_the_project_tool_reports_the_refusal_at_once(tmp_path, monkeypatch):
    """``desktop_project`` must not promise a move that the end of the turn would drop."""
    chat = await _chat_on(tmp_path, monkeypatch, 'faraway')
    try:
        answer = _move(chat, chat.worktree)
        assert answer['moved'] is False and 'faraway' in answer['not_moved_reason'], answer
        assert chat.authority.sessions[chat.sid].pending_workspace is None
    finally:
        await _closed(chat)


_SECRETS = "secrets: {command: {enabled: true, command: 'echo CMDTEST_API_KEY=sk-test'}}\n"


def _needs_a_secret(monkeypatch, name):
    """The profile's one plugin: it registers *name* only when the first load finds its external secret."""
    from agent.secret_scope import get_secret
    from hermes_cli import plugins
    loads = []

    def discover(force=False):
        if not loads and get_secret('CMDTEST_API_KEY') == 'sk-test':
            terminal_env_registry.register_provider(_provider(name, False, False))
        loads.append(1)
    monkeypatch.setattr(plugins, 'discover_plugins', discover)


@pytest.mark.asyncio
@pytest.mark.platforms('posix')
async def test_the_first_plugin_load_has_the_profiles_external_secrets(tmp_path, monkeypatch):
    chat = await _chat_on(tmp_path, monkeypatch, 'vaulted')
    _needs_a_secret(monkeypatch, 'vaulted')
    config = Path(chat.store.persistence.scope.profile_dir) / 'config.yaml'
    config.write_text(config.read_text() + _SECRETS)  # after creating the chat, which would load them already
    chat.authority.runner.config = SimpleNamespace(multiplex_profiles=True)
    try:
        assert 'result' in await _pick(chat, chat.worktree)
        assert _folders(chat) == (str(chat.worktree), str(chat.worktree))
    finally:
        await _closed(chat)


@pytest.mark.asyncio
@pytest.mark.platforms('posix')
@pytest.mark.parametrize('backend,terminal_follows', [
    ('hostrunner', True), ('vaulted', True), ('local', True), ('boxed', False), ('ssh', False), ('modal', False),
    ('daytona', False), ('vercel_sandbox', False), ('docker', False),
    ('docker, docker_mount_cwd_to_workspace: true', True)])
async def test_a_recovered_chat_follows_its_folder_once_the_terminal_runs_here(
        tmp_path, monkeypatch, backend, terminal_follows):
    """The chat got a new folder while its backend ran elsewhere; the profile then switches to *backend*."""
    chat = await _chat_on(tmp_path, monkeypatch, 'faraway')
    viewer = None
    try:
        home = Path(chat.store.persistence.scope.profile_dir)
        shutil.rmtree(chat.start)
        assert 'result' in await _pick(chat, chat.worktree)
        assert _folders(chat) == (str(chat.worktree), _TERMINAL_HOME)

        await chat.owner.close()
        chat.store.close_all_db_handles()
        config = home / 'config.yaml'
        config.write_text(config.read_text().replace('backend: faraway', f'backend: {backend}') + _SECRETS)
        _needs_a_secret(monkeypatch, 'vaulted')
        chat.store, chat.authority = await _owner_authority(home)
        chat.authority.runner.config = SimpleNamespace(multiplex_profiles=True)
        chat.owner = viewer = _connect(chat.authority)
        await _call(viewer, 'session.resume', session_id=chat.sid)
        assert _folders(chat) == (str(chat.worktree), str(chat.worktree) if terminal_follows else _TERMINAL_HOME)
    finally:
        await _closed(chat)


class _Bridge:
    """``GatewayClient.rpc`` over the real dispatch: a refusal arrives as the client's own error."""

    def __init__(self, connection):
        self.connection, self.events = connection, asyncio.Queue()

    async def rpc(self, method, _timeout=None, **params):
        from hermes_cli.gateway_client import rpc_error
        reply = await self.connection.dispatch({'id': 1, 'method': method, 'params': params})
        if 'error' in reply:
            raise rpc_error(reply['error'])
        return reply['result']


def _editor(chat):
    from acp_adapter.gateway_server import GatewayACPAgent
    agent = GatewayACPAgent()
    agent._home = Path(chat.store.persistence.scope.profile_dir)
    agent._gateway = _Bridge(chat.owner)
    return agent


@pytest.mark.asyncio
@pytest.mark.parametrize('verb', ['load_session', 'resume_session', 'fork_session'])
@pytest.mark.parametrize('backend', ['faraway', 'hostrunner'])
async def test_an_editor_in_another_folder_opens_the_chat(tmp_path, monkeypatch, backend, verb):
    """The chat keeps its folder when its terminal runs elsewhere, and follows the editor when it does not."""
    chat = await _chat_on(tmp_path, monkeypatch, backend)
    try:
        agent = _editor(chat)
        opened = await getattr(agent, verb)(cwd=str(chat.worktree), session_id=chat.sid, mcp_servers=[])
        sid = opened.session_id if verb == 'fork_session' else chat.sid
        assert sid in agent._snapshots and not agent._mutations.pending
        assert _policy(chat.authority, sid).cwd == str(chat.start if backend == 'faraway' else chat.worktree)
    finally:
        await _closed(chat)


@pytest.mark.asyncio
async def test_an_editors_missing_folder_is_still_refused(tmp_path, monkeypatch):
    from hermes_cli.gateway_client import GatewayRPCError
    chat = await _chat_on(tmp_path, monkeypatch, 'hostrunner')
    try:
        with pytest.raises(GatewayRPCError, match='invalid_params'):
            await _editor(chat).load_session(cwd=str(tmp_path / 'gone'), session_id=chat.sid, mcp_servers=[])
    finally:
        await _closed(chat)
