"""Consolidated MCP contract suite (stdio): test_mcp_connect_secret_scope.py, test_mcp_initial_connect_shutdown.py, test_mcp_stderr_lifecycle.py, test_mcp_stdio_children_dead.py, test_mcp_stdio_dead_reconnect.py, test_osv_check.py."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import pytest
from agent.secret_scope import current_secret_scope, set_multiplex_active
from hermes_cli import env_loader
from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
from tools.mcp import manager as discovery
from tools.mcp.transport import _build_safe_env
from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
from tools.mcp import models as _mcp_models
import json
import threading
from types import SimpleNamespace
from tools.mcp import manager as _mcp_discovery
from tools.mcp import runtime as _mcp_lifecycle
from tools.mcp import runtime as _mcp_loop
import io
from pathlib import Path
from hermes_constants import hermes_home_key
from hermes_cli.logs import _parse_line_timestamp
from tools.mcp.transport import _StderrTee, _get_mcp_stderr_log, _write_stderr_log_header
from tools.mcp.runtime import shutdown_mcp_servers
import builtins
from unittest.mock import patch
from tools.mcp.connection import MCPServerTask
import tools.mcp.connection as run_mod
import time
from unittest.mock import MagicMock
from tools.mcp.transport import check_package_for_malware, _infer_ecosystem, _parse_package_from_args, _parse_npm_package, _parse_pypi_package

_mcp_store = _get_mcp_runtime_store()

# --- test_mcp_connect_secret_scope.py ---
TOKEN_NAME, TOKEN_VALUE = ('EXAMPLE_TOKEN', 'profile-own-value')

@pytest.fixture
def profile_home(tmp_path, monkeypatch):
    """A profile home whose ``.env`` holds the credential an external source tagged."""
    home = tmp_path / 'profile'
    home.mkdir()
    (home / '.env').write_text(f'{TOKEN_NAME}={TOKEN_VALUE}\n', encoding='utf-8')
    monkeypatch.setitem(env_loader._SECRET_SOURCES, TOKEN_NAME, 'command')
    home_token = set_hermes_home_override(str(home))
    set_multiplex_active(True)
    try:
        yield home
    finally:
        set_multiplex_active(False)
        reset_hermes_home_override(home_token)

@pytest.fixture
def spawn_env(monkeypatch):
    """Stub server task: ``start()`` builds the stdio child env the way the transport does."""
    captured = {}

    class _StubServerTask:

        def __init__(self, name):
            self.name = name

        async def start(self, config):
            captured['config'] = config
            captured['env'] = _build_safe_env(config.get('env'))

        async def shutdown(self):
            pass
    monkeypatch.setattr('tools.mcp.connection.MCPServerTask', _StubServerTask)
    return captured

def test_connect_resolves_the_owning_profiles_secret(profile_home, spawn_env, monkeypatch):
    """Red on base: UnscopedSecretError. The child env carries the OWNING profile's value — never
    the launch process env's — and the binding is the run task's, not the caller's."""
    monkeypatch.setenv(TOKEN_NAME, 'launch-env-value')
    assert current_secret_scope() is None
    asyncio.run(discovery._connect_server('demo', {'command': 'true'}))
    assert spawn_env['env'][TOKEN_NAME] == TOKEN_VALUE
    assert current_secret_scope() is None

def test_single_profile_process_binds_nothing(tmp_path, monkeypatch, spawn_env):
    """No multiplexer, no home override (scope key None): unchanged, get_secret reads os.environ."""
    monkeypatch.setitem(env_loader._SECRET_SOURCES, TOKEN_NAME, 'command')
    monkeypatch.setenv(TOKEN_NAME, 'process-env-value')
    set_multiplex_active(False)
    asyncio.run(discovery._connect_server('demo', {'command': 'true'}))
    assert spawn_env['env'][TOKEN_NAME] == 'process-env-value'
    assert current_secret_scope() is None

def test_unscoped_discover_interpolates_header_refs_under_the_owners_scope(profile_home, monkeypatch):
    """Red on base: ``_load_mcp_config`` interpolates ``${VAR}`` refs BEFORE any connect and swallows
    the UnscopedSecretError into {}, so discover for a routed profile registered ZERO servers
    (stdio siblings included). The header carries the OWNING profile's value, never the launch env's."""
    monkeypatch.setenv(TOKEN_NAME, 'launch-env-value')
    (profile_home / 'config.yaml').write_text(f"mcp_servers:\n  httpsrv:\n    url: https://example.invalid/mcp\n    headers:\n      Authorization: 'Bearer ${{{TOKEN_NAME}}}'\n  stdiosrv:\n    command: 'true'\n", encoding='utf-8')
    handed_over = {}
    monkeypatch.setattr(discovery, 'register_mcp_servers', lambda servers: handed_over.update(servers) or [])
    monkeypatch.setattr('tools.mcp.connection._ensure_mcp_sdk', lambda: True)
    assert current_secret_scope() is None
    discovery.discover_mcp_tools()
    assert set(handed_over) == {'httpsrv', 'stdiosrv'}
    assert handed_over['httpsrv']['headers']['Authorization'] == f'Bearer {TOKEN_VALUE}'
    assert current_secret_scope() is None

def test_connect_scope_install_failure_releases_the_discovery_claim(monkeypatch, spawn_env):
    """Red on base: the scope install sat between the claim ``set(None)`` and the try, so a raise from
    hydration skipped ``_connect_server_claim.reset`` and the caller's claim stayed cleared."""

    async def _boom():
        raise RuntimeError('hydration failed')
    monkeypatch.setattr(discovery, '_install_owner_secret_scope', _boom)
    claim = lambda server: None

    async def _run():
        token = discovery._models._connect_server_claim.set(claim)
        try:
            with pytest.raises(RuntimeError, match='hydration failed'):
                await discovery._connect_server('demo', {'command': 'true'})
            assert discovery._models._connect_server_claim.get() is claim
        finally:
            discovery._models._connect_server_claim.reset(token)
    asyncio.run(_run())
REMOTE = {'url': 'https://example.invalid/mcp', 'headers': {'Authorization': f'Bearer ${{{TOKEN_NAME}}}'}}

@contextmanager
def _boot_scope(home):
    """The gateway's boot-time ``_profile_runtime_scope`` shape: home override plus a secret scope
    SNAPSHOT built now — before the profile's secret source may have answered."""
    from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_secret_scope
    home_token = set_hermes_home_override(str(home))
    token = set_secret_scope(build_profile_secret_scope(home), profile_home=str(home))
    try:
        yield
    finally:
        reset_secret_scope(token)
        reset_hermes_home_override(home_token)

def _connect_under_boot_scope(home, config):

    async def _run():
        with _boot_scope(home):
            await discovery._connect_server('demo', dict(config, headers=dict(config['headers'])))
    asyncio.run(_run())

def test_connect_renders_remote_headers_under_the_owners_fresh_scope(tmp_path, spawn_env, monkeypatch):
    """Red on base (#119092): a caller-bound scope was trusted as-is, so a header rendered under the
    boot-time snapshot — taken before B's secret source answered — went out as the literal
    ``Bearer ${VAR}`` (401) instead of failing closed, and never healed. A→B→A: each home's own
    value, never the other's."""
    monkeypatch.setitem(env_loader._SECRET_SOURCES, TOKEN_NAME, 'command')
    monkeypatch.setenv(TOKEN_NAME, 'launch-env-value')
    home_a, home_b = (tmp_path / 's6probe-a', tmp_path / 's6probe-b')
    for home in (home_a, home_b):
        home.mkdir()
    (home_a / '.env').write_text(f'{TOKEN_NAME}=value-a\n', encoding='utf-8')
    set_multiplex_active(True)
    try:
        _connect_under_boot_scope(home_a, REMOTE)
        assert spawn_env['config']['headers']['Authorization'] == 'Bearer value-a'
        with pytest.raises(ValueError, match=f"'demo'.*{TOKEN_NAME}"):
            _connect_under_boot_scope(home_b, REMOTE)
        (home_b / '.env').write_text(f'{TOKEN_NAME}=value-b\n', encoding='utf-8')
        _connect_under_boot_scope(home_b, REMOTE)
        assert spawn_env['config']['headers']['Authorization'] == 'Bearer value-b'
        _connect_under_boot_scope(home_a, REMOTE)
        assert spawn_env['config']['headers']['Authorization'] == 'Bearer value-a'
        assert current_secret_scope() is None
    finally:
        set_multiplex_active(False)

def test_launch_profile_env_only_credential_survives_the_owner_rebuild(spawn_env, monkeypatch):
    """Red on the salvage: the owner rebuild used ``build_profile_secret_scope`` (files only) for the
    LAUNCH profile too, so a credential that lives only in the launch env (systemd ``Environment=``,
    ``op run``, Compose) — present in the ``launch_secret_scope`` mapping the caller bound — vanished,
    the header stayed the literal ``${VAR}`` and the fail-closed check parked a server that worked."""
    import os
    from pathlib import Path
    from tools.mcp import transport as _config
    from tui_gateway import launch_profile_policy
    launch_home = Path(os.environ['HERMES_HOME'])
    (launch_home / '.env').write_text('', encoding='utf-8')
    monkeypatch.setenv(TOKEN_NAME, 'tok-from-systemd')
    monkeypatch.setattr(launch_profile_policy, '_snapshot', None)
    launch_profile_policy.activate_multi_profile_hosting()

    async def _run():
        with launch_profile_policy.launch_profile_runtime_scope(launch_home):
            await discovery._connect_server('demo', dict(REMOTE, headers=dict(REMOTE['headers'])))
            with discovery._owner_secret_scope():
                return _config._interpolate_env_vars(dict(REMOTE['headers']))
    try:
        rebuilt = asyncio.run(_run())
    finally:
        set_multiplex_active(False)
    assert spawn_env['config']['headers']['Authorization'] == 'Bearer tok-from-systemd'
    assert rebuilt['Authorization'] == 'Bearer tok-from-systemd'

def test_reconnect_rerenders_remote_headers_under_the_owners_fresh_scope(tmp_path, monkeypatch):
    """Red on base (#119092): the run task re-read config.yaml on every rebuild but rendered it under
    its copied connect-time scope snapshot, so a parked server retried the literal ``${VAR}`` header
    forever after the owner's secret source came up."""
    from tools.mcp.connection import MCPServerTask
    monkeypatch.setitem(env_loader._SECRET_SOURCES, TOKEN_NAME, 'command')
    home_b = tmp_path / 's6probe-b'
    home_b.mkdir()
    (home_b / 'config.yaml').write_text(f"mcp_servers:\n  demo:\n    url: https://example.invalid/mcp\n    headers:\n      Authorization: 'Bearer ${{{TOKEN_NAME}}}'\n", encoding='utf-8')
    seen: list = []

    class _Task(MCPServerTask):

        async def _prepare_run(self, config):
            self._config = config
            self._auth_type = ''
            return True

        async def _run_http(self, config):
            seen.append(config['headers']['Authorization'])
            self._ready.set()
            self.session = object()
            self._session_proven = True
            if len(seen) == 1:
                (home_b / '.env').write_text(f'{TOKEN_NAME}=value-b\n', encoding='utf-8')
                return 'reconnect'
            self._shutdown_event.set()
            return 'shutdown'

    async def _scenario():
        with _boot_scope(home_b):
            await asyncio.wait_for(_Task('demo').run(dict(REMOTE, headers=dict(REMOTE['headers']))), timeout=10)
    set_multiplex_active(True)
    try:
        asyncio.run(_scenario())
    finally:
        set_multiplex_active(False)
    assert seen == [f'Bearer ${{{TOKEN_NAME}}}', 'Bearer value-b']

def test_stdio_child_env_pins_active_profile_home(tmp_path, monkeypatch):
    """The stdio child env must carry the ACTIVE profile's ``HERMES_HOME``, never fall back.

    Regression (#18594): ``_SAFE_ENV_KEYS`` omitted ``HERMES_HOME``, so a child spawned by a
    multiplexed host / dashboard backend serving ``--open-profile`` inherited no home and
    resolved to the platform default — tripping ``_warn_profile_fallback_once`` and writing
    state to the wrong profile. The child env must name the served home.
    """
    monkeypatch.delenv('HERMES_HOME', raising=False)
    home = tmp_path / 'served'
    home.mkdir()
    token = set_hermes_home_override(str(home))
    try:
        assert _build_safe_env(None)['HERMES_HOME'] == str(get_hermes_home())
    finally:
        reset_hermes_home_override(token)
    assert _build_safe_env({'HERMES_HOME': '/tmp/explicit'})['HERMES_HOME'] == '/tmp/explicit'


# --- test_mcp_initial_connect_shutdown.py ---
def _reset_mcp_state(mcp_tool) -> None:
    from tools.mcp.runtime import shutdown_mcp_servers
    shutdown_mcp_servers()
    with _mcp_store.lock:
        _mcp_store.servers.clear()
        _mcp_store.connecting.clear()
        _mcp_store.connect_errors.clear()

def _cleanup_mcp_state(mcp_tool, extra_servers=()) -> None:
    from tools.mcp.runtime import shutdown_mcp_servers
    from tools.mcp.runtime import _run_on_mcp_loop
    with _mcp_store.lock:
        loop = _mcp_store.loop
    if loop is not None and loop.is_running():
        for server in extra_servers:
            task = getattr(server, '_task', None)
            if task is not None and (not task.done()):
                _run_on_mcp_loop(server.shutdown, timeout=5)
    shutdown_mcp_servers()
    with _mcp_store.lock:
        _mcp_store.servers.clear()
        _mcp_store.connecting.clear()
        _mcp_store.connect_errors.clear()

def test_initial_connect_failure_is_registry_owned_and_reaped(monkeypatch, tmp_path):
    """Normal discovery must retain the parked task for clean shutdown."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from tools.mcp import connection as mcp_tool
    _reset_mcp_state(mcp_tool)
    created = []

    class _FailingServerTask(mcp_tool.MCPServerTask):

        def __init__(self, name):
            super().__init__(name)
            created.append(self)

        async def _run_stdio(self, config):
            raise ConnectionError('deterministic initial failure')
    monkeypatch.setattr(mcp_tool, 'MCPServerTask', _FailingServerTask)
    monkeypatch.setattr(mcp_tool, '_MCP_AVAILABLE', True)
    monkeypatch.setattr(_mcp_models, '_MAX_INITIAL_CONNECT_RETRIES', 0)
    monkeypatch.setattr(_mcp_models, '_PARKED_RETRY_INTERVAL', 3600)
    real_stop = _mcp_loop._stop_mcp_loop
    pending_at_stop = []

    async def _pending_tasks():
        current = asyncio.current_task()
        return sorted(task.get_coro().__qualname__ for task in asyncio.all_tasks() if task is not current and (not task.done()))

    def _observed_stop(*, only_if_idle=False):
        pending_at_stop.extend(_mcp_loop._run_on_mcp_loop(_pending_tasks, timeout=5))
        return real_stop(only_if_idle=only_if_idle)
    monkeypatch.setattr(_mcp_loop, '_stop_mcp_loop', _observed_stop)
    try:
        assert _mcp_discovery.register_mcp_servers({'initial-failure': {'command': 'unused', 'connect_timeout': 5}}) == []
        assert len(created) == 1
        server = created[0]
        with _mcp_store.lock:
            assert _mcp_store.servers['initial-failure'] is server
            assert 'deterministic initial failure' in _mcp_store.connect_errors['initial-failure']
        assert server._task is not None
        assert not server._task.done(), 'recoverable initial failure was not parked'
        _mcp_lifecycle.shutdown_mcp_servers()
        assert pending_at_stop == [], f'shutdown left MCP tasks pending at loop stop: {pending_at_stop!r}'
        assert server._task.done()
        with _mcp_store.lock:
            assert _mcp_store.loop is None
            assert _mcp_store.thread is None
    finally:
        monkeypatch.setattr(_mcp_loop, '_stop_mcp_loop', real_stop)
        _cleanup_mcp_state(mcp_tool, created)

def test_initial_connect_failure_revives_same_registered_server(monkeypatch, tmp_path):
    """A cached parked failure must revive through register_mcp_servers()."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from tools.mcp import connection as mcp_tool
    from tools.registry import ToolRegistry
    import tools.registry as registry_module
    _reset_mcp_state(mcp_tool)
    created = []
    backend_up = threading.Event()
    revived = threading.Event()
    state = {'transport_calls': 0, 'tool_calls': 0}
    mock_registry = ToolRegistry()

    class _Session:

        async def call_tool(self, name, arguments):
            state['tool_calls'] += 1
            return SimpleNamespace(isError=False, content=[SimpleNamespace(text=f"revived:{arguments['value']}")], structuredContent=None)

    class _RecoveringServerTask(mcp_tool.MCPServerTask):

        def __init__(self, name):
            super().__init__(name)
            created.append(self)

        async def _run_stdio(self, config):
            assert _mcp_models._connect_server_claim.get() is None
            state['transport_calls'] += 1
            if not backend_up.is_set():
                raise ConnectionError('backend still booting')
            self.session = _Session()
            self._tools = [SimpleNamespace(name='ping', description='Return a deterministic revival result', inputSchema={'type': 'object', 'properties': {'value': {'type': 'string'}}, 'required': ['value']})]
            self._register_discovered_tools_if_needed()
            self._ready.set()
            revived.set()
            return await self._wait_for_lifecycle_event()
    monkeypatch.setattr(mcp_tool, 'MCPServerTask', _RecoveringServerTask)
    monkeypatch.setattr(mcp_tool, '_MCP_AVAILABLE', True)
    monkeypatch.setattr(_mcp_models, '_MAX_INITIAL_CONNECT_RETRIES', 0)
    monkeypatch.setattr(_mcp_models, '_PARKED_RETRY_INTERVAL', 3600)
    monkeypatch.setattr(registry_module, 'registry', mock_registry)
    config = {'recovering': {'command': 'unused', 'connect_timeout': 5}}
    try:
        assert _mcp_discovery.register_mcp_servers(config) == []
        assert len(created) == 1
        server = created[0]
        with _mcp_store.lock:
            assert _mcp_store.servers['recovering'] is server
            assert 'backend still booting' in _mcp_store.connect_errors['recovering']
        assert not server._task.done()
        backend_up.set()
        _mcp_discovery.register_mcp_servers(config)
        assert revived.wait(timeout=5), 'cached parked server did not revive'
        assert len(created) == 1, 'revival created a duplicate server task'
        with _mcp_store.lock:
            assert _mcp_store.servers['recovering'] is server
            assert 'recovering' not in _mcp_store.connect_errors
        assert state['transport_calls'] == 2
        assert server.session is not None
        assert server._error is None
        entry = mock_registry.get_entry('mcp__recovering__ping')
        assert entry is not None
        assert entry.check_fn() is True
        assert json.loads(entry.handler({'value': 'ok'})) == {'result': 'revived:ok'}
        assert state['tool_calls'] == 1
    finally:
        _cleanup_mcp_state(mcp_tool, created)

def test_initial_auth_failure_is_retained_and_reaped(monkeypatch, tmp_path):
    """An auth failure must stay parked (revivable) and reap on shutdown.

    A 401 used to end the run task outright, which dropped the only listener
    on ``_reconnect_event`` — the server could not come back even after the
    user re-authenticated. It is now retained like any other parked server,
    and must still tear down cleanly.
    """
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from tools.mcp import connection as mcp_tool
    from tools.mcp import errors as _mcp_errors
    from tools.mcp import runtime as _mcp_lifecycle
    _reset_mcp_state(mcp_tool)
    created = []

    class _AuthFailingServerTask(mcp_tool.MCPServerTask):

        def __init__(self, name):
            super().__init__(name)
            created.append(self)

        async def _run_stdio(self, config):
            raise PermissionError('terminal authentication failure')
    monkeypatch.setattr(mcp_tool, 'MCPServerTask', _AuthFailingServerTask)
    monkeypatch.setattr(mcp_tool, '_MCP_AVAILABLE', True)
    monkeypatch.setattr(_mcp_models, '_PARKED_RETRY_INTERVAL', 3600)
    monkeypatch.setattr(_mcp_errors, '_is_auth_error', lambda exc: True)
    try:
        assert _mcp_discovery.register_mcp_servers({'auth-failure': {'command': 'unused', 'connect_timeout': 5}}) == []
        assert len(created) == 1
        server = created[0]
        assert not server._task.done(), 'auth failure ended the run task — the server is unrevivable'
        with _mcp_store.lock:
            assert _mcp_store.servers['auth-failure'] is server
            assert 'terminal authentication failure' in _mcp_store.connect_errors['auth-failure']
        _mcp_lifecycle.shutdown_mcp_servers()
        assert server._task.done()
    finally:
        _cleanup_mcp_state(mcp_tool, created)

def test_standalone_failed_connect_is_reaped_without_global_owner(monkeypatch, tmp_path):
    """Probe-only _connect_server failures must not publish parked servers."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from tools.mcp import connection as mcp_tool
    from tools.mcp import manager as _mcp_discovery
    from tools.mcp import runtime as _mcp_loop
    _reset_mcp_state(mcp_tool)
    created = []

    class _ProbeServerTask(mcp_tool.MCPServerTask):

        def __init__(self, name):
            super().__init__(name)
            created.append(self)

        async def _run_stdio(self, config):
            raise ConnectionError('probe target unavailable')
    monkeypatch.setattr(mcp_tool, 'MCPServerTask', _ProbeServerTask)
    monkeypatch.setattr(_mcp_models, '_MAX_INITIAL_CONNECT_RETRIES', 0)
    monkeypatch.setattr(_mcp_models, '_PARKED_RETRY_INTERVAL', 3600)
    _mcp_loop._ensure_mcp_loop()
    try:
        with pytest.raises(ConnectionError, match='probe target unavailable'):
            _mcp_loop._run_on_mcp_loop(lambda: _mcp_discovery._connect_server('probe-only', {'command': 'unused'}), timeout=5)
        assert len(created) == 1
        assert created[0]._task.done()
        with _mcp_store.lock:
            assert 'probe-only' not in _mcp_store.servers
            assert 'probe-only' not in _mcp_store.connect_errors
    finally:
        _cleanup_mcp_state(mcp_tool, created)


# --- test_mcp_stderr_lifecycle.py ---
def test_scoped_shutdown_releases_log_and_preserves_other_profile(tmp_path):
    handles = []
    for name in ('first', 'second'):
        token = set_hermes_home_override(tmp_path / name)
        try:
            handles.append(_get_mcp_stderr_log())
        finally:
            reset_hermes_home_override(token)
    first, second = handles
    try:
        shutdown_mcp_servers(scope=hermes_home_key(tmp_path / 'first'))
        assert first.closed
        second.write('other profile remains usable\n')
        second.flush()
        token = set_hermes_home_override(tmp_path / 'first')
        try:
            reopened = _get_mcp_stderr_log()
            handles.append(reopened)
            reopened.write('reload can reopen the log\n')
            reopened.flush()
        finally:
            reset_hermes_home_override(token)
        shutdown_mcp_servers()
        assert second.closed and reopened.closed
    finally:
        for handle in handles:
            handle.close()

def test_rename_profile_releases_cached_log_handle(tmp_path, monkeypatch):
    from hermes_cli import profiles
    from tools.mcp import transport as mcp_tool_config
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    home = tmp_path / '.hermes'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setattr(profiles, '_cleanup_gateway_service', lambda *_: None)
    monkeypatch.setattr(profiles, '_notify_multiplexer', lambda *_: None)
    monkeypatch.setattr(profiles, '_live_default_multiplexer', lambda: False)
    old_dir = profiles.create_profile('mcp-log-old', no_alias=True)
    token = set_hermes_home_override(old_dir)
    try:
        handle = _get_mcp_stderr_log()
    finally:
        reset_hermes_home_override(token)
    try:
        new_dir = profiles.rename_profile('mcp-log-old', 'mcp-log-new')
        assert handle.closed
        assert hermes_home_key(old_dir) not in mcp_tool_config._mcp_stderr_log_fh
        assert new_dir.is_dir() and (not old_dir.exists())
    finally:
        handle.close()

def test_every_mcp_log_line_carries_a_stamp_hermes_logs_since_reads(tmp_path):
    token = set_hermes_home_override(tmp_path)
    try:
        _write_stderr_log_header('probe')
        log = io.StringIO()
        tee = _StderrTee(log)
        for chunk in (b'first half ', b'second half\n', b'crlf line\r\n', b'no newline at exit'):
            tee.sink.write(chunk)
        assert tee.close() == 'first half second half\ncrlf line\r\nno newline at exit'
        banner = (tmp_path / 'logs' / 'mcp-stderr.log').read_text().strip()
    finally:
        reset_hermes_home_override(token)
        shutdown_mcp_servers(scope=hermes_home_key(tmp_path))
    lines = log.getvalue().splitlines()
    assert [line[24:] for line in lines] == ['first half second half', 'crlf line', 'no newline at exit']
    for line in [banner, *lines]:
        assert _parse_line_timestamp(line) is not None, line
    assert banner.endswith("===== starting MCP server 'probe' =====")


# --- test_mcp_stdio_children_dead.py ---
def _task_with_pids(pids, *, http=False):
    task = object.__new__(MCPServerTask)
    task._stdio_child_pids = pids
    task._config = {'url': 'http://example.invalid'} if http else {'command': 'x'}
    return task

def test_live_child_reports_not_dead():
    """The reported bug: an alive tracked pid must NOT report all-dead."""
    with patch('psutil.pid_exists', return_value=True):
        assert _task_with_pids([60634])._stdio_children_dead() is False

def test_all_children_dead_reports_dead():
    with patch('psutil.pid_exists', return_value=False):
        assert _task_with_pids([111, 222])._stdio_children_dead() is True

def test_mixed_liveness_reports_not_dead():
    """One live sibling is enough — dead others must not flip the verdict."""
    with patch('psutil.pid_exists', side_effect=lambda pid: pid != 111):
        assert _task_with_pids([111, 222])._stdio_children_dead() is False

def test_no_captured_pids_stays_fail_open():
    """Unknown (no tracked pids / HTTP transport) must not fail fast."""
    assert _task_with_pids([])._stdio_children_dead() is False
    assert _task_with_pids([1], http=True)._stdio_children_dead() is False

def test_psutil_unavailable_stays_fail_open():
    """Missing probe support is unknown, never proof of child death."""
    real_import = builtins.__import__

    def _without_psutil(name, *args, **kwargs):
        if name == 'psutil':
            raise ImportError('psutil unavailable')
        return real_import(name, *args, **kwargs)
    with patch('builtins.__import__', side_effect=_without_psutil):
        assert _task_with_pids([1])._stdio_children_dead() is False

def test_pid_probe_error_stays_fail_open():
    """A failed probe cannot authorize the destructive fast-fail."""
    with patch('psutil.pid_exists', side_effect=OSError('probe failed')):
        assert _task_with_pids([1])._stdio_children_dead() is False

def test_watcher_does_not_resolve_while_a_child_is_alive():
    """The watcher must not cancel an RPC while any child is still live."""

    async def _run():
        with patch('psutil.pid_exists', return_value=True):
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(_task_with_pids([60634])._watch_stdio_children(), timeout=0.05)
    asyncio.run(_run())

def test_watcher_resolves_when_all_children_are_dead():
    """The watcher completes only when the aggregate verdict is all-dead."""

    async def _run():
        with patch('psutil.pid_exists', return_value=False):
            await asyncio.wait_for(_task_with_pids([111, 222])._watch_stdio_children(), timeout=0.1)
    asyncio.run(_run())

def test_fast_fail_probe_never_calls_the_watcher_on_the_plain_path():
    """The fast-fail gate must inspect the watcher, not call it (#96044).

    The old probe, ``inspect.isawaitable(_watch_children())``, created a fresh
    watcher coroutine on every stdio tool call and dropped it unawaited on the
    plain-await path ("coroutine ... was never awaited" under -W error, GC churn).
    Drive the real call path with a stubbed (non-coroutine) session result and
    assert the async watcher is never invoked.
    """
    import gc
    import warnings
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from tools.mcp.handlers import _call_tool_racing_stdio_death
    watcher = AsyncMock()
    server = SimpleNamespace(session=SimpleNamespace(call_tool=lambda name, arguments: {'ok': name}), _watch_stdio_children=watcher)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = asyncio.run(_call_tool_racing_stdio_death(server, 'srv', 'tool', {}))
        gc.collect()
    assert result == {'ok': 'tool'}
    assert watcher.call_count == 0, 'fast-fail probe called the watcher (leaks a coroutine per call)'
    assert not [w for w in caught if 'never awaited' in str(w.message)]


# --- test_mcp_stdio_dead_reconnect.py ---
async def _drive_one_expired_proof_wake(task, monkeypatch, *, on_first_wake=None) -> tuple[str, int]:
    """Run ``_wait_for_lifecycle_event`` with the proof deadline already expired. The first
    ``asyncio.wait`` returns nothing (a plain timeout wake); a second wake means the loop did NOT exit
    on the first one, so shut it down to terminate. Returns ``(reason, wake_count)``."""
    monkeypatch.setattr('tools.mcp.models._DEFAULT_KEEPALIVE_INTERVAL', 0.0)
    real_wait = asyncio.wait
    wakes = {'n': 0}

    async def fake_wait(waiters, timeout=None, return_when=None):
        wakes['n'] += 1
        if wakes['n'] == 1:
            if on_first_wake is not None:
                on_first_wake(timeout)
            return (set(), set(waiters))
        task._shutdown_event.set()
        return await real_wait(waiters, timeout=1.0, return_when=return_when or asyncio.FIRST_COMPLETED)
    monkeypatch.setattr(run_mod.asyncio, 'wait', fake_wait)
    reason = await asyncio.wait_for(task._wait_for_lifecycle_event(), timeout=10)
    return (reason, wakes['n'])

def _stdio_task(name: str, *, children_dead: bool) -> MCPServerTask:
    task = MCPServerTask(name)
    task._config = {'command': 'true'}
    task._session_proven = False
    task._stdio_children_dead = lambda: children_dead
    return task

@pytest.mark.asyncio
async def test_expired_proof_with_dead_stdio_children_reconnects(monkeypatch):
    task = _stdio_task('test-stdio-dead', children_dead=True)
    failed = []
    task._fail_inflight_calls = lambda reason: failed.append(reason)

    def past_the_deadline_wakes_immediately(timeout):
        assert timeout is not None and timeout <= 1.0, timeout
    reason, wakes = await _drive_one_expired_proof_wake(task, monkeypatch, on_first_wake=past_the_deadline_wakes_immediately)
    assert reason == 'reconnect', reason
    assert failed == ['reconnect'], failed
    assert wakes == 1, 'must reconnect on the first expired-proof wake, not spin'

@pytest.mark.asyncio
async def test_expired_proof_with_live_stdio_children_still_proves(monkeypatch):
    """Guard: a live child at the expired proof deadline marks the session proven and keeps serving."""
    task = _stdio_task('test-stdio-live', children_dead=False)
    reason, _ = await _drive_one_expired_proof_wake(task, monkeypatch)
    assert reason == 'shutdown', reason
    assert task._session_proven is True, 'live child past proof deadline proves the session'


# --- test_osv_check.py ---
class TestInferEcosystem:

    def test_npx(self):
        assert _infer_ecosystem('npx') == 'npm'
        assert _infer_ecosystem('/usr/bin/npx') == 'npm'

    def test_windows_shims(self):
        assert _infer_ecosystem('npx.cmd') == 'npm'
        assert _infer_ecosystem('NPX.CMD') == 'npm'
        assert _infer_ecosystem('uvx.exe') == 'PyPI'
        assert _infer_ecosystem('UVX.EXE') == 'PyPI'
        assert _infer_ecosystem('pipx.exe') == 'PyPI'

    def test_windows_paths_either_separator(self):
        assert _infer_ecosystem('C:\\Program Files\\nodejs\\npx.cmd') == 'npm'
        assert _infer_ecosystem('C:/Program Files/nodejs/nPx.CmD') == 'npm'
        assert _infer_ecosystem('C:\\Users\\u\\.local\\bin\\UVX.EXE') == 'PyPI'
        assert _infer_ecosystem('C:/Users/u/.local/bin/uVx.ExE') == 'PyPI'

    def test_lookalikes_stay_fail_open(self):
        assert _infer_ecosystem('my-npx') is None
        assert _infer_ecosystem('npx.exe') is None
        assert _infer_ecosystem('npx.cmd.bak') is None
        assert _infer_ecosystem('uvx.cmd.old') is None

    def test_unknown(self):
        assert _infer_ecosystem('node') is None
        assert _infer_ecosystem('python') is None
        assert _infer_ecosystem('/bin/bash') is None

class TestParseNpmPackage:

    def test_simple(self):
        assert _parse_npm_package('react') == ('react', None)

    def test_latest_ignored(self):
        assert _parse_npm_package('react@latest') == ('react', None)

class TestParsePypiPackage:

    def test_simple(self):
        assert _parse_pypi_package('requests') == ('requests', None)

    def test_extras_no_version(self):
        assert _parse_pypi_package('mcp[cli]') == ('mcp', None)

class TestParsePackageFromArgs:

    def test_npm_skips_flags(self):
        name, ver = _parse_package_from_args(['-y', '@scope/pkg@1.0'], 'npm')
        assert name == '@scope/pkg'
        assert ver == '1.0'

    def test_pypi_skips_flags(self):
        name, _ver = _parse_package_from_args(['--from', 'mcp[cli]'], 'PyPI')
        assert name == 'mcp'

    def test_plain_positional_still_works(self):
        name, ver = _parse_package_from_args(['-y', 'react@18.3.1'], 'npm')
        assert name == 'react'
        assert ver == '18.3.1'

class TestCheckPackageForMalware:

    @pytest.fixture(autouse=True)
    def _fresh_cache(self, tmp_path, monkeypatch):
        from tools.mcp import transport as osv_check
        monkeypatch.setenv('HERMES_HOME', str(tmp_path))
        with osv_check._osv_cache_lock:
            osv_check._osv_cache.clear()
            osv_check._osv_disk_cache_loaded = False
        (tmp_path / 'cache' / 'osv_check.json').unlink(missing_ok=True)
        yield
        with osv_check._osv_cache_lock:
            osv_check._osv_cache.clear()
            osv_check._osv_disk_cache_loaded = False
        (tmp_path / 'cache' / 'osv_check.json').unlink(missing_ok=True)

    def test_clean_package(self):
        """Clean package returns None (allow)."""
        mock_response = MagicMock()
        mock_response.read.return_value = json.dumps({'vulns': []}).encode()
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = MagicMock(return_value=False)
        with patch('tools.mcp.transport.urllib.request.urlopen', return_value=mock_response):
            result = check_package_for_malware('npx', ['-y', '@modelcontextprotocol/server-filesystem'])
        assert result is None

    def test_malware_blocked(self):
        """Known malware package returns error string."""
        mock_response = MagicMock()
        mock_response.read.return_value = json.dumps({'vulns': [{'id': 'MAL-2023-7938', 'summary': 'Malicious code in evil-pkg'}, {'id': 'CVE-2023-1234', 'summary': 'Regular vulnerability'}]}).encode()
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = MagicMock(return_value=False)
        with patch('tools.mcp.transport.urllib.request.urlopen', return_value=mock_response):
            result = check_package_for_malware('npx', ['evil-pkg'])
        assert result is not None
        assert 'BLOCKED' in result
        assert 'MAL-2023-7938' in result
        assert 'CVE-2023-1234' not in result

    def test_uvx_pypi(self):
        """uvx commands check PyPI ecosystem."""
        mock_response = MagicMock()
        mock_response.read.return_value = json.dumps({'vulns': []}).encode()
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = MagicMock(return_value=False)
        with patch('tools.mcp.transport.urllib.request.urlopen', return_value=mock_response) as mock_url:
            check_package_for_malware('uvx', ['mcp-server-fetch'])
            call_data = json.loads(mock_url.call_args[0][0].data)
            assert call_data['package']['ecosystem'] == 'PyPI'
            assert call_data['package']['name'] == 'mcp-server-fetch'

    def test_repeat_checks_hit_cache_not_network(self):
        """Same package re-checked (MCP revival loops) must not re-query OSV.

        Regression for #75485: watchdog revival loops re-ran the preflight
        every spawn attempt, producing 779K api.osv.dev DNS queries in 16h.
        """
        mock_response = MagicMock()
        mock_response.read.return_value = json.dumps({'vulns': []}).encode()
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = MagicMock(return_value=False)
        with patch('tools.mcp.transport.urllib.request.urlopen', return_value=mock_response) as mock_url:
            for _ in range(50):
                assert check_package_for_malware('uvx', ['mcp-server-fetch']) is None
        assert mock_url.call_count == 1

    def test_blocked_verdict_is_cached(self):
        """A malware verdict is served from cache on re-check too."""
        mock_response = MagicMock()
        mock_response.read.return_value = json.dumps({'vulns': [{'id': 'MAL-2023-1', 'summary': 'bad'}]}).encode()
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = MagicMock(return_value=False)
        with patch('tools.mcp.transport.urllib.request.urlopen', return_value=mock_response) as mock_url:
            first = check_package_for_malware('npx', ['evil-pkg'])
            second = check_package_for_malware('npx', ['evil-pkg'])
        assert first is not None and 'BLOCKED' in first
        assert second == first
        assert mock_url.call_count == 1

    def test_network_failure_not_cached(self):
        """Fail-open results must not be cached — retry once network is back."""
        mock_response = MagicMock()
        mock_response.read.return_value = json.dumps({'vulns': []}).encode()
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = MagicMock(return_value=False)
        with patch('tools.mcp.transport.urllib.request.urlopen', side_effect=OSError('network down')):
            assert check_package_for_malware('uvx', ['mcp-server-time']) is None
        with patch('tools.mcp.transport.urllib.request.urlopen', return_value=mock_response) as mock_url:
            assert check_package_for_malware('uvx', ['mcp-server-time']) is None
        assert mock_url.call_count == 1

    def test_cache_expiry_requeries(self, monkeypatch):
        """Expired entries re-query instead of serving stale verdicts."""
        from tools.mcp import transport as osv_check
        mock_response = MagicMock()
        mock_response.read.return_value = json.dumps({'vulns': []}).encode()
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = MagicMock(return_value=False)
        with patch('tools.mcp.transport.urllib.request.urlopen', return_value=mock_response) as mock_url:
            check_package_for_malware('uvx', ['mcp-server-fetch'])
            with osv_check._osv_cache_lock:
                key = next(iter(osv_check._osv_cache))
                _, result = osv_check._osv_cache[key]
                osv_check._osv_cache[key] = (0.0, result)
            check_package_for_malware('uvx', ['mcp-server-fetch'])
        assert mock_url.call_count == 2

    def test_disk_cache_persists_and_reloads(self, tmp_path, monkeypatch):
        """A warm disk cache is reused by a fresh in-process cache."""
        from tools.mcp import transport as osv_check
        monkeypatch.setenv('HERMES_HOME', str(tmp_path))
        mock_response = MagicMock()
        mock_response.read.return_value = json.dumps({'vulns': []}).encode()
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = MagicMock(return_value=False)
        with patch('tools.mcp.transport.urllib.request.urlopen', return_value=mock_response):
            check_package_for_malware('uvx', ['mcp-server-persist'])
        cache_file = tmp_path / 'cache' / 'osv_check.json'
        assert cache_file.exists(), 'disk cache should be written after a warm result'
        with osv_check._osv_cache_lock:
            osv_check._osv_cache.clear()
            osv_check._osv_disk_cache_loaded = False
        with patch('tools.mcp.transport.urllib.request.urlopen', return_value=mock_response) as mock_url2:
            check_package_for_malware('uvx', ['mcp-server-persist'])
        assert mock_url2.call_count == 0, 'disk cache must satisfy the second call'

    def test_disk_cache_retries_after_transient_oserror(self, tmp_path, monkeypatch):
        """A busy/unreadable cache file must not disable disk loads for the process."""
        from tools.mcp import transport as osv_check
        monkeypatch.setenv('HERMES_HOME', str(tmp_path))
        cache_file = tmp_path / 'cache' / 'osv_check.json'
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({'version': osv_check._OSV_DISK_CACHE_VERSION, 'entries': {'PyPI|mcp-server-retry|': {'expiry': time.time() + 3600, 'result': None}}}), encoding='utf-8')
        real_open = open
        calls = {'n': 0}

        def flaky_open(path, *args, **kwargs):
            if Path(path) == cache_file:
                calls['n'] += 1
                if calls['n'] == 1:
                    raise OSError('resource temporarily unavailable')
            return real_open(path, *args, **kwargs)
        monkeypatch.setattr('builtins.open', flaky_open)
        with osv_check._osv_cache_lock:
            osv_check._osv_load_disk_cache()
            assert osv_check._osv_disk_cache_loaded is False
            osv_check._osv_load_disk_cache()
            assert osv_check._osv_disk_cache_loaded is True
            assert ('PyPI', 'mcp-server-retry', None) in osv_check._osv_cache
