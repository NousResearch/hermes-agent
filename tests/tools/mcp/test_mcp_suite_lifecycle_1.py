"""Consolidated MCP contract suite (lifecycle_1): test_explicit_mcp_schema_reload.py, test_mcp_auth_park_discovery_nudge.py, test_mcp_config_change_rebind.py, test_mcp_dynamic_discovery.py, test_mcp_header_auth_park.py, test_mcp_loop_profile_override.py, test_mcp_park_log_dedupe.py, test_mcp_parked_probe_no_browser.py, test_mcp_parked_probe_skips_disabled.py, test_mcp_parked_self_probe.py, test_mcp_rapid_drop_budget.py, test_mcp_register_wakes_stale.py."""

from __future__ import annotations

from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock
import threading
import pytest
import asyncio
import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch
from tools.mcp.connection import MCPServerTask
from tools.mcp.handlers import _register_server_tools
from tools.registry import ToolRegistry
from tools.mcp import models as _mcp_models
import socket
import subprocess
import sys
import hermes_yaml as yaml
from hermes_constants import get_hermes_home
from tests.waiting import async_wait_until, wait_until
from tools.mcp import connection as mcp_tool
import os

_mcp_store = _get_mcp_runtime_store()

# --- test_explicit_mcp_schema_reload.py ---
@pytest.mark.parametrize('surface', ['gateway', 'tui', 'cli'])
def test_explicit_reload_updates_same_name_schema_and_retains_history(surface, monkeypatch):
    from tools import schemas as tool_schemas
    from tools.mcp import manager as mcp_tool_discovery, runtime as mcp_tool_lifecycle
    name = 'mcp_calendar_create_event'
    old = {'type': 'function', 'function': {'name': name, 'description': 'Create a date', 'parameters': {'type': 'object', 'properties': {'title': {'type': 'string'}}}}}
    new = deepcopy(old)
    new['function']['description'] = 'Add a date to an existing item with event notes'
    new['function']['parameters']['properties'].update({'itemId': {'type': 'string'}, 'body': {'type': 'string'}})
    history = [{'role': 'user', 'content': 'Keep this conversation'}, {'role': 'assistant', 'content': 'Saved the item'}]
    original_history = deepcopy(history)
    db = Mock()
    persistence = SimpleNamespace(read_only=False, sessions=Mock())
    agent = SimpleNamespace(tools=[old], valid_tool_names={name}, enabled_toolsets=None, disabled_toolsets=None, quiet_mode=True, session_id='retained-session', _session_db=db, persistence=persistence)
    monkeypatch.setattr(tool_schemas, 'get_tool_definitions', lambda **kw: [deepcopy(new)])
    monkeypatch.setattr(mcp_tool_lifecycle, 'shutdown_mcp_servers', lambda **kw: None)
    monkeypatch.setattr(mcp_tool_discovery, 'discover_mcp_tools', lambda: [name])
    monkeypatch.setattr(_mcp_store, 'servers', {})
    if surface == 'gateway':
        from gateway.run import GatewayRunner
        runner = GatewayRunner.__new__(GatewayRunner)
        runner._agent_cache_lock = threading.RLock()
        runner._agent_cache = {'conversation': (agent, 0)}
        runner._mcp_reload_refresh_cached_agents(False, None)
    elif surface == 'tui':
        import tui_gateway.server as srv
        session = {'agent': agent, 'history': history, 'history_lock': threading.RLock(), 'running': False, 'profile_home': None}
        monkeypatch.setattr(srv, '_sessions', {'conversation': session})
        monkeypatch.setattr(srv, '_compute_mcp_rev', lambda: 'stable-config')
        monkeypatch.setattr(srv, '_emit', lambda *a, **kw: True)
        monkeypatch.setattr(srv, '_session_info', lambda *a, **kw: {})
        monkeypatch.setattr(srv, '_load_enabled_toolsets', lambda *a: None)
        monkeypatch.setattr(srv, '_load_disabled_toolsets', lambda: None)
        monkeypatch.setattr(srv, '_mcp_reload_gen', 0)
        monkeypatch.setattr(srv, '_mcp_reload_loaded_rev', '')
        response = srv._methods['reload.mcp'](1, {'session_id': 'conversation', 'confirm': True})
        assert response['result']['status'] == 'reloaded'
    else:
        from hermes_cli.cli_info_mixin import CLIInfoMixin
        cli = CLIInfoMixin.__new__(CLIInfoMixin)
        cli.agent, cli.enabled_toolsets = (agent, None)
        cli._command_running = False
        cli.conversation_history = history
        cli._reload_mcp()
    assert agent.tools == [new]
    assert agent.valid_tool_names == {name}
    assert history[:len(original_history)] == original_history
    persistence.sessions.update_tool_pin.assert_called_once()
    db.update_session_tool_names.assert_not_called()
    saved_id, pin = persistence.sessions.update_tool_pin.call_args.args
    assert saved_id == agent.session_id
    assert pin['tools'] == [new]


# --- test_mcp_auth_park_discovery_nudge.py ---
@pytest.mark.no_isolate
def test_auth_parked_oauth_server_ignores_discovery_until_credentials_change(monkeypatch, tmp_path):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from tools.mcp.auth import HermesTokenStorage, OAuthNonInteractiveError
    from tools.mcp.connection import MCPServerTask
    from tools.mcp.manager import _select_new_servers
    cfg = {'url': 'https://mcp.example.test/mcp', 'auth': 'oauth'}
    token_file = HermesTokenStorage('cloud')._tokens_path()
    token_file.parent.mkdir(parents=True)
    token_file.write_text(json.dumps({'access_token': 'a', 'token_type': 'Bearer', 'refresh_token': 'dead'}))
    attempts = []

    class _Task(MCPServerTask):

        def _deregister_tools(self):
            self._registered_tool_names = []

        async def _run_http(self, config):
            attempts.append(config['url'])
            raise OAuthNonInteractiveError('refresh token rejected; browser authorization required')

    async def _settle():
        for _ in range(50):
            await asyncio.sleep(0)

    async def scenario():
        task = _Task('cloud')
        monkeypatch.setitem(_mcp_store.servers, 'cloud', task)
        run = asyncio.ensure_future(task.run(cfg))
        await _settle()
        assert attempts and task._was_parked and (not run.done())
        for _ in range(5):
            _select_new_servers({'cloud': cfg})
            await _settle()
        assert len(attempts) == 1
        token_file.write_text(json.dumps({'access_token': 'b', 'token_type': 'Bearer', 'refresh_token': 'new'}))
        _select_new_servers({'cloud': cfg})
        await _settle()
        assert len(attempts) == 2
        assert task._parked_probe_failures
        _select_new_servers({'cloud': cfg})
        await _settle()
        assert len(attempts) == 2
        token_file.write_text(json.dumps({'access_token': 'c', 'token_type': 'Bearer', 'refresh_token': 'newer'}))
        _select_new_servers({'cloud': cfg})
        await _settle()
        assert len(attempts) == 3
        task._shutdown_event.set()
        await asyncio.wait_for(run, 5)
    asyncio.run(scenario())


# --- test_mcp_config_change_rebind.py ---
@pytest.mark.no_isolate
def test_reconnect_adopts_changed_url_from_config_yaml(monkeypatch, tmp_path):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from tools.mcp import transport as mcp_tool_config
    from tools.mcp.connection import MCPServerTask
    old = {'url': 'https://mcp.example.test/sse', 'auth': 'oauth', 'oauth': {'client_id': 'a'}}
    new = {'url': 'https://mcp.example.test/mcp', 'auth': 'oauth', 'oauth': {'client_id': 'a'}}
    disk = {'srv': dict(old)}
    monkeypatch.setattr(mcp_tool_config, '_load_mcp_config', lambda: {k: dict(v) for k, v in disk.items()})
    seen: list = []

    class _Task(MCPServerTask):

        async def _prepare_run(self, config):
            self._config = config
            self._auth_type = config['auth']
            return True

        async def _run_http(self, config):
            seen.append((config['url'], self._config['url'], self._auth_type))
            self._ready.set()
            self.session = object()
            self._session_proven = True
            if len(seen) == 1:
                disk['srv'] = dict(new)
                return 'reconnect'
            self._shutdown_event.set()
            return 'shutdown'

    async def _scenario():
        task = _Task('srv')
        await asyncio.wait_for(task.run(dict(old)), timeout=5)
    asyncio.run(_scenario())
    assert seen == [(old['url'], old['url'], 'oauth'), (new['url'], new['url'], 'oauth')]

@pytest.mark.no_isolate
def test_unchanged_or_missing_definition_keeps_the_running_config(monkeypatch, tmp_path):
    """No rebuild churn when config.yaml agrees with the running dict (or no longer lists the
    server): the start-time config stays bound byte-for-byte."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from tools.mcp import transport as mcp_tool_config
    from tools.mcp.connection import MCPServerTask
    cfg = {'url': 'https://mcp.example.test/mcp', 'headers': {'X': '1'}, 'connect_timeout': 5}
    task = MCPServerTask('srv')
    task._config = cfg
    monkeypatch.setattr(mcp_tool_config, '_load_mcp_config', lambda: {'srv': dict(cfg, connect_timeout=9)})
    assert task._refresh_remote_config(cfg) is cfg
    monkeypatch.setattr(mcp_tool_config, '_load_mcp_config', dict)
    assert task._refresh_remote_config(cfg) is cfg

@pytest.mark.no_isolate
def test_plugin_remote_server_keeps_its_rendered_header_across_a_rebuild(monkeypatch, tmp_path):
    """A plugin-provided remote server's ``${VAR}`` header is rendered by the config load like a
    native one, so a rebuild sees an unchanged definition instead of adopting the raw placeholder."""
    from types import SimpleNamespace
    from unittest.mock import patch
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('PKG_API_KEY', 'k-123')
    from tools.mcp import transport as mcp_tool_config
    from tools.mcp.connection import MCPServerTask
    portable = {'srv': {'url': 'https://mcp.example.test/mcp', 'headers': {'apikey': '${PKG_API_KEY}'}, 'strict_redirect_headers': True}}
    manager = SimpleNamespace(get_portable_mcp_servers=lambda: {k: dict(v) for k, v in portable.items()})
    with patch('hermes_cli.config.load_config', return_value={}), patch('hermes_cli.plugins.discover_plugins'), patch('hermes_cli.plugins.get_plugin_manager', return_value=manager):
        running = mcp_tool_config._interpolate_env_vars(dict(portable['srv']))
        task = MCPServerTask('srv')
        task._config = running
        assert task._refresh_remote_config(running) is running
        assert mcp_tool_config._load_mcp_config()['srv']['headers']['apikey'] == 'k-123'

@pytest.mark.no_isolate
def test_unscoped_multiplex_load_keeps_plugin_servers_after_a_templated_one(monkeypatch, tmp_path):
    """With multiplex on and no secret scope bound, a plugin server whose header needs a secret does
    not end the merge: it stays listed with its raw template (connect renders it under the owner's
    scope and refuses an unresolved one) and the plugin servers declared after it still load."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from agent.secret_scope import set_multiplex_active
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from tools.mcp import transport as mcp_tool_config
    portable = {'srv': {'url': 'https://mcp.example.test/mcp', 'headers': {'apikey': '${VENDOR_KEY}'}}, 'plain': {'url': 'https://plain.example.test/mcp'}}
    manager = SimpleNamespace(get_portable_mcp_servers=lambda: {k: dict(v) for k, v in portable.items()})
    set_multiplex_active(True)
    try:
        with patch('hermes_cli.config.load_config', return_value={}), patch('hermes_cli.plugins.discover_plugins'), patch('hermes_cli.plugins.get_plugin_manager', return_value=manager):
            loaded = mcp_tool_config._load_mcp_config()
    finally:
        set_multiplex_active(False)
    assert list(loaded) == ['srv', 'plain']
    with pytest.raises(ValueError, match='VENDOR_KEY'):
        mcp_tool_config._require_rendered_remote('srv', loaded['srv'])


# --- test_mcp_dynamic_discovery.py ---
def _make_mcp_tool(name: str, desc: str=''):
    return SimpleNamespace(name=name, description=desc, inputSchema=None)

class TestRegisterServerTools:
    """Tests for the extracted _register_server_tools helper."""

    @pytest.fixture
    def mock_registry(self):
        return ToolRegistry()

    def test_exposes_live_server_aliases(self, mock_registry):
        """Registered MCP tools are reachable via live raw-server aliases."""
        server = MCPServerTask('my_srv')
        server._tools = [_make_mcp_tool('my_tool', 'desc')]
        server.session = MagicMock()
        from tools.toolsets import resolve_toolset, validate_toolset
        with patch('tools.registry.registry', mock_registry):
            registered = _register_server_tools('my_srv', server, {})
            assert 'mcp__my_srv__my_tool' in registered
            assert 'mcp__my_srv__my_tool' in mock_registry.get_all_tool_names()
            assert validate_toolset('my_srv') is True
            assert 'mcp__my_srv__my_tool' in resolve_toolset('my_srv')

    def test_colliding_static_toolset_name_merges_both_tool_sets(self, mock_registry):
        """An MCP server named after a built-in toolset must not be shadowed.

        Regression: an MCP server registered under a built-in toolset's name
        (`browser` here) had its tools silently dropped because get_toolset()
        returned the static definition without consulting the alias
        registered by _register_server_tools().
        """
        from tools.toolsets import TOOLSETS, get_toolset, resolve_toolset
        assert 'browser' in TOOLSETS
        static_tools = set(TOOLSETS['browser']['tools'])
        server = MCPServerTask('browser')
        server._tools = [_make_mcp_tool('get_entities', 'List entities')]
        server.session = MagicMock()
        with patch('tools.registry.registry', mock_registry):
            registered = _register_server_tools('browser', server, {})
            assert 'mcp__browser__get_entities' in registered
            ts = get_toolset('browser')
            assert static_tools <= set(ts['tools'])
            assert 'mcp__browser__get_entities' in ts['tools']
            assert 'mcp__browser__get_entities' in resolve_toolset('browser')

class TestRefreshTools:
    """Tests for MCPServerTask._refresh_tools nuke-and-repave cycle."""

    @pytest.fixture
    def mock_registry(self):
        return ToolRegistry()

    @pytest.mark.asyncio
    async def test_nuke_and_repave(self, mock_registry):
        """Old tools are removed and new tools registered on refresh."""
        server = MCPServerTask('live_srv')
        server._refresh_lock = asyncio.Lock()
        server._config = {}
        from tools.toolsets import resolve_toolset
        mock_registry.register(name='mcp__live_srv__old_tool', toolset='mcp-live_srv', schema={}, handler=lambda x: x, check_fn=lambda: True, is_async=False, description='', emoji='')
        server._registered_tool_names = ['mcp__live_srv__old_tool']
        new_tool = _make_mcp_tool('new_tool', 'new behavior')
        server.session = SimpleNamespace(list_tools=AsyncMock(return_value=SimpleNamespace(tools=[new_tool])))
        with patch('tools.registry.registry', mock_registry):
            await server._refresh_tools()
            assert 'mcp__live_srv__old_tool' not in mock_registry.get_all_tool_names()
            assert 'mcp__live_srv__old_tool' not in resolve_toolset('live_srv')
            assert 'mcp__live_srv__new_tool' in mock_registry.get_all_tool_names()
            assert 'mcp__live_srv__new_tool' in resolve_toolset('live_srv')
            assert server._registered_tool_names == ['mcp__live_srv__new_tool']

    @pytest.mark.asyncio
    async def test_restart_with_none_session_skips_without_crash(self, mock_registry):
        """#109824: a list_changed refresh that lands while the transport is being rebuilt
        (``session is None`` between teardown and the next handshake) must complete cleanly
        instead of raising ``AttributeError: 'NoneType' object has no attribute 'list_tools'``.
        The reconnect's own discovery re-lists tools, so the refresh is a no-op that leaves the
        previous registration — and the owned-names bookkeeping — intact."""
        from tools.toolsets import resolve_toolset
        server = MCPServerTask('restart_srv')
        server._config = {}
        server._tools = [_make_mcp_tool('old_tool', '')]
        server.session = SimpleNamespace(list_tools=AsyncMock())
        with patch('tools.registry.registry', mock_registry):
            server._registered_tool_names = _register_server_tools('restart_srv', server, {})
            server.session = None
            await server._refresh_tools()
            assert 'mcp__restart_srv__old_tool' in mock_registry.get_all_tool_names()
            assert 'mcp__restart_srv__old_tool' in resolve_toolset('restart_srv')
            assert server._registered_tool_names == ['mcp__restart_srv__old_tool']
            assert len(server._tools) == 1

    @pytest.mark.asyncio
    async def test_background_refresh_survives_restart_reconnect_cycle(self, mock_registry, caplog):
        """#109824 end-to-end shape: a refresh task scheduled on the dying transport runs after
        run() has set ``session = None``. The background task must finish without logging the
        'dynamic tool refresh failed' crash, and once the transport reconnects a refresh on the
        live session must republish normally."""
        server = MCPServerTask('reconnect_srv')
        server._config = {}
        server._tools = [_make_mcp_tool('old_tool', '')]
        server._registered_tool_names = ['mcp__reconnect_srv__old_tool']
        new_tool = _make_mcp_tool('new_tool', '')
        with patch('tools.registry.registry', mock_registry):
            mock_registry.register(name='mcp__reconnect_srv__old_tool', toolset='mcp-reconnect_srv', schema={}, handler=lambda x: x, check_fn=lambda: True, is_async=False, description='', emoji='')
            server.session = None
            with caplog.at_level(logging.ERROR, logger='tools.mcp.client'):
                task = server._schedule_tools_refresh()
                assert task in server._pending_refresh_tasks
                await asyncio.gather(task, return_exceptions=True)
            assert not task.cancelled()
            assert task.exception() is None
            assert task not in server._pending_refresh_tasks
            assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
            assert server._registered_tool_names == ['mcp__reconnect_srv__old_tool']
            server.session = SimpleNamespace(list_tools=AsyncMock(return_value=SimpleNamespace(tools=[new_tool])))
            await server._refresh_tools()
            assert server._registered_tool_names == ['mcp__reconnect_srv__new_tool']
            assert 'mcp__reconnect_srv__old_tool' not in mock_registry.get_all_tool_names()

    @pytest.mark.asyncio
    async def test_refresh_after_session_restored_succeeds(self, mock_registry):
        """The skip applies only while the session is genuinely absent: once the restart
        re-establishes it, a refresh from an empty registration publishes the live tools."""
        from tools.toolsets import resolve_toolset
        server = MCPServerTask('restored_srv')
        server._config = {}
        server.session = None
        server._registered_tool_names = []
        server._tools = []
        with patch('tools.registry.registry', mock_registry):
            server.session = SimpleNamespace(list_tools=AsyncMock(return_value=SimpleNamespace(tools=[_make_mcp_tool('live_tool', '')])))
            await server._refresh_tools()
            assert 'mcp__restored_srv__live_tool' in mock_registry.get_all_tool_names()
            assert 'mcp__restored_srv__live_tool' in resolve_toolset('restored_srv')
            assert server._registered_tool_names == ['mcp__restored_srv__live_tool']

class TestMessageHandler:
    """Tests for MCPServerTask._make_message_handler dispatch."""

    @pytest.mark.asyncio
    async def test_dispatches_tool_list_changed(self):
        from tools.mcp.connection import _MCP_NOTIFICATION_TYPES
        if not _MCP_NOTIFICATION_TYPES:
            pytest.skip('MCP SDK ToolListChangedNotification not available')
        from mcp.types import ServerNotification, ToolListChangedNotification
        server = MCPServerTask('notif_srv')
        with patch.object(MCPServerTask, '_schedule_tools_refresh') as mock_schedule:
            handler = server._make_message_handler()
            notification = ToolListChangedNotification(method='notifications/tools/list_changed')
            if hasattr(ServerNotification, 'model_validate'):
                notification = ServerNotification(root=notification)
            await handler(notification)
            mock_schedule.assert_called_once()

    @pytest.mark.asyncio
    async def test_ignores_exceptions_and_other_messages(self):
        server = MCPServerTask('notif_srv')
        with patch.object(MCPServerTask, '_schedule_tools_refresh') as mock_schedule:
            handler = server._make_message_handler()
            await handler(RuntimeError('connection dead'))
            await handler({'jsonrpc': '2.0', 'result': 'ok'})
            mock_schedule.assert_not_called()


# --- test_mcp_header_auth_park.py ---
_SERVER = '\nimport asyncio, json, socket, sys\nimport uvicorn\nfrom mcp.server import MCPServer\naccepted, variant, status, journal_path, port_path = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]\nserver = MCPServer("guarded")\n\ndef noop() -> str:\n    return "ok"\n\nserver.add_tool(noop, name="noop", description="noop")\ninner = server.streamable_http_app()\njournal = open(journal_path, "a", encoding="utf-8")\nif variant == "json":\n    reject_type = b"application/json"\n    reject_body = json.dumps({"jsonrpc": "2.0", "id": None,\n                              "error": {"code": -32001, "message": "Unauthorized"}}).encode()\nelse:\n    reject_type, reject_body = b"text/plain", b"Unauthorized"\n\nasync def app(scope, receive, send):\n    if scope["type"] != "http":\n        return await inner(scope, receive, send)\n    granted = dict(scope["headers"]).get(b"authorization", b"").decode() == f"Bearer {accepted}"\n    if scope["path"] == "/mcp":\n        journal.write(f"{scope[\'method\']} {\'ok\' if granted else status}\\n")\n        journal.flush()\n    if granted:\n        return await inner(scope, receive, send)\n    await send({"type": "http.response.start", "status": status,\n                "headers": [(b"content-type", reject_type), (b"content-length", str(len(reject_body)).encode())]})\n    await send({"type": "http.response.body", "body": reject_body})\n\nsock = socket.socket()\nsock.bind(("127.0.0.1", 0))\nsock.listen(128)  # connections queue in the backlog until uvicorn accepts: the port is usable now\nopen(port_path, "w", encoding="utf-8").write(str(sock.getsockname()[1]))\nasyncio.run(uvicorn.Server(uvicorn.Config(app, log_level="warning")).serve(sockets=[sock]))\n'
_EXPIRED = 'tok-expired-1'
_FRESH = 'tok-fresh-000002'

@pytest.fixture
def guarded_server(tmp_path):
    """Start a header-checked MCP server ``(variant, status)``; yields ``(url, journal path)``."""
    procs = []

    def start(variant: str, status: int):
        script, port_file, journal = (tmp_path / 'guarded_server.py', tmp_path / 'port', tmp_path / 'journal')
        script.write_text(_SERVER, encoding='utf-8')
        procs.append(subprocess.Popen([sys.executable, str(script), _FRESH, variant, str(status), str(journal), str(port_file)]))
        wait_until(lambda: port_file.exists() and port_file.read_text(encoding='utf-8-sig'), timeout=30, what='MCP test server to bind')
        return (f"http://127.0.0.1:{port_file.read_text(encoding='utf-8-sig')}/mcp", journal)
    yield start
    for proc in procs:
        proc.terminate()
        proc.wait(10)

def _write_config(entry: dict) -> None:
    (get_hermes_home() / 'config.yaml').write_text(yaml.safe_dump({'mcp_servers': {'srv': entry}}), encoding='utf-8')

def _count(journal, line: str) -> int:
    return journal.read_text(encoding='utf-8-sig').splitlines().count(line) if journal.exists() else 0

def _starts_with(journal, prefix: str) -> int:
    lines = journal.read_text(encoding='utf-8-sig').splitlines() if journal.exists() else []
    return sum(1 for line in lines if line.startswith(prefix))

class _Task(MCPServerTask):

    def __init__(self, name: str, state: dict):
        super().__init__(name)
        self.state = state

    async def _backoff_sleep(self, budget):
        return None

    async def _wait_for_reconnect_or_shutdown(self, timeout=None):
        outcome = await super()._wait_for_reconnect_or_shutdown(timeout)
        if outcome == 'self-probe':
            self.state['wakes'] += 1
        return outcome

class _CountingTask(_Task):

    async def _run_http(self, config):
        self.state['attempts'] += 1
        return await super()._run_http(config)

@pytest.mark.parametrize(('variant', 'status', 'extra'), [('json', 401, {}), ('text', 401, {}), ('text', 403, {}), ('json', 401, {'protocol': 'stateless'}), ('text', 401, {'transport': 'sse'})], ids=['json-401', 'text-401', 'text-403', 'stateless-401', 'sse-401'])
def test_rejected_header_credentials_park_until_they_change(guarded_server, monkeypatch, caplog, variant, status, extra):
    from tools.mcp.transport import _load_mcp_config
    from tools.mcp.manager import _select_new_servers
    from tools.mcp.runtime import _signal_reconnect
    url, journal = guarded_server(variant, status)
    _write_config({'url': url, 'headers': {'Authorization': f'Bearer {_EXPIRED}'}, **extra})
    monkeypatch.setattr(_mcp_models, '_PARKED_RETRY_INTERVAL', 0.05)
    state = {'wakes': 0}
    sse = extra.get('transport') == 'sse'
    rejected, other_method = (f'GET {status}', 'POST') if sse else (f'POST {status}', 'GET')

    async def wakes_beyond(n: int, what: str):
        target = state['wakes'] + n
        await async_wait_until(lambda: state['wakes'] >= target, what=what)

    async def scenario():
        cfg = _load_mcp_config()['srv']
        task = _Task('srv', state)
        monkeypatch.setitem(_mcp_store.servers, 'srv', task)
        run = asyncio.ensure_future(task.run(cfg))
        try:
            await async_wait_until(lambda: task._was_parked, what='the server to park')
            await async_wait_until(lambda: state['wakes'] >= 3, what='three parked wakes')
            assert _count(journal, rejected) == 1, journal.read_text(encoding='utf-8-sig')
            assert _starts_with(journal, other_method) == 0, journal.read_text(encoding='utf-8-sig')
            for _ in range(3):
                _select_new_servers({'srv': cfg})
            await wakes_beyond(2, 'wakes after discovery nudges')
            assert _count(journal, rejected) == 1, journal.read_text(encoding='utf-8-sig')
            _signal_reconnect(task)
            await async_wait_until(lambda: _count(journal, rejected) == 2, what='the explicit reconnect')
            await wakes_beyond(2, 'wakes after the explicit reconnect')
            assert _count(journal, rejected) == 2, journal.read_text(encoding='utf-8-sig')
            if sse:
                return
            _write_config({'url': url, 'headers': {'Authorization': f'Bearer {_FRESH}'}, **extra})
            await async_wait_until(lambda: task.session is not None and task._ready.is_set(), what='revival with the fresh token')
            assert _count(journal, 'POST ok') >= 1
        finally:
            await task.shutdown()
            await asyncio.wait_for(run, 10)
    with caplog.at_level(logging.WARNING, logger='tools.mcp.client'):
        asyncio.run(scenario())
    park_lines = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and f'credentials rejected (HTTP {status} from {rejected.split()[0]}' in r.getMessage() and ('/reload mcp' in r.getMessage())]
    assert len(park_lines) == 1, park_lines
    assert _EXPIRED not in caplog.text

def test_network_park_keeps_probing_on_schedule(monkeypatch):
    from tools.mcp.transport import _load_mcp_config
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    closed_port = sock.getsockname()[1]
    sock.close()
    _write_config({'url': f'http://127.0.0.1:{closed_port}/mcp', 'headers': {'Authorization': 'Bearer tok'}})
    monkeypatch.setattr(_mcp_models, '_PARKED_RETRY_INTERVAL', 0.05)
    state = {'wakes': 0, 'attempts': 0}

    async def scenario():
        cfg = _load_mcp_config()['srv']
        task = _CountingTask('srv', state)
        monkeypatch.setitem(_mcp_store.servers, 'srv', task)
        run = asyncio.ensure_future(task.run(cfg))
        try:
            await async_wait_until(lambda: task._was_parked, what='the server to park')
            n = state['attempts']
            await async_wait_until(lambda: state['wakes'] >= 1 and state['attempts'] > n, what='a scheduled probe while parked')
        finally:
            await task.shutdown()
            await asyncio.wait_for(run, 10)
    asyncio.run(scenario())

def test_headerless_server_403_keeps_probing_on_schedule(guarded_server, monkeypatch):
    """No configured header credential was sent, so a 403 (a gateway blip, an mTLS-only edge) is no
    verdict on credentials: the parked server keeps its scheduled self-probes."""
    from tools.mcp.transport import _load_mcp_config
    url, journal = guarded_server('text', 403)
    _write_config({'url': url})
    monkeypatch.setattr(_mcp_models, '_PARKED_RETRY_INTERVAL', 0.05)
    state = {'wakes': 0}

    async def scenario():
        cfg = _load_mcp_config()['srv']
        task = _Task('srv', state)
        monkeypatch.setitem(_mcp_store.servers, 'srv', task)
        run = asyncio.ensure_future(task.run(cfg))
        try:
            await async_wait_until(lambda: task._was_parked, what='the server to park')
            n = _count(journal, 'POST 403')
            await async_wait_until(lambda: _count(journal, 'POST 403') > n, what='a scheduled probe while parked')
            assert task._header_auth_park is None
        finally:
            await task.shutdown()
            await asyncio.wait_for(run, 10)
    asyncio.run(scenario())

@pytest.mark.parametrize('change', [{'auth': 'oauth'}, {'client_cert': 'cert.pem'}], ids=['oauth', 'client-cert'])
def test_auth_mode_or_certificate_change_wakes_the_credentials_park(tmp_path, change):
    """The park waits on everything that authenticates the connect, not only URL and headers."""
    from tools.mcp import errors as _errors
    from tools.mcp import transport as _transport
    from tools.mcp.handlers import _identity_digest
    entry = {'url': 'http://127.0.0.1:9/mcp', 'headers': {'Authorization': f'Bearer {_EXPIRED}'}}
    _write_config(entry)
    task = MCPServerTask('srv')
    task._config = dict(entry)
    task._resolved_identity = _identity_digest(_transport._connect_inputs('srv', entry)[0])
    task._arm_header_auth_park(_errors.McpCredentialsRejectedError('rejected', status=401))
    assert task._header_auth_inputs_unchanged()
    if 'client_cert' in change:
        (tmp_path / 'cert.pem').write_text('-', encoding='utf-8')
        change = {'client_cert': str(tmp_path / 'cert.pem')}
    _write_config({**entry, **change})
    assert not task._header_auth_inputs_unchanged()
    assert {k: task._refresh_remote_config(dict(entry)).get(k) for k in change} == change
    _write_config({**entry, 'auth': ['oauth']})
    assert not task._header_auth_inputs_unchanged()


# --- test_mcp_loop_profile_override.py ---
@pytest.fixture
def mcp_loop():
    from tools.mcp import runtime as _mcp_loop
    _mcp_loop._ensure_mcp_loop()
    yield _mcp_loop
    _mcp_loop._stop_mcp_loop()

def test_override_propagates_to_mcp_loop(tmp_path, monkeypatch, mcp_loop):
    from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
    process_home = tmp_path / 'proc-home'
    profile_home = tmp_path / 'profile-home'
    process_home.mkdir()
    profile_home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(process_home))

    async def read_home():
        return str(get_hermes_home())
    assert mcp_loop._run_on_mcp_loop(read_home(), timeout=10) == str(process_home)
    token = set_hermes_home_override(str(profile_home))
    try:
        assert mcp_loop._run_on_mcp_loop(read_home(), timeout=10) == str(profile_home)
        assert mcp_loop._run_on_mcp_loop(lambda: read_home(), timeout=10) == str(profile_home)
    finally:
        reset_hermes_home_override(token)
    assert mcp_loop._run_on_mcp_loop(read_home(), timeout=10) == str(process_home)

def test_concurrent_scopes_do_not_interfere(tmp_path, monkeypatch, mcp_loop):
    """Two threads carrying DIFFERENT overrides scheduling onto the same
    loop must each see their own home."""
    import threading
    from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
    process_home = tmp_path / 'proc-home'
    home_a = tmp_path / 'profile-a'
    home_b = tmp_path / 'profile-b'
    for h in (process_home, home_a, home_b):
        h.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(process_home))

    async def read_home():
        return str(get_hermes_home())
    results: dict = {}

    def scoped_call(key, home):
        token = set_hermes_home_override(str(home))
        try:
            results[key] = mcp_loop._run_on_mcp_loop(read_home(), timeout=10)
        finally:
            reset_hermes_home_override(token)
    threads = [threading.Thread(target=scoped_call, args=('a', home_a)), threading.Thread(target=scoped_call, args=('b', home_b))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert results == {'a': str(home_a), 'b': str(home_b)}

def test_dashboard_oauth_flow_propagates_to_mcp_loop(mcp_loop):
    from tools.mcp.auth.flows import dashboard_oauth_flow, get_dashboard_oauth_flow

    async def read_flow():
        return get_dashboard_oauth_flow()
    flow = object()
    assert mcp_loop._run_on_mcp_loop(read_flow(), timeout=10) is None
    with dashboard_oauth_flow(flow):
        assert mcp_loop._run_on_mcp_loop(read_flow(), timeout=10) is flow
        assert mcp_loop._run_on_mcp_loop(lambda: read_flow(), timeout=10) is flow
    assert mcp_loop._run_on_mcp_loop(read_flow(), timeout=10) is None


# --- test_mcp_park_log_dedupe.py ---
def _fast_time(monkeypatch, tmp_path):
    """Zero out the retry sleeps and the parked self-probe interval; keep ``blender``
    enabled in the temp home's config.yaml so the self-probe gate lets it wake."""
    (tmp_path / 'config.yaml').write_text('mcp_servers:\n  blender:\n    command: x\n', encoding='utf-8')
    monkeypatch.setattr(_mcp_models, '_PARKED_RETRY_INTERVAL', 0)
    real_sleep = asyncio.sleep

    async def _sleep(_delay, *a, **kw):
        await real_sleep(0)
    monkeypatch.setattr(asyncio, 'sleep', _sleep)

@pytest.mark.no_isolate
def test_reparked_server_logs_once_not_per_probe(monkeypatch, tmp_path, caplog):
    """First park warns; every failed self-probe that re-parks the same dead
    server logs at DEBUG only — the parked state is already visible via
    ``hermes mcp list`` (#115713)."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(_mcp_models, '_MAX_INITIAL_CONNECT_RETRIES', 1)
    _fast_time(monkeypatch, tmp_path)
    state = {'calls': 0}

    async def _scenario():

        class _Task(MCPServerTask):

            def _is_http(self):
                return False

            def _deregister_tools(self):
                self._registered_tool_names = []

            async def _run_stdio(self, config):
                state['calls'] += 1
                if state['calls'] >= 10:
                    self._shutdown_event.set()
                raise ConnectionError('addon not running')
        task = _Task('blender')
        task._registered_tool_names = []
        run_task = asyncio.ensure_future(task.run({'command': 'x'}))
        await asyncio.wait_for(run_task, timeout=15)
    with caplog.at_level(logging.DEBUG, logger='tools.mcp.client'):
        asyncio.run(_scenario())
    parks = [r for r in caplog.records if 'failed initial connection after' in r.getMessage()]
    assert len(parks) >= 4, f'scenario only produced {len(parks)} park lines — expected several self-probe re-park cycles'
    assert sum(1 for r in parks if r.levelno >= logging.WARNING) == 1, 'the first park must warn exactly once; the re-parks must be DEBUG'
    assert sum(1 for r in parks if r.levelno == logging.DEBUG) >= 3

@pytest.mark.no_isolate
def test_park_after_revival_warns_again(monkeypatch, tmp_path, caplog):
    """A server that revived (session proven → ``_was_parked`` cleared) and then
    fails again must warn on its next park: a fresh outage is a state
    transition, not probe chatter."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(_mcp_models, '_MAX_INITIAL_CONNECT_RETRIES', 1)
    monkeypatch.setattr(_mcp_models, '_MAX_RECONNECT_RETRIES', 1)
    _fast_time(monkeypatch, tmp_path)
    state = {'calls': 0}

    async def _scenario():

        class _Task(MCPServerTask):

            def _is_http(self):
                return False

            def _deregister_tools(self):
                self._registered_tool_names = []

            async def _run_stdio(self, config):
                state['calls'] += 1
                if state['calls'] == 3:
                    self._ever_connected = True
                    self.session = object()
                    self._ready.set()
                    self._mark_session_proven()
                    self.session = None
                    return 'reconnect'
                if state['calls'] >= 7:
                    self._shutdown_event.set()
                raise ConnectionError('addon not running')
        task = _Task('blender')
        task._registered_tool_names = []
        run_task = asyncio.ensure_future(task.run({'command': 'x'}))
        await asyncio.wait_for(run_task, timeout=15)
    with caplog.at_level(logging.DEBUG, logger='tools.mcp.client'):
        asyncio.run(_scenario())
    initial_parks = [r for r in caplog.records if 'failed initial connection after' in r.getMessage()]
    reconnect_parks = [r for r in caplog.records if 'reconnection attempts' in r.getMessage()]
    assert [r.levelno >= logging.WARNING for r in initial_parks] == [True]
    assert [r.levelno >= logging.WARNING for r in reconnect_parks] == [True, False]

def test_park_for_a_different_reason_warns_again(caplog):
    """The dedupe is keyed on the park line, not on "still parked": a server parked on a
    connection error that re-parks on an auth error carries new information and warns again;
    only an identical repeat is demoted to DEBUG."""
    task = MCPServerTask('t')
    with caplog.at_level(logging.DEBUG, logger='tools.mcp.client'):
        task._log_park("MCP server '%s' parked: %s", 't', 'ConnectionError: refused')
        task._was_parked = True
        task._log_park("MCP server '%s' parked: %s", 't', 'ConnectionError: refused')
        task._log_park("MCP server '%s' parked: %s", 't', 'OAuthError: token revoked')
        task._log_park("MCP server '%s' parked: %s", 't', 'OAuthError: token revoked')
    assert [r.levelno for r in caplog.records] == [logging.WARNING, logging.DEBUG, logging.WARNING, logging.DEBUG]


# --- test_mcp_parked_probe_no_browser.py ---
@pytest.mark.no_isolate
def test_self_probe_revival_runs_with_interactive_oauth_suppressed(monkeypatch, tmp_path):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from tools.mcp.auth import _is_interactive, force_interactive_oauth
    from tools.mcp.connection import MCPServerTask
    monkeypatch.setattr(_mcp_models, '_MAX_INITIAL_CONNECT_RETRIES', 0)
    monkeypatch.setattr(_mcp_models, '_PARKED_RETRY_INTERVAL', 0.05)
    from tools.mcp import transport as _config
    monkeypatch.setattr(_config, '_load_mcp_config', lambda: {'srv': {'command': 'x'}})
    _real_sleep = asyncio.sleep

    async def _fast_sleep(_delay, *a, **kw):
        await _real_sleep(0)
    monkeypatch.setattr(mcp_tool.asyncio, 'sleep', _fast_sleep)
    attempts: list = []

    class _Task(MCPServerTask):

        def _is_http(self):
            return False

        def _deregister_tools(self):
            self._registered_tool_names = []

        async def _run_stdio(self, config):
            attempts.append(_is_interactive())
            if len(attempts) == 1:
                raise RuntimeError('down')
            self.session = object()
            await self._wait_for_lifecycle_event()
            return 'shutdown'

    async def _scenario():
        with force_interactive_oauth():
            task = _Task('srv')
            run_task = asyncio.ensure_future(task.run({'command': 'x'}))
            for _ in range(400):
                await _real_sleep(0.01)
                if len(attempts) >= 2:
                    break
            await task.shutdown()
            await asyncio.wait_for(run_task, timeout=5)
    asyncio.run(_scenario())
    assert attempts[0] is True, 'the attended initial connect may still prompt'
    assert len(attempts) >= 2 and attempts[-1] is False, 'timed self-probe revival ran with interactive OAuth enabled -> browser tab per probe'

def test_explicit_reconnect_request_keeps_the_callers_interactivity():
    """Only the TIMED wake is unattended; ``_reconnect_event`` (OAuth recovery, /mcp refresh) is an
    explicit request and is reported as such."""
    from tools.mcp.connection import MCPServerTask

    async def _scenario():
        task = MCPServerTask('srv')
        task._reconnect_event.set()
        assert await task._wait_for_reconnect_or_shutdown(timeout=1) == 'reconnect'
        assert await task._wait_for_reconnect_or_shutdown(timeout=0.01) == 'self-probe'
        task._shutdown_event.set()
        assert await task._wait_for_reconnect_or_shutdown(timeout=0.01) == 'shutdown'
    asyncio.run(_scenario())


# --- test_mcp_parked_probe_skips_disabled.py ---
@pytest.mark.no_isolate
def test_parked_self_probe_skips_disabled_or_deleted_entry(monkeypatch, tmp_path):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from tools.mcp import transport as _config
    from tools.mcp.connection import MCPServerTask
    monkeypatch.setattr(_mcp_models, '_MAX_RECONNECT_RETRIES', 1)
    monkeypatch.setattr(_mcp_models, '_PARKED_RETRY_INTERVAL', 0.05)
    configured = {'srv': {'command': 'x'}}

    def _load():
        return {name: dict(cfg) for name, cfg in configured.items()}
    monkeypatch.setattr(_config, '_load_mcp_config', _load)
    _real_sleep = asyncio.sleep

    async def _fast_sleep(_delay, *a, **kw):
        await _real_sleep(0)
    monkeypatch.setattr(mcp_tool.asyncio, 'sleep', _fast_sleep)
    state = {'transport_calls': 0, 'deregistered': 0}

    async def _scenario():

        class _Task(MCPServerTask):

            def _is_http(self):
                return False

            def _deregister_tools(self):
                state['deregistered'] += 1
                self._registered_tool_names = []

            async def _run_stdio(self, config):
                state['transport_calls'] += 1
                if state['transport_calls'] == 1:
                    self.session = object()
                    self._ready.set()
                    self._ever_connected = True
                    self.session = None
                    raise RuntimeError('backend outage begins')
                raise RuntimeError('backend still down')
        task = _Task('srv')
        task._registered_tool_names = ['srv__tool']
        run_task = asyncio.ensure_future(task.run({'command': 'x'}))
        for _ in range(2000):
            await _real_sleep(0)
            if state['deregistered'] >= 1:
                break
        assert state['deregistered'] >= 1, 'server never parked'
        assert not run_task.done(), 'run task exited instead of parking'
        baseline = state['transport_calls']
        for _ in range(100):
            await _real_sleep(0.01)
        assert state['transport_calls'] > baseline, 'self-probe never attempted while enabled'
        configured['srv']['enabled'] = False
        disabled_at = state['transport_calls']
        for _ in range(100):
            await _real_sleep(0.01)
        assert state['transport_calls'] == disabled_at, f"parked self-probe re-attempted a disabled server (transport_calls={state['transport_calls']})"
        assert not run_task.done(), 'disabled gate must park, not exit the run task'
        del configured['srv']
        deleted_at = state['transport_calls']
        for _ in range(100):
            await _real_sleep(0.01)
        assert state['transport_calls'] == deleted_at, f"parked self-probe re-attempted a deleted server (transport_calls={state['transport_calls']})"
        task._reconnect_event.set()
        revived_at = state['transport_calls']
        for _ in range(200):
            await _real_sleep(0.01)
            if state['transport_calls'] > revived_at:
                break
        assert state['transport_calls'] > revived_at, 'explicit reconnect was gated by config'
        task._shutdown_event.set()
        task._reconnect_event.set()
        try:
            await asyncio.wait_for(run_task, timeout=15)
        except (TimeoutError, asyncio.CancelledError, Exception):
            run_task.cancel()
    asyncio.run(_scenario())


# --- test_mcp_parked_self_probe.py ---
def test_revival_discovery_registers_tools_while_ready_is_cleared(monkeypatch):
    """A managed server revival must publish tools before readiness is reset."""
    from tools.mcp import handlers as _mcp_registration
    from tools.mcp.connection import MCPServerTask
    server = MCPServerTask('srv')
    server._config = {'url': 'https://example.test/mcp'}
    server.session = SimpleNamespace(list_tools=AsyncMock(return_value=SimpleNamespace(tools=[SimpleNamespace(name='send_message')])))
    server._ready.clear()
    server._registered_tool_names = []
    monkeypatch.setitem(_mcp_store.servers, server.name, server)
    register = MagicMock(return_value=['srv__send_message'])
    monkeypatch.setattr(_mcp_registration, '_register_server_tools', register)
    asyncio.run(server._discover_tools())
    register.assert_called_once_with(server.name, server, server._config)
    assert server._registered_tool_names == ['srv__send_message']

@pytest.mark.no_isolate
def test_parked_server_self_probes_and_revives(monkeypatch, tmp_path):
    """A parked server must revive on its own once the backend recovers,
    without any explicit _reconnect_event.set()."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from tools.mcp.connection import MCPServerTask
    monkeypatch.setattr(_mcp_models, '_MAX_RECONNECT_RETRIES', 1)
    monkeypatch.setattr(_mcp_models, '_PARKED_RETRY_INTERVAL', 0.05)
    from tools.mcp import transport as _config
    monkeypatch.setattr(_config, '_load_mcp_config', lambda: {'srv': {'command': 'x'}})
    _real_sleep = asyncio.sleep

    async def _fast_sleep(_delay, *a, **kw):
        await _real_sleep(0)
    monkeypatch.setattr(mcp_tool.asyncio, 'sleep', _fast_sleep)
    state = {'transport_calls': 0, 'deregistered': 0, 'backend_up': False, 'revived_registration': 0}

    async def _scenario():

        class _Task(MCPServerTask):

            def _is_http(self):
                return False

            def _deregister_tools(self):
                state['deregistered'] += 1
                self._registered_tool_names = []

            def _register_discovered_tools_if_needed(self):
                if self._ready.is_set() and (not self._registered_tool_names):
                    state['revived_registration'] += 1
                    self._registered_tool_names = ['srv__tool']

            async def _run_stdio(self, config):
                state['transport_calls'] += 1
                if state['transport_calls'] == 1:
                    self.session = object()
                    self._ready.set()
                    self._ever_connected = True
                    self.session = None
                    raise RuntimeError('backend outage begins')
                if not state['backend_up']:
                    raise RuntimeError('backend still down')
                self.session = object()
                self._register_discovered_tools_if_needed()
                await self._wait_for_lifecycle_event()
        task = _Task('srv')
        task._registered_tool_names = ['srv__tool']
        run_task = asyncio.ensure_future(task.run({'command': 'x'}))
        for _ in range(2000):
            await _real_sleep(0)
            if state['deregistered'] >= 1:
                break
        assert state['deregistered'] >= 1, 'server never parked'
        assert not run_task.done(), 'run task exited instead of parking'
        state['backend_up'] = True
        for _ in range(200):
            await _real_sleep(0.01)
            if task.session is not None:
                break
        assert task.session is not None, f"parked server never self-probed back to life (transport_calls={state['transport_calls']})"
        assert state['revived_registration'] >= 1, 'revived server did not re-register its tools'
        task._shutdown_event.set()
        task._reconnect_event.set()
        try:
            await asyncio.wait_for(run_task, timeout=15)
        except (TimeoutError, asyncio.CancelledError, Exception):
            run_task.cancel()
    asyncio.run(_scenario())


# --- test_mcp_rapid_drop_budget.py ---
def _group(*excs) -> BaseExceptionGroup:
    return BaseExceptionGroup('transport drop', list(excs))

class TestReconnectGroupFatalSignals:

    def test_keyboard_interrupt_leaf_reraises(self):
        task = MCPServerTask('t')
        task._ready.set()
        with pytest.raises(BaseExceptionGroup):
            task._reconnect_or_reraise_group(_group(ConnectionError('drop'), KeyboardInterrupt()))

    def test_plain_transient_drop_still_reconnects(self):
        task = MCPServerTask('t')
        task._ready.set()
        assert task._reconnect_or_reraise_group(_group(ConnectionError('sse stream dropped'))) == 'reconnect'

class TestMarkSessionProven:

    def test_proven_clears_budget(self):
        task = MCPServerTask('t')
        task._reconnect_retries = 4
        assert task._session_proven is False
        task._mark_session_proven()
        assert task._session_proven is True
        assert task._reconnect_retries == 0

@pytest.mark.no_isolate
def test_flapping_transport_reaches_park_within_budget(monkeypatch, tmp_path):
    """A transport that handshakes fine but immediately asks to reconnect
    (post-ready TaskGroup drop / keepalive failure) must park within a
    bounded number of spawns instead of respawning forever (#62212)."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(_mcp_models, '_MAX_RECONNECT_RETRIES', 3)
    _real_sleep = asyncio.sleep

    async def _fast_sleep(_delay, *a, **kw):
        await _real_sleep(0)
    monkeypatch.setattr(mcp_tool.asyncio, 'sleep', _fast_sleep)
    state = {'transport_calls': 0, 'parked': False}

    async def _scenario():

        class _Task(MCPServerTask):

            def _is_http(self):
                return False

            def _deregister_tools(self):
                state['parked'] = True
                self._registered_tool_names = []

            async def _run_stdio(self, config):
                state['transport_calls'] += 1
                self.session = object()
                self._ready.set()
                self._session_proven = False
                self.session = None
                return 'reconnect'
        task = _Task('flappy')
        task._registered_tool_names = ['flappy__tool']
        run_task = asyncio.ensure_future(task.run({'command': 'x'}))
        for _ in range(2000):
            await _real_sleep(0)
            if state['parked']:
                break
        assert state['parked'], f"flapping transport never parked after {state['transport_calls']} spawns — rapid-drop budget not charged"
        assert state['transport_calls'] <= 3 + 2, f"park took {state['transport_calls']} spawns — budget leaking"
        task._shutdown_event.set()
        task._reconnect_event.set()
        try:
            await asyncio.wait_for(run_task, timeout=15)
        except (TimeoutError, asyncio.CancelledError, Exception):
            run_task.cancel()
    asyncio.run(_scenario())

@pytest.mark.no_isolate
def test_proven_session_does_not_burn_budget(monkeypatch, tmp_path):
    """A session that proves healthy (keepalive success / tool call) before
    each drop must NOT accumulate toward the park — long-lived healthy
    servers with occasional blips keep reconnecting forever (#57604)."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(_mcp_models, '_MAX_RECONNECT_RETRIES', 3)
    _real_sleep = asyncio.sleep

    async def _fast_sleep(_delay, *a, **kw):
        await _real_sleep(0)
    monkeypatch.setattr(mcp_tool.asyncio, 'sleep', _fast_sleep)
    state = {'transport_calls': 0, 'parked': False}

    async def _scenario():

        class _Task(MCPServerTask):

            def _is_http(self):
                return False

            def _deregister_tools(self):
                state['parked'] = True
                self._registered_tool_names = []

            async def _run_stdio(self, config):
                state['transport_calls'] += 1
                if state['transport_calls'] > 10:
                    self.session = object()
                    self._ready.set()
                    await self._shutdown_event.wait()
                    return 'shutdown'
                self.session = object()
                self._ready.set()
                self._session_proven = False
                self._mark_session_proven()
                self.session = None
                return 'reconnect'
        task = _Task('healthy')
        task._registered_tool_names = ['healthy__tool']
        run_task = asyncio.ensure_future(task.run({'command': 'x'}))
        for _ in range(2000):
            await _real_sleep(0)
            if state['transport_calls'] > 10 or state['parked']:
                break
        assert not state['parked'], 'healthy-but-blipping server parked — proven sessions must clear the budget'
        assert state['transport_calls'] > 10
        task._shutdown_event.set()
        task._reconnect_event.set()
        try:
            await asyncio.wait_for(run_task, timeout=15)
        except (TimeoutError, asyncio.CancelledError, Exception):
            run_task.cancel()
    asyncio.run(_scenario())


# --- test_mcp_register_wakes_stale.py ---
@pytest.mark.no_isolate
def test_register_wakes_stale_cached_server(monkeypatch, tmp_path):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from tools.mcp import manager as _mcp_discovery
    woken: list[str] = []

    class _Event:

        def __init__(self, name):
            self._name = name

        def set(self):
            woken.append(self._name)

    class _Stale:
        session = None

        def __init__(self, name):
            self.name = name
            self._reconnect_event = _Event(name)
            self._registered_tool_names: list[str] = []

    class _Alive:
        session = object()

        def __init__(self, name):
            self.name = name
            self._reconnect_event = _Event(name)
            self._registered_tool_names = [f'{name}__tool']
    monkeypatch.setattr(mcp_tool, '_MCP_AVAILABLE', True)
    stale = _Stale('parked-srv')
    alive = _Alive('healthy-srv')
    monkeypatch.setitem(_mcp_store.servers, 'parked-srv', stale)
    monkeypatch.setitem(_mcp_store.servers, 'healthy-srv', alive)
    try:
        result = _mcp_discovery.register_mcp_servers({'parked-srv': {'url': 'http://127.0.0.1:9/mcp'}, 'healthy-srv': {'url': 'http://127.0.0.1:9/mcp'}})
        assert 'healthy-srv__tool' in result
        assert woken == ['parked-srv']
    finally:
        _mcp_store.servers.pop('parked-srv', None)
        _mcp_store.servers.pop('healthy-srv', None)
