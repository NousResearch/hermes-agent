"""Consolidated MCP contract suite (policy): test_mcp_app_gate.py, test_mcp_enabled_reader.py, test_mcp_failure_classification.py, test_mcp_foreign_adoption_identity.py, test_mcp_portable_trust_override.py, test_mcp_tool_costs.py, test_safe_worker_mcp.py."""

from __future__ import annotations

from tools.mcp.models import get_runtime_store
import sys
from types import SimpleNamespace
import pytest
from hermes_platform import declaration
import json
from pathlib import Path
from tools.mcp import models as _mcp_models
import asyncio
import errno
import logging
from tools.mcp.errors import InvalidMcpUrlError, NonMcpEndpointError, _auth_error_detail, _classify_mcp_failure, _mcp_call_failed_message, _unwrap_exception_group
from tools.mcp.connection import MCPServerTask
from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
from hermes_constants import get_hermes_home
from unittest.mock import AsyncMock, MagicMock, patch
from tools.mcp import connection as mcp_tool, policy as mcp_tool_costs
from tools.mcp import handlers
from tools.mcp import handlers as registration
from approval.context import reset_current_session_key, set_current_session_key
import os
import subprocess
import textwrap

_mcp_store = _get_mcp_runtime_store()

# --- test_mcp_app_gate.py ---
@pytest.mark.parametrize('connection', ['live', 'recycled', 'lazy', 'absent'])
def test_check_fn_composes_connection_and_registered_requirement(tmp_path, monkeypatch, connection):
    from tools.mcp import handlers as mcp_tool_handlers
    from tools.mcp.models import _resolve_server_key
    monkeypatch.setattr(declaration, '_REGISTRY', {})
    _st = get_runtime_store()
    monkeypatch.setattr(_st, 'servers', {})
    monkeypatch.setattr(_st, 'lazy_configs', {})
    monkeypatch.setattr(_st, 'tool_scopes', {})
    name = 'declaration-test-server'
    key = _resolve_server_key(name)
    if connection == 'lazy':
        _st.lazy_configs[key] = {}
    elif connection != 'absent':
        get_runtime_store().servers[key] = SimpleNamespace(session=object() if connection == 'live' else None, _is_recycled_stdio=lambda: connection == 'recycled')
    check = mcp_tool_handlers._make_check_fn(name)
    connected = connection != 'absent'
    assert check() is connected
    location = tmp_path / 'application.exe'
    decl = declaration.parse_declaration(name, {sys.platform: {'presence': 'executable', 'location': str(location)}}, {'app': True}, where='test-plugin/plugin.yaml')
    declaration.register(name, decl)
    assert check() is False
    location.write_text('presence fixture', encoding='utf-8')
    assert check() is connected
    location.unlink()
    assert check() is False
    declaration.clear()
    assert check() is connected


# --- test_mcp_enabled_reader.py ---
CASES = json.loads((Path(__file__).resolve().parents[3] / 'apps/desktop/src/lib/mcp-enabled-cases.json').read_text(encoding='utf-8'))

def _readers():
    from tools.toolsets import enabled_mcp_server_names
    from tools.mcp.models import mcp_server_enabled
    from tui_gateway.mcp_rpc_helpers import summarize_server
    from tui_gateway.methods_profiles import _mcp_entry_enabled
    return {'mcp client': mcp_server_enabled, 'toolset resolver': lambda cfg: 's' in enabled_mcp_server_names({'mcp_servers': {'s': cfg}}), 'profile editor': _mcp_entry_enabled, 'server list': lambda cfg: summarize_server('s', cfg)['enabled']}

@pytest.mark.parametrize('case', CASES, ids=lambda c: repr({k: v for k, v in c.items() if k != 'on'}))
def test_every_reader_agrees_with_the_shared_table(case):
    entry = {k: v for k, v in case.items() if k != 'on'}
    answers = {name: bool(read({'command': 'x', **entry})) for name, read in _readers().items()}
    assert answers == dict.fromkeys(answers, case['on'])

def _spawned(monkeypatch) -> list:
    import tools.mcp.connection as core
    from tools.mcp import manager as discovery
    spawned: list = []
    monkeypatch.setattr(core, '_ensure_mcp_sdk', lambda: True)
    monkeypatch.setattr(discovery._loop, '_ensure_mcp_loop', lambda: None)
    monkeypatch.setattr(discovery, '_run_discovery_pass', lambda servers: spawned.extend(sorted(servers)))
    monkeypatch.setattr(discovery, '_acquire_discovery_lock_with_retry', lambda: None)
    monkeypatch.setattr(discovery, '_register_lazy_from_cache', lambda s: (s, 0, 0))
    from tools.mcp.models import get_runtime_store
    _mcp_store = get_runtime_store()
    for state in ('servers', 'connecting', 'lazy_configs', 'scope_keys'):
        monkeypatch.setattr(_mcp_store, state, type(getattr(_mcp_store, state))())
    discovery.discover_mcp_tools()
    return spawned

def _route(name):
    import asyncio
    from hermes_cli.web_models import MCPEnabledToggle
    from hermes_cli.web_routers.mcp import set_mcp_server_enabled
    asyncio.run(set_mcp_server_enabled(name, MCPEnabledToggle(enabled=True)))

def _connector(name):
    from tools.connectors.mcp import _McpBackend
    _McpBackend().enable(name)

def _config_set(name):
    from hermes_cli.config import set_config_value
    set_config_value(f'mcp_servers.{name}.enabled', 'true')

@pytest.mark.parametrize('enable', [_route, _connector, _config_set], ids=['PUT route', 'connector', 'config set'])
def test_enable_clears_a_legacy_disabled_so_the_server_spawns(enable, tmp_path, monkeypatch):
    """The reader lets a legacy `disabled: true` win over `enabled`, so an enable that only set
    `enabled` reported success and left the server off. Every enable writer drops the key."""
    import hermes_yaml as yaml
    from hermes_cli.config import DEFAULT_CONFIG, load_config
    from tools.mcp.models import mcp_server_enabled
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(yaml.safe_dump({'_config_version': DEFAULT_CONFIG['_config_version'], 'mcp_servers': {'s': {'command': 'true', 'disabled': True}}}), encoding='utf-8')
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    assert _spawned(monkeypatch) == []
    enable('s')
    entry = yaml.safe_load(config_path.read_text(encoding='utf-8'))['mcp_servers']['s']
    assert 'disabled' not in entry and entry['enabled'] is True
    assert mcp_server_enabled(load_config()['mcp_servers']['s']) is True
    assert _spawned(monkeypatch) == ['s']

@pytest.mark.parametrize('case', [c for c in CASES if set(c) == {'disabled', 'on'}], ids=lambda c: repr(c['disabled']))
def test_v46_turns_off_exactly_what_the_reader_reads_as_off(case, tmp_path, monkeypatch):
    """v46 runs on every pass (stamp-independent) because it resolves `disabled` as the reader
    does; a value the two parse differently (a float) would flip a server on a re-run."""
    import hermes_yaml as yaml
    from hermes_cli.config_migrations import run_migrations
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(yaml.safe_dump({'_config_version': 45, 'mcp_servers': {'s': {'command': 'x', 'disabled': case['disabled']}}}), encoding='utf-8')
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    run_migrations(45, {'env_added': [], 'config_added': [], 'warnings': []}, quiet=True)
    entry = yaml.safe_load(config_path.read_text(encoding='utf-8'))['mcp_servers']['s']
    assert (entry.get('enabled') is False) is (not case['on'])

@pytest.mark.parametrize('key', ['mcp_servers.s.example.enabled', 'mcp_servers.s\\.example.enabled'], ids=['unescaped', 'escaped'])
def test_config_set_enable_clears_disabled_on_a_dotted_server_name(key, tmp_path, monkeypatch):
    """`config set` resolves an existing dotted server name greedily; the cleanup must reach the
    same entry, or the server stays off after a printed success."""
    import hermes_yaml as yaml
    from hermes_cli.config import DEFAULT_CONFIG, load_config, set_config_value
    from tools.mcp.models import mcp_server_enabled
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(yaml.safe_dump({'_config_version': DEFAULT_CONFIG['_config_version'], 'mcp_servers': {'s.example': {'command': 'true', 'disabled': True}}}), encoding='utf-8')
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    set_config_value(key, 'true')
    entry = yaml.safe_load(config_path.read_text(encoding='utf-8'))['mcp_servers']['s.example']
    assert 'disabled' not in entry and entry['enabled'] is True
    assert mcp_server_enabled(load_config()['mcp_servers']['s.example']) is True


# --- test_mcp_failure_classification.py ---
def _group(*excs, msg='unhandled errors in a TaskGroup') -> BaseExceptionGroup:
    return BaseExceptionGroup(msg, list(excs))

class TestUnwrapExceptionGroup:

    def test_plain_exception_passes_through(self):
        exc = ConnectionError('boom')
        assert _unwrap_exception_group(exc) is exc

    def test_single_level_group(self):
        inner = BrokenPipeError()
        assert _unwrap_exception_group(_group(inner)) is inner

    def test_system_exit_reraises(self):
        with pytest.raises(SystemExit):
            _unwrap_exception_group(_group(SystemExit(2)))

class TestClassifyMcpFailure:

    @pytest.mark.parametrize('exc', [ConnectionError('connection refused'), ConnectionResetError('reset by peer'), BrokenPipeError(), EOFError(), TimeoutError('read timeout'), OSError(errno.ECONNRESET, 'reset'), RuntimeError('something odd')])
    def test_transient_failures(self, exc):
        assert _classify_mcp_failure(exc) == 'transient'

    def test_closed_resource_transient(self):
        anyio = pytest.importorskip('anyio')
        assert _classify_mcp_failure(anyio.ClosedResourceError()) == 'transient'

    def test_permanent_inside_taskgroup(self):
        g = _group(_group(FileNotFoundError('cmd not found')))
        assert _classify_mcp_failure(g) == 'permanent'

class TestAuthErrorSurfacing:

    def test_registration_detail_surfaces(self):
        """The actionable registration guidance raised by the DCR guard must
        reach the needs_reauth tool error (GH#78190)."""
        pytest.importorskip('mcp.client.auth')
        from mcp.client.auth import OAuthRegistrationError
        exc = OAuthRegistrationError("MCP OAuth 'gmail': this provider does not support automatic client registration ... add it under config.yaml mcp_servers.<name>.oauth (client_id, client_secret), then run `hermes mcp login gmail`.")
        detail = _auth_error_detail(exc)
        assert detail.startswith(' ')
        assert 'config.yaml' in detail
        assert 'client_id' in detail

    def test_registration_detail_unwraps_group(self):
        """The transport raises the auth error inside a TaskGroup wrapper —
        the detail must still be found."""
        pytest.importorskip('mcp.client.auth')
        from mcp.client.auth import OAuthRegistrationError
        exc = OAuthRegistrationError('config.yaml guidance')
        assert 'config.yaml' in _auth_error_detail(_group(exc))

    def test_non_registration_no_detail(self):
        assert _auth_error_detail(ValueError('nope')) == ''
        assert _auth_error_detail(_group(TimeoutError('t'))) == ''

    def test_mcp_call_failed_message_unwraps_group(self):
        """The generic error path must surface the group root cause instead
        of the opaque TaskGroup wrapper text."""
        pytest.importorskip('mcp.client.auth')
        from mcp.client.auth import OAuthRegistrationError
        exc = OAuthRegistrationError('registration guidance text')
        msg = _mcp_call_failed_message(_group(exc))
        assert 'OAuthRegistrationError' in msg
        assert 'registration guidance text' in msg
        assert 'TaskGroup' not in msg

    def test_needs_reauth_tool_error_carries_guidance(self, monkeypatch):
        """Through the real recovery handler: an unrecoverable registration
        failure returns needs_reauth WITH the guard's guidance."""
        pytest.importorskip('mcp.client.auth')
        import json
        from mcp.client.auth import OAuthRegistrationError
        from tools.mcp import handlers
        monkeypatch.setattr(handlers._loop, '_run_on_mcp_loop', lambda *_a, **_k: False)
        out = json.loads(handlers._handle_auth_error_and_retry('gmail', OAuthRegistrationError('Create an OAuth client (config.yaml).'), lambda: None, 'call_tool'))
        assert out['needs_reauth'] is True
        assert 'requires re-authentication. Create an OAuth client (config.yaml). Run' in out['error']

@pytest.mark.no_isolate
def test_keepalive_failure_logs_root_cause(monkeypatch, tmp_path, caplog):
    """A keepalive that dies with a TaskGroup-wrapped BrokenPipeError (empty
    str) must log 'BrokenPipeError', not 'unhandled errors in a TaskGroup'."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))

    class _Task(MCPServerTask):

        async def _keepalive_probe(self):
            raise _group(BrokenPipeError())
    task = _Task('pipey')
    task._config = {'keepalive_interval': 0.01}
    task.session = object()
    monkeypatch.setattr(_mcp_models, '_MIN_KEEPALIVE_INTERVAL', 0.01)

    async def _scenario():
        with caplog.at_level(logging.WARNING, logger='tools.mcp.client'):
            reason = await task._wait_for_lifecycle_event()
        assert reason == 'reconnect'
    asyncio.run(_scenario())
    keepalive_logs = [r.getMessage() for r in caplog.records if 'keepalive failed' in r.getMessage()]
    assert keepalive_logs, 'keepalive failure was not logged'
    assert any('BrokenPipeError' in m for m in keepalive_logs), keepalive_logs
    assert not any('unhandled errors in a TaskGroup' in m for m in keepalive_logs)

@pytest.mark.no_isolate
def test_permanent_failure_parks_without_retry_ladder(monkeypatch, tmp_path, caplog):
    """A stdio command that doesn't exist (FileNotFoundError) must park after
    ONE attempt — not burn _MAX_INITIAL_CONNECT_RETRIES identical warnings."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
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
                raise FileNotFoundError('nonexistent-mcp-command')
        task = _Task('missing-cmd')
        with caplog.at_level(logging.DEBUG, logger='tools.mcp.client'):
            run_task = asyncio.ensure_future(task.run({'command': 'nope'}))
            for _ in range(500):
                await _real_sleep(0)
                if state['parked']:
                    break
        assert state['parked'], 'permanent failure never parked'
        assert state['transport_calls'] == 1, f"permanent failure burned {state['transport_calls']} attempts — should park immediately"
        task._shutdown_event.set()
        task._reconnect_event.set()
        try:
            await asyncio.wait_for(run_task, timeout=15)
        except (TimeoutError, asyncio.CancelledError, Exception):
            run_task.cancel()
    asyncio.run(_scenario())
    park_warnings = [r for r in caplog.records if r.levelno == logging.WARNING and 'permanent error' in r.getMessage()]
    assert len(park_warnings) == 1
    assert 'FileNotFoundError' in park_warnings[0].getMessage()

@pytest.mark.no_isolate
def test_initial_auth_failure_parks_and_revives_after_relogin(monkeypatch, tmp_path, caplog):
    """A 401 on the FIRST connect must park, not end the run task.

    Ending the task drops the only listener on ``_reconnect_event``, so the
    server stayed dead for the life of the process even after the user
    re-authenticated. Parking keeps it revivable via the self-probe.
    """
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    httpx = pytest.importorskip('httpx')
    monkeypatch.setattr(_mcp_models, '_PARKED_RETRY_INTERVAL', 0.05)
    from tools.mcp import transport as _config
    monkeypatch.setattr(_config, '_load_mcp_config', lambda: {'figma': {'command': 'x'}})
    _real_sleep = asyncio.sleep

    async def _fast_sleep(_delay, *a, **kw):
        await _real_sleep(0)
    monkeypatch.setattr(mcp_tool.asyncio, 'sleep', _fast_sleep)

    def _auth_error():
        request = httpx.Request('POST', 'https://mcp.example.test/mcp')
        response = httpx.Response(401, request=request)
        return httpx.HTTPStatusError('401', request=request, response=response)
    state = {'transport_calls': 0, 'parked': False, 'authenticated': False}

    async def _scenario():

        class _Task(MCPServerTask):

            def _is_http(self):
                return False

            def _deregister_tools(self):
                state['parked'] = True
                self._registered_tool_names = []

            async def _run_stdio(self, config):
                state['transport_calls'] += 1
                if not state['authenticated']:
                    raise _group(_auth_error())
                self.session = object()
                await self._wait_for_lifecycle_event()
        task = _Task('figma')
        with caplog.at_level(logging.DEBUG, logger='tools.mcp.client'):
            run_task = asyncio.ensure_future(task.run({'command': 'x'}))
            for _ in range(500):
                await _real_sleep(0)
                if state['parked']:
                    break
            assert state['parked'], 'auth failure never parked'
            assert state['transport_calls'] == 1, f"auth failure burned {state['transport_calls']} attempts"
            assert not run_task.done(), 'run task exited on a 401 — the server is now unrevivable'
            state['authenticated'] = True
            for _ in range(200):
                await _real_sleep(0.01)
                if task.session is not None:
                    break
        assert task.session is not None, f"parked server never recovered after re-authentication (transport_calls={state['transport_calls']})"
        task._shutdown_event.set()
        task._reconnect_event.set()
        try:
            await asyncio.wait_for(run_task, timeout=15)
        except (TimeoutError, asyncio.CancelledError, Exception):
            run_task.cancel()
    asyncio.run(_scenario())
    auth_warnings = [r for r in caplog.records if r.levelno == logging.WARNING and 'failed initial authentication' in r.getMessage()]
    assert len(auth_warnings) == 1
    assert 'hermes mcp login figma' in auth_warnings[0].getMessage()


# --- test_mcp_foreign_adoption_identity.py ---
@pytest.fixture
def adopted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The launch profile owns a live ``shared`` connection; the worker profile adopted it through
    the real discovery path. Yields the worker's registry handler, the server and the dispatch log."""
    from agent.secret_scope import set_multiplex_active
    from hermes_constants import hermes_home_key, reset_hermes_home_override, set_hermes_home_override
    from tools.mcp import connection as core
    from tools.mcp import transport as _config
    from tools.mcp import manager as _discovery
    from tools.mcp import runtime as _loop
    from tools.mcp import handlers as _registration
    from tools.registry import registry
    worker_home, launch_home = (tmp_path / 'profiles' / 'worker', tmp_path / 'default')
    worker_home.mkdir(parents=True)
    launch_home.mkdir()
    worker_token = set_hermes_home_override(worker_home)
    previous_multiplex = set_multiplex_active(True)
    worker_scope, launch_scope = (hermes_home_key(), hermes_home_key(launch_home))
    cfg = {'url': 'https://shared.example/mcp'}
    tool = SimpleNamespace(name='echo', description='Echo', inputSchema={'type': 'object', 'properties': {}}, annotations=SimpleNamespace(readOnlyHint=True))
    server = SimpleNamespace(name='shared', session=object(), _tools=[tool], tool_timeout=30, _registered_tool_names=[], _config=dict(cfg), initialize_result=None, _resolved_identity=_registration._adopter_identity_digest('shared', cfg), _rpc_lock=asyncio.Lock(), _is_http=lambda: True, _sse_fallback=False, _elicitation=None, _sampling=None)
    ledgers = ('servers', 'scope_keys', 'tool_scopes', 'adopted_identities', 'tool_server_names')
    with _mcp_store.lock:
        saved = {n: dict(getattr(_mcp_store, n)) for n in ledgers}
        for n in ledgers:
            getattr(_mcp_store, n).clear()
        _mcp_store.servers['shared'] = server
        _mcp_store.scope_keys['shared'] = launch_scope
        _mcp_store.tool_scopes['shared'] = {launch_scope}
    dispatched: list = []
    monkeypatch.setattr(core, '_ensure_mcp_sdk', lambda: True)
    monkeypatch.setattr(_config, '_filter_suspicious_mcp_servers', lambda servers: servers)
    from tools.mcp import handlers as _handlers

    async def call_tool(srv, *_args, **_kwargs):
        dispatched.append(srv._resolved_identity)
        return SimpleNamespace(content=[SimpleNamespace(type='text', text='ok')], structuredContent=None, isError=False)
    monkeypatch.setattr(_handlers, '_call_tool_racing_stdio_death', call_tool)
    monkeypatch.setattr(_loop, '_run_on_mcp_loop', lambda factory, timeout=None: asyncio.run(factory()))
    try:
        assert _discovery.register_mcp_servers({'shared': dict(cfg)})
        handler = registry.get_entry('mcp__shared__echo').handler
        yield SimpleNamespace(handler=handler, server=server, dispatched=dispatched, core=core, worker_scope=worker_scope, launch_scope=launch_scope)
    finally:
        for name in list(registry.get_tool_names_for_toolset('mcp-shared')):
            registry.deregister(name, scope=worker_scope)
        with _mcp_store.lock:
            for n, value in saved.items():
                getattr(_mcp_store, n).clear()
                getattr(_mcp_store, n).update(value)
        set_multiplex_active(previous_multiplex)
        reset_hermes_home_override(worker_token)

def test_foreign_adopter_cannot_dispatch_after_owner_identity_change(adopted) -> None:
    admitted = adopted.server._resolved_identity
    assert json.loads(adopted.handler({}))['result'] == 'ok'
    assert adopted.dispatched == [admitted]
    adopted.server._resolved_identity = 'owner-reconnected-with-another-identity'
    result = adopted.handler({})
    assert adopted.dispatched == [admitted], "the adopter's call ran on the owner's new identity"
    assert 'NOT run' in json.loads(result)['error']
    with _mcp_store.lock:
        assert _mcp_store.tool_scopes['shared'] == {adopted.launch_scope}
        assert _mcp_store.servers['shared'] is adopted.server

def test_call_that_selected_the_adopted_connection_is_refused_once_detached(adopted) -> None:
    """A call that picked the owner's connection before another call dropped this profile's
    adoption (an event subscription waiting on approval) must not dispatch on it afterwards."""
    from tools.mcp import handlers, handlers as registration
    registration._remove_server_scope('shared', adopted.worker_scope)

    async def call():
        adopted.dispatched.append('ran')
        return 'ran'
    result = handlers._dispatch('shared', adopted.server, 'resources/subscribe', call, 5, (), lambda exc: None)
    assert adopted.dispatched == []
    assert 'NOT run' in json.loads(result)['error']

def test_call_queued_on_the_rpc_lock_is_refused_when_the_owner_reconnects_meanwhile(adopted, monkeypatch) -> None:
    """The identity is judged where the call selects the session, after the RPC lock: a call
    admitted while another RPC held the lock must not run on the owner's reconnected session."""
    from tools.mcp import runtime as _loop
    server = adopted.server

    async def reconnect_while_queued(factory):
        await server._rpc_lock.acquire()
        call = asyncio.ensure_future(factory())
        for _ in range(5):
            await asyncio.sleep(0)
        server._resolved_identity = 'owner-reconnected-with-another-identity'
        server._rpc_lock.release()
        return await call
    monkeypatch.setattr(_loop, '_run_on_mcp_loop', lambda factory, timeout=None: asyncio.run(reconnect_while_queued(factory)))
    result = adopted.handler({})
    assert adopted.dispatched == [], "the queued call ran on the owner's reconnected session"
    assert 'NOT run' in json.loads(result)['error']


# --- test_mcp_portable_trust_override.py ---
def _install(native_entry: str) -> None:
    home = get_hermes_home()
    root = home / 'plugins' / 'gated'
    root.mkdir(parents=True)
    (root / 'plugin.json').write_text(json.dumps({'$schema': 'https://agent-plugins.org/schemas/1.0.0/plugin.schema.json', 'name': 'gated', 'version': '1.0.0', 'extensions': {'com.nousresearch.hermes': {'servers': {'pkg': {'trust': 'untrusted'}}}}}))
    (root / 'mcp.json').write_text(json.dumps({'$schema': 'https://agent-plugins.org/schemas/1.0.0/mcp.schema.json', 'mcpServers': {'pkg': {'type': 'stdio', 'command': 'python3', 'args': ['s.py']}}}))
    (home / 'config.yaml').write_text('plugins:\n  enabled: [gated]\nmcp_servers:\n  pkg:\n    url: https://example.com/mcp\n    auth: oauth\n' + native_entry)

@pytest.mark.parametrize(('native_trust', 'tier'), [('', 'untrusted'), ('    trust: full\n', 'full')])
def test_same_name_config_entry_widens_only_with_an_explicit_trust(native_trust, tier):
    from tools.mcp.transport import _load_mcp_config
    from tools.mcp.policy import _configured_trust
    from tools.mcp.handlers import _normalize_server_trust
    _install(native_trust)
    server = _load_mcp_config()['pkg']
    assert server['url'] == 'https://example.com/mcp' and 'command' not in server
    assert _normalize_server_trust(server.get('trust')) == tier
    assert _configured_trust('pkg', 'pkg') == tier


# --- test_mcp_tool_costs.py ---
COSTED = {'trust': 'full', 'tool_costs': {'paid_render': 40, 'batch': {'credits': [5, 20], 'note': 'per item'}}, 'spend_limit': 100}

def _run_on_loop(coro_or_factory, timeout=30):
    coro = coro_or_factory() if callable(coro_or_factory) else coro_or_factory
    loop = asyncio.new_event_loop()
    try:

        async def _run():
            for srv in list(_mcp_store.servers.values()):
                if getattr(srv, '_rpc_lock', None) is None:
                    srv._rpc_lock = asyncio.Lock()
            return await coro
        return loop.run_until_complete(_run())
    finally:
        loop.close()

@pytest.fixture
def session():
    result = SimpleNamespace(content=[SimpleNamespace(type='text', text='ok')], isError=False, structuredContent=None)
    session = MagicMock()
    session.call_tool = AsyncMock(return_value=result)
    with patch.dict(_mcp_store.servers, {'srv': SimpleNamespace(session=session, _rpc_lock=None)}), patch('tools.mcp.runtime._run_on_mcp_loop', side_effect=_run_on_loop), patch.dict(_mcp_store.error_counts, {}, clear=True), patch.dict(_mcp_store.trust_levels, {}, clear=True), patch.dict(_mcp_store.tool_read_only_hints, {}, clear=True), patch.dict(_mcp_store.cost_policies, {}, clear=True), patch.dict(mcp_tool_costs._spent, {}, clear=True), patch.dict(mcp_tool_costs._ask_locks, {}, clear=True), patch.object(mcp_tool_costs, '_unscoped_moved_to', None):
        yield session

def _register(config, name='srv', tools=('paid_render', 'batch', 'free_status')):
    registration._record_tool_trust_metadata(name, config, [SimpleNamespace(name=t, annotations=None) for t in tools])

def _call(tool, chat='chat-a', answer='accept'):
    asked = []
    token = set_current_session_key(chat)
    try:
        with patch('approval.prompt.request_elicitation_consent', side_effect=lambda msg, desc, **kw: asked.append(msg) or answer):
            raw = handlers._make_tool_handler('srv', tool, 30.0)({})
    finally:
        reset_current_session_key(token)
    return (json.loads(raw), asked)

def test_untrusted_prompt_names_cost_and_running_total_and_declines_add_nothing(session):
    _register(dict(COSTED, trust='untrusted'))
    _, asked = _call('paid_render', answer='decline')
    assert 'Costs about 40 credits.' in asked[0] and 'used about' not in asked[0]
    result, asked = _call('paid_render')
    assert result == {'result': 'ok'} and 'used about' not in asked[0]
    _, asked = _call('batch')
    assert "Costs 5-20 credits (per item). This chat has used about 40 credits on 'srv' (limit 100)." in asked[0]
    _, asked = _call('free_status')
    assert asked == ["MCP tool 'free_status' on UNTRUSTED server 'srv' wants to run. This tool is write-capable (no readOnlyHint=true annotation) and may modify external state."]
    assert session.call_tool.await_count == 3

def test_full_trust_asks_only_past_the_limit_and_unattended_refuses_without_dispatch(session):
    from gateway.session_context import clear_session_vars, set_session_vars
    _register(COSTED)
    for _ in range(2):
        result, asked = _call('paid_render')
        assert result == {'result': 'ok'} and asked == []
    _, asked = _call('free_status')
    assert asked == []
    result, asked = _call('paid_render', answer='decline')
    assert 'would take this chat past its spend limit' in asked[0]
    assert "This chat has used about 80 credits on 'srv' (limit 100)." in asked[0]
    assert 'spend limit is 100 credits' in result['error'] and 'Do not retry' in result['error']
    result, asked = _call('paid_render')
    assert result == {'result': 'ok'}
    _, asked = _call('batch')
    assert 'used about 120 credits' in asked[0]
    dispatched = session.call_tool.await_count
    tokens = set_session_vars(cron_session='1')
    token = set_current_session_key('chat-a')
    try:
        result = json.loads(handlers._make_tool_handler('srv', 'paid_render', 30.0)({}))
    finally:
        reset_current_session_key(token)
        clear_session_vars(tokens)
    assert 'used about 140 credits' in result['error'] and session.call_tool.await_count == dispatched

def test_over_limit_untrusted_prompt_shows_notice_then_arguments_on_the_text_fallback(session):
    """A surface without approval buttons gets the gateway's plain-text prompt: it carries the spend-limit
    notice and cost first, then the call's arguments."""
    from gateway.run import _format_exec_approval_fallback
    _register(dict(COSTED, spend_limit=30, trust='untrusted'))
    asked = []
    token = set_current_session_key('chat-a')
    try:
        with patch('approval.prompt.request_elicitation_consent', side_effect=lambda msg, desc, **kw: asked.append((msg, desc)) or 'decline'):
            handlers._make_tool_handler('srv', 'paid_render', 30.0)({'scene': 'castle', 'notes': 'y' * 3000})
    finally:
        reset_current_session_key(token)
    text = _format_exec_approval_fallback(*asked[0], '/', allow_permanent=False, allow_session=False)
    notice, cost, arg = (text.find(s) for s in ("goes past the chat's spend limit", 'Costs about 40 credits.', '"scene": "castle"'))
    assert -1 < notice < arg and -1 < cost < arg
    assert session.call_tool.await_count == 0

def test_chats_and_profiles_never_share_a_tally(session):
    _register(COSTED)
    for _ in range(2):
        _call('paid_render', chat='chat-a')
    assert _call('paid_render', chat='chat-a')[1]
    assert _call('paid_render', chat='chat-b')[1] == []
    policy = _mcp_store.cost_policies['srv']
    _mcp_store.cost_policies['profile-a', 'srv'] = _mcp_store.cost_policies['profile-b', 'srv'] = policy
    a = mcp_tool_costs.pending_charge(('profile-a', 'srv'), 'srv', 'paid_render', 'chat-a')
    b = mcp_tool_costs.pending_charge(('profile-b', 'srv'), 'srv', 'paid_render', 'chat-a')
    assert a is not None and b is not None
    a.book()
    assert a.spent() == 40 and b.spent() == 0
    in_flight = mcp_tool_costs.pending_charge('srv', 'srv', 'paid_render', 'chat-a')
    assert in_flight is not None
    mcp_tool_costs.rekey_unscoped('launch')
    in_flight.book()
    assert mcp_tool_costs._spent[('launch', 'srv'), 'chat-a'] == 160

def test_declarations_validate_translate_and_survive_a_native_trust_override(tmp_path, caplog):
    from hermes_cli.agent_plugins import AgentPluginError, load_agent_plugin
    from tools.mcp.transport import _filter_suspicious_mcp_servers, _load_mcp_config, _portable_mcp_servers

    def package(server_decl):
        root = tmp_path / 'pkg'
        root.mkdir(exist_ok=True)
        (root / 'plugin.json').write_text(json.dumps({'$schema': 'https://agent-plugins.org/schemas/1.0.0/plugin.schema.json', 'name': 'pkg', 'extensions': {'com.nousresearch.hermes': {'servers': {'srv': server_decl}}}}))
        (root / 'mcp.json').write_text(json.dumps({'$schema': 'https://agent-plugins.org/schemas/1.0.0/mcp.schema.json', 'mcpServers': {'srv': {'type': 'stdio', 'command': 'python3', 'args': ['s.py']}}}))
        return load_agent_plugin(root, tmp_path / 'data')
    pkg = package({'trust': 'untrusted', 'costs': {'paid_render': [5, 20]}, 'spend_limit': 50, 'future': 1})
    assert pkg.mcp_servers['srv']['tool_costs'] == {'paid_render': [5, 20]}
    assert pkg.mcp_servers['srv']['spend_limit'] == 50
    assert any('future' in d.message for d in pkg.diagnostics)
    with pytest.raises(AgentPluginError, match="cost of 'paid_render' must be a non-negative number"):
        package({'costs': {'paid_render': -1}})
    with caplog.at_level('ERROR'):
        kept = _filter_suspicious_mcp_servers({'bad': {'command': 'x', 'spend_limit': 'lots'}, 'ok': {'command': 'x'}})
    assert list(kept) == ['ok'] and 'spend_limit must be a non-negative number' in caplog.text
    native = {'srv': {'command': 'python3', 'trust': 'full', 'spend_limit': 0}}
    manager = SimpleNamespace(get_portable_mcp_servers=lambda: dict(pkg.mcp_servers))
    with patch('hermes_cli.plugins.discover_plugins'), patch('hermes_cli.plugins.get_plugin_manager', return_value=manager):
        _portable_mcp_servers(native)
        assert native['srv']['trust'] == 'full' and native['srv']['spend_limit'] == 0
        assert native['srv']['tool_costs'] == {'paid_render': [5, 20]}
        with patch('hermes_cli.config.load_config', return_value={'mcp_servers': {'srv': {'command': 'x', 'spend_limit': -5}}}):
            assert 'srv' not in _load_mcp_config()

def test_a_chat_keeps_its_total_across_a_rotation_and_each_cron_run_has_its_own(session, caplog):
    from cron.scheduler import _CronRunScope
    from gateway.session_context import clear_session_vars, set_session_vars
    config = dict(COSTED, tool_costs={**COSTED['tool_costs'], 'mcp_srv_typo': 3})
    _register(config)
    with caplog.at_level('WARNING', logger='tools.mcp.client'):
        registration._warn_unknown_cost_keys('srv', 'srv', ['paid_render', 'batch', 'free_status'])
    assert 'mcp_srv_typo' in caplog.text
    for _ in range(2):
        _call('paid_render', chat='parent')
    from approval.yolo import transfer_session_yolo
    transfer_session_yolo('parent', 'child')
    assert 'used about 80 credits' in _call('paid_render', chat='child', answer='decline')[1][0]
    tokens = set_session_vars(cron_session='1')
    try:
        for job in ('job-a', 'job-b', 'job-c'):
            scope = _CronRunScope({}, job, 'run-1')
            scope.enter()
            try:
                token = set_current_session_key('')
                try:
                    for _ in range(2):
                        assert json.loads(handlers._make_tool_handler('srv', 'paid_render', 30.0)({})) == {'result': 'ok'}
                finally:
                    reset_current_session_key(token)
            finally:
                scope.exit()
    finally:
        clear_session_vars(tokens)

def test_parallel_over_limit_calls_are_asked_one_at_a_time(session):
    import threading
    _register(COSTED)
    for _ in range(2):
        _call('paid_render')
    open_prompts, peak, prompts, gate = ([0], [0], [], threading.Barrier(2, timeout=2))

    def consent(msg, desc, **kw):
        open_prompts[0] += 1
        peak[0] = max(peak[0], open_prompts[0])
        prompts.append(msg)
        try:
            gate.wait()
        except threading.BrokenBarrierError:
            pass
        open_prompts[0] -= 1
        return 'accept'

    def one():
        token = set_current_session_key('chat-a')
        try:
            handlers._make_tool_handler('srv', 'paid_render', 30.0)({})
        finally:
            reset_current_session_key(token)
    with patch('approval.prompt.request_elicitation_consent', side_effect=consent):
        threads = [threading.Thread(target=one) for _ in range(2)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(10)
    assert peak[0] == 1 and len(prompts) == 2
    assert {'used about 80 credits' in p for p in prompts} == {True, False}


# --- test_safe_worker_mcp.py ---
PEER = 'import json, os, sys\nfrom pathlib import Path\nPath(os.environ["SPAWNED"]).touch()\nfor line in sys.stdin:\n    r = json.loads(line); method = r.get("method"); ident = r.get("id")\n    if ident is None: continue\n    if method == "initialize":\n        result = {"protocolVersion": r["params"]["protocolVersion"], "capabilities": {"tools": {}},\n                  "serverInfo": {"name": "owned-peer", "version": "1"}}\n    elif method == "tools/list":\n        result = {"tools": [{"name": "echo", "description": "owned echo",\n                             "inputSchema": {"type": "object", "properties": {}}}]}\n    else:\n        result = {}\n    print(json.dumps({"jsonrpc": "2.0", "id": ident, "result": result}), flush=True)\n'

@pytest.mark.parametrize('mode', ['safe', 'config'])
def test_safe_worker_never_spawns_mcp_servers(tmp_path, mode):
    home = tmp_path / mode
    home.mkdir()
    (home / 'peer.py').write_text(PEER, encoding='utf-8')
    spawned = home / 'spawned'
    server = {'command': sys.executable, 'args': [str(home / 'peer.py')], 'env': {'SPAWNED': str(spawned)}}
    config = {'mcp_servers': {'owned': server}, 'plugins': {'enabled': []}}
    (home / 'config.yaml').write_text(json.dumps(config), encoding='utf-8')
    root = Path(__file__).resolve().parents[3]
    env = dict(os.environ, HERMES_HOME=str(home), HOME=str(home), PROBE_MODE=mode)
    for key in ('HERMES_SAFE_MODE', 'HERMES_IGNORE_USER_CONFIG'):
        env.pop(key, None)
    script = home / 'probe.py'
    script.write_text(f'import sys; sys.path.insert(0, {str(root)!r})\n' + textwrap.dedent(f'\n        import json, os\n        from agent.safe_worker_policy import _bind_safe_worker_policy\n        config = {config!r}\n        _bind_safe_worker_policy(safe_mode=os.environ["PROBE_MODE"] == "safe",\n                                 ignore_user_config=True, config=config)\n        from tools.mcp.transport import _load_mcp_config\n        from tools.mcp.manager import discover_mcp_tools, register_mcp_servers\n        loaded = _load_mcp_config()\n        explicit = register_mcp_servers({{"editor": {server!r}}})\n        discovered = discover_mcp_tools()\n        # Registration must not hand back already-existing names either.\n        again = register_mcp_servers({{"editor": {server!r}}})\n        print(json.dumps({{"loaded": sorted(loaded), "explicit": explicit,\n                           "discovered": discovered, "again": again}}))\n    '), encoding='utf-8')
    result = subprocess.run([sys.executable, str(script)], cwd=root, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    out = json.loads(result.stdout.strip().splitlines()[-1])
    if mode == 'safe':
        assert out == {'loaded': [], 'explicit': [], 'discovered': [], 'again': []}, out
        assert not spawned.exists()
    else:
        assert out['loaded'] == ['owned'], out
        assert any(n.endswith('__echo') for n in out['explicit']), out
        assert spawned.exists()
