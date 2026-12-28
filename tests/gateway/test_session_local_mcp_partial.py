"""An editor MCP server that is down for one turn costs that turn its tools, not the turn (#174123)."""
import json
import sys
import textwrap
import threading
from types import SimpleNamespace

import pytest

from persistence.core.errors import AuthorityRefusal

# A minimal stdio MCP server (raw JSON-RPC lines) with one tool. While its DOWN file exists it
# exits at once.
_SERVER = textwrap.dedent('''
    import json, pathlib, sys
    down, tool = pathlib.Path(sys.argv[1]), sys.argv[2]
    if down.exists():
        sys.exit(1)
    for line in sys.stdin:
        msg = json.loads(line)
        method, mid = msg.get('method'), msg.get('id')
        if method == 'initialize':
            result = {'protocolVersion': msg['params']['protocolVersion'], 'capabilities': {'tools': {}},
                      'serverInfo': {'name': 'fake', 'version': '1'}}
        elif method == 'tools/list':
            result = {'tools': [{'name': tool, 'description': tool, 'inputSchema': {'type': 'object'}}]}
        elif mid is None:
            continue
        else:
            result = {}
        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': result}) + '\\n')
        sys.stdout.flush()
''')


@pytest.fixture
def mcp_loop():
    from tools.mcp import runtime as mcp_runtime
    mcp_runtime._ensure_mcp_loop()
    yield
    mcp_runtime.shutdown_mcp_servers()
    mcp_runtime._stop_mcp_loop()


def _spec(tmp_path, name, tool):
    script = tmp_path / 'fake_server.py'
    script.write_text(_SERVER)
    return {'name': name, 'command': sys.executable, 'env': [],
            'args': [str(script), str(tmp_path / f'{tool}.down'), tool]}


def _clear_cooldowns():
    from tools.mcp.models import get_runtime_store
    store = get_runtime_store()
    store.connect_failures.clear()
    store.connect_retry_after.clear()


def _frozen(authority, servers, tmp_path):
    """The manifest a session was frozen with (both servers up), as ``rebind_editor_mcp`` stores it."""
    from gateway import session_local_mcp
    sid = 'sid-' + tmp_path.name
    scope = session_local_mcp.session_scope(authority, sid)
    names = session_local_mcp._server_names(scope, servers)
    with session_local_mcp._borrowed(authority, scope, servers, names, str(tmp_path), partial=True) as (schemas, connected):
        assert connected == [0, 1] if len(servers) == 2 else connected == [0]
    data = {'scope': scope, 'fingerprint': session_local_mcp.fingerprint(servers), 'schemas': schemas,
            'names': {str(i): name for i, name in names.items()}}
    authority._local_editor_mcp = {scope: servers}
    return SimpleNamespace(editor_mcp_json=json.dumps(data), cwd=str(tmp_path)), data


def test_an_execution_runs_when_a_frozen_server_is_down_this_turn(tmp_path, mcp_loop):
    from gateway import session_local_mcp
    from tools.registry import registry
    # The long shared name makes both wire names lose their server suffix to the length cap: which
    # tools are missing must not be guessed from a name prefix.
    long = 'connector-relay-with-a-very-long-shared-name-prefix-'
    servers = [_spec(tmp_path, long + 'one', 'steady'), _spec(tmp_path, long + 'two', 'flaky')]
    authority = SimpleNamespace(sessions={}, profile_id='p')
    policy, data = _frozen(authority, servers, tmp_path)
    assert len(data['schemas']) == 2

    def offered():
        _clear_cooldowns()
        with session_local_mcp.editor_mcp_scope(authority, policy):
            return {registry.get_schema(n)['description'].split()[-1] for n in registry.get_all_tool_names()
                    if registry.get_toolset_for_tool(n).startswith('mcp-editor_')}
    (tmp_path / 'flaky.down').touch()
    assert offered() == {'steady'}
    (tmp_path / 'flaky.down').unlink()
    assert offered() == {'steady', 'flaky'}  # back up, cooldown over: its tools are back


def test_a_changed_schema_still_refuses_the_turn(tmp_path, mcp_loop):
    from gateway import session_local_mcp
    servers = [_spec(tmp_path, 'good', 'steady')]
    authority = SimpleNamespace(sessions={}, profile_id='p')
    policy, data = _frozen(authority, servers, tmp_path)
    tool = next(iter(data['schemas']))
    data['schemas'][tool] = {**data['schemas'][tool], 'description': 'frozen before a change'}
    policy.editor_mcp_json = json.dumps(data)
    with pytest.raises(AuthorityRefusal, match='acp_mcp_schema_changed'):
        with session_local_mcp.editor_mcp_scope(authority, policy):
            pass


def test_every_turn_may_wake_a_sessions_own_parked_server(monkeypatch):
    """Its self-probe reads mcp_servers, where an editor server never is: only a turn revives it."""
    from tools.mcp import manager
    from tools.registry import session_tool_scope
    woken = []
    monkeypatch.setattr(manager._loop, '_signal_reconnect', woken.append)
    parked = SimpleNamespace(session=None, _parked_probe_failures=3)
    scope = 'editor-session:parked'
    with session_tool_scope(scope):
        key = manager._server_key('editor_x', scope, current=False)
        monkeypatch.setitem(manager._store.servers, key, parked)
        manager._select_new_servers({'editor_x': {'command': 'x'}})
    assert woken == [parked]


def test_a_server_still_listing_its_tools_is_not_connected(monkeypatch):
    """Its session opens before its tools register: counted as up, the turn is refused as schema drift."""
    from gateway.session_local_mcp import _connected
    from tools.mcp import runtime
    scope, listing = 'editor-session:listing', threading.Event()
    monkeypatch.setitem(runtime._store.servers, runtime._server_key('editor_x', scope),
                        SimpleNamespace(session=object(), _ready=listing))
    assert _connected(scope, {0: 'editor_x'}) == []
    listing.set()
    assert _connected(scope, {0: 'editor_x'}) == [0]
