"""One unreachable or slow editor MCP server must not refuse an ACP session's turn.

An editor can pass several MCP servers per session. A connector relay among them may answer
``initialize`` in ~1.5 s normally but take 6-7 s under load. With a fixed 5 s connect budget and an
all-or-nothing execution check, that one server refused the whole turn with
``acp_mcp_discovery_failed``.
"""
import json
import logging
import sys
import textwrap
from types import SimpleNamespace

import pytest

from persistence.core.errors import AuthorityRefusal

# A minimal stdio MCP server (raw JSON-RPC lines). Attempts are counted in a file; on the attempts
# listed in SLOW it sleeps DELAY seconds before answering ``initialize``. TOOL names its one tool.
_SERVER = textwrap.dedent('''
    import json, pathlib, sys, time
    count, delay, slow, tool = pathlib.Path(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4]
    n = int(count.read_text() or 0) + 1 if count.exists() else 1
    count.write_text(str(n))
    slow = {int(x) for x in slow.split(',') if x}
    for line in sys.stdin:
        msg = json.loads(line)
        method, mid = msg.get('method'), msg.get('id')
        if method == 'initialize':
            if n in slow or -1 in slow:
                time.sleep(delay)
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


def _spec(tmp_path, name, *, delay=0.0, slow=(), tool='ping'):
    script = tmp_path / 'fake_server.py'
    script.write_text(_SERVER)
    return {'name': name, 'command': sys.executable, 'env': [],
            'args': [str(script), str(tmp_path / f'{name}.count'), str(delay), ','.join(map(str, slow)), tool]}


def _attempts(tmp_path, name):
    path = tmp_path / f'{name}.count'
    return int(path.read_text()) if path.exists() else 0


def _clear_cooldowns():
    from tools.mcp.models import get_runtime_store
    store = get_runtime_store()
    store.connect_failures.clear()
    store.connect_retry_after.clear()


def test_a_handshake_slower_than_five_seconds_connects(tmp_path, mcp_loop):
    from gateway import session_local_mcp
    servers = [_spec(tmp_path, 'slow-relay', delay=6.5, slow=[1])]
    scope = 'editor-session:slow-' + tmp_path.name
    names = session_local_mcp._server_names(scope, servers)
    authority = SimpleNamespace(sessions={}, profile_id='p')
    with session_local_mcp._borrowed(authority, scope, servers, names, str(tmp_path)) as (schemas, connected):
        assert connected == [0]
        assert any(name.endswith('__ping') for name in schemas)


def test_a_server_that_never_connects_leaves_the_turn_running_without_it(tmp_path, monkeypatch, mcp_loop, caplog):
    from gateway import session_local_mcp
    monkeypatch.setattr(session_local_mcp, '_editor_connect_timeout', lambda: 1.5)
    servers = [_spec(tmp_path, 'good', tool='ok'), _spec(tmp_path, 'slow-relay', delay=4, slow=[-1], tool='down')]
    scope = 'editor-session:down-' + tmp_path.name
    names = session_local_mcp._server_names(scope, servers)
    authority = SimpleNamespace(sessions={}, profile_id='p')
    with caplog.at_level(logging.WARNING, logger='gateway.session_local_mcp'):
        with session_local_mcp._borrowed(authority, scope, servers, names, str(tmp_path)) as (schemas, connected):
            assert connected == [0]
            assert sorted(name.rsplit('__', 1)[1] for name in schemas) == ['ok']
    assert "'slow-relay'" in caplog.text and 'runs without its tools' in caplog.text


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


def test_an_execution_runs_when_a_frozen_server_is_down_this_turn(tmp_path, monkeypatch, mcp_loop, caplog):
    from gateway import session_local_mcp
    from tools.registry import registry
    monkeypatch.setattr(session_local_mcp, '_editor_connect_timeout', lambda: 1.5)
    # slow-relay answers at freeze time (attempt 1), then hangs past the budget on every later attempt.
    servers = [_spec(tmp_path, 'good', tool='ok'), _spec(tmp_path, 'slow-relay', delay=4, slow=[2, 3, 4], tool='down')]
    authority = SimpleNamespace(sessions={}, profile_id='p')
    policy, data = _frozen(authority, servers, tmp_path)
    assert len(data['schemas']) == 2
    _clear_cooldowns()
    with caplog.at_level(logging.WARNING, logger='gateway.session_local_mcp'):
        with session_local_mcp.editor_mcp_scope(authority, policy):
            live = [n for n in registry.get_all_tool_names() if n.startswith('mcp__editor_')]
            assert any(n.endswith('__ok') for n in live)
            assert not any(n.endswith('__down') for n in live)
    assert 'runs without its tools' in caplog.text
    assert _attempts(tmp_path, 'slow-relay') == 2


def test_a_changed_schema_still_refuses_the_turn(tmp_path, mcp_loop):
    from gateway import session_local_mcp
    servers = [_spec(tmp_path, 'good', tool='ok')]
    authority = SimpleNamespace(sessions={}, profile_id='p')
    policy, data = _frozen(authority, servers, tmp_path)
    tool = next(iter(data['schemas']))
    data['schemas'][tool] = {**data['schemas'][tool], 'description': 'frozen before a change'}
    policy.editor_mcp_json = json.dumps(data)
    with pytest.raises(AuthorityRefusal, match='acp_mcp_schema_changed'):
        with session_local_mcp.editor_mcp_scope(authority, policy):
            pass


def test_without_servers_drops_only_the_named_servers_tools():
    from gateway.session_local_mcp import _without_servers
    schemas = {'mcp__editor_a_1__x': 1, 'mcp__editor_a_12__y': 2, 'mcp__editor_b_2__z': 3}
    assert _without_servers(schemas, ['editor_a_1']) == {'mcp__editor_a_12__y': 2, 'mcp__editor_b_2__z': 3}
    assert _without_servers(schemas, []) is schemas


@pytest.mark.parametrize('raw', [0, -3, 'x', True, None])
def test_a_bad_editor_connect_timeout_falls_back_to_the_default(monkeypatch, raw):
    from gateway import session_local_mcp
    from hermes_cli import config
    monkeypatch.setattr(config, 'load_config', lambda: {'mcp': {'editor_connect_timeout': raw}})
    assert session_local_mcp._editor_connect_timeout() == session_local_mcp._EDITOR_CONNECT_TIMEOUT


def test_editor_connect_timeout_is_read_from_config(monkeypatch):
    from gateway import session_local_mcp
    from hermes_cli import config
    monkeypatch.setattr(config, 'load_config', lambda: {'mcp': {'editor_connect_timeout': 20}})
    assert session_local_mcp._editor_connect_timeout() == 20.0
    assert session_local_mcp._configs([{'name': 'a', 'command': 'x', 'args': []}], {0: 'editor_a_0'}, '/')[
        'editor_a_0']['connect_timeout'] == 20.0
