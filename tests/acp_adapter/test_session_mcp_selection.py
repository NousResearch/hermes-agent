"""Which editor MCP servers a session freezes, and under which names (#134889 ACP-8, ACP-9)."""
from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
_mcp_store = _get_mcp_runtime_store()
import json
import sys
import time

from gateway.session_policy import build_policy, bind_launch_key, policy_scope
from tests.acp_adapter.test_session_mcp_policy import owner


def _policy(authority, sid, specs, tmp_path):
    private = {}
    result = build_policy({'source': 'acp', 'cwd': str(tmp_path), 'model': 'local',
        'toolsets': [], 'editor': {'mcp_servers': specs}}, {}, private_secrets=private)
    return bind_launch_key(authority, sid, result, None, config_secrets=private)


def _editor_tools():
    from tools.registry import registry
    return [n for n in registry.get_all_tool_names() if n.startswith('mcp__')]


def test_a_broken_editor_server_is_left_out_of_the_session(server_spec, tmp_path):
    from tools.registry import registry
    _servers = _mcp_store.servers
    silent = {'name': 'silent', 'command': sys.executable, 'args': ['-c', 'import time; time.sleep(120)'], 'env': []}
    authority = owner()
    started = time.monotonic()
    p = _policy(authority, 'mixed', [silent, server_spec], tmp_path)
    assert time.monotonic() - started < 25
    started = time.monotonic()
    with policy_scope(p, authority=authority):
        names = _editor_tools()
        assert len(names) == 1 and 'PRIVATE_A' in registry.dispatch(names[0], {})
    # The execution never respawned the broken server (that alone would cost its connect timeout).
    assert time.monotonic() - started < 4
    assert not any(key[-1].startswith('editor_') for key in _servers)


def test_an_editor_server_slower_than_five_seconds_to_start_still_serves(server_spec, tmp_path):
    """A cold `npx <server>` takes ~6s before it answers: the freeze keeps it and every turn
    (which respawns it once the freeze's connection closed) connects instead of refusing (#166580)."""
    from tools.registry import registry
    slow = tmp_path / 'slow_mcp.py'
    slow.write_text(f"import runpy, time\ntime.sleep(6)\nrunpy.run_path({server_spec['args'][0]!r})\n")
    authority = owner()
    p = _policy(authority, 'cold', [dict(server_spec, args=[str(slow)])], tmp_path)
    assert len(json.loads(p.editor_mcp_json)['schemas']) == 1
    with policy_scope(p, authority=authority):
        (name,) = _editor_tools()
        assert 'PRIVATE_A' in registry.dispatch(name, {})


def test_editor_tool_names_keep_the_server_name(server_spec, tmp_path, monkeypatch):
    authority = owner()
    p = _policy(authority, 'named', [server_spec], tmp_path)
    with policy_scope(p, authority=authority):
        (name,) = _editor_tools()
    assert name.startswith('mcp__editor_same_editor_name_') and name.endswith('__echo')
    # A manifest frozen before names were recorded keeps executing under the names it froze.
    import gateway.session_local_mcp as local_mcp
    import hashlib
    def legacy(scope, servers):
        prefix = hashlib.sha256(scope.encode()).hexdigest()[:20]
        return {i: f'editor_{prefix}_{i}' for i in range(len(servers))}
    with monkeypatch.context() as patched:
        patched.setattr(local_mcp, '_server_names', legacy)
        old = _policy(authority, 'legacy', [server_spec], tmp_path)
    data = json.loads(old.editor_mcp_json)
    del data['names']
    from dataclasses import replace
    old = replace(old, editor_mcp_json=json.dumps(data))
    with policy_scope(old, authority=authority):
        (legacy_name,) = _editor_tools()
    assert legacy_name in data['schemas']


def test_a_server_down_since_the_session_opened_joins_once_it_is_back(server_spec, tmp_path, monkeypatch):
    """Its failed start stays parked. Every due turn start wakes it without waiting for its answer, and a
    later turn start, due or not, freezes it in."""
    import asyncio
    from types import SimpleNamespace
    from gateway import session_local_mcp as local_mcp, session_policy
    from tests.waiting import wait_until
    from tools.mcp import models
    monkeypatch.setattr(models, '_MAX_INITIAL_CONNECT_RETRIES', 0)
    down, silent = tmp_path / 'down', tmp_path / 'silent'
    down.touch()
    silent.touch()
    peer = tmp_path / 'flaky_mcp.py'
    peer.write_text(f"import pathlib, runpy, sys, time\nif pathlib.Path({str(down)!r}).exists(): sys.exit(1)\n"
                    f"while pathlib.Path({str(silent)!r}).exists(): time.sleep(.05)\n"
                    f"runpy.run_path({server_spec['args'][0]!r})\n")
    authority = owner()
    p = _policy(authority, 'down', [dict(server_spec, args=[str(peer)])], tmp_path)
    scope = local_mcp.session_scope(authority, 'down')
    assert json.loads(p.editor_mcp_json)['names'] == {}
    joined = []

    async def commit(_authority, _ref, _servers, found):
        joined.append(found)
    monkeypatch.setattr(local_mcp, '_viewed', lambda *_: True)
    monkeypatch.setattr(local_mcp, '_commit_refreeze', commit)
    monkeypatch.setattr(local_mcp, 'authority_persistence', lambda _authority: SimpleNamespace(
        bindings=SimpleNamespace(receipt=lambda _sid: SimpleNamespace(policy=None))))
    monkeypatch.setattr(session_policy, 'restore_policy', lambda _policy: p)
    held = local_mcp._held(authority, scope)

    def turn_start(due=True):
        if due:
            held.left_out = (*held.left_out[:2], 0.0)  # its backoff has passed
        asyncio.run(local_mcp._refreeze(authority, SimpleNamespace(session_id='down')))
        return joined
    try:
        turn_start()
        (server,) = _mcp_store.servers.values()
        failures = server._connect_failure_seq
        assert not turn_start()
        wait_until(lambda: server._connect_failure_seq > failures, timeout=20, what='the woken start failed too')
        down.unlink()
        started = time.monotonic()
        assert not turn_start()
        assert time.monotonic() - started < 8, 'a turn start waited for a server that does not answer'
        silent.unlink()
        wait_until(lambda: turn_start(due=False), timeout=20, what='a later turn start freezes it in')
        assert [connected for _schemas, connected in joined] == [[0]] and joined[0][0]
    finally:
        local_mcp._disconnect(held, scope)
