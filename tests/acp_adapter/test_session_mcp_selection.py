"""Which editor MCP servers a session freezes, and under which names (#134889 ACP-8, ACP-9)."""
from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
_mcp_store = _get_mcp_runtime_store()
import hashlib
import json
import sys
import time

import pytest

from gateway.session_policy import build_policy, bind_launch_key, policy_scope
from persistence.core.errors import AuthorityRefusal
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
    tag = hashlib.sha256(b'named').hexdigest()[:8]
    assert name == f'mcp__same_editor_name_{tag}__echo'
    # A manifest frozen before names were recorded keeps executing under the names it froze.
    import gateway.session_local_mcp as local_mcp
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
    legacy_prefix = hashlib.sha256(data['scope'].encode()).hexdigest()[:20]
    assert legacy_name == f'mcp__editor_{legacy_prefix}_0__echo'
    assert legacy_name in data['schemas']


def test_server_names_use_the_legacy_tagged_canonical_name():
    from gateway.session_local_mcp import _server_names
    from tools.mcp.schema import mcp_prefixed_tool_name
    sid = 'sid-example'
    tag = hashlib.sha256(sid.encode()).hexdigest()[:8]
    names = _server_names(sid, [{'name': 'paseo'}])
    assert names == {0: f'paseo_{tag}'}
    assert mcp_prefixed_tool_name(names[0], 'echo') == f'mcp__paseo_{tag}__echo'


def _stdio_spec(name):
    return {'name': name, 'command': sys.executable, 'args': ['-c', 'pass'], 'env': []}


@pytest.mark.parametrize('first,second', [('git-hub', 'git_hub'), ('my.tools', 'my tools')])
def test_validate_servers_rejects_sanitized_name_collisions(first, second):
    from gateway.session_local_mcp import validate_servers
    with pytest.raises(AuthorityRefusal) as excinfo:
        validate_servers([_stdio_spec(first), _stdio_spec(second)])
    assert excinfo.value.reason == 'invalid_params'
    assert excinfo.value.field == 'editor.mcp_servers'
    assert excinfo.value.detail == 'unusable server spec: duplicate server'


@pytest.mark.parametrize('first,second', [('git-hub', 'git-lab'), ('my.tools', 'my-other-tools'),
                                           ('alpha', 'beta')])
def test_validate_servers_accepts_distinct_sanitized_names(first, second):
    from gateway.session_local_mcp import validate_servers
    validate_servers([_stdio_spec(first), _stdio_spec(second)])
