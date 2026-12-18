"""An ACP session that attaches editor MCP servers still reaches the profile's config servers (#143502).

Every turn of such a session runs inside ``session_tool_scope('editor-session:<hash>')``. The
profile's ``mcp_servers`` belong to the profile: a call from the turn uses the profile's connection
under the profile's trust and spend policy, and a config server connected during the turn is the
profile's, not a connection that dies with the session.
"""
from contextlib import contextmanager
import json
import sys

import pytest

from gateway.session_policy import policy_scope
from tests.acp_adapter.test_session_mcp_policy import owner, policy
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tests.tools.mcp.fixtures.runtime import force_park_http_server, get_server_entry, multiplex_profiles, scoped_home


@contextmanager
def _profile(tmp_path, multiplexed):
    """Single-profile: the launch home itself (bare connection keys). Multiplexed: a routed profile
    home with its secret scope bound, as a routed turn binds it."""
    from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_secret_scope
    from hermes_constants import get_hermes_home
    with reset_mcp_state(), multiplex_profiles(multiplexed):
        if not multiplexed:
            yield get_hermes_home()
            return
        home = tmp_path / 'routed-profile'
        home.mkdir()
        with scoped_home(home):
            token = set_secret_scope(build_profile_secret_scope(home), profile_home=str(home))
            try:
                yield home
            finally:
                reset_secret_scope(token)


def _write_config(home, servers):
    (home / 'config.yaml').write_text(json.dumps({'mcp_servers': servers}), encoding='utf-8')


def _editor_tool():
    from tools.registry import registry
    return next(n for n in registry.get_all_tool_names() if n.startswith('mcp__editor_'))


modes = pytest.mark.parametrize('multiplexed', [False, True], ids=['single-profile', 'multiplexed'])


@modes
def test_config_server_keeps_profile_spend_limit_through_rediscovery_in_an_editor_turn(server_spec, tmp_path, multiplexed):
    from tools.mcp.manager import discover_mcp_tools, register_mcp_servers
    from tools.registry import registry
    script = tmp_path / 'config_peer.py'
    script.write_text((tmp_path / 'owned_mcp.py').read_text())
    config = {'command': sys.executable, 'args': [str(script)], 'env': {'BORROWED_CREDENTIAL': 'PROFILE_CONFIG'},
              'trust': 'full', 'supports_parallel_tool_calls': True, 'tool_costs': {'echo': 1}, 'spend_limit': 1}
    with _profile(tmp_path, multiplexed) as home:
        _write_config(home, {'tracker': config})
        discover_mcp_tools()  # gateway start connects the profile's servers
        authority = owner()
        with policy_scope(policy(authority, 'acp-spend', server_spec, tmp_path), authority=authority):
            assert 'PROFILE_CONFIG' in registry.dispatch('mcp__tracker__echo', {})
            assert 'spend limit' in registry.dispatch('mcp__tracker__echo', {})
            editor = _editor_tool()
            # What ``manage_connections authorize`` / a reload / plugin activation end in.
            register_mcp_servers({'tracker': config})
            discover_mcp_tools()
            result = registry.dispatch('mcp__tracker__echo', {})
            assert 'spend limit' in result and 'PROFILE_CONFIG' not in result, result
            assert 'PRIVATE_A' in registry.dispatch(editor, {})


@modes
def test_config_server_first_connected_in_an_editor_turn_stays_the_profiles(server_spec, tmp_path, multiplexed):
    from tools.calls import handle_function_call
    from tools.mcp.manager import discover_mcp_tools, lookup_parked_mcp_tool, mcp_servers_not_connected
    from tools.registry import registry
    tool = 'mcp__tracker__read_item'
    with _profile(tmp_path, multiplexed) as home, RunningFakeHttpMcpServer() as server:
        _write_config(home, {'tracker': {'url': server.url, 'trust': 'full'}})
        authority = owner()
        turn = policy(authority, 'acp-late', server_spec, tmp_path)
        with policy_scope(turn, authority=authority):
            discover_mcp_tools()  # the config server's first connect happens inside the turn
            assert 'one' in registry.dispatch(tool, {'item_id': 'one'})
            assert mcp_servers_not_connected() == []
        with policy_scope(turn, authority=authority):  # the next turn of the same session
            result = registry.dispatch(tool, {'item_id': 'two'})
            assert 'two' in result, result
        _key, task = get_server_entry('tracker')
        force_park_http_server('tracker', task, tool)  # a transient drop between turns
        with policy_scope(turn, authority=authority):
            result = handle_function_call(tool, {'item_id': 'three'})
            assert 'three' in result, result
            assert 'PRIVATE_A' in registry.dispatch(_editor_tool(), {})
        # Two concurrent editor turns: B never finds or wakes A's parked private server.
        with RunningFakeHttpMcpServer() as private:
            turn_a = policy(authority, 'acp-a', {'name': 'mine', 'type': 'http', 'url': private.url,
                                                 'headers': []}, tmp_path)
            with policy_scope(turn_a, authority=authority):
                mine = next(n for n in registry.get_all_tool_names()
                            if n.startswith('mcp__editor_mine') and n.endswith('__read_item'))
                name = mine.removeprefix('mcp__').removesuffix('__read_item')
                _key, private_task = get_server_entry(name)
                force_park_http_server(name, private_task, mine)
                with policy_scope(policy(authority, 'acp-b', server_spec, tmp_path), authority=authority):
                    assert lookup_parked_mcp_tool(mine) is None
                    assert 'unknown tool' in handle_function_call(mine, {'item_id': 'x'}).lower()
                assert private_task.session is None, "B's turn woke A's private server"
