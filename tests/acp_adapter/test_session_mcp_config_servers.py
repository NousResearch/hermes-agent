"""An ACP session that attaches editor MCP servers still reaches the profile's config servers (#143502).

Every turn of such a session runs inside ``session_tool_scope('editor-session:<hash>')``. The
profile's ``mcp_servers`` connect at gateway start under the profile's own key, so a call resolved
under the session scope used to find nothing and answer "is not connected" in 0.00 s, and a
discovery pass inside the turn unregistered the editor's servers.
"""
from contextlib import contextmanager
import json
import sys

import pytest

from gateway.session_policy import policy_scope
from tests.acp_adapter.test_session_mcp_policy import owner, policy
from tests.tools.mcp.fixtures import reset_mcp_state
from tests.tools.mcp.fixtures.runtime import multiplex_profiles, scoped_home


def _config_server(tmp_path, home, marker):
    """Write the profile's config.yaml with one stdio server whose tool answers *marker*."""
    script = tmp_path / 'config_peer.py'
    script.write_text((tmp_path / 'owned_mcp.py').read_text())
    config = {'command': sys.executable, 'args': [str(script)], 'env': {'BORROWED_CREDENTIAL': marker}}
    (home / 'config.yaml').write_text(json.dumps({'mcp_servers': {'tracker': config}}), encoding='utf-8')
    return config


@contextmanager
def _profile_secrets(home):
    """The profile's secret scope, as a routed turn binds it (a multiplexer reads no global env)."""
    from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_secret_scope
    token = set_secret_scope(build_profile_secret_scope(home), profile_home=str(home))
    try:
        yield
    finally:
        reset_secret_scope(token)


def _editor_tools():
    from tools.registry import registry
    return sorted(n for n in registry.get_all_tool_names() if n.startswith('mcp__editor_'))


@pytest.mark.parametrize('multiplexed', [False, True], ids=['single-profile', 'multiplexed'])
def test_config_server_answers_inside_an_editor_mcp_turn(server_spec, tmp_path, multiplexed):
    from tools.mcp.manager import discover_mcp_tools, register_mcp_servers
    from tools.registry import registry
    home = tmp_path / 'profile-home'
    home.mkdir()
    with reset_mcp_state(), multiplex_profiles(multiplexed), scoped_home(home), _profile_secrets(home):
        config = _config_server(tmp_path, home, 'PROFILE_CONFIG')
        discover_mcp_tools()  # gateway start connects the profile's servers
        assert 'PROFILE_CONFIG' in registry.dispatch('mcp__tracker__echo', {})
        authority = owner()
        with policy_scope(policy(authority, 'acp-turn', server_spec, tmp_path), authority=authority):
            editor = _editor_tools()
            assert len(editor) == 1
            result = registry.dispatch('mcp__tracker__echo', {})
            assert 'PROFILE_CONFIG' in result, result
            assert 'PRIVATE_A' in registry.dispatch(editor[0], {})
            # What ``manage_connections authorize tracker`` ends in: the editor's servers survive it.
            register_mcp_servers({'tracker': config})
            assert _editor_tools() == editor
            assert 'PRIVATE_A' in registry.dispatch(editor[0], {})
            assert 'PROFILE_CONFIG' in registry.dispatch('mcp__tracker__echo', {})
