"""An ACP execution's session tool scope reaches its own profile's config MCP connections (#143502).

An ACP session that borrows editor MCP servers runs each turn under ``session_tool_scope(
'editor-session:<hash>')``. Its profile's config servers (``mcp_servers`` in config.yaml) are keyed by
the profile (bare name outside a multiplexer, ``(profile, name)`` under one), so a call resolved
``(session scope, name)``, found nothing and answered "is not connected" in 0.00 s.
"""
from types import SimpleNamespace

import pytest


@pytest.fixture
def ledgers(monkeypatch):
    from tools.mcp.models import get_runtime_store
    store = get_runtime_store()
    for attr in ('servers', 'lazy_configs', 'tool_scopes', 'scope_keys', 'adopted_identities'):
        monkeypatch.setattr(store, attr, {})
    return store


def _live(name):
    return SimpleNamespace(name=name, session=object())


def test_single_profile_session_scope_reaches_the_bare_connection(ledgers, monkeypatch):
    from agent import secret_scope
    from tools.registry import session_tool_scope
    from tools.mcp.models import _foreign_admission, _resolve_server_key
    monkeypatch.setattr(secret_scope, 'serves_routed_profile', lambda: False)
    server = ledgers.servers['search'] = _live('search')
    with session_tool_scope('editor-session:abc'):
        assert _resolve_server_key('search') == 'search'
        assert _foreign_admission('search', server) is None
        # A name the profile does not have keeps the session's own (absent) key.
        assert _resolve_server_key('github') == ('editor-session:abc', 'github')


def test_multiplexed_session_scope_reaches_its_profile_connection_only(ledgers, monkeypatch):
    from agent import secret_scope
    from tools.registry import registry, session_tool_scope
    from tools.mcp.models import _foreign_admission, _resolve_server_key
    monkeypatch.setattr(secret_scope, 'serves_routed_profile', lambda: True)
    monkeypatch.setattr(registry, 'current_scope_key', lambda: '/profiles/alpha')
    mine = ledgers.servers[('/profiles/alpha', 'docs')] = _live('docs')
    ledgers.servers[('/profiles/other', 'docs')] = _live('docs')
    ledgers.scope_keys[('/profiles/alpha', 'docs')] = '/profiles/alpha'
    with session_tool_scope('editor-session:abc'):
        assert _resolve_server_key('docs') == ('/profiles/alpha', 'docs')
        assert _foreign_admission('docs', mine) is None
    # The profile overlay itself (no session scope) is unchanged and never reaches another profile.
    monkeypatch.setattr(registry, 'current_scope_key', lambda: '/profiles/gamma')
    assert _resolve_server_key('docs') == ('/profiles/gamma', 'docs')


def test_the_session_scope_own_connection_still_wins(ledgers, monkeypatch):
    from agent import secret_scope
    from tools.registry import session_tool_scope
    from tools.mcp.models import _resolve_server_key
    monkeypatch.setattr(secret_scope, 'serves_routed_profile', lambda: False)
    ledgers.servers['editor_x'] = _live('editor_x')
    ledgers.servers[('editor-session:abc', 'editor_x')] = _live('editor_x')
    with session_tool_scope('editor-session:abc'):
        assert _resolve_server_key('editor_x') == ('editor-session:abc', 'editor_x')


def test_another_session_scope_never_reaches_a_sibling_session_connection(ledgers, monkeypatch):
    from agent import secret_scope
    from tools.registry import session_tool_scope
    from tools.mcp.models import _resolve_server_key
    monkeypatch.setattr(secret_scope, 'serves_routed_profile', lambda: False)
    ledgers.servers[('editor-session:a', 'editor_x')] = _live('editor_x')
    with session_tool_scope('editor-session:b'):
        assert _resolve_server_key('editor_x') == ('editor-session:b', 'editor_x')
