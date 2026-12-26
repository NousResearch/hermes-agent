"""The tool-definition memo and the toolset memo must be keyed by the session tool scope.

An editor (ACP) session registers its MCP servers into a session tool scope overlay, visible only
inside ``session_tool_scope``. The session snapshot and settled-info refresh read
``get_tool_definitions`` with the session's toolsets outside that scope, so they see none of the
editor tools. While the memo was keyed by profile alone, that read cached a catalog without them
and the session's next agent build reused it. From the second turn on, the model saw no editor MCP
tools: no ``tool_search`` wrappers, and an empty ``tool_search`` catalog.
"""
import pytest

from tools import schemas as tool_schemas
from tools import toolsets as toolsets_mod
from tools.registry import registry, session_tool_scope
from tools.schemas import get_tool_definitions
from tools.toolsets import resolve_toolset

SCOPE = "editor-session:test-memo-scope"
TOOLSET = "mcp-editor_probe_0123abcd"
TOOL = "mcp__editor_probe_0123abcd__list_items"
RAW = {"enabled_toolsets": [TOOLSET], "quiet_mode": True, "skip_tool_search_assembly": True}


def _clear_memos():
    tool_schemas._tool_defs_cache.clear()
    toolsets_mod._resolve_toolset_memo.clear()


def _names(defs):
    return {d["function"]["name"] for d in defs}


@pytest.fixture
def editor_tool():
    _clear_memos()
    registry.register(name=TOOL, toolset=TOOLSET, scope=SCOPE,
                      schema={"name": TOOL, "description": "List items from the editor's server",
                              "parameters": {"type": "object", "properties": {}}},
                      handler=lambda args, **kw: "[]")
    yield
    registry.deregister(TOOL, scope=SCOPE)
    _clear_memos()


def test_profile_read_does_not_hide_session_tools_from_the_session(editor_tool):
    assert TOOL not in _names(get_tool_definitions(**RAW))
    with session_tool_scope(SCOPE):
        assert TOOL in _names(get_tool_definitions(**RAW))


def test_session_read_does_not_leak_session_tools_into_the_profile(editor_tool):
    with session_tool_scope(SCOPE):
        assert TOOL in _names(get_tool_definitions(**RAW))
    assert TOOL not in _names(get_tool_definitions(**RAW))


def test_assembled_session_catalog_ignores_an_earlier_profile_read(editor_tool):
    """The agent build path (tool_search assembly) after a snapshot read matches a cold build."""
    assembled = {"enabled_toolsets": ["memory", TOOLSET], "quiet_mode": True}
    with session_tool_scope(SCOPE):
        cold = _names(get_tool_definitions(**assembled))
    _clear_memos()
    get_tool_definitions(**assembled)
    with session_tool_scope(SCOPE):
        assert _names(get_tool_definitions(**assembled)) == cold
    assert cold - {"memory"}, "the editor toolset contributed nothing to the session catalog"


def test_toolset_resolution_is_keyed_by_session_scope(editor_tool):
    assert TOOL not in resolve_toolset(TOOLSET)
    with session_tool_scope(SCOPE):
        assert TOOL in resolve_toolset(TOOLSET)
    assert TOOL not in resolve_toolset(TOOLSET)
