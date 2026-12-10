"""Prepare a turn's scoped MCP surface before its agent or cache signature is built."""

from tools.mcp.auth import suppress_interactive_oauth
from tools.mcp.manager import discover_mcp_tools
from hermes_constants import get_hermes_home, hermes_home_key
from tools.registry import current_session_tool_scope, session_tool_scope


def prepare_scoped_mcp_tools(enabled_toolsets):
    """Run in the scoped turn worker; unattended discovery never opens interactive OAuth."""
    # A standalone gateway starts unscoped, while agent construction binds its profile.
    # Populate that profile overlay before the schema snapshot; keep editor-session scopes.
    scope = current_session_tool_scope() or hermes_home_key(get_hermes_home())
    with session_tool_scope(scope), suppress_interactive_oauth():
        discover_mcp_tools(allowed_mcp_names=list(enabled_toolsets))
