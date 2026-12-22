"""A forced MCP restart (a plugin reloaded from disk) never claims a connection it only borrows.

Under multiplex a profile whose server has the same launch route as another profile's reuses that
profile's live connection. Detaching it and rediscovering just re-adopts the owner's process, so a
forced restart that reported the borrowed server as restarted told the reload its code was new while
the old process kept answering. Now the borrowed server is left attached, is not reported restarted,
and ``mcp_servers_borrowed`` names it so the caller can say a restart is needed.
"""
from __future__ import annotations

import pytest

from tests.tools.mcp.fixtures import (
    RunningFakeHttpMcpServer,
    connect_shared_http_server,
    get_server_entry,
    multiplex_profiles,
    reset_mcp_state,
    scoped_home,
)
from tools.mcp.manager import mcp_servers_borrowed, restart_mcp_servers_with_new_inputs


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def test_forced_restart_leaves_a_borrowed_connection_and_names_it(tmp_path) -> None:
    with multiplex_profiles(True), RunningFakeHttpMcpServer() as srv:
        cfg = f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
        owner_home, adopter_home, _, owner_key, task = connect_shared_http_server(tmp_path, cfg, cfg, prefix="force")

        with scoped_home(adopter_home):
            assert mcp_servers_borrowed({"shared"}) == ["shared"]
            assert restart_mcp_servers_with_new_inputs({"shared"}, force=True) == []
        assert get_server_entry("shared") == (owner_key, task)  # the owner's process, untouched

        with scoped_home(owner_home):
            assert mcp_servers_borrowed({"shared"}) == []
            assert restart_mcp_servers_with_new_inputs({"shared"}, force=True) == ["shared"]
        assert get_server_entry("shared")[1] is not task  # the owner's own connection did restart
