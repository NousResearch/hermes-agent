"""Bridge client lifetime: bounded frame history and per-call waiter release.

``StdioBridgeClient`` lives inside the long-running ``hermes-tools`` MCP child,
so anything it accumulates per call or per frame grows for the whole session.
These tests pin the two bounded structures without needing a live parent.
"""

from __future__ import annotations

import json
import socket
import sys

import pytest

_LINUX_ONLY = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="Delegated MCP Unix-socket bridge is Linux-only",
)


@_LINUX_ONLY
def test_stdio_client_frame_history_is_bounded():
    """The frame log keeps only recent diagnostics, not the whole session."""
    import agent.transports.delegated_mcp_uds as uds

    client = uds.StdioBridgeClient()
    limit = uds.CLIENT_FRAME_HISTORY_MAX
    for index in range(limit * 3):
        client._on_frame({"type": "note", "n": index})
    assert len(client.frames) == limit
    assert client.frames[-1] == {"type": "note", "n": limit * 3 - 1}


@_LINUX_ONLY
def test_stdio_client_retires_waiter_after_call():
    """A completed call must not leave its waiter behind for the session's life."""
    import agent.transports.delegated_mcp_uds as uds

    client = uds.StdioBridgeClient()
    sent = []

    def _write(payload):
        sent.append(payload)
        client._on_frame(
            {"type": "tool_result", "id": payload["id"], "ok": True, "text": "ok-1"}
        )

    sock, peer = socket.socketpair()
    client._sock = sock
    client._write = _write
    try:
        assert client.tool_call("todo_list", {"merge": False}, timeout=1) == "ok-1"
        assert sent and sent[0]["type"] == "tool_call"
        assert client._waiters == {}
    finally:
        client.close()
        peer.close()


@_LINUX_ONLY
def test_stdio_client_retires_waiter_after_timeout():
    """A timed-out call releases its waiter, and a late answer resurrects nothing."""
    import agent.transports.delegated_mcp_uds as uds

    client = uds.StdioBridgeClient()
    sent = []

    sock, peer = socket.socketpair()
    client._sock = sock
    client._write = lambda payload: sent.append(payload)
    try:
        result = json.loads(client.tool_call("todo_list", {"merge": False}, timeout=0.05))
        assert result["error"] == "tool_timeout"
        assert client._waiters == {}
        # A frame arriving after we gave up must be recorded, not resurrect state.
        client._on_frame(
            {"type": "tool_result", "id": sent[0]["id"], "ok": True, "text": "late"}
        )
        assert client._waiters == {}
    finally:
        client.close()
        peer.close()
