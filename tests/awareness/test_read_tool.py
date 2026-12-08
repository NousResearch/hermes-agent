"""Behaviour contract for the awareness session's ``connector_read`` tool: it is the read path of
``hermes connectors call`` (a write tool is refused without being called, a read returns data), and
only the awareness wake's toolset carries it, so other sessions' tools are unchanged."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from awareness.wake import WAKE_TOOLSETS
from tools import calls as tool_calls
from tools.connectors import reads
from tools.registry import discover_builtin_tools, registry
from tools.schemas import get_tool_definitions


@pytest.fixture
def hosted(monkeypatch):
    """A signed-in profile whose gmail listing has one read tool and one write tool."""
    dispatched: list[tuple[str, dict]] = []
    tools = [SimpleNamespace(slug="GMAIL_FETCH_EMAILS", facet="read"),
             SimpleNamespace(slug="GMAIL_SEND_EMAIL", facet="write")]
    monkeypatch.setattr(reads.gateway_config, "connectors_available", lambda: True)
    monkeypatch.setattr(reads.gateway_config, "guest_identity_pending", lambda: False)
    monkeypatch.setattr(reads.portal_client, "PortalConnectorClient", lambda: object())
    monkeypatch.setattr(reads.tools_cache, "read_tools", lambda slug, client: SimpleNamespace(tools=tools))

    def handle(name, args, **_ids):
        dispatched.append((name, args))
        return json.dumps({"response": {"messages": [{"id": "m1", "subject": "Prod is down"}]}})

    monkeypatch.setattr(tool_calls, "handle_function_call", handle)
    return dispatched


def _call(args: dict) -> dict:
    discover_builtin_tools()
    entry = registry.get_entry("connector_read")
    assert entry is not None
    return json.loads(entry.handler(args, session_id="awareness"))


def test_a_write_tool_is_refused_and_a_read_returns_data(hosted):
    refused = _call({"app": "gmail", "tool": "GMAIL_SEND_EMAIL", "arguments": {"to": "x@example.com"}})
    assert refused["connector_error"] == "refused" and hosted == []

    read = _call({"app": "gmail", "tool": "GMAIL_FETCH_EMAILS", "arguments": {"max_results": 1}})
    assert read == {"response": {"messages": [{"id": "m1", "subject": "Prod is down"}]}}
    assert hosted == [("connectors__gmail__FETCH_EMAILS", {"max_results": 1})]


def test_only_the_awareness_wake_carries_the_tool():
    discover_builtin_tools()
    names = lambda toolsets: {t["function"]["name"] for t in get_tool_definitions(toolsets, quiet_mode=True)}
    assert "connector_read" in names(WAKE_TOOLSETS)
    assert "connector_read" not in names(None)  # "all toolsets"
    assert "connector_read" not in names(["hermes-cli"])
