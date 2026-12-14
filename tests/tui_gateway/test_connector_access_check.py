"""The Connections page's access check over the real RPC dispatch (``connectors.check`` / ``connectors.checks``).

- nothing is read without consent, and a tool or app without a read-only check is refused before any call
- a read reports a status only: the response never reaches the reply or the stored record
- a read answered by a different account than the one picked is not a success, and is never recorded as one
"""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

from hermes_constants import get_hermes_home
from tools import calls as tool_calls
from tools.connectors import reads
from tools.connectors.access_check import CHECK_TTL_SECONDS
from tui_gateway import server

SECRET = "quarterly numbers nobody may log"


class _Transport:
    """Collects the frame a long handler writes back instead of returning."""

    def __init__(self):
        self.frames = []
        self.arrived = threading.Event()

    def write(self, obj):
        self.frames.append(obj)
        self.arrived.set()
        return True

    def close(self):
        pass


def _rpc(method, **params):
    transport = _Transport()
    reply = server.dispatch({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, transport)
    if reply is not None:
        return reply
    assert transport.arrived.wait(5), "no reply"
    return next(frame for frame in transport.frames if frame.get("id") == 1)


@pytest.fixture
def gmail(monkeypatch):
    """A signed-in profile whose gmail listing has one read tool and one write tool."""
    dispatched: list[tuple[str, dict]] = []
    reply: dict = {"response": {"messages": [{"id": "m1", "snippet": SECRET}]}, "account": "work"}
    tools = [SimpleNamespace(slug="GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID", facet="read"),
             SimpleNamespace(slug="GMAIL_SEND_EMAIL", facet="write")]
    monkeypatch.setattr("tools.connectors.connectors_available", lambda: True)
    monkeypatch.setattr(reads.gateway_config, "connectors_available", lambda: True)
    monkeypatch.setattr(reads.gateway_config, "guest_identity_pending", lambda: False)
    monkeypatch.setattr(reads.portal_client, "PortalConnectorClient", lambda: object())
    monkeypatch.setattr(reads.tools_cache, "read_tools", lambda slug, client: SimpleNamespace(tools=tools))

    def handle(name, args, **_ids):
        dispatched.append((name, args))
        return json.dumps(reply)

    monkeypatch.setattr(tool_calls, "handle_function_call", handle)
    return SimpleNamespace(dispatched=dispatched, reply=reply)


def _check(**params):
    return _rpc("connectors.check", **{"slug": "gmail", "tool": "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID",
                                       "account": "work", "arguments": {"message_id": "m1"}, **params})


def test_check_reads_one_item_as_the_picked_account_and_keeps_only_its_status(gmail):
    assert _rpc("connectors.check", slug="gmail", tool="GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID")["error"]["code"] == 4000
    assert _check(consent=False)["error"]["code"] == 4000
    assert _check(consent=True, tool="GMAIL_SEND_EMAIL")["result"]["status"] == "refused"
    assert gmail.dispatched == []

    ok = _check(consent=True)["result"]
    assert gmail.dispatched == [("connectors__gmail__FETCH_MESSAGE_BY_MESSAGE_ID",
                                 {"message_id": "m1", "connector_alias": "work"})]
    assert ok["status"] == "ok" and ok["answered_by"] == "work"
    assert ok["record"]["expires_at"] == ok["record"]["last_success_at"] + CHECK_TTL_SECONDS
    stored = (get_hermes_home() / "connectors" / "access_checks.json").read_text()
    assert SECRET not in json.dumps(ok) and SECRET not in stored and "m1" not in stored

    gmail.reply["account"] = "home"
    wrong = _check(consent=True)["result"]
    assert wrong["status"] == "wrong_account" and wrong["answered_by"] == "home"
    assert wrong["record"]["last_success_at"] == ok["record"]["last_success_at"]

    listed = _rpc("connectors.checks", slug="gmail")["result"]
    assert "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID" in listed["read_tools"]
    assert "GMAIL_SEND_EMAIL" not in listed["read_tools"]
    assert [(r["account"], r["last_status"]) for r in listed["records"]] == [("work", "wrong_account")]


def test_an_app_with_no_read_only_tool_is_refused_before_any_call(gmail):
    assert _rpc("connectors.checks", slug="dropbox")["result"] == {"read_tools": [], "records": []}
    refused = _rpc("connectors.check", slug="dropbox", tool="DROPBOX_UPLOAD_FILE", consent=True)["result"]
    assert refused["status"] == "refused" and refused["record"]["last_success_at"] is None
    assert gmail.dispatched == []
