"""A tool whose schema asks for the chat gets it as a random ID in a header, and the gateway is told to look again."""

import contextvars
from types import SimpleNamespace

import pytest

from gateway.session_context import clear_session_vars, scoped_session_key, set_session_vars
from tools.connectors.event_inbox import EventInbox
from tools.connectors.gateway import files
from tools.connectors.gateway.bridge import connector_describe, run_remote
from tools.connectors.gateway.client import ConnectorClient
from tools.connectors.gateway.merge import partition_calls
from tools.connectors.search import search_connectors

MANAGE = "connectors__triggers__MANAGE"
SESSION_KEY = "agent:main:telegram:dm:15551234567"
ROW = {"connector": "triggers", "tool": "TRIGGERS_MANAGE", "description": "d", "file_downloadable": None,
       "input_schema": {"type": "object", "properties": {"action": {"type": "string"}}}, "requires_context": ["chat"]}


class Response:
    headers: dict = {}

    def __init__(self, status_code, body):
        self.status_code, self._body = status_code, body

    def json(self):
        return self._body


class Gateway:
    def __init__(self, *statuses):
        self.statuses, self.headers = list(statuses), []

    def request(self, method, url, *, headers=None, json=None, timeout=None):
        if url.endswith("/schemas"):
            return Response(200, {"schemas": {}, "notFound": json["tools"]})
        self.headers.append(headers)
        status = self.statuses.pop(0) if self.statuses else 200
        return Response(status, {"result": {"data": {"ok": True}}} if status == 200 else {"error": "nope"})


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_SESSION_KEY", "agent:main:slack:dm:somebody-else")
    monkeypatch.setattr(files, "_FILE_INPUTS", {})
    return tmp_path


def _describe():
    leg = connector_describe([MANAGE], availability=lambda: True, client_factory=lambda: SimpleNamespace(
        schemas=lambda slugs: {"schemas": {"TRIGGERS_MANAGE": ROW}, "not_found": []}))
    return leg.payload["tools"][MANAGE]["parameters"]


def _search():
    hits = {"results": [{"use_case": "q", "tools": ["TRIGGERS_MANAGE"]}], "schemas": {"TRIGGERS_MANAGE": ROW}}
    [group], _failure = search_connectors(["q"], lambda _queries: SimpleNamespace(failure=None, payload=hits))
    return group.entries[0].schema["function"]["parameters"]


def _call(gateway, action="write", name=MANAGE):
    tokens = iter(f"Bearer {n}" for n in range(9))
    client = ConnectorClient(transport=gateway, endpoint_resolver=lambda: "https://gw.test", sleep=lambda _s: None,
                             header_provider=lambda _url: {"Authorization": next(tokens)})
    planned = partition_calls([{"name": name, "arguments": {"action": action}}]).remote
    return run_remote(planned, "call-1", availability=lambda: True, client_factory=lambda: client)


@pytest.mark.parametrize("learn", [_describe, _search])
def test_the_chat_goes_out_as_a_random_id_that_the_model_never_sees(home, learn):
    assert set(learn()["properties"]) == {"action"}
    gateway = Gateway(401, 503)  # a renewed sign-in and a retry carry it too
    with scoped_session_key(SESSION_KEY):
        _call(gateway)
        _call(gateway, "edit")
        contextvars.copy_context().run(_call, gateway)  # a subagent runs in a copy of its parent's context
    with scoped_session_key("agent:main:cli:dm:2"):
        _call(gateway)
    *same, other = [headers["x-hermes-chat-id"] for headers in gateway.headers]
    assert len(same) == 5 and len(set(same)) == 1 and other != same[0]
    assert same[0].startswith("c_") and len(same[0]) >= 24 and "15551234567" not in same[0]
    inbox = EventInbox(home / "event_inbox.db")
    assert inbox.chat_id_for("default", SESSION_KEY) == same[0], "saved, so an event finds its way back"
    assert inbox.asked() == 4


def test_a_call_outside_a_chat_says_so_and_never_borrows_one():
    _describe()
    gateway = Gateway()
    _call(gateway)
    tokens = set_session_vars(platform="", chat_id="")  # what a scheduled job binds
    try:
        _call(gateway)
    finally:
        clear_session_vars(tokens)
    assert [headers["x-hermes-chat-id"] for headers in gateway.headers] == ["none", "none"]


def test_a_tool_that_does_not_ask_for_the_chat_gets_none_of_this(home):
    files.model_parameters("connectors__gmail__SEND_EMAIL", ROW["input_schema"], requires_context=None)
    gateway = Gateway()
    with scoped_session_key(SESSION_KEY):
        _call(gateway, name="connectors__gmail__SEND_EMAIL")
    assert "x-hermes-chat-id" not in gateway.headers[0] and not (home / "event_inbox.db").exists()
