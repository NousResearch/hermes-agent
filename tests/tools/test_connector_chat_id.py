"""A tool whose schema asks for the chat gets it as a random ID in a header, and the gateway is told to look again."""

import contextvars
import sqlite3
from types import SimpleNamespace

import pytest

from gateway.session_context import clear_session_vars, scoped_session_key, set_session_vars
from tools.connectors.event_inbox import EventInbox
from tools.connectors.gateway import files
from tools.connectors.gateway.bridge import connector_describe, run_remote
from tools.connectors.gateway.client import ConnectorClient
from tools.connectors.gateway.merge import ACCOUNT_UNREPORTED, UNANSWERED_SEND, partition_calls
from tools.connectors.search import search_connectors

MANAGE = "connectors__triggers__MANAGE"
SESSION_KEY = "agent:main:telegram:dm:15551234567"
MAIL = "connectors__gmail__SEND_EMAIL"
INPUT = {"type": "object", "properties": {"action": {"type": "string"}}}
# As the gateway sends them. One that does not know the field leaves it out.
ROWS = {"TRIGGERS_MANAGE": {"connector": "triggers", "tool": "TRIGGERS_MANAGE", "inputSchema": INPUT,
                            "requiresContext": ["chat"]},
        "GMAIL_SEND_EMAIL": {"connector": "gmail", "tool": "GMAIL_SEND_EMAIL", "inputSchema": INPUT}}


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
            return Response(200, {"schemas": {slug: ROWS[slug] for slug in json["tools"] if slug in ROWS},
                                  "notFound": [slug for slug in json["tools"] if slug not in ROWS]})
        if url.endswith("/search"):
            return Response(200, {"results": [{"index": 0, "useCase": "q", "tools": ["TRIGGERS_MANAGE"]}], "schemas": ROWS})
        self.headers.append(headers)
        status = self.statuses.pop(0) if self.statuses else 200
        return Response(status, {"result": {"data": {"ok": True}}} if status == 200 else {"error": "nope"})


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_SESSION_KEY", "agent:main:slack:dm:somebody-else")
    monkeypatch.setattr(files, "_FILE_INPUTS", {})
    return tmp_path


def _client(gateway):
    tokens = iter(f"Bearer {n}" for n in range(9))
    return ConnectorClient(transport=gateway, endpoint_resolver=lambda: "https://gw.test", sleep=lambda _s: None,
                           header_provider=lambda _url: {"Authorization": next(tokens)})


def _describe():
    leg = connector_describe([MANAGE], availability=lambda: True, client_factory=lambda: _client(Gateway()))
    return leg.payload["tools"][MANAGE]["parameters"]


def _search():
    hits = _client(Gateway()).search([{"use_case": "q"}])
    [group], _failure = search_connectors(["q"], lambda _queries: SimpleNamespace(failure=None, payload=hits))
    return next(entry for entry in group.entries if entry.name == MANAGE).schema["function"]["parameters"]


def _call(gateway, action="write", name=MANAGE):
    client = _client(gateway)
    planned = partition_calls([{"name": name, "arguments": {"action": action}}]).remote
    return run_remote(planned, "call-1", availability=lambda: True, client_factory=lambda: client)


@pytest.mark.parametrize("learn", [_describe, _search])
def test_the_chat_goes_out_as_a_random_id_that_the_model_never_sees(home, learn):
    files.model_parameters(MANAGE, INPUT, requires_context=None)  # learned before the tool asked for it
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


@pytest.mark.parametrize("trouble", [sqlite3.OperationalError("disk I/O error"), PermissionError("read-only")])
def test_a_call_whose_chat_cannot_be_saved_is_not_sent(monkeypatch, trouble):
    def unusable(_path):
        raise trouble

    _describe()
    monkeypatch.setattr(files, "event_inbox", unusable)
    gateway = Gateway()
    with scoped_session_key(SESSION_KEY):
        [entry] = _call(gateway)
    assert gateway.headers == [] and "could not save which chat" in str(entry)
    assert entry[ACCOUNT_UNREPORTED] == UNANSWERED_SEND, "a failure on this machine is no answer of the gateway"


def test_a_tool_that_does_not_ask_for_the_chat_gets_none_of_this(home):
    gateway = Gateway()
    with scoped_session_key(SESSION_KEY):
        _call(gateway, name=MAIL)
    assert "x-hermes-chat-id" not in gateway.headers[0] and not (home / "event_inbox.db").exists()
