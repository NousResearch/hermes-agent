"""Hosted script reads through the real pipeline (``tools.calls``, the bridge, the files layer, the connector
client) to a scripted gateway: only the verified vendor slug is ever sent, a result without the call's
response is no success, and a call refused before it was sent is a refusal (exit 2), not a retryable failure."""

from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace

import pytest

from agent.runtime_scope import bind_state
from tests.tools._connector_effect_fixtures import _MISS, _Response, _Wire, _real_client
from tests.tools.test_sandbox_scope_conformance import A
from tools import calls as tool_calls
from tools.connectors import reads
from tools.connectors.read_request import ConnectorReadError, Failure, ReadRequest
from tools.connectors.reads import connector_read


class _RecordingWire(_Wire):
    def __init__(self, *outcomes):
        super().__init__(*outcomes)
        self.looked_up: list[list[str]] = []

    def request(self, method, url, *, headers=None, json=None, timeout=None):
        if url.endswith("/schemas"):
            self.looked_up.append(json["tools"])
        return super().request(method, url, headers=headers, json=json, timeout=timeout)

    @property
    def sent(self) -> list[str]:
        return [body["call"]["tool"] for body in self.executes]


def _found(slug: str) -> _Response:
    return _Response(200, {"result": {"connector": "gmail", "tool": slug, "data": {"messages": []}}})


@pytest.fixture
def read_gmail(monkeypatch):
    """Signed in, with connectors in the session; ``read_gmail(wire, slug)`` reads the allow-listed ``slug``."""
    from hermes_cli import plugins

    manager = plugins.PluginManager()
    monkeypatch.setattr(plugins, "_plugin_manager", manager)
    monkeypatch.setattr(plugins, "_delivery_manager", lambda: manager)
    monkeypatch.setattr(tool_calls, "_select_tool_names", lambda *_a, **_k: {"manage_connections"})
    monkeypatch.setattr(reads.gateway_config, "connectors_availability", lambda: reads.gateway_config.Availability(True))
    monkeypatch.setattr(reads.gateway_config, "guest_identity_pending", lambda: False)
    monkeypatch.setattr(reads.portal_client, "PortalConnectorClient", lambda: object())

    def read(wire, slug="GMAIL_FETCH_EMAILS", **arguments):
        _real_client(monkeypatch, wire)
        monkeypatch.setattr(reads, "READ_ALLOWLIST", {"gmail": frozenset({slug})})
        monkeypatch.setattr(reads.tools_cache, "read_tools", lambda *_a, **_k: SimpleNamespace(
            stale=False, tools=[SimpleNamespace(slug=slug, facet="read")]))
        return connector_read(ReadRequest(app="gmail", tool=slug, arguments=arguments))

    read.hooks = manager._hooks
    return read


@pytest.mark.parametrize("slug", ["GMAIL_FETCH_EMAILS", "FETCH_EMAILS"], ids=["prefixed", "literal"])
def test_a_read_sends_only_the_slug_it_verified(read_gmail, monkeypatch, slug):
    """Both slugs compose the same tool name; a read looks up and sends the one that was allow-listed and
    marked read, and its miss is final. An ordinary call of that name keeps its literal-slug retry."""
    missed = _RecordingWire(_MISS, _found("FETCH_EMAILS"))
    with pytest.raises(ConnectorReadError) as raised:
        read_gmail(missed, slug, query="x")
    assert raised.value.failure is Failure.refused
    assert missed.sent == [slug] and missed.looked_up == [[slug]]

    answered = _RecordingWire(_found(slug))
    assert read_gmail(answered, slug, query="x") == {"response": {"messages": []}}
    assert answered.sent == [slug]

    ordinary = _RecordingWire(_MISS, _found("FETCH_EMAILS"))
    _real_client(monkeypatch, ordinary)
    result = json.loads(tool_calls.handle_function_call("connectors__gmail__FETCH_EMAILS", {}))
    assert result == {"response": {"messages": []}}
    assert ordinary.sent == ["GMAIL_FETCH_EMAILS", "FETCH_EMAILS"]


@pytest.mark.parametrize("slug", ["GMAIL_FETCH_EMAILS", "FETCH_EMAILS"], ids=["prefixed", "literal"])
def test_a_watched_read_carries_its_connection_and_its_verified_slug_together(read_gmail, monkeypatch, slug):
    """A watched account's read in the awareness chat: the gateway gets the pinned connection id (no name)
    and the one slug the read verified, and the outward check judges that slug, so no card is shown."""
    from awareness.session import AWARENESS_SESSION_ID, ensure_session, open_store

    store = open_store()
    ensure_session(store)
    store.close()
    monkeypatch.setattr("awareness.outward.request_elicitation_consent", lambda *_a, **_k: pytest.fail("a read asks no one"))
    read_gmail(_RecordingWire(_found(slug)), slug)  # lists and allows ``slug``
    wire = _RecordingWire(_found(slug))
    _real_client(monkeypatch, wire)
    pinned = ReadRequest(app="gmail", tool=slug, arguments={"query": "x"}, account="work", connection_id="conn_1")
    assert connector_read(pinned, attended=True, session_id=AWARENESS_SESSION_ID) == {"response": {"messages": []}}
    (call,) = [body["call"] for body in wire.executes]
    assert (call["tool"], call["account"], call["arguments"]) == (slug, "conn_1", {"query": "x"})


@pytest.mark.parametrize("replaced", ["3 new messages", "{}", "[]", '{"error": null}', '{"response": null}'])
def test_a_result_without_the_response_is_a_failed_read(read_gmail, replaced):
    """A transform_tool_result plugin may replace the result. Without a ``response`` there is nothing to hand
    the script, so the read fails instead of printing null; a response that is null is still a success."""
    read_gmail.hooks["transform_tool_result"] = [lambda **_k: replaced]
    wire = _RecordingWire(_found("GMAIL_FETCH_EMAILS"))
    if replaced == '{"response": null}':
        assert read_gmail(wire) == {"response": None}
        return
    with pytest.raises(ConnectorReadError) as raised:
        read_gmail(wire)
    assert raised.value.failure is Failure.failed and "gave no response" in str(raised.value)


@pytest.mark.parametrize("scope", ["hosted-agent", "session-without-connectors"])
def test_a_call_refused_before_the_hooks_is_a_refusal(read_gmail, monkeypatch, scope):
    if scope == "session-without-connectors":
        monkeypatch.setattr(tool_calls, "_select_tool_names", lambda *_a, **_k: set())
    wire = _RecordingWire()
    with bind_state(A) if scope == "hosted-agent" else contextlib.nullcontext():
        with pytest.raises(ConnectorReadError, match="not available") as raised:
            read_gmail(wire)
    assert raised.value.failure is Failure.refused
    assert wire.routes == []
