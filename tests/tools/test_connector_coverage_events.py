"""Every connector call leaves one content-free coverage record in the profile's own log.

The record joins actor, account, action, decision and outcome by request id, never carries the
call's arguments, response data or credentials, and leaves what the hosted side never reported
(its policy revision, the provider's own confirmation) as unknown."""

import base64
import json

import pytest

from tools.connectors.gateway.bridge import run_remote
from tools.connectors.gateway.client import ConnectorClient
from tools.connectors.gateway.merge import partition_calls
from tools.connectors.portal.client import PortalConnectorClient

SECRET_ARG = "fixture-secret-body-text"
SECRET_DATA = "fixture-mailbox-content"


class _Response:
    def __init__(self, status, body, request_id):
        self.status_code, self._body, self.text = status, body, json.dumps(body)
        self.headers = {"x-request-id": request_id}

    def json(self):
        return self._body


class _Transport:
    """Answers schema lookups by listing every asked tool, and execute calls from ``replies`` in order."""

    def __init__(self, *replies):
        self.replies = list(replies)

    def request(self, method, url, *, headers=None, json=None, timeout=None):
        if url.endswith("/schemas"):
            schemas = {slug: {"connector": slug.split("_")[0].lower(), "tool": slug, "inputSchema": {}}
                       for slug in (json or {})["tools"]}
            return _Response(200, {"schemas": schemas, "notFound": []}, "req-schemas")
        return _Response(*self.replies.pop(0))


def _jwt(sub):
    claims = base64.urlsafe_b64encode(json.dumps({"sub": sub}).encode()).decode().rstrip("=")
    return f"e30.{claims}.sig"


def _seed_tools_cache(home, token):
    """The portal tools listing as the Connections page caches it, for a synthetic member."""
    portal = PortalConnectorClient(endpoint_resolver=lambda: "https://portal.test",
                                   header_provider=lambda url: {"Authorization": f"Bearer {token}"})
    from tools.connectors.portal.tools_cache import _cache_path, _member_key

    path = _cache_path(portal.origin(), _member_key(token), "gmail")
    path.parent.mkdir(parents=True, exist_ok=True)
    tool = {"name": "n", "description": "d", "hints": [], "categories": [], "noAuth": False, "deprecated": False}
    path.write_text(json.dumps({
        "connector": "gmail", "toolkit_version": "1", "etag": "e", "fetched_at": 0.0,
        "tools": [{**tool, "slug": "GMAIL_FETCH_EMAILS", "facet": "read"},
                  {**tool, "slug": "GMAIL_SEND_EMAIL", "facet": "write"}],
    }))
    return portal


def _events(home):
    path = home / "logs" / "connector-events.log"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def test_allowed_read_and_blocked_write_trace_from_policy_to_outcome(home, monkeypatch):
    token = _jwt("fixture-member")
    portal = _seed_tools_cache(home, token)
    monkeypatch.setattr("tools.connectors.coverage.portal_client", lambda: portal)
    policy = PortalConnectorClient(
        transport=_Transport((200, {"layers": [], "effective": {
            "version": 1, "revision": "rev-7", "issuedAtMs": 1, "mode": "allow", "connectors": ["gmail"],
            "tools": {"gmail": {"disable": ["GMAIL_SEND_EMAIL"]}}}}, "req-policy")),
        endpoint_resolver=lambda: "https://portal.test",
        header_provider=lambda url: {"Authorization": f"Bearer {token}"})
    policy.policy()

    transport = _Transport(
        (200, {"result": {"connector": "gmail", "tool": "GMAIL_FETCH_EMAILS", "data": {"body": SECRET_DATA},
                          "account": "work"}}, "req-read"),
        (403, {"code": "TOOL_NOT_ALLOWED", "message": "Turned off by your policy."}, "req-write"),
    )
    client = ConnectorClient(transport=transport, endpoint_resolver=lambda: "https://tool-gateway.test",
                             header_provider=lambda url: {"Authorization": f"Bearer {token}"})
    calls = [{"name": "connectors__gmail__fetch_emails", "arguments": {"query": SECRET_ARG}},
             {"name": "connectors__gmail__send_email", "arguments": {"body": SECRET_ARG}}]
    run_remote(partition_calls(calls).remote, "call-1", availability=lambda: True,
               client_factory=lambda: client, turn_id="turn-1")

    events = _events(home)
    policy_event, read, write = events
    assert policy_event["event"] == "connector_policy"
    assert (policy_event["policy_revision"], policy_event["request_id"]) == ("rev-7", "req-policy")
    assert {k: read[k] for k in ("request_id", "dispatch", "turn", "connector", "account", "action", "decision",
                                  "decided_by", "outcome")} == {
        "request_id": "req-read", "dispatch": "call-1", "turn": "turn-1", "connector": "gmail",
        "account": "work", "action": "read", "decision": "allowed", "decided_by": "gateway", "outcome": "ok"}
    assert {k: write[k] for k in ("request_id", "action", "decision", "decided_by", "outcome")} == {
        "request_id": "req-write", "action": "write", "decision": "denied", "decided_by": "gateway",
        "outcome": "TOOL_NOT_ALLOWED"}
    for event in (read, write):
        # The gateway reports no per-call policy revision and no provider-side confirmation.
        assert event["policy_revision"] is None and event["service_confirmation"] == "unknown"
    raw = (home / "logs" / "connector-events.log").read_text()
    assert SECRET_ARG not in raw and SECRET_DATA not in raw and token not in raw


def test_agent_off_write_is_recorded_as_a_local_denial_in_this_profile_only(home, tmp_path_factory, monkeypatch):
    import hermes_yaml as yaml

    (home / "config.yaml").write_text(yaml.safe_dump({"tools": {"connectors": {"disabled_connectors": ["gmail"]}}}))
    monkeypatch.setattr("tools.connectors.coverage.portal_client", lambda: None)
    client = ConnectorClient(transport=_Transport(), endpoint_resolver=lambda: "https://tool-gateway.test",
                             header_provider=lambda url: {"Authorization": "Bearer t"})
    run_remote(partition_calls([{"name": "connectors__gmail__send_email", "arguments": {"body": SECRET_ARG}}]).remote,
               "call-2", availability=lambda: True, client_factory=lambda: client)

    (event,) = _events(home)
    assert (event["request_id"], event["decision"], event["decided_by"], event["outcome"], event["action"]) == (
        None, "denied", "agent", "CONNECTOR_OFF_FOR_AGENT", "unknown")
    other = tmp_path_factory.mktemp("other-profile")
    assert _events(other) == []
