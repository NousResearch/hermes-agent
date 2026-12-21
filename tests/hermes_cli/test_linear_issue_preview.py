"""Linear issue previews for chat links: validation, credential ladder, normalization, cache, route."""

import asyncio
import email.message
import io
import json
import threading
import urllib.error
from concurrent.futures import Future

import pytest

from agent.secret_scope import reset_secret_scope, set_secret_scope
from hermes_cli import linear_issue_preview as lp
from hermes_cli import web_server
from hermes_cli.web_routers import linear as linear_router

pytest.importorskip("starlette.testclient")
from starlette.testclient import TestClient
from tests.waiting import wait_until

SECRET = "lin_api_supersecretvalue"
# A wall-clock epoch (seconds) in the range real Linear reset headers live in.
NOW = 1_765_000_000
# The autouse fixture stubs these; tests that exercise the real ones use the originals.
_REAL_CONNECTOR_READY = lp._connector_ready
_REAL_API_KEY = lp._api_key


def _issue(**over):
    issue = {
        "identifier": "HADESK-455",
        "title": "Show Linear previews in chat",
        "description": "## Goal\n\n<!-- hidden -->Show **live** state for [links](https://x.y) in chat.",
        "url": "https://linear.app/nous/issue/HADESK-455/show-linear-previews",
        "priority": 2,
        "priorityLabel": "High",
        "updatedAt": "2026-12-05T08:00:44.000Z",
        "state": {"name": "In Progress", "type": "started", "color": "#f2c94c"},
        "assignee": {"name": "Ada Lovelace", "displayName": "ada"},
        "team": {"key": "HADESK", "name": "Hermes Desktop"},
        "project": {"name": "Desktop polish"},
        "labels": {
            "nodes": [
                {"name": "Feature", "color": "#BB87FC"},
                {"name": "UI", "color": "red"},
                {"name": "Chat", "color": "#abc"},
                {"name": "Extra", "color": "#000000"},
            ]
        },
    }
    issue.update(over)
    return issue


def _data(org="nous", **over):
    data = {"issue": _issue(**over)}
    if org is not None:
        data["organization"] = {"urlKey": org}
    return data


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    lp.clear_cache()
    monkeypatch.delenv("LINEAR_API_KEY", raising=False)
    monkeypatch.setattr(lp, "_connector_ready", lambda: False)
    yield
    lp.clear_cache()


class _Api:
    """Records direct API calls; answers per key from ``answers`` (a data dict or an error)."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def __call__(self, identifier, key):
        self.calls.append((identifier, key))
        answer = self.answers.get(key, self.answers.get("*"))
        if isinstance(answer, Exception):
            raise answer
        return answer


class _Connector:
    """Stands in for ``ConnectorClient.execute``: records identifiers, answers with ``results``."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def __call__(self, identifier):
        self.calls.append(identifier)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _with_key(monkeypatch, key=SECRET):
    monkeypatch.setattr(lp, "_api_key", lambda: key)


def _with_connector(monkeypatch, answer):
    connector = _Connector(answer)
    monkeypatch.setattr(lp, "_connector_ready", lambda: True)
    monkeypatch.setattr(lp, "_connector_execute", connector)
    return connector


def _status(fn):
    with pytest.raises(lp.LinearPreviewError) as info:
        fn()
    return info.value


# ── validation ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "workspace,identifier",
    [
        ("", "ABC-1"),
        ("-nous", "ABC-1"),
        ("_nous", "ABC-1"),
        ("a" * 65, "ABC-1"),
        ("nous/x", "ABC-1"),
        ("nous.app", "ABC-1"),
        ("nous", ""),
        ("nous", "ABC"),
        ("nous", "ABC-0"),
        ("nous", "ABC-01"),
        ("nous", "1BC-1"),
        ("nous", "ABCDEFGHIJK-1"),
        ("nous", "ABC-12345678901"),
        ("nous", "AB_C-1"),
        ("nous", "ABC-1/../x"),
        ("nous", "ABC-١٢"),
        ("nous", "ABC-²"),
    ],
)
def test_validate_rejects_malformed(workspace, identifier):
    assert _status(lambda: lp.validate_issue_ref(workspace, identifier)).status == 400


def test_validate_canonicalizes_identifier_to_upper_case():
    assert lp.validate_issue_ref("nous", "hadesk-455") == ("nous", "HADESK-455")
    assert lp.validate_issue_ref(" Nous-Research_1 ", "a1-9") == ("Nous-Research_1", "A1-9")
    assert lp.validate_issue_ref("a" * 64, "ABCDEFGHIJ-1234567890")[1] == "ABCDEFGHIJ-1234567890"


# ── normalization ─────────────────────────────────────────────────────────────


def test_payload_shape_and_excerpt(monkeypatch):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": _data()}))
    payload = lp.get_issue_preview("Nous", "hadesk-455")
    assert payload == {
        "workspace": "nous",
        "identifier": "HADESK-455",
        "title": "Show Linear previews in chat",
        "stateName": "In Progress",
        "stateType": "started",
        "stateColor": "#f2c94c",
        "priority": 2,
        "priorityLabel": "High",
        "assignee": "Ada Lovelace",
        "teamKey": "HADESK",
        "teamName": "Hermes Desktop",
        "projectName": "Desktop polish",
        "labels": [
            {"name": "Feature", "color": "#BB87FC"},
            {"name": "UI", "color": ""},
            {"name": "Chat", "color": "#abc"},
        ],
        "bodyExcerpt": "Show live state for links in chat.",
        "url": "https://linear.app/nous/issue/HADESK-455/show-linear-previews",
        "updatedAt": "2026-12-05T08:00:44.000Z",
    }


def test_sparse_issue_gets_safe_defaults():
    data = {"issue": {"identifier": "ABC-1", "title": "t", "priority": 9, "state": {"type": "weird", "color": "url(x)"}}}
    payload = lp.normalize_issue("Nous", "ABC-1", data)
    assert payload["workspace"] == "nous"
    assert payload["stateType"] == "unstarted"
    assert payload["stateColor"] == ""
    assert (payload["priority"], payload["priorityLabel"]) == (4, "Low")
    assert payload["assignee"] == payload["projectName"] == payload["teamKey"] == ""
    assert payload["labels"] == []
    assert payload["bodyExcerpt"] == ""
    assert payload["url"] == "https://linear.app/nous/issue/ABC-1"
    assert payload["updatedAt"] == ""


@pytest.mark.parametrize(
    "priority,expected", [(None, 0), (-3, 0), (True, 0), ("2", 0), (0, 0), (1, 1), (3.0, 3), (7, 4)]
)
def test_priority_is_clamped(priority, expected):
    payload = lp.normalize_issue("nous", "ABC-1", {"issue": {"identifier": "ABC-1", "priority": priority}})
    assert payload["priority"] == expected
    assert payload["priorityLabel"] == lp.PRIORITY_LABELS[expected]


@pytest.mark.parametrize("state_type", sorted(lp.STATE_TYPES))
def test_known_state_types_pass_through(state_type):
    data = {"issue": {"identifier": "ABC-1", "state": {"type": state_type.upper()}}}
    assert lp.normalize_issue("nous", "ABC-1", data)["stateType"] == state_type


def test_assignee_falls_back_to_display_name():
    data = {"issue": {"identifier": "ABC-1", "assignee": {"name": "", "displayName": "ada"}}}
    assert lp.normalize_issue("nous", "ABC-1", data)["assignee"] == "ada"


@pytest.mark.parametrize("url", ["javascript:alert(1)", "https://evil.example/issue/ABC-1", "", None])
def test_non_linear_url_falls_back_to_the_canonical_link(url):
    data = {"issue": {"identifier": "ABC-1", "url": url}, "organization": {"urlKey": "nous"}}
    assert lp.normalize_issue("Nous", "ABC-1", data)["url"] == "https://linear.app/nous/issue/ABC-1"


def test_moved_issue_answers_under_its_canonical_identifier():
    data = {"issue": {"identifier": "NEW-9"}, "organization": {"urlKey": "nous"}}
    assert lp.normalize_issue("nous", "OLD-3", data)["identifier"] == "NEW-9"


# ── credential ladder ─────────────────────────────────────────────────────────


def test_api_key_is_used_first_and_connector_is_not_called(monkeypatch):
    _with_key(monkeypatch)
    api = _Api({SECRET: _data()})
    monkeypatch.setattr(lp, "_api_fetch", api)
    connector = _with_connector(monkeypatch, AssertionError("connector must not run"))
    assert lp.get_issue_preview("nous", "HADESK-455")["title"]
    assert api.calls == [("HADESK-455", SECRET)]
    assert connector.calls == []


def test_unconfigured_profile_fails_fast_without_network(monkeypatch):
    monkeypatch.setattr(lp, "_api_fetch", lambda *a: pytest.fail("no key: no direct call"))
    monkeypatch.setattr(lp, "_connector_execute", lambda *a: pytest.fail("no identity: no connector call"))
    error = _status(lambda: lp.get_issue_preview("nous", "ABC-1"))
    assert (error.status, error.detail) == (404, lp.NOT_CONNECTED_DETAIL)
    assert not lp._buckets  # nothing charged


def test_connector_ready_requires_a_nous_token_and_no_pending_guest(monkeypatch):
    from tools.connectors.gateway import config
    import tools.managed_tool_gateway as mtg

    calls = []
    monkeypatch.setattr(config, "connectors_available", lambda: calls.append("available") or True)
    monkeypatch.setattr(config, "guest_identity_pending", lambda: False)
    monkeypatch.setattr(mtg, "peek_nous_access_token", lambda: None)
    real_ready = _REAL_CONNECTOR_READY  # the autouse fixture stubs lp._connector_ready
    assert real_ready() is False
    assert calls == []  # token check first: no availability scan without an identity
    monkeypatch.setattr(mtg, "peek_nous_access_token", lambda: "tok")
    monkeypatch.setattr(config, "guest_identity_pending", lambda: True)
    assert real_ready() is False
    monkeypatch.setattr(config, "guest_identity_pending", lambda: False)
    assert real_ready() is True
    monkeypatch.setattr(config, "connectors_available", lambda: False)
    assert real_ready() is False


def test_connector_ready_fails_closed_on_error(monkeypatch):
    import tools.managed_tool_gateway as mtg

    def boom():
        raise RuntimeError("auth store unreadable")

    monkeypatch.setattr(mtg, "peek_nous_access_token", boom)
    assert _REAL_CONNECTOR_READY() is False


def test_connector_answers_without_a_key_nested_envelope(monkeypatch):
    nested = {"data": {"data": _data(), "errors": None}, "successful": True, "error": None}
    connector = _with_connector(monkeypatch, [{"data": nested, "error": None}])
    payload = lp.get_issue_preview("nous", "hadesk-455")
    assert payload["identifier"] == "HADESK-455"
    assert payload["stateType"] == "started"
    assert connector.calls == ["HADESK-455"]


class _SlugClient:
    """Answers TOOL_NOT_FOUND for every wire slug except ``accepts``."""

    def __init__(self, accepts):
        self.accepts = accepts
        self.slugs = []

    def execute(self, calls):
        self.slugs.append(calls[0].tool)
        if calls[0].tool != self.accepts:
            return [{"error": {"code": "TOOL_NOT_FOUND", "message": "no such tool"}}]
        return [{"data": {"data": _data()}, "error": None}]


@pytest.mark.parametrize(
    ("accepts", "sent"),
    [
        ("LINEAR_RUN_QUERY_OR_MUTATION", ["LINEAR_RUN_QUERY_OR_MUTATION"]),
        ("RUN_QUERY_OR_MUTATION", ["LINEAR_RUN_QUERY_OR_MUTATION", "RUN_QUERY_OR_MUTATION"]),
    ],
)
def test_connector_execute_sends_the_vendor_wire_slug_first(monkeypatch, accepts, sent):
    # The gateway knows the tool by its vendor slug; the bare tool name answers TOOL_NOT_FOUND.
    import tools.connectors.gateway.client as client_mod

    client = _SlugClient(accepts)
    monkeypatch.setattr(client_mod, "ConnectorClient", lambda: client)
    results = lp._connector_execute("HADESK-455")
    assert client.slugs == sent
    assert results[0]["error"] is None


def test_connector_answers_with_a_direct_graphql_envelope(monkeypatch):
    _with_connector(monkeypatch, [{"data": {"data": _data()}, "error": None}])
    assert lp.get_issue_preview("nous", "HADESK-455")["teamKey"] == "HADESK"


def test_connector_answers_with_a_json_string_envelope(monkeypatch):
    body = json.dumps({"data": {"data": _data()}, "successful": True})
    _with_connector(monkeypatch, [{"data": body, "error": None}])
    assert lp.get_issue_preview("nous", "HADESK-455")["teamName"] == "Hermes Desktop"


def test_connector_execute_sends_the_planned_call(monkeypatch):
    import tools.connectors.gateway.client as client_mod

    seen = []

    class FakeClient:
        def execute(self, planned):
            seen.extend(planned)
            return [{"data": {"data": _data()}, "error": None}]

    monkeypatch.setattr(client_mod, "ConnectorClient", FakeClient)
    monkeypatch.setattr(lp, "_connector_ready", lambda: True)
    lp.get_issue_preview("nous", "hadesk-455")
    (call,) = seen
    assert (call.position, call.name, call.connector, call.tool) == (
        0,
        "connectors__linear__RUN_QUERY_OR_MUTATION",
        "linear",
        "LINEAR_RUN_QUERY_OR_MUTATION",
    )
    assert call.arguments == {"query_or_mutation": lp._ISSUE_QUERY, "variables": {"id": "HADESK-455"}}
    assert "organization { urlKey }" in lp._ISSUE_QUERY
    assert "labels(first: 4)" in lp._ISSUE_QUERY


@pytest.mark.parametrize("status", [401, 403])
def test_rejected_key_falls_back_to_the_connector(monkeypatch, status):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": lp._UpstreamError(status)}))
    connector = _with_connector(monkeypatch, [{"data": {"data": _data()}, "error": None}])
    assert lp.get_issue_preview("nous", "HADESK-455")["title"]
    assert connector.calls == ["HADESK-455"]


def test_key_for_another_workspace_falls_back_to_the_connector(monkeypatch):
    _with_key(monkeypatch)
    api = _Api({"*": _data(org="other-org")})
    monkeypatch.setattr(lp, "_api_fetch", api)
    connector = _with_connector(monkeypatch, [{"data": {"data": _data()}, "error": None}])
    assert lp.get_issue_preview("nous", "HADESK-455")["workspace"] == "nous"
    assert len(api.calls) == 1 and connector.calls == ["HADESK-455"]


def test_workspace_mismatch_never_leaks_another_orgs_issue(monkeypatch):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": _data(org="other-org")}))
    error = _status(lambda: lp.get_issue_preview("nous", "HADESK-455"))
    assert (error.status, error.detail) == (404, lp.NOT_FOUND_DETAIL)


def test_connector_workspace_mismatch_is_404(monkeypatch):
    _with_connector(monkeypatch, [{"data": {"data": _data(org="other-org")}, "error": None}])
    assert _status(lambda: lp.get_issue_preview("nous", "HADESK-455")).status == 404


def test_workspace_match_is_case_insensitive(monkeypatch):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": _data(org="NousResearch")}))
    assert lp.get_issue_preview("nousresearch", "HADESK-455")["workspace"] == "NousResearch"


# Answers whose issue can't be tied to a workspace: no organization, or no usable ``urlKey``.
_UNNAMED_ORGS = [
    pytest.param(lambda d: d.pop("organization"), id="organization-missing"),
    pytest.param(lambda d: d.update(organization=None), id="organization-null"),
    pytest.param(lambda d: d.update(organization={}), id="urlKey-missing"),
    pytest.param(lambda d: d.update(organization={"urlKey": None}), id="urlKey-null"),
    pytest.param(lambda d: d.update(organization={"urlKey": ""}), id="urlKey-empty"),
    pytest.param(lambda d: d.update(organization={"urlKey": "   "}), id="urlKey-blank"),
]


def _unnamed(mutate):
    data = _data()
    mutate(data)
    return data


@pytest.mark.parametrize("mutate", _UNNAMED_ORGS)
def test_checked_fails_closed_without_an_organization_url_key(mutate):
    with pytest.raises(lp._UpstreamError) as info:
        lp._checked(_unnamed(mutate), "nous")
    assert (info.value.status, info.value.reason) == (404, lp._AMBIGUOUS)


@pytest.mark.parametrize("mutate", _UNNAMED_ORGS)
def test_key_answer_without_an_organization_url_key_is_404(monkeypatch, mutate):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": _unnamed(mutate)}))
    error = _status(lambda: lp.get_issue_preview("nous", "HADESK-455"))
    assert (error.status, error.detail) == (404, lp.NOT_FOUND_DETAIL)


@pytest.mark.parametrize("mutate", _UNNAMED_ORGS)
def test_connector_answer_without_an_organization_url_key_is_404(monkeypatch, mutate):
    _with_connector(monkeypatch, [{"data": {"data": _unnamed(mutate)}, "error": None}])
    error = _status(lambda: lp.get_issue_preview("nous", "HADESK-455"))
    assert (error.status, error.detail) == (404, lp.NOT_FOUND_DETAIL)


def test_key_answer_without_an_organization_falls_back_to_the_connector(monkeypatch):
    _with_key(monkeypatch)
    api = _Api({"*": _data(org=None)})
    monkeypatch.setattr(lp, "_api_fetch", api)
    connector = _with_connector(monkeypatch, [{"data": {"data": _data()}, "error": None}])
    assert lp.get_issue_preview("nous", "HADESK-455")["workspace"] == "nous"
    assert len(api.calls) == 1 and connector.calls == ["HADESK-455"]


def test_key_and_connector_answers_without_an_organization_are_404(monkeypatch):
    _with_key(monkeypatch)
    api = _Api({"*": _data(org=None)})
    monkeypatch.setattr(lp, "_api_fetch", api)
    connector = _with_connector(monkeypatch, [{"data": {"data": _data(org=None)}, "error": None}])
    error = _status(lambda: lp.get_issue_preview("nous", "HADESK-455"))
    assert (error.status, error.detail) == (404, lp.NOT_FOUND_DETAIL)
    assert len(api.calls) == 1 and connector.calls == ["HADESK-455"]


@pytest.mark.parametrize("status", [0, 500, 502])
def test_key_outage_never_fans_out_to_the_connector(monkeypatch, status):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": lp._UpstreamError(status)}))
    connector = _with_connector(monkeypatch, AssertionError("must not run"))
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-1")).status == 502
    assert connector.calls == []


def test_key_rate_limit_never_fans_out_to_the_connector(monkeypatch):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": lp._UpstreamError(429, 120.0)}))
    connector = _with_connector(monkeypatch, AssertionError("must not run"))
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-1")).status == 429
    assert connector.calls == []


def test_real_not_found_in_the_matching_workspace_does_not_fan_out(monkeypatch):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": {"organization": {"urlKey": "nous"}, "issue": None}}))
    connector = _with_connector(monkeypatch, AssertionError("must not run"))
    error = _status(lambda: lp.get_issue_preview("nous", "ABC-1"))
    assert (error.status, error.detail) == (404, lp.NOT_FOUND_DETAIL)
    assert connector.calls == []


def test_rejected_key_without_a_connector_reports_not_connected(monkeypatch):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": lp._UpstreamError(401)}))
    error = _status(lambda: lp.get_issue_preview("nous", "ABC-1"))
    assert (error.status, error.detail) == (404, lp.NOT_CONNECTED_DETAIL)


# ── connector failures ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "code",
    ["CONNECTION_REQUIRED", "CONNECTION_EXPIRED", "TOOL_NOT_ALLOWED", "ALIAS_REQUIRED", "ALIAS_UNKNOWN", "TOOL_NOT_FOUND"],
)
def test_disconnected_connector_is_404_cached_briefly(monkeypatch, code):
    now = [0.0]
    monkeypatch.setattr(lp, "_clock", lambda: now[0])
    connector = _with_connector(monkeypatch, [{"data": None, "error": {"code": code, "message": "connect Linear"}}])
    error = _status(lambda: lp.get_issue_preview("nous", "ABC-1"))
    assert (error.status, error.detail) == (404, lp.NOT_CONNECTED_DETAIL)
    now[0] += lp.TTL_ERROR_S - 1
    _status(lambda: lp.get_issue_preview("nous", "ABC-1"))
    assert len(connector.calls) == 1
    now[0] += 2
    connector.answer = [{"data": {"data": _data(identifier="ABC-1")}, "error": None}]
    assert lp.get_issue_preview("nous", "ABC-1")["identifier"] == "ABC-1"


def test_gateway_auth_error_is_404(monkeypatch):
    from tools.connectors.gateway.errors import GatewayAuthError

    _with_connector(monkeypatch, GatewayAuthError("no token", code="NO_TOKEN", status=401))
    error = _status(lambda: lp.get_issue_preview("nous", "ABC-1"))
    assert (error.status, error.detail) == (404, lp.NOT_CONNECTED_DETAIL)


def test_gateway_unavailable_is_404(monkeypatch):
    from tools.connectors.gateway.errors import GatewayUnavailable

    _with_connector(monkeypatch, GatewayUnavailable("no origin", code="NO_ORIGIN"))
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-1")).status == 404


def test_gateway_outage_is_502(monkeypatch):
    from tools.connectors.gateway.errors import ToolGatewayError

    _with_connector(monkeypatch, ToolGatewayError("boom", code="HTTP_503", status=503, retryable=True))
    error = _status(lambda: lp.get_issue_preview("nous", "ABC-1"))
    assert (error.status, error.detail) == (502, lp.UNAVAILABLE_DETAIL)


@pytest.mark.parametrize("exc", [RuntimeError("bug"), ConnectionError("reset"), ValueError("bad json")])
def test_unexpected_connector_failures_are_502(monkeypatch, exc):
    _with_connector(monkeypatch, exc)
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-1")).status == 502
    assert not lp._inflight


def test_gateway_rate_limit_is_429_and_cools_down(monkeypatch):
    from tools.connectors.gateway.errors import RateLimited

    now = [0.0]
    monkeypatch.setattr(lp, "_clock", lambda: now[0])
    connector = _with_connector(monkeypatch, RateLimited("slow down", retry_after=300.0, status=429))
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-1")).status == 429
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-2")).status == 429
    assert len(connector.calls) == 1
    assert not lp._cache


def test_provider_rate_limit_code_is_429(monkeypatch):
    _with_connector(monkeypatch, [{"data": None, "error": {"code": "PROVIDER_RATE_LIMITED", "message": "x"}}])
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-1")).status == 429


def test_provider_error_is_502(monkeypatch):
    _with_connector(monkeypatch, [{"data": None, "error": {"code": "PROVIDER_ERROR", "message": "upstream died"}}])
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-1")).status == 502


def test_connector_graphql_not_found_is_404(monkeypatch):
    nested = {
        "data": {"data": None, "errors": [{"message": "Entity not found: Issue"}]},
        "successful": False,
        "error": "Entity not found: Issue",
    }
    _with_connector(monkeypatch, [{"data": nested, "error": None}])
    error = _status(lambda: lp.get_issue_preview("nous", "ABC-1"))
    assert (error.status, error.detail) == (404, lp.NOT_FOUND_DETAIL)


def test_connector_garbage_is_502(monkeypatch):
    _with_connector(monkeypatch, [{"data": "not json", "error": None}])
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-1")).status == 502
    lp.clear_cache()
    _with_connector(monkeypatch, [])
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-1")).status == 502


# ── direct API: HTTP, headers, rate limits ────────────────────────────────────


def _headers(**values):
    message = email.message.Message()
    for name, value in values.items():
        message[name.replace("_", "-")] = str(value)
    return message


class _Urlopen:
    """Answers ``urlopen`` with queued (status, headers, body) tuples and records each request."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        status, headers, body = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if status >= 400:
            raw = json.dumps(body).encode() if body is not None else b""
            raise urllib.error.HTTPError(request.full_url, status, "error", headers, io.BytesIO(raw))
        return _Response(headers, body)


class _Response:
    def __init__(self, headers, body):
        self.headers = headers
        self._body = body

    def read(self):
        return json.dumps(self._body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_api_request_shape_and_bare_authorization(monkeypatch):
    _with_key(monkeypatch)
    upstream = _Urlopen((200, _headers(), {"data": _data()}))
    monkeypatch.setattr(lp.urllib.request, "urlopen", upstream)
    assert lp.get_issue_preview("nous", "hadesk-455")["title"]
    (request,) = upstream.requests
    assert request.full_url == "https://api.linear.app/graphql"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == SECRET  # personal keys carry no Bearer prefix
    body = json.loads(request.data)
    assert body == {"query": lp._ISSUE_QUERY, "variables": {"id": "HADESK-455"}}


def test_bearer_value_is_kept_as_is(monkeypatch):
    _with_key(monkeypatch, "Bearer oauth-token")
    upstream = _Urlopen((200, _headers(), {"data": _data()}))
    monkeypatch.setattr(lp.urllib.request, "urlopen", upstream)
    lp.get_issue_preview("nous", "HADESK-455")
    assert upstream.requests[0].get_header("Authorization") == "Bearer oauth-token"


def test_api_not_found_with_null_data_falls_back_to_the_connector(monkeypatch):
    # issue(id:) is non-null, so a miss nulls the whole answer: the organization is unknown.
    _with_key(monkeypatch)
    errors = [{"message": "Entity not found: Issue", "extensions": {"code": "INPUT_ERROR"}}]
    monkeypatch.setattr(lp.urllib.request, "urlopen", _Urlopen((200, _headers(), {"data": None, "errors": errors})))
    connector = _with_connector(monkeypatch, [{"data": {"data": _data()}, "error": None}])
    assert lp.get_issue_preview("nous", "HADESK-455")["title"]
    assert connector.calls == ["HADESK-455"]


def test_api_not_found_without_connector_is_cached_ten_minutes(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(lp, "_clock", lambda: now[0])
    _with_key(monkeypatch)
    errors = [{"message": "Entity not found: Issue"}]
    upstream = _Urlopen((400, _headers(), {"errors": errors}))
    monkeypatch.setattr(lp.urllib.request, "urlopen", upstream)
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-1")).status == 404
    now[0] += lp.TTL_NOT_FOUND_S - 1
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-1")).status == 404
    assert len(upstream.requests) == 1
    now[0] += 2
    _status(lambda: lp.get_issue_preview("nous", "ABC-1"))
    assert len(upstream.requests) == 2


@pytest.mark.parametrize(
    "status,body",
    [
        (401, None),
        (400, {"errors": [{"message": "Authentication required", "extensions": {"code": "AUTHENTICATION_ERROR"}}]}),
    ],
)
def test_api_auth_failures_map_to_not_connected(monkeypatch, status, body):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp.urllib.request, "urlopen", _Urlopen((status, _headers(), body)))
    error = _status(lambda: lp.get_issue_preview("nous", "ABC-1"))
    assert (error.status, error.detail) == (404, lp.NOT_CONNECTED_DETAIL)


@pytest.mark.parametrize(
    "status,body,headers",
    [
        (400, {"errors": [{"message": "Rate limit exceeded", "extensions": {"code": "RATELIMITED"}}]},
         {"X_RateLimit_Requests_Remaining": 0, "X_RateLimit_Requests_Reset": (NOW + 900) * 1000}),
        (429, None, {"Retry_After": 900}),
        (429, None, {"X_RateLimit_Requests_Reset": NOW + 900}),
    ],
)
def test_rate_limit_cools_down_until_reset_with_zero_upstream_calls(monkeypatch, status, body, headers):
    now = [0.0]
    monkeypatch.setattr(lp, "_clock", lambda: now[0])
    monkeypatch.setattr(lp, "_wall", lambda: float(NOW))
    _with_key(monkeypatch)
    upstream = _Urlopen((status, _headers(**headers), body), (200, _headers(), {"data": _data(identifier="ABC-7")}))
    monkeypatch.setattr(lp.urllib.request, "urlopen", upstream)
    for ident in ("ABC-7", "ABC-8", "ABC-7"):
        error = _status(lambda: lp.get_issue_preview("nous", ident))
        assert (error.status, error.detail) == (429, lp.RATE_LIMITED_DETAIL)
    assert len(upstream.requests) == 1
    assert not lp._cache  # 429 is never cached
    now[0] += 899
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-9")).status == 429
    assert len(upstream.requests) == 1
    now[0] += 2
    assert lp.get_issue_preview("nous", "ABC-7")["identifier"] == "ABC-7"
    assert len(upstream.requests) == 2


@pytest.mark.parametrize(
    "reset,expected",
    [
        ((NOW + 300) * 1000, 300.0),  # epoch milliseconds, as Linear sends them
        (NOW + 300, 300.0),  # epoch seconds
        ((NOW + 5) * 1000, 60.0),
        ((NOW + 90_000) * 1000, 3600.0),
    ],
)
def test_reset_delay_handles_milliseconds_and_is_clamped(monkeypatch, reset, expected):
    monkeypatch.setattr(lp, "_wall", lambda: float(NOW))
    assert lp._reset_delay(_headers(X_RateLimit_Requests_Reset=reset)) == expected


def test_low_remaining_quota_stops_previews_until_reset(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(lp, "_clock", lambda: now[0])
    monkeypatch.setattr(lp, "_wall", lambda: float(NOW))
    _with_key(monkeypatch)
    low = _headers(
        X_RateLimit_Requests_Remaining=10,
        X_RateLimit_Requests_Limit=1500,
        X_RateLimit_Requests_Reset=(NOW + 600) * 1000,
    )
    upstream = _Urlopen((200, low, {"data": _data(identifier="ABC-1")}))
    monkeypatch.setattr(lp.urllib.request, "urlopen", upstream)
    assert lp.get_issue_preview("nous", "ABC-1")["identifier"] == "ABC-1"
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-2")).status == 429
    assert len(upstream.requests) == 1
    now[0] += 601
    lp.get_issue_preview("nous", "ABC-2")
    assert len(upstream.requests) == 2


def test_healthy_remaining_quota_keeps_going_upstream(monkeypatch):
    _with_key(monkeypatch)
    ok = _headers(X_RateLimit_Requests_Remaining=1400, X_RateLimit_Requests_Limit=1500)
    upstream = _Urlopen((200, ok, {"data": _data()}))
    monkeypatch.setattr(lp.urllib.request, "urlopen", upstream)
    for n in range(1, 4):
        lp.get_issue_preview("nous", f"ABC-{n}")
    assert len(upstream.requests) == 3


@pytest.mark.parametrize("status", [500, 503])
def test_api_5xx_is_502_and_cached_briefly(monkeypatch, status):
    now = [0.0]
    monkeypatch.setattr(lp, "_clock", lambda: now[0])
    _with_key(monkeypatch)
    upstream = _Urlopen((status, _headers(), None))
    monkeypatch.setattr(lp.urllib.request, "urlopen", upstream)
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-1")).status == 502
    now[0] += lp.TTL_ERROR_S - 1
    _status(lambda: lp.get_issue_preview("nous", "ABC-1"))
    assert len(upstream.requests) == 1
    now[0] += 2
    _status(lambda: lp.get_issue_preview("nous", "ABC-1"))
    assert len(upstream.requests) == 2


def test_network_failure_is_502(monkeypatch):
    _with_key(monkeypatch)

    def fail(request, timeout=None):
        raise urllib.error.URLError("unreachable")

    monkeypatch.setattr(lp.urllib.request, "urlopen", fail)
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-1")).status == 502


def test_errors_and_logs_never_carry_the_key(monkeypatch, caplog):
    _with_key(monkeypatch)

    def explode(identifier, key):
        raise RuntimeError(f"weird failure with {key}")

    monkeypatch.setattr(lp, "_api_fetch", explode)
    caplog.set_level("DEBUG")
    error = _status(lambda: lp.get_issue_preview("nous", "ABC-1"))
    assert error.status == 502
    assert SECRET not in error.detail
    assert SECRET not in caplog.text.split("Traceback")[0]
    for entry in lp._cache.values():
        assert SECRET not in repr(entry[1])


def test_payload_never_carries_the_key(monkeypatch):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp.urllib.request, "urlopen", _Urlopen((200, _headers(), {"data": _data()})))
    payload = lp.get_issue_preview("nous", "ABC-1")
    assert SECRET not in json.dumps(payload)


# ── cache + coalescing + budget ───────────────────────────────────────────────


@pytest.mark.parametrize(
    "state_type,ttl",
    [("completed", lp.TTL_SETTLED_S), ("canceled", lp.TTL_SETTLED_S), ("started", lp.TTL_ACTIVE_S),
     ("backlog", lp.TTL_ACTIVE_S), ("triage", lp.TTL_ACTIVE_S)],
)
def test_cache_ttl_by_state(monkeypatch, state_type, ttl):
    now = [0.0]
    monkeypatch.setattr(lp, "_clock", lambda: now[0])
    _with_key(monkeypatch)
    api = _Api({"*": _data(state={"name": "x", "type": state_type, "color": "#fff"})})
    monkeypatch.setattr(lp, "_api_fetch", api)
    lp.get_issue_preview("nous", "ABC-1")
    now[0] += ttl - 1
    lp.get_issue_preview("nous", "ABC-1")
    assert len(api.calls) == 1
    now[0] += 2
    lp.get_issue_preview("nous", "ABC-1")
    assert len(api.calls) == 2


def test_cache_key_ignores_workspace_and_identifier_case(monkeypatch):
    _with_key(monkeypatch)
    api = _Api({"*": _data()})
    monkeypatch.setattr(lp, "_api_fetch", api)
    lp.get_issue_preview("nous", "hadesk-455")
    lp.get_issue_preview("NOUS", "HADESK-455")
    assert len(api.calls) == 1


def test_cached_payload_is_a_copy(monkeypatch):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": _data()}))
    lp.get_issue_preview("nous", "ABC-1")["title"] = "mutated"
    assert lp.get_issue_preview("nous", "ABC-1")["title"] == "Show Linear previews in chat"


def test_cache_is_bounded(monkeypatch):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": _data()}))
    monkeypatch.setattr(lp, "BUDGET_AUTH", (1000.0, 0.0))
    for n in range(1, lp.CACHE_MAX_ENTRIES + 20):
        lp.get_issue_preview("nous", f"ABC-{n}")
    assert len(lp._cache) == lp.CACHE_MAX_ENTRIES


def test_concurrent_lookups_share_one_request(monkeypatch):
    _with_key(monkeypatch)
    started = threading.Event()
    release = threading.Event()
    calls = []

    def slow(identifier, key):
        calls.append(identifier)
        started.set()
        release.wait(5)
        return _data()

    monkeypatch.setattr(lp, "_api_fetch", slow)
    real_claim = lp._claim
    followers = []

    def claim(key):
        claimed = real_claim(key)
        if not claimed[3] and claimed[0] is None:
            followers.append(key)
        return claimed

    monkeypatch.setattr(lp, "_claim", claim)
    results = []

    def run():
        results.append(lp.get_issue_preview("nous", "HADESK-455"))

    threads = [threading.Thread(target=run) for _ in range(6)]
    threads[0].start()
    assert started.wait(5)
    for thread in threads[1:]:
        thread.start()
    wait_until(lambda: len(followers) == 5, what="five lookups joined the in-flight request")
    release.set()
    for thread in threads:
        thread.join(5)
    assert len(calls) == 1
    assert len(results) == 6
    assert all(r["identifier"] == "HADESK-455" for r in results)


def test_coalesced_failure_is_raised_to_every_waiter(monkeypatch):
    key = (*lp._scope_id(), "nous", "ABC-1")
    pending = Future()
    lp._inflight[key] = pending
    pending.set_result(lp.LinearPreviewError(404, lp.NOT_FOUND_DETAIL))
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-1")).status == 404


def test_budget_is_charged_only_upstream_and_exhausts_to_429(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(lp, "_clock", lambda: now[0])
    _with_key(monkeypatch)
    api = _Api({"*": _data()})
    monkeypatch.setattr(lp, "_api_fetch", api)
    burst = int(lp.BUDGET_AUTH[0])
    for n in range(1, burst + 1):
        lp.get_issue_preview("nous", f"ABC-{n}")
        lp.get_issue_preview("nous", f"ABC-{n}")  # cache hit: free
    assert len(api.calls) == burst
    error = _status(lambda: lp.get_issue_preview("nous", "ABC-999"))
    assert (error.status, error.detail) == (429, lp.RATE_LIMITED_DETAIL)
    now[0] += 1 / lp.BUDGET_AUTH[1] + 0.01
    lp.get_issue_preview("nous", "ABC-999")
    assert len(api.calls) == burst + 1


def test_over_budget_answers_with_the_expired_preview(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(lp, "_clock", lambda: now[0])
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": _data()}))
    first = lp.get_issue_preview("nous", "ABC-1")
    now[0] += lp.TTL_ACTIVE_S + 1
    lp._start_cooldown(lp._budget_key("key"), 600)
    assert lp.get_issue_preview("nous", "ABC-1") == first


def test_clear_cache_resets_budgets_and_cooldowns(monkeypatch):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": _data()}))
    lp._start_cooldown(lp._budget_key("key"), 600)
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-1")).status == 429
    lp.clear_cache()
    assert lp.get_issue_preview("nous", "ABC-1")["title"]


def test_unexpected_error_is_502_and_logged_without_secrets(monkeypatch):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "normalize_issue", lambda *a: (_ for _ in ()).throw(KeyError("boom")))
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": _data()}))
    assert _status(lambda: lp.get_issue_preview("nous", "ABC-1")).status == 502
    assert not lp._inflight


# ── profile scope ─────────────────────────────────────────────────────────────


def _in_scope(secrets, home, fn):
    token = set_secret_scope(secrets, profile_home=home)
    try:
        return fn()
    finally:
        reset_secret_scope(token)


def test_api_key_is_read_from_the_requesting_profile_scope(monkeypatch):
    monkeypatch.setenv("LINEAR_API_KEY", "launch-secret")
    monkeypatch.setattr(lp, "_api_key", _REAL_API_KEY)
    api = _Api({"profile-b-secret": _data(), "launch-secret": lp._UpstreamError(401)})
    monkeypatch.setattr(lp, "_api_fetch", api)
    payload = _in_scope({"LINEAR_API_KEY": "profile-b-secret"}, "/profiles/b", lambda: lp.get_issue_preview("nous", "ABC-1"))
    assert payload["title"]
    assert [c[1] for c in api.calls] == ["profile-b-secret"]


def test_unscoped_multiplex_read_never_uses_the_ambient_key(monkeypatch):
    from agent import secret_scope

    def unscoped(name, default=None):
        raise secret_scope.UnscopedSecretError(name)

    monkeypatch.setattr(secret_scope, "get_secret", unscoped)
    monkeypatch.setenv("LINEAR_API_KEY", "launch-secret")
    assert _REAL_API_KEY() is None


def test_one_profiles_cached_failure_never_masks_another(monkeypatch):
    monkeypatch.setattr(lp, "_api_key", _REAL_API_KEY)
    api = _Api({"profile-b-secret": _data()})
    monkeypatch.setattr(lp, "_api_fetch", api)
    error = _in_scope({"LINEAR_API_KEY": ""}, "/profiles/a", lambda: _status(lambda: lp.get_issue_preview("nous", "ABC-1")))
    assert error.status == 404
    payload = _in_scope({"LINEAR_API_KEY": "profile-b-secret"}, "/profiles/b", lambda: lp.get_issue_preview("nous", "ABC-1"))
    assert payload["title"]
    assert [c[1] for c in api.calls] == ["profile-b-secret"]


def test_budget_is_per_profile_scope(monkeypatch):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": _data()}))
    _in_scope({}, "/profiles/a", lambda: lp._start_cooldown(lp._budget_key("key"), 600))
    assert _in_scope({}, "/profiles/a", lambda: _status(lambda: lp.get_issue_preview("nous", "ABC-1"))).status == 429
    assert _in_scope({}, "/profiles/b", lambda: lp.get_issue_preview("nous", "ABC-1"))["title"]


# ── route ─────────────────────────────────────────────────────────────────────


@pytest.fixture
def client():
    previous = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.auth_required = False
    test_client = TestClient(web_server.app)
    test_client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    try:
        yield test_client
    finally:
        if previous is None:
            try:
                delattr(web_server.app.state, "auth_required")
            except AttributeError:
                pass
        else:
            web_server.app.state.auth_required = previous


def test_route_returns_payload(client, monkeypatch):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": _data()}))
    res = client.get("/api/linear/issue", params={"workspace": "nous", "identifier": "hadesk-455"})
    assert res.status_code == 200
    body = res.json()
    assert body["identifier"] == "HADESK-455"
    assert set(body) == {
        "workspace", "identifier", "title", "stateName", "stateType", "stateColor", "priority",
        "priorityLabel", "assignee", "teamKey", "teamName", "projectName", "labels", "bodyExcerpt",
        "url", "updatedAt",
    }


@pytest.mark.parametrize(
    "params",
    [{}, {"workspace": "nous"}, {"identifier": "ABC-1"}, {"workspace": "../x", "identifier": "ABC-1"},
     {"workspace": "nous", "identifier": "ABC-0"}, {"workspace": "nous", "identifier": "ABC-١"}],
)
def test_route_rejects_invalid_input_with_400(client, monkeypatch, params):
    monkeypatch.setattr(lp, "_api_fetch", lambda *a: pytest.fail("must not go upstream"))
    assert client.get("/api/linear/issue", params=params).status_code == 400


def test_route_runs_the_lookup_in_the_requested_profile_scope(client, monkeypatch):
    scopes = []

    async def fake_scoped(profile, fn):
        scopes.append(profile)
        return fn()

    monkeypatch.setattr(linear_router, "config_scoped_to_thread", fake_scoped)
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": _data()}))
    res = client.get("/api/linear/issue", params={"workspace": "nous", "identifier": "ABC-1", "profile": "worker"})
    assert res.status_code == 200
    assert scopes == ["worker"]


def test_route_maps_not_connected_to_404(client):
    res = client.get("/api/linear/issue", params={"workspace": "nous", "identifier": "ABC-1"})
    assert res.status_code == 404
    assert res.json()["detail"] == lp.NOT_CONNECTED_DETAIL


def test_route_maps_a_rate_limit_to_429(client, monkeypatch):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": lp._UpstreamError(429, 600.0)}))
    res = client.get("/api/linear/issue", params={"workspace": "nous", "identifier": "ABC-1"})
    assert res.status_code == 429
    assert res.json()["detail"] == lp.RATE_LIMITED_DETAIL


def test_route_maps_an_outage_to_502(client, monkeypatch):
    _with_key(monkeypatch)
    monkeypatch.setattr(lp, "_api_fetch", _Api({"*": lp._UpstreamError(0)}))
    assert client.get("/api/linear/issue", params={"workspace": "nous", "identifier": "ABC-1"}).status_code == 502


def test_route_runs_at_most_four_lookups_at_once(monkeypatch):
    lock = threading.Lock()
    running = [0]
    peak = [0]
    group = threading.Barrier(4, timeout=5)

    def lookup(workspace, identifier):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        group.wait()
        with lock:
            running[0] -= 1
        return {"identifier": identifier}

    monkeypatch.setattr(lp, "get_issue_preview", lookup)

    async def burst():
        return await asyncio.gather(
            *(linear_router.linear_issue_preview_route("nous", f"ABC-{n}") for n in range(1, 21))
        )

    # Two event loops: the cap is per loop, never bound to the first loop that used it.
    for _ in range(2):
        peak[0] = 0
        answers = asyncio.run(burst())
        assert [a["identifier"] for a in answers] == [f"ABC-{n}" for n in range(1, 21)]
        assert peak[0] == linear_router.LINEAR_ISSUE_MAX_CONCURRENT == 4


def test_route_requires_auth():
    unauth = TestClient(web_server.app)
    assert unauth.get("/api/linear/issue", params={"workspace": "nous", "identifier": "ABC-1"}).status_code == 401
