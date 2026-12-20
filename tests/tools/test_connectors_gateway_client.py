"""Behavior tests for ConnectorClient and the bridge entry points.

DI-callable idiom (test_managed_tool_gateway.py precedent): fakes are
injected through the constructor seams — no module mocks, no patching of
transports. FakeTransport records requests and replays queued responses.
"""

import json
import logging
from dataclasses import replace as dataclass_replace

import pytest

from tools.connectors.gateway.bridge import ConnectorLeg, connector_search_hits
from tools.connectors.gateway.client import ConnectorClient
from tools.connectors.gateway.errors import (
    GatewayAuthError,
    GatewayUnavailable,
    IdempotencyConflict,
    ToolGatewayError,
)
from tools.connectors.gateway.names import vendor_slug_candidates


class FakeResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body
        self.text = json.dumps(body)

    def json(self):
        return self._body


class FakeTransport:
    """Records requests; replays queued responses (exceptions raise)."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def request(self, method, url, *, headers=None, json=None, timeout=None):
        self.requests.append(
            {"method": method, "url": url, "headers": dict(headers or {}), "json": json, "timeout": timeout}
        )
        outcome = self.responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_client(transport):
    return ConnectorClient(
        transport=transport,
        endpoint_resolver=lambda: "https://tool-gateway.test",
        header_provider=lambda url: {"Authorization": "Bearer nous-token"},
    )


def execute_envelope(results):
    errors = sum(1 for r in results if r.get("error"))
    return {
        "results": results,
        "successCount": len(results) - errors,
        "errorCount": errors,
        "totalCount": len(results),
    }


PLAN_CALLS = [
    {"name": "connectors__gmail__SEND_EMAIL", "arguments": {"to": "x"}},
    {"name": "connectors__slack__POST_MESSAGE", "arguments": {}},
]


def planned(calls=PLAN_CALLS):
    from tools.connectors.gateway.merge import partition_calls

    return tuple(
        dataclass_replace(
            plan,
            tool=vendor_slug_candidates(plan.connector, plan.tool)[0],
        )
        for plan in partition_calls(calls).remote
    )


# ---------------------------------------------------------------------------
# execute: request shape + idempotency
# ---------------------------------------------------------------------------


def single_result(connector, tool, data):
    return {"result": {"connector": connector, "tool": tool, "data": data}}


def test_execute_sends_one_single_call_request_per_call_with_its_own_key():
    transport = FakeTransport(
        FakeResponse(200, single_result("gmail", "GMAIL_SEND_EMAIL", {"id": "m1"})),
        FakeResponse(200, single_result("slack", "SLACK_POST_MESSAGE", "ok")),
    )
    results = make_client(transport).execute(planned())

    assert [r["url"] for r in transport.requests] == ["https://tool-gateway.test/v1/connectors/execute"] * 2
    assert [r["json"] for r in transport.requests] == [
        {"call": {"connector": "gmail", "tool": "GMAIL_SEND_EMAIL", "arguments": {"to": "x"}}},
        {"call": {"connector": "slack", "tool": "SLACK_POST_MESSAGE", "arguments": {}}},
    ]
    keys = [r["headers"]["x-idempotency-key"] for r in transport.requests]
    assert all(keys) and keys[0] != keys[1]
    assert transport.requests[0]["headers"]["Authorization"] == "Bearer nous-token"
    assert results == [
        {"data": {"id": "m1"}, "error": None},
        {"data": "ok", "error": None},
    ]


def test_execute_result_carries_the_gateway_data_use_requirement():
    gmail = single_result("gmail", "GMAIL_FETCH_EMAILS", {"id": "m1"})
    gmail["result"]["dataUse"] = {"requires": ["no_training"]}
    transport = FakeTransport(FakeResponse(200, gmail), FakeResponse(200, single_result("slack", "SLACK_POST_MESSAGE", "ok")))

    results = make_client(transport).execute(planned())

    assert results == [{"data": {"id": "m1"}, "error": None, "data_use": ["no_training"]},
                       {"data": "ok", "error": None}]


def test_retry_on_5xx_reuses_the_same_idempotency_key():
    transport = FakeTransport(
        FakeResponse(502, {"error": {"code": "BAD_GATEWAY", "message": "upstream"}}),
        FakeResponse(200, single_result("gmail", "GMAIL_SEND_EMAIL", "sent")),
    )
    results = make_client(transport).execute(planned(PLAN_CALLS[:1]))

    assert len(transport.requests) == 2
    first_key = transport.requests[0]["headers"]["x-idempotency-key"]
    second_key = transport.requests[1]["headers"]["x-idempotency-key"]
    assert first_key == second_key
    assert results[0]["data"] == "sent"


def test_retry_on_transport_failure_reuses_key_then_gives_up():
    transport = FakeTransport(
        ConnectionError("reset"), ConnectionError("reset again")
    )
    with pytest.raises(ToolGatewayError) as exc_info:
        make_client(transport).execute(planned(PLAN_CALLS[:1]))
    assert exc_info.value.code == "TRANSPORT_ERROR"
    assert len(transport.requests) == 2
    assert (
        transport.requests[0]["headers"]["x-idempotency-key"]
        == transport.requests[1]["headers"]["x-idempotency-key"]
    )


def test_4xx_never_retries():
    transport = FakeTransport(
        FakeResponse(400, {"error": {"code": "BAD_REQUEST", "message": "nope"}})
    )
    with pytest.raises(ToolGatewayError):
        make_client(transport).execute(planned(PLAN_CALLS[:1]))
    assert len(transport.requests) == 1


def test_409_raises_idempotency_conflict_and_never_retries():
    transport = FakeTransport(
        FakeResponse(
            409,
            {"error": {"code": "IDEMPOTENCY_CONFLICT", "message": "key reused"}},
        )
    )
    with pytest.raises(IdempotencyConflict):
        make_client(transport).execute(planned(PLAN_CALLS[:1]))
    assert len(transport.requests) == 1


# ---------------------------------------------------------------------------
# status mapping + auth
# ---------------------------------------------------------------------------


def test_404_raises_gateway_unavailable_the_dark_signal():
    transport = FakeTransport(FakeResponse(404, {"error": {"code": "NOT_FOUND", "message": "no route"}}))
    with pytest.raises(GatewayUnavailable):
        make_client(transport).execute(planned(PLAN_CALLS[:1]))


def test_401_raises_auth_error_and_missing_token_fails_fast():
    transport = FakeTransport(
        FakeResponse(401, {"error": {"code": "UNAUTHORIZED", "message": "expired"}})
    )
    with pytest.raises(GatewayAuthError):
        make_client(transport).execute(planned(PLAN_CALLS[:1]))

    # No token -> no request at all.
    no_token = FakeTransport()
    client = ConnectorClient(
        transport=no_token,
        endpoint_resolver=lambda: "https://tool-gateway.test",
        header_provider=lambda url: {},
    )
    with pytest.raises(GatewayAuthError):
        client.execute(planned(PLAN_CALLS[:1]))
    assert no_token.requests == []


UNAUTHORIZED = FakeResponse(401, {"error": {"code": "UNAUTHORIZED", "message": "expired"}})


def test_a_401_resends_once_with_a_new_bearer_and_never_resends_a_refused_one(monkeypatch):
    monkeypatch.setenv("CONNECTOR_GATEWAY_URL", "https://connector-gateway.test")
    monkeypatch.setenv("TOOL_GATEWAY_USER_TOKEN", "override-token")
    refused = FakeTransport(FakeResponse(200, {"items": []}), UNAUTHORIZED, UNAUTHORIZED)
    client = ConnectorClient(transport=refused, endpoint_resolver=lambda: "https://connector-gateway.test")
    assert client.list_connectors() == []
    with pytest.raises(GatewayAuthError):
        client.list_connectors()
    with pytest.raises(GatewayAuthError, match="no portal access token"):
        client.list_connectors()
    assert [r["headers"]["Authorization"] for r in refused.requests] == ["Bearer override-token"] * 2

    bearers = iter(["Bearer old", "Bearer new"])
    rotated = FakeTransport(UNAUTHORIZED, FakeResponse(200, {"items": []}))
    client = ConnectorClient(transport=rotated, endpoint_resolver=lambda: "https://tool-gateway.test",
                             header_provider=lambda url: {"Authorization": next(bearers)})
    assert client.list_connectors() == []
    assert [r["headers"]["Authorization"] for r in rotated.requests] == ["Bearer old", "Bearer new"]


def test_a_401_mid_batch_keeps_the_answered_calls_and_sends_nothing_after():
    calls = PLAN_CALLS + [{"name": "connectors__notion__CREATE_PAGE", "arguments": {}}]
    transport = FakeTransport(FakeResponse(200, single_result("gmail", "GMAIL_SEND_EMAIL", "sent")), UNAUTHORIZED,
                              UNAUTHORIZED)  # the spare answer is for a request that must never be made

    results = make_client(transport).execute(planned(calls))

    assert len(transport.requests) == 2
    assert [r["data"] for r in results] == ["sent", None, None]
    assert [(r["error"] or {}).get("code") for r in results] == [None, "UNAUTHORIZED", "UNAUTHORIZED"]


def test_connection_required_409_is_a_call_entry_with_link_and_account():
    transport = FakeTransport(
        FakeResponse(
            409,
            {
                "code": "CONNECTION_REQUIRED",
                "family": "product",
                "message": "connect gmail",
                "connector": "gmail",
                "connectUrl": "https://example.test/connect/1",
                "connectionId": "ca_1",
                "requestId": "req_1",
            },
        )
    )
    (result,) = make_client(transport).execute(planned(PLAN_CALLS[:1]))
    assert len(transport.requests) == 1
    assert result["error"]["code"] == "CONNECTION_REQUIRED"
    assert result["error"]["connect_url"] == "https://example.test/connect/1"
    assert result["error"]["connection_id"] == "ca_1"
    assert result["error"]["request_id"] == "req_1"


def _connect_lines(caplog):
    return [(r.levelno, r.getMessage()) for r in caplog.records if r.name == "tools.connectors.gateway.client"
            or r.getMessage().startswith("connector connectors.connections")]


def test_a_connect_whose_app_could_not_start_logs_its_op_request_id_and_reason_but_no_link(caplog):
    caplog.set_level(logging.DEBUG)
    response = FakeResponse(200, {
        "results": [
            {"connector": "shopify", "status": "failed", "statusReason": "shop domain   is required",
             "connectUrl": "https://vendor.test/oauth?state=secret-state-value"},
            {"connector": "gmail", "status": "initiated", "connectUrl": "https://vendor.test/oauth?state=other",
             "connectionId": "ca_2"},
        ],
        "summary": {"total": 2, "initiated": 1, "failed": 1},
    })
    response.headers = {"X-Request-Id": "req_shop_1"}
    out = make_client(FakeTransport(response)).connections(["shopify", "gmail"], op="3b798c934fc1")

    assert [row["status"] for row in out["results"]] == ["failed", "initiated"]
    lines = _connect_lines(caplog)
    assert (logging.WARNING, "connector connectors.connections 200 CONNECT_FAILED request_id=req_shop_1 dispatch=-") in lines
    assert (logging.WARNING, "connector shopify: sign-in could not start op=3b798c934fc1 request_id=req_shop_1 "
                             "reason=shop domain is required") in lines
    # One failure line for the one failed app; the started app never reads as a failure.
    assert sum(1 for level, msg in lines if level == logging.WARNING) == 2
    assert "gmail" not in caplog.text
    assert "secret-state-value" not in caplog.text and "vendor.test" not in caplog.text


def test_a_refused_connect_falls_back_to_the_instruction_and_names_no_op_off_desktop(caplog):
    caplog.set_level(logging.DEBUG)
    transport = FakeTransport(FakeResponse(200, {
        "results": [{"connector": "granola", "status": "failed",
                     "instruction": "This connector is not allowed by your organization's policy."}],
    }))
    make_client(transport).connections(["granola"])
    assert (logging.WARNING, "connector granola: sign-in could not start op=- request_id=- "
                             "reason=This connector is not allowed by your organization's policy.") in _connect_lines(caplog)


@pytest.mark.parametrize("field", ["statusReason", "instruction"])
def test_a_sign_in_link_inside_the_reason_never_reaches_the_log(caplog, field):
    caplog.set_level(logging.DEBUG)
    response = FakeResponse(200, {
        "results": [{"connector": "shopify", "status": "failed",
                     field: "Could not open https://vendor.test/oauth?state=secret-state-value&code=abc, try again"}],
    })
    response.headers = {"X-Request-Id": "req_shop_2"}
    out = make_client(FakeTransport(response)).connections(["shopify"], op="op_url")

    assert out["results"][0]["status"] == "failed"
    lines = _connect_lines(caplog)
    assert (logging.WARNING, "connector connectors.connections 200 CONNECT_FAILED request_id=req_shop_2 dispatch=-") in lines
    assert (logging.WARNING, "connector shopify: sign-in could not start op=op_url request_id=req_shop_2 "
                             "reason=Could not open [redacted-url] try again") in lines
    assert "secret-state-value" not in caplog.text and "vendor.test" not in caplog.text


def test_a_connect_that_started_every_app_is_a_debug_success_line(caplog):
    caplog.set_level(logging.DEBUG)
    transport = FakeTransport(FakeResponse(200, {
        "results": [{"connector": "gmail", "status": "initiated", "connectUrl": "https://vendor.test/x",
                     "connectionId": "ca_1"}],
    }))
    make_client(transport).connections(["gmail"], op="op1")
    assert _connect_lines(caplog) == [(logging.DEBUG, "connector connectors.connections 200 - request_id=- dispatch=-")]


# ---------------------------------------------------------------------------
# bridge: connector_search_hits silent degradation (D32)
# ---------------------------------------------------------------------------


def test_search_hits_empty_on_unavailable_dark_gateway_and_names_a_real_failure():
    assert connector_search_hits(
        [{"use_case": "send mail"}], availability=lambda: False
    ) == ConnectorLeg()

    def dark_factory():
        raise GatewayUnavailable("dark", code="NOT_FOUND", status=404)

    assert (
        connector_search_hits(
            [{"use_case": "send mail"}],
            availability=lambda: True,
            client_factory=dark_factory,
        )
        == ConnectorLeg()
    )

    def boom_factory():
        raise RuntimeError("boom")

    assert (
        connector_search_hits(
            [{"use_case": "send mail"}],
            availability=lambda: True,
            client_factory=boom_factory,
        )
        == ConnectorLeg(failure="unreachable")
    )

    def rejected_factory():
        raise GatewayAuthError("token rejected", code="UNAUTHORIZED", status=401)

    assert (
        connector_search_hits(
            [{"use_case": "send mail"}],
            availability=lambda: True,
            client_factory=rejected_factory,
        )
        == ConnectorLeg(failure="sign_in_expired")
    )

    def forbidden_factory():
        raise GatewayAuthError("no entitlement", code="FORBIDDEN", status=403)

    assert (
        connector_search_hits(
            [{"use_case": "send mail"}],
            availability=lambda: True,
            client_factory=forbidden_factory,
        )
        == ConnectorLeg()
    )


def test_search_hits_pass_through_on_success():
    class FakeClient:
        def search(self, queries):
            assert queries == [{"use_case": "send mail"}]
            return {"results": [{"index": 1, "use_case": "send mail"}]}

    leg = connector_search_hits(
        [{"use_case": "send mail"}],
        availability=lambda: True,
        client_factory=lambda: FakeClient(),
    )
    assert leg.failure is None
    assert leg.payload["results"][0]["use_case"] == "send mail"


# ---------------------------------------------------------------------------
# default endpoint resolver: the SHARED origin, not a fabricated vendor
# ---------------------------------------------------------------------------


_GATEWAY_ENV_KEYS = (
    "TOOL_GATEWAY_URL",
    "CONNECTOR_GATEWAY_URL",
    "TOOL_GATEWAY_DOMAIN",
    "TOOL_GATEWAY_SCHEME",
)


def _resolve_with_env(**overrides):
    """Run the default resolver with ONLY the given gateway env keys set."""
    import os
    from unittest.mock import patch

    from tools.connectors.gateway.client import _default_endpoint_resolver

    env = {k: v for k, v in os.environ.items() if k not in _GATEWAY_ENV_KEYS}
    env.update(overrides)
    with patch.dict("os.environ", env, clear=True):
        return _default_endpoint_resolver()


def test_default_resolver_uses_the_connector_gateway_origin():
    # Connector routes live on the connectors deployment's own host, so the
    # resolver wants that origin — never a fabricated "connectors" vendor
    # passthrough host, and never the media/on-origin-vendor host.
    assert _resolve_with_env(CONNECTOR_GATEWAY_URL="http://127.0.0.1:3009") == (
        "http://127.0.0.1:3009"
    )
    assert _resolve_with_env(TOOL_GATEWAY_DOMAIN="gw.example.com") == (
        "https://connector-gateway.gw.example.com"
    )


def test_default_resolver_ignores_the_media_host_override():
    # TOOL_GATEWAY_URL moves the media/on-origin-vendor host only. Letting it
    # drag the connectors client along would silently point connector calls at
    # a host that does not serve them.
    assert _resolve_with_env(
        TOOL_GATEWAY_URL="http://127.0.0.1:3009",
        TOOL_GATEWAY_DOMAIN="gw.example.com",
    ) == "https://connector-gateway.gw.example.com"


def test_default_resolver_is_none_on_a_misconfigured_scheme():
    assert _resolve_with_env(TOOL_GATEWAY_SCHEME="ftp") is None
