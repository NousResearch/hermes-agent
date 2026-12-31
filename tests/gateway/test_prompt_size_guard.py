"""Tests for the opt-in gateway pre-flight prompt-size guard."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.prompt_size_guard import (
    DEFAULT_MAX_PROMPT_TOKENS,
    REJECTION_METRIC_NAME,
    caller_identity,
    check_prompt_size,
    format_rejection_metrics_prometheus,
    guard_inbound_request,
    normalize_max_prompt_tokens,
    rejection_context,
    rejection_metric_snapshot,
    reset_rejection_metrics,
    resolve_max_prompt_tokens,
)
from hermes_cli.config_defaults import DEFAULT_CONFIG


@pytest.fixture(autouse=True)
def _reset_metrics():
    reset_rejection_metrics()
    yield
    reset_rejection_metrics()


def test_default_is_disabled_opt_in():
    assert DEFAULT_MAX_PROMPT_TOKENS == 0
    assert DEFAULT_CONFIG["gateway"]["max_prompt_tokens"] == 0
    assert resolve_max_prompt_tokens({}) == 0
    assert resolve_max_prompt_tokens({"gateway": {}}) == 0
    assert resolve_max_prompt_tokens({"gateway": {"max_prompt_tokens": None}}) == 0
    assert resolve_max_prompt_tokens({"gateway": {"max_prompt_tokens": 0}}) == 0
    assert resolve_max_prompt_tokens({"gateway": {"max_prompt_tokens": ""}}) == 0

    with patch("gateway.prompt_size_guard.estimate_request_tokens") as est:
        result = guard_inbound_request(
            {"messages": [{"role": "user", "content": "x" * 100_000}]},
            limit=0,
            route="chat_completions",
        )
    assert result == {
        "allowed": True,
        "prompt_tokens": 0,
        "limit": 0,
        "source": "disabled",
    }
    est.assert_not_called()
    assert rejection_metric_snapshot() == []


def test_normalize_and_resolve_validation():
    assert normalize_max_prompt_tokens(None) == 0
    assert normalize_max_prompt_tokens("") == 0
    assert normalize_max_prompt_tokens("  ") == 0
    assert normalize_max_prompt_tokens(0) == 0
    assert normalize_max_prompt_tokens("0") == 0
    assert normalize_max_prompt_tokens(4096) == 4096
    assert normalize_max_prompt_tokens(" 8192 ") == 8192

    for bad in (True, False, -1, "-5", 1.5, "abc", [], {}):
        with pytest.raises(ValueError):
            normalize_max_prompt_tokens(bad)

    assert resolve_max_prompt_tokens({"gateway": {"max_prompt_tokens": "bad"}}) == 0
    assert resolve_max_prompt_tokens({"gateway": {"max_prompt_tokens": -10}}) == 0
    assert resolve_max_prompt_tokens({"gateway": {"max_prompt_tokens": True}}) == 0
    assert resolve_max_prompt_tokens({"gateway": {"max_prompt_tokens": 12000}}) == 12000


def test_exact_count_threshold_and_boundary():
    req = {"prompt_tokens": 500, "messages": [{"role": "user", "content": "hi"}]}

    at_limit = check_prompt_size(req, 500)
    assert at_limit == {
        "allowed": True,
        "prompt_tokens": 500,
        "limit": 500,
        "source": "exact",
    }

    over_limit = check_prompt_size(req, 499)
    assert over_limit == {
        "allowed": False,
        "prompt_tokens": 500,
        "limit": 499,
        "source": "exact",
    }

    nested = {"usage": {"prompt_tokens": 300}, "messages": []}
    assert check_prompt_size(nested, 300)["source"] == "exact"

    obj = SimpleNamespace(exact_prompt_tokens=250, messages=[])
    assert check_prompt_size(obj, 200) == {
        "allowed": False,
        "prompt_tokens": 250,
        "limit": 200,
        "source": "exact",
    }


def test_estimate_path_includes_system_prompt():
    req = {
        "system": "You are a concise assistant. " * 20,
        "messages": [{"role": "user", "content": "hello " * 100}],
    }
    res_pass = check_prompt_size(req, 100_000)
    assert res_pass["allowed"] is True
    assert res_pass["source"] == "estimate"
    assert res_pass["prompt_tokens"] > 0

    res_fail = check_prompt_size(req, 10)
    assert res_fail["allowed"] is False
    assert res_fail["source"] == "estimate"
    assert res_fail["prompt_tokens"] > 10


def test_rejection_emits_structured_log_and_increments_counter(caplog):
    ctx = rejection_context(
        {"peer_principal": "alice", "user_agent": "pytest-client"},
        request_id="req-123",
        model="test-model",
        profile="default",
    )
    ctx["secret_prompt"] = "MUST_NOT_APPEAR"

    with caplog.at_level(logging.WARNING, logger="gateway.prompt_size_guard"):
        result = guard_inbound_request(
            {"prompt_tokens": 1200, "messages": [{"role": "user", "content": "PRIVATE_TEXT"}]},
            limit=1000,
            route="chat_completions",
            context=ctx,
        )
        # Second rejection for the same caller/model increments the same bucket.
        guard_inbound_request(
            {"prompt_tokens": 1500, "messages": []},
            limit=1000,
            route="responses",
            context=ctx,
        )
        # Passing request does not increment.
        guard_inbound_request(
            {"prompt_tokens": 500, "messages": []},
            limit=1000,
            route="runs",
            context=ctx,
        )

    assert result is not None and not result["allowed"]
    assert len(caplog.records) == 2
    event = json.loads(caplog.records[0].getMessage())
    assert event["event"] == "prompt_size_rejection"
    assert event["route"] == "chat_completions"
    assert event["prompt_tokens"] == 1200
    assert event["limit"] == 1000
    assert event["excess_tokens"] == 200
    assert event["token_source"] == "exact"
    assert event["caller"] == "alice"
    assert event["model"] == "test-model"
    assert event["request_id"] == "req-123"
    assert "secret_prompt" not in event
    assert "MUST_NOT_APPEAR" not in caplog.text
    assert "PRIVATE_TEXT" not in caplog.text

    snapshot = rejection_metric_snapshot()
    assert snapshot == [{"caller": "alice", "model": "test-model", "count": 2}]

    prom = format_rejection_metrics_prometheus()
    assert f"# HELP {REJECTION_METRIC_NAME}" in prom
    assert f'# TYPE {REJECTION_METRIC_NAME} counter' in prom
    assert f'{REJECTION_METRIC_NAME}{{caller="alice", model="test-model"}} 2' in prom


def test_caller_identity_precedence():
    assert caller_identity(None) == "unknown"
    assert caller_identity({}) == "unknown"
    assert caller_identity({"real_ip": "192.0.2.1"}) == "192.0.2.1"
    assert caller_identity({"forwarded_for": "192.0.2.2", "real_ip": "192.0.2.1"}) == "192.0.2.2"
    assert caller_identity({"peer_ip": "192.0.2.3", "forwarded_for": "192.0.2.2"}) == "192.0.2.3"
    assert caller_identity({"remote": "192.0.2.4", "peer_ip": "192.0.2.3"}) == "192.0.2.4"
    assert caller_identity({"peer_principal": "bob", "remote": "192.0.2.4"}) == "bob"


def test_guard_fails_open_on_internal_error():
    with patch("gateway.prompt_size_guard.check_prompt_size", side_effect=RuntimeError("boom")):
        result = guard_inbound_request({"messages": []}, limit=100, route="runs")
    assert result is None
    assert rejection_metric_snapshot() == []


def test_http_413_rejection_response_envelope():
    aiohttp_web = pytest.importorskip("aiohttp.web")
    from gateway.platforms.api_server import _prompt_size_rejection_response

    check = {
        "allowed": False,
        "prompt_tokens": 1200,
        "limit": 1000,
        "source": "estimate",
    }
    resp = _prompt_size_rejection_response(check, route="chat_completions", request_id="chatcmpl-abc")
    assert isinstance(resp, aiohttp_web.Response)
    assert resp.status == 413
    payload = json.loads(resp.body.decode("utf-8"))
    err = payload["error"]
    assert err["code"] == "prompt_too_large"
    assert err["type"] == "invalid_request_error"
    assert err["prompt_tokens"] == 1200
    assert err["limit"] == 1000
    assert err["excess_tokens"] == 200
    assert err["token_source"] == "estimate"
    assert err["request_id"] == "chatcmpl-abc"
    assert "hint" in err

    resp_no_id = _prompt_size_rejection_response(check, route="responses")
    payload_no_id = json.loads(resp_no_id.body.decode("utf-8"))
    assert "request_id" not in payload_no_id["error"]
