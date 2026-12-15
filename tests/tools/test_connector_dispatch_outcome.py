"""A failed connector call says where it stopped, so a refusal is never mistaken for a lost reply.

``not_sent``: Hermes or the gateway refused it before the app was asked, so nothing changed.
``unknown``: no answer came back, so the app may already have done it; never repeat it blindly.
Both run the real bridge and client over a transport that plays the gateway.
"""

import json

import pytest

from tools.connectors.gateway import client as client_module
from tools.connectors.gateway.bridge import run_remote
from tools.connectors.gateway.client import ConnectorClient
from tools.connectors.gateway.merge import partition_calls


class _Gateway:
    """Applies each idempotency key once, like the real gateway, and can lose every reply."""

    def __init__(self, *, lose_replies=False, refuse=None, refuse_retry=None, refuse_after=0):
        self.lose_replies = lose_replies
        self.refuse = refuse
        self.refuse_retry = refuse_retry
        self.refuse_after = refuse_after
        self.applied = {}
        self.keys = []

    def request(self, method, url, *, headers=None, json=None, timeout=None):
        if url.endswith("/schemas"):
            slugs = next((v for v in (json or {}).values() if isinstance(v, list)), [])
            return _Response(200, {"schemas": {s: {"connector": "notion", "tool": s, "input_schema": {"type": "object"}}
                                               for s in slugs}})
        key = (headers or {}).get("x-idempotency-key")
        self.keys.append(key)
        if self.refuse is not None and len(self.keys) > self.refuse_after:
            status, body = self.refuse
            return _Response(status, body)
        if self.refuse_retry is not None and key in self.applied:
            status, body = self.refuse_retry
            return _Response(status, body)
        self.applied.setdefault(key, json)
        if self.lose_replies:
            raise ConnectionResetError("connection reset after the request was written")
        return _Response(200, {"result": {"data": {"ok": True}}})


class _Response:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body
        self.headers = {}
        self.text = json.dumps(body)

    def json(self):
        return self._body


@pytest.fixture(autouse=True)
def _fresh_legacy_memory(monkeypatch):
    monkeypatch.setattr(client_module, "_LEGACY_EXECUTE_ORIGINS", set())


def _run(gateway, *, available=True):
    planned = partition_calls([{"name": "connectors__notion__UPDATE_PAGE", "arguments": {"page": "p1"}}]).remote
    client = ConnectorClient(transport=gateway, endpoint_resolver=lambda: "https://tool-gateway.test",
                             header_provider=lambda url: {"Authorization": "Bearer t"}, sleep=lambda s: None)
    return run_remote(planned, "call_1", availability=lambda: available, client_factory=lambda: client)[0]


@pytest.mark.parametrize("refuse_retry", [
    None,
    (401, {"error": {"code": "UNAUTHORIZED", "message": "Sign in again."}}),
    (403, {"code": "TOOL_NOT_ALLOWED", "family": "product", "message": "Turned off."}),
    # Answers that would otherwise send the call again under a new key: the literal-slug retry for a
    # missing tool, and the older gateway's array form.
    (404, {"code": "TOOL_NOT_FOUND", "family": "product", "message": "No such tool."}),
    (400, {"error": {"code": "VALIDATION_ERROR", "message": "Invalid body."}, "issues": [{"path": ["tools"]}]}),
], ids=["retry-reply-lost-too", "retry-sign-in-rejected", "retry-tool-turned-off", "retry-tool-not-found",
        "retry-rejects-single-call-form"])
def test_a_lost_reply_after_the_edit_is_unknown_and_never_resent_under_a_new_key(refuse_retry):
    # A refusal of the same-key retry says nothing about the first attempt, which already ran.
    gateway = _Gateway(lose_replies=True, refuse_retry=refuse_retry)

    error = _run(gateway)["error"]

    assert len(gateway.applied) == 1, "the retry reused the key, so the edit ran once"
    assert len(set(gateway.keys)) == 1
    assert error["outcome"] == "unknown"
    assert "read" in error["next_step"].lower() and "do not repeat" in error["next_step"].lower()


@pytest.mark.parametrize("gateway,available", [
    (_Gateway(refuse=(403, {"code": "TOOL_NOT_ALLOWED", "family": "product", "message": "Turned off."})), True),
    (_Gateway(refuse=(409, {"code": "CONNECTION_REQUIRED", "family": "product", "message": "Connect."})), True),
    (_Gateway(refuse=(401, {"error": {"code": "UNAUTHORIZED", "message": "Sign in again."}})), True),
    (_Gateway(), False),
], ids=["tool-turned-off", "not-connected", "sign-in-rejected", "connectors-unavailable"])
def test_a_preflight_refusal_is_not_sent_and_never_suggests_a_read_back(gateway, available):
    error = _run(gateway, available=available)["error"]

    assert not gateway.applied
    assert error["outcome"] == "not_sent"
    assert "next_step" not in error


def test_a_refusal_later_in_a_batch_keeps_the_calls_that_already_ran():
    gateway = _Gateway(refuse=(401, {"error": {"code": "UNAUTHORIZED", "message": "Sign in again."}}), refuse_after=1)
    planned = partition_calls([{"name": "connectors__notion__UPDATE_PAGE", "arguments": {"page": p}}
                               for p in ("p1", "p2", "p3")]).remote
    client = ConnectorClient(transport=gateway, endpoint_resolver=lambda: "https://tool-gateway.test",
                             header_provider=lambda url: {"Authorization": "Bearer t"}, sleep=lambda s: None)

    first, second, third = run_remote(planned, "call_1", availability=lambda: True, client_factory=lambda: client)

    assert len(gateway.applied) == 1
    assert "error" not in first, "the first edit ran and must not be reported as not sent"
    assert second["error"]["outcome"] == third["error"]["outcome"] == "not_sent"


@pytest.mark.parametrize("refusal", ["connectors-off-in-session", "hook-blocks-a-batch-entry"])
def test_a_call_hermes_refuses_itself_is_not_sent_through_the_real_dispatch(monkeypatch, refusal):
    """Refusals before the gateway (session scope, a pre_tool_call hook) say so, alone or inside a batch."""
    from hermes_cli import plugins
    from tools import calls
    from tools.connectors.gateway import bridge, config
    from tools.registry import invalidate_check_fn_cache

    gateway = _Gateway()
    monkeypatch.setattr(config, "connectors_available", lambda: True)
    monkeypatch.setattr(bridge, "connectors_available", lambda: True)
    invalidate_check_fn_cache()
    monkeypatch.setattr(bridge, "_default_client_factory", lambda call=None: ConnectorClient(
        transport=gateway, endpoint_resolver=lambda: "https://tool-gateway.test",
        header_provider=lambda url: {"Authorization": "Bearer t"}, sleep=lambda s: None))
    name = "connectors__notion__UPDATE_PAGE"
    if refusal == "connectors-off-in-session":
        result = json.loads(calls.handle_function_call(name, {"page": "p1"}, enabled_toolsets=["terminal"]))
        error = result["error"]
    else:
        monkeypatch.setattr(plugins, "_dispatch_pre_tool_call_hooks",
                            lambda tool, args, **kw: ("Edits need review first.", None))
        result = json.loads(calls.handle_function_call(
            "tool_call", {"calls": [{"name": name, "arguments": {"page": "p1"}}]},
            enabled_toolsets=["connections"], tool_call_id="batch-1"))
        error = result["results"][0]["error"]

    assert not gateway.applied
    assert error["outcome"] == "not_sent"
    assert "next_step" not in error
