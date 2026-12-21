"""Shared fixtures and synthetic gateway wires for the connector approval-effect tests.

Each connector test module that drives an approved call imports from here: the isolated approval
session and account records (``_gateway_session``, autouse in every module that binds it), the call
paths, the scripted gateway routes and the failure builders.
"""

import importlib
import json

import pytest

import approval.context as approval_context
from approval import gate as approval
from hermes_cli.plugins import _PreToolCallDirective
from tools.connectors import effects

SESSION = "connector-effect-session"


@pytest.fixture(autouse=True)
def _gateway_session(monkeypatch):
    # A call below lazily imports this module, whose ``from approval.context import
    # get_current_session_key`` would otherwise bind the patched lambda for every later test.
    importlib.import_module("tools.connectors.mcp")
    monkeypatch.setattr(approval, "get_current_session_key", lambda default="default": SESSION)
    monkeypatch.setattr(approval_context, "get_current_session_key", lambda default="default": SESSION)
    monkeypatch.setattr(approval, "is_current_session_yolo_enabled", lambda: False)
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False, raising=False)
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback", lambda: None, raising=False)
    monkeypatch.setattr(approval, "_is_interactive_cli", lambda: False)
    monkeypatch.setattr(approval, "_is_gateway_approval_context", lambda: False)
    monkeypatch.setattr(approval_context, "_is_gateway_approval_context", lambda: False)
    monkeypatch.setattr(approval, "_is_cron_approval_context", lambda: False)
    monkeypatch.setattr(approval_context, "_is_cron_approval_context", lambda: False)
    monkeypatch.setattr(approval, "_is_single_query_approval_context", lambda: False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "api_server")
    monkeypatch.setattr(effects, "_records", {})
    monkeypatch.setattr(effects, "_cleared_at", 0)
    # An Always answer below must not outlive its test in this worker's in-memory allowlist.
    monkeypatch.setattr(approval, "_permanent_approved", set())
    monkeypatch.setattr(approval, "_permanent_approved_by_home", {})
    monkeypatch.setattr(approval, "_permanent_baseline_by_home", {})
    yield
    approval.clear_session(SESSION)


def _remember(name, args, account):
    effects.remember_account(name, args, account, effects.account_report_order())


def _sibling_call(name, args, card_args=None):
    """The open card for *name* (on *card_args*, else *args*), then another call of it through
    dispatch with no approval: what that call's outcome does to the card."""
    from tools.connectors import dispatch

    card = effects.effect_summary(name, card_args or args)
    assert card is not None
    return card, json.loads(dispatch.dispatch_connector_call(name, args, "sibling"))


_SEND = "connectors__gmail__GMAIL_SEND_EMAIL"
_ANA = {"to": "ana@example.com"}


_OUTLOOK_SEND = "connectors__outlook__OUTLOOK_SEND_EMAIL"


def _through_the_call_path(monkeypatch, tool, args, mutate, *, approve=True, while_pending=lambda: None,
                           real_dispatch=False):
    """One handle_function_call with a plugin approve rule (answered once, after ``while_pending`` runs
    with its card open) and one tool_execution middleware that edits ``args`` in place; returns (result,
    the arguments the connector ran with). ``real_dispatch`` keeps the real connector dispatch (the
    caller fakes the gateway below it) and returns no arguments."""
    from tools import connectors
    from hermes_cli import plugins
    from tools import calls

    ran = []
    if not real_dispatch:
        monkeypatch.setattr(connectors, "dispatch_connector_call",
                            lambda name, final, *rest, **kw: ran.append(json.loads(json.dumps(final)))
                            or '{"response": "ok"}')

    def middleware(args, next_call):
        mutate(args)
        return next_call()

    manager = plugins.PluginManager()
    manager._middleware["tool_execution"] = [middleware]
    monkeypatch.setattr(plugins, "_delivery_manager", lambda: manager)
    directive = (_PreToolCallDirective(action="approve", message="Sending mail needs your OK", rule_key="mail")
                 if approve else _PreToolCallDirective())
    monkeypatch.setattr(plugins, "_get_pre_tool_call_directive_details", lambda *a, **k: directive)
    monkeypatch.setattr(calls, "_select_tool_names", lambda *a, **k: {"manage_connections"})
    cards = []

    def notify(data):
        cards.append(data)
        while_pending()
        approval.resolve_gateway_approval(SESSION, "once", request_id=data["request_id"])

    approval.register_gateway_notify(SESSION, notify)
    try:
        result = calls.handle_function_call(tool, args, task_id="t", tool_call_id="c1", session_id=SESSION)
    finally:
        approval.unregister_gateway_notify(SESSION)
    assert bool(cards) == approve
    return result, ran


# ── The execution boundary: every execute transmission rechecks the approved account ──

_GATEWAY = "https://tool-gateway.test"
_NO_FILES = {"type": "object", "properties": {"to_email": {"type": "string"}, "to": {"type": "string"}}}


class _Response:
    def __init__(self, status, body, headers=None):
        self.status_code, self._body, self.text, self.headers = status, body, json.dumps(body), headers or {}

    def json(self):
        return self._body


class _Wire:
    """The gateway's connector routes behind a real :class:`ConnectorClient`. ``schemas`` answers with
    *schema* (or raises/returns each of *schema_outcomes* in turn), ``files/stage`` with *stage* (or each
    of *stage_outcomes*), the legacy ``files/upload`` with each of *upload_outcomes*; every execute
    transmission takes the next of *outcomes*: a response, an exception to raise, or a callable run then
    answered by its result."""

    def __init__(self, *outcomes, schema=_NO_FILES, schema_outcomes=(), stage=None, stage_outcomes=(),
                 upload_outcomes=()):
        self.outcomes, self.schema, self.schema_outcomes, self.stage = list(outcomes), schema, list(schema_outcomes), stage
        self.stage_outcomes, self.upload_outcomes = list(stage_outcomes), list(upload_outcomes)
        self.executes, self.routes, self.keys = [], [], []

    def request(self, method, url, *, headers=None, json=None, timeout=None):
        route = url.removeprefix(f"{_GATEWAY}/v1/connectors/")
        self.routes.append(route)
        if route == "schemas":
            if self.schema_outcomes:
                return self._answer(self.schema_outcomes.pop(0))
            return _Response(200, {"schemas": {slug: {"connector": slug.split("_")[0].lower(), "tool": slug,
                                                      "inputSchema": self.schema} for slug in json["tools"]}})
        if route == "files/stage":
            return self._answer(self.stage_outcomes.pop(0)) if self.stage_outcomes else _Response(200, self.stage)
        if route == "files/upload":
            return self._answer(self.upload_outcomes.pop(0))
        self.executes.append(json)
        self.keys.append((headers or {}).get("x-idempotency-key"))
        return self._answer(self.outcomes.pop(0))

    @staticmethod
    def _answer(outcome):
        if callable(outcome) and not isinstance(outcome, _Response):
            outcome = outcome()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _synthetic_bearer(url):
    return {"Authorization": "Bearer synthetic"}


def _no_sleep(seconds):
    pass


def _client(transport=None, *, origin=lambda: _GATEWAY, bearers=_synthetic_bearer, sleep=_no_sleep, storage=None):
    """A real :class:`ConnectorClient` on *transport* (None: the real ``requests`` transport) at *origin*,
    with *storage* (an ``httpx`` transport) for presigned uploads. ``bearers=None`` keeps the client's
    own header provider; pass ``sleep=time.sleep`` to keep its real sleep."""
    import httpx

    from tools.connectors.gateway.client import ConnectorClient

    factory = None if storage is None else (lambda: httpx.Client(transport=storage, trust_env=False))
    return ConnectorClient(transport=transport, endpoint_resolver=origin, header_provider=bearers, sleep=sleep,
                           storage_factory=factory)


def _plan(args=None):
    """The one approved send the client tests execute."""
    from tools.connectors.gateway.merge import PlannedCall

    return PlannedCall(position=0, name=_OUTLOOK_SEND, connector="outlook", tool="OUTLOOK_SEND_EMAIL",
                       arguments=args or {"to_email": "ben@example.com"})


def _real_client(monkeypatch, wire, *, bearers=None, sleep=_no_sleep, storage=None, legacy=False,
                 origin=lambda: _GATEWAY):
    """Route the real dispatch → run_remote → execute_with_files → ConnectorClient path to *wire*."""
    from tools.connectors.gateway import bridge, client as client_mod, files

    monkeypatch.setattr(client_mod, "_LEGACY_EXECUTE_ORIGINS", {_GATEWAY} if legacy else set())
    monkeypatch.setattr(files, "_FILE_INPUTS", {})  # a cold schema cache: every attempt looks it up
    monkeypatch.setattr(bridge, "connectors_available", lambda: True)
    monkeypatch.setattr(bridge, "_default_client_factory", lambda *a, **k: _client(
        wire, origin=origin, bearers=bearers or _synthetic_bearer, sleep=sleep, storage=storage))


def _sent(account="a@example.com"):
    return _Response(200, {"result": {"connector": "outlook", "tool": "OUTLOOK_SEND_EMAIL", "data": {"id": "m1"},
                                      "account": account}})


def _legacy(error=None, account="a@example.com"):
    """A legacy array envelope with one result: a success, or *error* (a code answered as "no such
    tool", or a whole error object)."""
    result = {"index": 0, "connector": "outlook", "tool": "OUTLOOK_SEND_EMAIL", "data": None if error else {"id": "m1"},
              "account": account}
    if error:
        result["error"] = error if isinstance(error, dict) else {"code": error, "message": "no such tool"}
    return _Response(200, {"results": [result], "successCount": 0 if error else 1, "errorCount": 1 if error else 0})


_MISS = _Response(404, {"code": "TOOL_NOT_FOUND", "message": "no such tool", "family": "product"})
_SINGLE_FORM_REJECTED = _Response(400, {"error": {"code": "VALIDATION_ERROR", "message": "tools: Required"}})
_LABELLED_502 = _Response(502, {"error": {"code": "TRANSPORT_ERROR", "message": "upstream"}})
_REFUSED = _Response(401, {"error": {"code": "UNAUTHORIZED", "message": "expired"}})
_RATE_LIMITED = _Response(429, {"error": {"code": "RATE_LIMITED", "message": "slow"}}, {"Retry-After": "1"})
_BUSY = _Response(503, {"error": {"code": "UNAVAILABLE", "message": "busy"}})


def _approved_send(monkeypatch, args=None):
    result, _ = _through_the_call_path(monkeypatch, _OUTLOOK_SEND, args or {"to_email": "ana@example.com"},
                                       lambda final: None, real_dispatch=True)
    return json.loads(result)


def _recorded():
    return effects.effect_summary(_OUTLOOK_SEND, {}).account


def _to_b():
    _remember(_OUTLOOK_SEND, {}, "b@example.com")


def _then(change, response):
    return lambda: (change(), response)[1]


def _chunked():
    import requests

    return requests.exceptions.ChunkedEncodingError("cut off")


def _refused_connect():
    """What ``requests`` raises for a refused connection: no request byte left, so no answer exists."""
    import requests
    from urllib3.exceptions import MaxRetryError, NewConnectionError

    reason = NewConnectionError(None, "Failed to establish a new connection: [Errno 111] Connection refused")
    return requests.ConnectionError(MaxRetryError(None, "/v1/connectors/execute", reason))


def _connect_timeout():
    import requests

    return requests.ConnectTimeout("connect timed out")


def _response_bearing_connection_error(status=200):
    """A status arrived and its body was lost (a 200 by default: the call ran, its reply did not arrive)."""
    import requests

    return requests.ConnectionError("broken mid-body", response=_Response(status, {}))


def _read_timeout():
    import requests

    return requests.ReadTimeout("read timed out")


_UNCERTAIN_FIRSTS = {"lost-200": _response_bearing_connection_error, "reset": lambda: ConnectionError("reset"),
                     "read-timeout": _read_timeout,
                     "answered-503": lambda: _BUSY}
_PROVEN_FIRSTS = {"refused-connect": _refused_connect, "connect-timeout": _connect_timeout}
