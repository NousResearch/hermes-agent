"""One terminal-result policy for connector calls: when an earlier transmission of a request may have
run the call, its final failure (returned or raised, single-call or legacy, on every connection
surface) never asks the agent to repeat it. Synthetic gateway answers through the real dispatch,
bridge and client; positive controls keep ordinary recovery where nothing may have run."""

import functools
import json
import time

import pytest

from tests.tools import _connector_effect_fixtures as fixtures
from tests.tools._connector_effect_fixtures import (
    _GATEWAY,
    _OUTLOOK_SEND,
    _PROVEN_FIRSTS,
    _RATE_LIMITED,
    _REFUSED,
    _UNCERTAIN_FIRSTS,
    _Response,
    _Wire,
    _approved_send,
    _client,
    _legacy,
    _read_timeout,
    _real_client,
    _recorded,
    _remember,
    _sent,
)

# The same isolated approval session and account records every connector effect test runs under.
_gateway_session = fixtures._gateway_session

_LINK = "https://connect.test/synthetic-link"
_EXPIRED = _Response(409, {"code": "CONNECTION_EXPIRED", "message": "Reconnect outlook, then retry the call.",
                           "family": "product", "connectUrl": _LINK, "connectionId": "conn-1"})
_RETRY_HINTED = _Response(502, {"code": "PROVIDER_ERROR", "message": "upstream failed, please retry",
                                "family": "backend", "hint": "Retry the call."})
_ALIAS_CHOICE = _Response(422, {"code": "ALIAS_REQUIRED", "message": "pick one and retry", "family": "product",
                                "hint": "Retry with connector_alias.",
                                "details": {"kind": "account_choice", "accounts": ["work", "home"]}})
_EXHAUSTED_5XX = _Response(503, {"error": {"code": "UNAVAILABLE", "message": "busy, retry later"}})
_EMPTY_LEGACY = _Response(200, {"results": [], "successCount": 0, "errorCount": 0})  # no slot for the call


# A legacy envelope whose one slot fails with *error*, naming no account unless one is given.
_legacy_failure = functools.partial(_legacy, account=None)
_LEGACY_EXPIRED = _legacy_failure({"code": "CONNECTION_EXPIRED", "message": "Reconnect, then retry the call.",
                                   "connectUrl": _LINK, "hint": "Reconnect, then retry the call."})
# name -> (the terminal answer of the same-key retry, legacy origin, the quoted code, its connection repair)
_TERMINALS = {
    "expired-link": (_EXPIRED, False, "CONNECTION_EXPIRED", True),
    "explicit-retry-hint": (_RETRY_HINTED, False, "PROVIDER_ERROR", False),
    "alias-choice-details": (_ALIAS_CHOICE, False, "ALIAS_REQUIRED", False),
    "raised-exhausted-5xx": (_EXHAUSTED_5XX, False, "UNAVAILABLE", False),
    "raised-auth": (_REFUSED, False, "UNAUTHORIZED", False),
    "legacy-expired": (_LEGACY_EXPIRED, True, "CONNECTION_EXPIRED", True),
    "legacy-raised-5xx": (_EXHAUSTED_5XX, True, "UNAVAILABLE", False),
}
_REPEAT_WORDS = ("retry the call", "then retry", "retry with", "please retry", "retry later")
# Terminals whose whole answer still carries no upstream outcome (a 5xx with no settled failure), so
# the final transmission is unresolved as well and the final-send wording is used.
_UNSETTLED_TERMINALS = {"raised-exhausted-5xx", "legacy-raised-5xx"}


def _terminal_after(monkeypatch, first, terminal, surface=None):
    from tools.connectors.turn import scoped_connection_surface

    answer, legacy, _, _ = _TERMINALS[terminal]
    wire = _Wire(first(), answer, _sent())
    _real_client(monkeypatch, wire, legacy=legacy)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    if surface is None:
        return wire, _approved_send(monkeypatch)
    with scoped_connection_surface(surface):
        return wire, _approved_send(monkeypatch)


@pytest.mark.parametrize("first", list(_UNCERTAIN_FIRSTS))
@pytest.mark.parametrize("terminal", list(_TERMINALS))
def test_a_failure_after_a_send_that_may_have_run_never_asks_for_it_again(monkeypatch, first, terminal):
    """A lost 200, a reset, a read timeout or an answered 503, then the same-key retry ends the request
    with a failure: returned (an expired link, an explicit retry hint, an account choice) or raised (an
    exhausted 5xx, a refused sign-in), single-call or legacy. The final model-facing result reports the
    outcome unknown, keeps only the connection repair, and nothing in it invites a resubmission."""
    from tools.connectors.gateway import errors

    wire, out = _terminal_after(monkeypatch, _UNCERTAIN_FIRSTS[first], terminal)
    _, _, code, repair = _TERMINALS[terminal]
    assert len(wire.executes) == 2 and len(wire.outcomes) == 1  # the send and its same-key retry; nothing more
    assert wire.keys[0] and wire.keys == [wire.keys[0]] * 2 and wire.executes[0] == wire.executes[1]
    wording = errors.FINAL_SEND_UNCERTAIN_MESSAGE if terminal in _UNSETTLED_TERMINALS else (
        errors.EARLIER_SEND_UNCERTAIN_MESSAGE)
    message = wording.format(failed=f" ({code})")
    if repair:
        assert out == {"error": {
            "code": "OUTCOME_UNKNOWN", "message": message, "connect_url": _LINK, "connector": "outlook",
            **({"connection_id": "conn-1"} if terminal == "expired-link" else {}),
            "hint": ("The connection expired. Show the user the connect_url to reconnect. Reconnecting does "
                     f"not show whether the earlier attempt ran. {errors.REPLAY_STOPPED_HINT}")}}
    else:
        assert out == {"error": {"code": "OUTCOME_UNKNOWN", "message": message, "hint": errors.REPLAY_STOPPED_HINT}}
    rendered = json.dumps(out).lower()
    assert not any(word in rendered for word in _REPEAT_WORDS), rendered
    assert "retryable" not in rendered and "details" not in rendered and "family" not in rendered
    assert "earlier_send_uncertain" not in rendered and "account_unreported" not in rendered
    assert _recorded() is None  # an answered failure naming no account still drops the record


@pytest.mark.parametrize(("surface", "keys", "hint"), [
    ("card", {"code", "message", "connector", "connection_id", "connect_card_available", "hint"}, "EXPIRED_CARD_HINT"),
    ("side", {"code", "message", "connector", "connection_id", "hint"}, "EXPIRED_SIDE_AGENT_HINT"),
], ids=["card", "side"])
def test_an_uncertain_expired_connection_keeps_each_surfaces_repair_and_no_rerun(monkeypatch, surface, keys, hint):
    from tools.connectors.gateway import errors

    wire, out = _terminal_after(monkeypatch, _read_timeout, "expired-link", surface=surface)
    error = out["error"]
    assert len(wire.executes) == 2 and set(out) == {"error"} and set(error) == keys
    assert error["code"] == "OUTCOME_UNKNOWN" and "connect_url" not in error
    assert error["hint"].startswith(getattr(errors, hint)) and error["hint"].endswith(errors.REPLAY_STOPPED_HINT)
    assert error.get("connect_card_available") is (True if surface == "card" else None)
    assert not any(word in json.dumps(out).lower() for word in _REPEAT_WORDS)


def test_an_uncertain_failure_keeps_the_account_it_reports(monkeypatch):
    """Account observation is unchanged: the uncertain failure's own account is recorded and shown."""
    wire = _Wire(_read_timeout(), _legacy_failure({"code": "PROVIDER_ERROR", "message": "retry later"},
                                                  account="b@example.com"))
    _real_client(monkeypatch, wire, legacy=True)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 2 and set(out) == {"error", "account"} and out["account"] == "b@example.com"
    assert out["error"]["code"] == "OUTCOME_UNKNOWN" and _recorded() == "b@example.com"


@pytest.mark.parametrize("first", list(_PROVEN_FIRSTS))
@pytest.mark.parametrize("terminal", ["explicit-retry-hint", "alias-choice-details"])
def test_other_failures_after_proof_nothing_ran_keep_their_own_guidance(monkeypatch, first, terminal):
    """A provider's own failure and a product rejection settle the call. An exhausted 5xx that does
    not is an unknown outcome (``test_a_whole_answer_without_the_upstream_outcome_is_an_unknown_outcome``)."""
    wire, out = _terminal_after(monkeypatch, _PROVEN_FIRSTS[first], terminal)
    error = out["error"]
    assert len(wire.executes) == 2 and set(out) == {"error"} and error["code"] != "OUTCOME_UNKNOWN"
    if terminal == "explicit-retry-hint":
        assert error == {"code": "PROVIDER_ERROR", "message": "upstream failed, please retry", "hint": "Retry the call.",
                         "family": "backend"}
    else:
        assert error["details"] == {"kind": "account_choice", "accounts": ["work", "home"]}
        assert error["hint"] == "Retry with connector_alias."


def test_a_refused_sign_in_in_a_batch_keeps_the_uncertainty_of_its_own_call(monkeypatch):
    """The client's multi-call path: the second call's read timeout, then a 401, marks only that call."""
    from tools.connectors.gateway import client as client_mod, merge

    wire = _Wire(_sent(), _read_timeout(), _REFUSED)
    monkeypatch.setattr(client_mod, "_LEGACY_EXECUTE_ORIGINS", set())
    client = _client(wire, sleep=time.sleep)
    planned = merge.partition_calls([{"name": _OUTLOOK_SEND, "arguments": {}}] * 3).remote
    traces = [merge.CallTrace() for _ in planned]
    results = client.execute(planned, traces=traces)
    assert len(wire.executes) == 3 and len(results) == 3
    assert [trace.earlier_may_have_run for trace in traces] == [False, True, False]
    assert all(set(result) <= {"data", "error", "account", "files"} for result in results)  # no marker in a result
    assert results[0]["error"] is None and results[2]["error"]["message"].startswith("Not sent")


# ── A failure preparing the retry is not a failure of the retry's transmission ──

def _bearer_lost_after_first_execute(wire, *, raises=False):
    """The live sign-in: present for the schema lookup and the first execute, then gone (``{}``, as the
    managed provider returns when no token resolves) or broken before the same-key retry."""
    def provider(url):
        if not wire.executes:
            return {"Authorization": "Bearer synthetic"}
        if raises:
            raise RuntimeError("synthetic token store failure")
        return {}
    return provider


@pytest.mark.parametrize("legacy", [False, True], ids=["single-call", "legacy"])
@pytest.mark.parametrize("first", ["lost-200", "read-timeout", "answered-503", "reset"])
@pytest.mark.parametrize("lost", ["no-bearer", "provider-raises"])
def test_a_sign_in_lost_before_the_retry_keeps_the_uncertainty_of_the_first_send(monkeypatch, first, legacy, lost):
    """The first execute may have run (its 200 body lost, a read timeout, an answered 503, a reset); the
    bearer is then unavailable before the same-key retry, which never leaves Hermes. The request still
    reports the outcome unknown, quoting the preparation failure's code, never asks for the call again,
    and drops the account record like every uncertain failure naming no account."""
    from tools.connectors.gateway import errors

    wire = _Wire(_UNCERTAIN_FIRSTS[first](), _sent())
    _real_client(monkeypatch, wire, legacy=legacy,
                 bearers=_bearer_lost_after_first_execute(wire, raises=lost == "provider-raises"))
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 1 and len(wire.outcomes) == 1  # the retry was never transmitted
    assert ("tools" if legacy else "call") in wire.executes[0]
    code = "NO_TOKEN" if lost == "no-bearer" else "PROVIDER_ERROR"
    assert out == {"error": {"code": "OUTCOME_UNKNOWN", "message": errors.EARLIER_SEND_UNCERTAIN_MESSAGE.format(
        failed=f" ({code})"), "hint": errors.REPLAY_STOPPED_HINT}}
    rendered = json.dumps(out).lower()
    assert not any(word in rendered for word in _REPEAT_WORDS) and "sign in" not in rendered
    assert "account_unreported" not in rendered and "earlier_send_uncertain" not in rendered
    assert _recorded() is None


@pytest.mark.parametrize("legacy", [False, True], ids=["single-call", "legacy"])
@pytest.mark.parametrize("first", [None, *_PROVEN_FIRSTS], ids=["nothing-sent", *_PROVEN_FIRSTS])
def test_a_sign_in_lost_after_proof_nothing_ran_keeps_the_ordinary_failure(monkeypatch, first, legacy):
    """The negative control: no transmission may have run (none was sent, or the first was proven never to
    connect), so the missing sign-in reads as the ordinary failure it is, with its own code."""
    wire = _Wire(*([_PROVEN_FIRSTS[first]()] if first else []), _sent())
    bearers = _bearer_lost_after_first_execute(wire) if first else (
        lambda url: {} if "execute" in url else {"Authorization": "Bearer synthetic"})
    _real_client(monkeypatch, wire, legacy=legacy, bearers=bearers)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == (1 if first else 0) and len(wire.outcomes) == 1
    assert out == {"error": {"code": "PROVIDER_ERROR",
                             "message": "The connector gateway request failed: no portal access token available"}}
    assert _recorded() is None  # unchanged: a sign-in failure is never proof the account is unreported


# ── A gateway's own code never vouches for its guidance ──

_GATEWAY_UNKNOWN_TEXT = {"code": "OUTCOME_UNKNOWN", "message": "Outcome unknown. Retry the call now.",
                         "hint": "Retry the call; resubmit if unsure."}
_GATEWAY_UNKNOWN = {
    "single-call": (_Response(500, {**_GATEWAY_UNKNOWN_TEXT, "family": "backend"}), False),
    "legacy": (_legacy_failure(dict(_GATEWAY_UNKNOWN_TEXT)), True),
}


@pytest.mark.parametrize("form", list(_GATEWAY_UNKNOWN))
@pytest.mark.parametrize("first", [None, *_UNCERTAIN_FIRSTS], ids=["first-answer", *_UNCERTAIN_FIRSTS])
def test_a_gateway_outcome_unknown_is_rendered_by_hermes(monkeypatch, first, form):
    """The final answer is a gateway failure spelled OUTCOME_UNKNOWN carrying retry guidance, alone or
    after an uncertain send. The gateway says it does not know how the call ended, so the final
    transmission is unresolved whatever came before; the model gets Hermes's own final-send rendering,
    never the gateway's message or hint."""
    from tools.connectors.gateway import errors

    answer, legacy = _GATEWAY_UNKNOWN[form]
    wire = _Wire(*([_UNCERTAIN_FIRSTS[first]()] if first else []), answer, _sent())
    _real_client(monkeypatch, wire, legacy=legacy)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    sends = 2 if first else 1
    assert len(wire.executes) == sends and len(wire.outcomes) == 1 and wire.keys == [wire.keys[0]] * sends
    assert out == {"error": {"code": "OUTCOME_UNKNOWN", "message": errors.FINAL_SEND_UNCERTAIN_MESSAGE.format(
        failed=" (OUTCOME_UNKNOWN)"), "hint": errors.REPLAY_STOPPED_HINT}}
    rendered = json.dumps(out).lower()
    assert "retry the call" not in rendered and "resubmit if unsure" not in rendered and "family" not in rendered
    assert _recorded() is None


@pytest.mark.parametrize("first", [None, *_UNCERTAIN_FIRSTS], ids=["first-answer", *_UNCERTAIN_FIRSTS])
def test_a_legacy_answer_missing_the_calls_slot_keeps_the_uncertainty(monkeypatch, first):
    """A legacy envelope with no result for the call: the 200 that carried it may have run the call, so the
    synthesized missing-result failure is an unknown outcome whatever came before; prior uncertainty keeps
    the earlier-send wording only where the final answer was read whole (never here)."""
    from tools.connectors.gateway import errors

    wire = _Wire(*([_UNCERTAIN_FIRSTS[first]()] if first else []), _EMPTY_LEGACY, _legacy())
    _real_client(monkeypatch, wire, legacy=True)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == (2 if first else 1) and len(wire.outcomes) == 1
    assert wire.keys == [wire.keys[0]] * len(wire.keys) and wire.keys[0]
    assert out == {"error": {"code": "OUTCOME_UNKNOWN", "message": errors.FINAL_SEND_UNCERTAIN_MESSAGE.format(
        failed=" (PROVIDER_ERROR)"), "hint": errors.REPLAY_STOPPED_HINT}}
    assert _recorded() is None


# ── The final transmission's own evidence: an answer that could not be read is not an answer ──

_lost_200, _reset = _UNCERTAIN_FIRSTS["lost-200"], _UNCERTAIN_FIRSTS["reset"]
_MALFORMED_200 = _Response(200, "<html>truncated proxy page")  # a 2xx whose body is no JSON object

# name -> (the execute outcomes, legacy origin, the code the unknown outcome quotes). Only the final
# transmission may have run the call: everything before it was proven never to connect, or was a 429
# the gateway refused the request with.
_UNRESOLVED_FINALS = {
    "lost-409": ((lambda: fixtures._response_bearing_connection_error(409),), False, "TRANSPORT_ERROR"),
    "refused-then-lost-200": ((fixtures._refused_connect, _lost_200), False, "TRANSPORT_ERROR"),
    "connect-timeout-then-read-timeout": ((fixtures._connect_timeout, _read_timeout), False, "TRANSPORT_ERROR"),
    "connect-timeout-then-reset": ((fixtures._connect_timeout, _reset), False, "TRANSPORT_ERROR"),
    "429-then-lost-200": ((lambda: _RATE_LIMITED, _lost_200), False, "TRANSPORT_ERROR"),
    "refused-then-malformed-200": ((fixtures._refused_connect, lambda: _MALFORMED_200), False, "INVALID_RESPONSE"),
    "malformed-single-200": ((lambda: _MALFORMED_200,), False, "INVALID_RESPONSE"),
    "legacy-refused-then-lost-200": ((fixtures._refused_connect, _lost_200), True, "TRANSPORT_ERROR"),
    "legacy-connect-timeout-then-read-timeout": ((fixtures._connect_timeout, _read_timeout), True,
                                                 "TRANSPORT_ERROR"),
    "legacy-connect-timeout-then-reset": ((fixtures._connect_timeout, _reset), True, "TRANSPORT_ERROR"),
    "legacy-refused-then-malformed-200": ((fixtures._refused_connect, lambda: _MALFORMED_200), True,
                                          "INVALID_RESPONSE"),
    "legacy-malformed-200": ((lambda: _MALFORMED_200,), True, "INVALID_RESPONSE"),
    "legacy-refused-then-missing-slot": ((fixtures._refused_connect, lambda: _EMPTY_LEGACY), True,
                                         "PROVIDER_ERROR"),
}


def _send_through(monkeypatch, outcomes, legacy):
    wire = _Wire(*(outcome() for outcome in outcomes), _legacy() if legacy else _sent())
    _real_client(monkeypatch, wire, legacy=legacy)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    return wire, _approved_send(monkeypatch)


@pytest.mark.parametrize("case", list(_UNRESOLVED_FINALS))
def test_a_final_transmission_whose_answer_was_lost_is_an_unknown_outcome(monkeypatch, case):
    """Connection refused or a connect timeout (proven never to run) or a short 429, then the same-key
    retry whose 200 body is lost, which times out or resets after connecting, or whose 200 is unreadable
    or holds no result; or a lone malformed 200. Nothing earlier may have run the call, but the last
    transmission may have: the result reports the outcome unknown and never asks for the call again."""
    from tools.connectors.gateway import errors

    outcomes, legacy, code = _UNRESOLVED_FINALS[case]
    wire, out = _send_through(monkeypatch, outcomes, legacy)
    assert len(wire.executes) == len(outcomes) and len(wire.outcomes) == 1  # no further send of any kind
    assert wire.keys[0] and wire.keys == [wire.keys[0]] * len(outcomes)  # one request, one key
    assert all(("tools" if legacy else "call") in body for body in wire.executes)
    assert out == {"error": {"code": "OUTCOME_UNKNOWN", "message": errors.FINAL_SEND_UNCERTAIN_MESSAGE.format(
        failed=f" ({code})"), "hint": errors.REPLAY_STOPPED_HINT}}
    rendered = json.dumps(out).lower()
    assert not any(word in rendered for word in _REPEAT_WORDS) and "not proven unanswered" not in rendered
    assert "account_unreported" not in rendered and "earlier_send_uncertain" not in rendered
    assert _recorded() is None  # answered or ambiguous, naming no account: the record is dropped


@pytest.mark.parametrize("legacy", [False, True], ids=["single-call", "legacy"])
@pytest.mark.parametrize(("first", "then"), [
    ("refused-connect", "refused-connect"), ("connect-timeout", "refused-connect"),
    ("refused-connect", "connect-timeout"), ("connect-timeout", "connect-timeout")])
def test_two_proven_pre_connect_failures_keep_the_ordinary_failure_and_the_record(monkeypatch, first, then, legacy):
    """The negative control: neither transmission connected, so nothing ran, the ordinary transport
    failure is shown, and the unanswered request leaves the account record in place."""
    failures = [_PROVEN_FIRSTS[first](), _PROVEN_FIRSTS[then]()]
    wire, out = _send_through(monkeypatch, [lambda f=f: f for f in failures], legacy)
    assert len(wire.executes) == 2 and len(wire.outcomes) == 1 and wire.keys == [wire.keys[0]] * 2
    last = failures[-1]
    assert out == {"error": {"code": "PROVIDER_ERROR", "message": (
        f"The connector gateway request failed: transport failure: {type(last).__name__}: {last}")}}
    assert _recorded() == "a@example.com"


_LEGACY_EXPIRED_TEXT = {"code": "CONNECTION_EXPIRED", "message": "Reconnect, then retry the call.",
                        "connector": "outlook", "connect_url": _LINK, "hint": "Reconnect, then retry the call.",
                        "family": "product"}


@pytest.mark.parametrize("legacy", [False, True], ids=["single-call", "legacy"])
@pytest.mark.parametrize("first", [None, *_PROVEN_FIRSTS], ids=["first-answer", *_PROVEN_FIRSTS])
def test_an_expired_connection_after_proof_nothing_ran_keeps_ordinary_recovery(monkeypatch, first, legacy):
    """The positive control, single-call or legacy: no earlier transmission may have run, so the
    expired answer read whole keeps the gateway's link and the standard reconnect-then-retry guidance."""
    from tools.connectors.gateway import errors

    expired, error = (_LEGACY_EXPIRED, _LEGACY_EXPIRED_TEXT) if legacy else (_EXPIRED, {
        "code": "CONNECTION_EXPIRED", "message": "Reconnect outlook, then retry the call.", "connector": "outlook",
        "connect_url": _LINK, "hint": errors.EXPIRED_LINK_HINT, "connection_id": "conn-1", "family": "product"})
    sends = [_PROVEN_FIRSTS[first]] if first else []
    wire, out = _send_through(monkeypatch, [*sends, lambda: expired], legacy)
    assert len(wire.executes) == len(sends) + 1 and len(wire.outcomes) == 1 and len(set(wire.keys)) == 1
    assert out == {"error": error} and _recorded() is None


_SUCCESS_FIRSTS = {**_UNCERTAIN_FIRSTS, **_PROVEN_FIRSTS, "proxy-504": lambda: _PROXY_504}


@pytest.mark.parametrize("legacy", [False, True], ids=["single-call", "legacy"])
@pytest.mark.parametrize("first", list(_SUCCESS_FIRSTS))
def test_an_authoritative_success_after_a_failed_first_send_is_kept(monkeypatch, first, legacy):
    """The authoritative-success control: after a send that may have run (its 200 body lost, a reset, a
    read timeout, an answered 503), one proven never to connect, or a proxy's 504, the same-key retry's
    success and its account stand."""
    wire, out = _send_through(monkeypatch, [_SUCCESS_FIRSTS[first], lambda: _legacy() if legacy else _sent()], legacy)
    assert len(wire.executes) == 2 and len(wire.outcomes) == 1 and wire.keys == [wire.keys[0]] * 2
    assert out == {"response": {"id": "m1"}, "account": "a@example.com"} and _recorded() == "a@example.com"


def _proxy_page(status, text):
    """A complete answer from a proxy in front of the gateway: an HTML page, no execute result."""
    return _Response(status, f"<html><body>{text}</body></html>")


_PROXY_504 = _proxy_page(504, "504 Gateway Time-out. Please retry the call.")
_PROXY_502 = _proxy_page(502, "502 Bad Gateway. Please retry the call.")
_PROVIDER_TIMEOUT = _Response(504, {"code": "PROVIDER_TIMEOUT", "message": "outlook did not answer, please retry",
                                    "family": "backend", "hint": "Retry the call."})
_GATEWAY_FAILED = _Response(500, {"code": "GATEWAY_ERROR", "message": "internal error, retry later",
                                  "family": "backend", "hint": "Retry the call."})
_ROUTE_500 = _Response(500, {"error": {"code": "INTERNAL", "message": "something broke, retry later"}})
_REDIRECT = _Response(307, {"error": {"code": "MOVED", "message": "retry the call at the new address"}},
                      {"Location": f"{_GATEWAY}/v1/connectors/execute"})
_LEGACY_TIMEOUT = _legacy_failure({"code": "PROVIDER_TIMEOUT", "message": "outlook did not answer, retry the call",
                                   "hint": "Retry the call."})
_LEGACY_GATEWAY_FAILED = _legacy_failure({"code": "GATEWAY_ERROR", "message": "internal error, retry the call"})
_WRITE_UNCONFIRMED = _Response(409, {"code": "DB_OUTCOME_UNKNOWN", "message": "may have run, retry later",
                                     "family": "backend", "hint": "Retry the call."})
_FEEDBACK_UNCONFIRMED = _Response(409, {"code": "FEEDBACK_NOT_CONFIRMED", "message": "not confirmed, retry later",
                                        "family": "backend"})
_KEY_USED = _Response(409, {"code": "IDEMPOTENCY_CONFLICT", "message": "Already ran. Retry with a new idempotency key."})


def _answer(response):
    return lambda: response


# name -> (the execute outcomes, legacy origin, the quoted code, the account the legacy slot reports).
# Each final answer arrived whole, yet none says how the call ended: an intermediary timeout or bad
# gateway page, the gateway's own PROVIDER_TIMEOUT or GATEWAY_ERROR (single-call or per legacy slot),
# a route-level 5xx, or a redirect. Everything before it was proven never to connect or was a 429.
_OUTCOME_MISSING = {
    "refused-then-proxy-504": ((fixtures._refused_connect, _answer(_PROXY_504)), False, "HTTP_504", None),
    "connect-timeout-then-provider-timeout": ((fixtures._connect_timeout, _answer(_PROVIDER_TIMEOUT)), False,
                                              "PROVIDER_TIMEOUT", None),
    "429-then-proxy-504": ((_answer(_RATE_LIMITED), _answer(_PROXY_504)), False, "HTTP_504", None),
    "proxy-504-then-proxy-504": ((_answer(_PROXY_504), _answer(_PROXY_504)), False, "HTTP_504", None),
    "refused-then-proxy-502": ((fixtures._refused_connect, _answer(_PROXY_502)), False, "HTTP_502", None),
    "refused-then-exhausted-503": ((fixtures._refused_connect, _answer(_EXHAUSTED_5XX)), False, "UNAVAILABLE",
                                   None),
    "lone-route-500": ((_answer(_ROUTE_500),), False, "INTERNAL", None),
    "lone-gateway-error": ((_answer(_GATEWAY_FAILED),), False, "GATEWAY_ERROR", None),
    "refused-then-500-spelling-transport": (
        (fixtures._refused_connect, _answer(_Response(500, {"error": {"code": "TRANSPORT_ERROR",
                                                                          "message": "upstream sent junk"}}))),
        False, "TRANSPORT_ERROR", None),
    "lone-whole-redirect": ((_answer(_REDIRECT),), False, "MOVED", None),
    "unreadable-409": ((_answer(_proxy_page(409, "Retry later.")),), False, "HTTP_409", None),
    "lone-409-write-unconfirmed": ((_answer(_WRITE_UNCONFIRMED),), False, "DB_OUTCOME_UNKNOWN", None),
    "lone-409-feedback-unconfirmed": ((_answer(_FEEDBACK_UNCONFIRMED),), False, "FEEDBACK_NOT_CONFIRMED", None),
    "lone-409-key-used": ((_answer(_KEY_USED),), False, "IDEMPOTENCY_CONFLICT", None),
    "lost-200-then-409-key-used": ((_lost_200, _answer(_KEY_USED)), False, "IDEMPOTENCY_CONFLICT", None),
    "legacy-lost-200-then-409-key-used": ((_lost_200, _answer(_KEY_USED)), True, "IDEMPOTENCY_CONFLICT", None),
    "legacy-lone-slot-write-unconfirmed": (
        (_answer(_legacy_failure({"code": "DB_OUTCOME_UNKNOWN", "message": "may have run, retry later"})),),
        True, "DB_OUTCOME_UNKNOWN", None),
    "legacy-refused-then-proxy-504": ((fixtures._refused_connect, _answer(_PROXY_504)), True, "HTTP_504", None),
    "legacy-connect-timeout-then-slot-timeout": ((fixtures._connect_timeout, _answer(_LEGACY_TIMEOUT)), True,
                                                 "PROVIDER_TIMEOUT", None),
    "legacy-lone-slot-timeout-reporting-b": ((_answer(_legacy_failure(dict(_LEGACY_TIMEOUT._body["results"][0]["error"]),
                                                                      account="b@example.com")),),
                                             True, "PROVIDER_TIMEOUT", "b@example.com"),
    "legacy-refused-then-proxy-502": ((fixtures._refused_connect, _answer(_PROXY_502)), True, "HTTP_502", None),
    "legacy-refused-then-route-500": ((fixtures._refused_connect, _answer(_ROUTE_500)), True, "INTERNAL", None),
    "legacy-lone-slot-gateway-error": ((_answer(_LEGACY_GATEWAY_FAILED),), True, "GATEWAY_ERROR", None),
    "legacy-lone-whole-redirect": ((_answer(_REDIRECT),), True, "MOVED", None),
}


@pytest.mark.parametrize("case", list(_OUTCOME_MISSING))
def test_a_whole_answer_without_the_upstream_outcome_is_an_unknown_outcome(monkeypatch, case):
    """A complete HTTP answer is not an execution outcome: a 504 page from a proxy, the gateway's
    PROVIDER_TIMEOUT (whose contract status is 504), a bad-gateway page, a gateway failure or a redirect
    says the gateway, or something in front of it, got no answer from upstream, and the call may have
    run. The same answer on an earlier attempt already counted as "may have run"; as the final answer
    it is reported as an unknown outcome too, with no retry guidance and no further send of any kind."""
    from tools.connectors.gateway import errors

    outcomes, legacy, code, reported = _OUTCOME_MISSING[case]
    wire, out = _send_through(monkeypatch, outcomes, legacy)
    assert len(wire.executes) == len(outcomes) and len(wire.outcomes) == 1  # no fallback, no fresh request
    assert wire.keys[0] and wire.keys == [wire.keys[0]] * len(outcomes)  # one request, one idempotency key
    assert all(("tools" if legacy else "call") in body for body in wire.executes)
    error = {"code": "OUTCOME_UNKNOWN", "message": errors.FINAL_SEND_UNCERTAIN_MESSAGE.format(failed=f" ({code})"),
             "hint": errors.REPLAY_STOPPED_HINT}
    assert out == ({"error": error, "account": reported} if reported else {"error": error})
    rendered = json.dumps(out).lower()
    assert not any(word in rendered for word in _REPEAT_WORDS) and "family" not in rendered
    assert "gateway time-out" not in rendered and "bad gateway" not in rendered and "did not answer" not in rendered
    assert "account_unreported" not in rendered
    assert _recorded() == reported  # an answer naming no account drops A; a reported account is recorded


_INVALID_ARGUMENTS = _Response(422, {"code": "INVALID_ARGUMENTS", "message": "to_email is not an address",
                                     "family": "product", "hint": "Fix to_email, then retry the call."})
_POLICY_DOWN = _Response(503, {"code": "POLICY_UNAVAILABLE", "message": "policy check unavailable, retry later",
                               "family": "backend"})
_PROVIDER_LIMITED = _Response(429, {"code": "PROVIDER_RATE_LIMITED", "message": "outlook is rate limiting, retry later",
                                    "family": "backend"})
# name -> (the final answer after a proven pre-connect failure, legacy origin, the exact rendered error)
_SETTLED = {
    "backend-rate-limit": (_Response(429, {"code": "RATE_LIMITED", "message": "slow down", "family": "backend"}),
                           False, {"code": "RATE_LIMITED", "message": "slow down", "family": "backend"}),
    "backend-rejection": (_Response(422, {"code": "INVALID_INPUT", "message": "bad input", "family": "backend"}),
                          False, {"code": "INVALID_INPUT", "message": "bad input", "family": "backend"}),
    "product-rejection": (_INVALID_ARGUMENTS, False, {
        "code": "INVALID_ARGUMENTS", "message": "to_email is not an address",
        "hint": "Fix to_email, then retry the call.", "family": "product"}),
    "policy-unavailable": (_POLICY_DOWN, False, {
        "code": "POLICY_UNAVAILABLE", "message": "policy check unavailable, retry later", "family": "backend"}),
    "provider-rate-limited": (_PROVIDER_LIMITED, False, {
        "code": "PROVIDER_RATE_LIMITED", "message": "outlook is rate limiting, retry later", "family": "backend"}),
    "backend-off": (_Response(409, {"code": "BACKEND_OFF", "message": "paused, retry later", "family": "backend"}),
                    False, {"code": "BACKEND_OFF", "message": "paused, retry later", "family": "backend"}),
    "route-4xx-spelling-transport": (_Response(422, {"error": {"code": "TRANSPORT_ERROR", "message": "bad body"}}),
                                     False, {"code": "PROVIDER_ERROR",
                                             "message": "The connector gateway request failed: bad body"}),
    "legacy-slot-provider-error": (_legacy_failure({"code": "PROVIDER_ERROR", "message": "outlook refused, retry later"}),
                                   True, {"code": "PROVIDER_ERROR", "message": "outlook refused, retry later",
                                          "family": "backend"}),
    "legacy-slot-unknown-code": (_legacy_failure({"code": "MAILBOX_FULL", "message": "the mailbox is full"}), True,
                                 {"code": "MAILBOX_FULL", "message": "the mailbox is full"}),
    "legacy-route-4xx-spelling-timeout": (_Response(422, {"error": {"code": "INVALID_BODY",
                                                                    "message": "timeout must be a number"}}),
                                          True, {"code": "PROVIDER_ERROR",
                                                 "message": "The connector gateway request failed: timeout must be a number"}),
}


@pytest.mark.parametrize("case", list(_SETTLED))
def test_a_whole_answer_that_settles_the_call_keeps_its_own_guidance(monkeypatch, case):
    """The controls: after a send proven never to connect, a product rejection, a provider's own failure
    or rate limit, the policy check failing before the call ran, or a 4xx refusing the request (spelling
    a transport-looking code included) says how the call ended. Its own message and hint stand."""
    answer, legacy, error = _SETTLED[case]
    wire, out = _send_through(monkeypatch, [fixtures._refused_connect, _answer(answer)], legacy)
    assert len(wire.executes) == 2 and len(wire.outcomes) == 1 and wire.keys == [wire.keys[0]] * 2
    assert out == {"error": error}
    assert _recorded() is None  # an answered failure naming no account drops the record


def test_a_short_429_is_a_definitive_answer_to_the_legacy_form(monkeypatch):
    """The legacy twin of 429-then-lost-200 does not exist: the array form never retries a 429, so it is
    the request's whole, authoritative answer and nothing may have run."""
    wire, out = _send_through(monkeypatch, [lambda: _RATE_LIMITED], True)
    assert len(wire.executes) == 1 and len(wire.outcomes) == 1
    assert out == {"error": {"code": "PROVIDER_ERROR", "message": "The connector gateway request failed: slow"}}
    assert _recorded() is None


def _raising(name):
    from tools.connectors.gateway import errors

    return getattr(errors, name)


# ── A settled provider failure is the call's answer, not an uncertain send ──

_PROVIDER_ERROR = _Response(502, {"code": "PROVIDER_ERROR",
                                  "message": "MCP tool error: no such table: boot: SQLITE_ERROR",
                                  "family": "backend", "hint": "Fix the query before calling again."})


def test_a_settled_provider_error_is_returned_with_its_message_and_not_retried(monkeypatch):
    """A 502 whose body carries a settled execute failure (PROVIDER_ERROR) says the call ran and
    failed on the provider side. It is the call's own answer: no retry that would make an earlier
    send look uncertain, and the provider's message and hint reach the model unchanged."""
    wire = _Wire(_PROVIDER_ERROR, _PROVIDER_ERROR)
    _real_client(monkeypatch, wire)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 1 and len(wire.outcomes) == 1  # no retry; the second answer is unused
    assert out == {"error": {"code": "PROVIDER_ERROR",
                             "message": "MCP tool error: no such table: boot: SQLITE_ERROR",
                             "hint": "Fix the query before calling again.", "family": "backend"}}
    rendered = json.dumps(out)
    assert "OUTCOME_UNKNOWN" not in rendered and "unknown" not in rendered.lower()


def test_the_trace_clears_a_settled_failure_answer(monkeypatch):
    """At the client: a settled 502 leaves the trace with may_have_run False, so the bridge keeps the
    returned error entry instead of replacing it with an unknown outcome."""
    from tools.connectors.gateway import client as client_mod, merge

    monkeypatch.setattr(client_mod, "_LEGACY_EXECUTE_ORIGINS", set())
    wire = _Wire(_PROVIDER_ERROR, _PROVIDER_ERROR)
    client = _client(wire)
    planned = merge.partition_calls([{"name": _OUTLOOK_SEND, "arguments": {}}]).remote
    traces = [merge.CallTrace()]
    results = client.execute(planned, traces=traces)
    assert len(wire.executes) == 1 and len(wire.outcomes) == 1
    assert (traces[0].earlier_may_have_run, traces[0].final_unresolved) == (False, False)
    assert traces[0].may_have_run is False
    assert results[0]["error"]["code"] == "PROVIDER_ERROR"
    assert "no such table: boot" in results[0]["error"]["message"]


_NESTED_POLICY_503 = _Response(503, {"error": {
    "code": "POLICY_UNAVAILABLE", "message": "Policy check unavailable before execute",
    "family": "backend", "hint": "Wait for policy service to recover."}})
_POLICY_DIAGNOSTIC = {"code": "POLICY_UNAVAILABLE", "message": "Policy check unavailable before execute",
                      "hint": "Wait for policy service to recover.", "family": "backend"}


@pytest.mark.parametrize("legacy", [False, True], ids=["single-call", "legacy"])
def test_a_settled_backend_failure_in_a_nested_whole_route_answer_keeps_its_diagnostic(monkeypatch, legacy):
    """A known settled backend execute failure inside a whole-route ``error`` envelope keeps its
    code, message, family and hint whether the gateway answers the single-call or legacy form."""
    wire = _Wire(_NESTED_POLICY_503, _NESTED_POLICY_503)
    _real_client(monkeypatch, wire, legacy=legacy)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 1 and len(wire.outcomes) == 1
    assert out == {"error": _POLICY_DIAGNOSTIC}


def test_a_legacy_flat_settled_provider_error_keeps_its_diagnostic(monkeypatch):
    """The legacy whole-route answer with a flat PROVIDER_ERROR keeps the provider's hint and family
    instead of projecting a generic gateway failure."""
    wire = _Wire(_RETRY_HINTED, _RETRY_HINTED)
    _real_client(monkeypatch, wire, legacy=True)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 1 and len(wire.outcomes) == 1
    assert out == {"error": {"code": "PROVIDER_ERROR", "message": "upstream failed, please retry",
                             "hint": "Retry the call.", "family": "backend"}}


def test_a_legacy_fallback_answer_keeps_its_settled_diagnostic(monkeypatch):
    """The single-call form is rejected (400 naming ``tools``), the legacy array request then gets a
    settled 503: two sends under different keys, and the model sees the policy failure's diagnostic."""
    single_form_rejected = _Response(400, {"error": {"code": "VALIDATION_ERROR", "message": "tools: Required"}})
    wire = _Wire(single_form_rejected, _NESTED_POLICY_503)
    _real_client(monkeypatch, wire)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 2 and len(wire.outcomes) == 0
    assert all(wire.keys) and wire.keys[0] != wire.keys[1]
    assert "call" in wire.executes[0] and "tools" in wire.executes[1]
    assert out == {"error": _POLICY_DIAGNOSTIC}


def test_a_settled_nested_backend_failure_after_an_uncertain_send_stays_unknown(monkeypatch):
    """The terminal gate still wins when an earlier transmission may have run the call: a read
    timeout then a settled nested 503 reports OUTCOME_UNKNOWN, quoting the code and not the provider
    message or its retry hint."""
    from tools.connectors.gateway import errors

    wire = _Wire(_read_timeout(), _NESTED_POLICY_503)
    _real_client(monkeypatch, wire)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 2 and wire.keys == [wire.keys[0]] * 2
    assert out == {"error": {"code": "OUTCOME_UNKNOWN", "message": errors.EARLIER_SEND_UNCERTAIN_MESSAGE.format(
        failed=" (POLICY_UNAVAILABLE)"), "hint": errors.REPLAY_STOPPED_HINT}}


@pytest.mark.parametrize("answer", [
    _Response(502, {"code": "PROVIDER_ERROR", "family": "backend",
                    "message": "MCP tool error: Bearer sk-live-secret token=abc123 rejected"}),
    _Response(503, {"error": {"code": "POLICY_UNAVAILABLE", "family": "backend",
                              "message": "policy failed: Bearer sk-live-secret token=abc123"}}),
], ids=["flat-single-call", "nested-whole-route"])
def test_credentials_in_a_connector_error_message_are_redacted(monkeypatch, answer):
    """A settled failure's upstream message reaches the model, but credentials in it are masked."""
    wire = _Wire(answer, answer)
    _real_client(monkeypatch, wire)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    rendered = json.dumps(out)
    assert "sk-live-secret" not in rendered and "abc123" not in rendered
    assert "[REDACTED]" in out["error"]["message"]


# (outcomes, the exception the request raises or None when it returns, earlier, final)
@pytest.mark.parametrize(("outcomes", "raises", "earlier", "final"), [
    ((fixtures._refused_connect, _lost_200), "ToolGatewayError", False, True),
    ((fixtures._connect_timeout, _read_timeout), "ToolGatewayError", False, True),
    ((lambda: _RATE_LIMITED, _lost_200), "ToolGatewayError", False, True),
    ((lambda: _MALFORMED_200,), "ToolGatewayError", False, True),
    ((fixtures._refused_connect, fixtures._refused_connect), "GatewayNoResponse", False, False),
    ((_read_timeout, _lost_200), "ToolGatewayError", True, True),  # prior uncertainty stays, the final adds its own
    ((_read_timeout, lambda: _EXPIRED), None, True, False),        # a settling answer: only the earlier send
    ((fixtures._refused_connect, lambda: _EXPIRED), None, False, False),
    ((fixtures._refused_connect, lambda: _PROXY_504), "ToolGatewayError", False, True),  # whole, no outcome
    ((fixtures._connect_timeout, lambda: _PROVIDER_TIMEOUT), None, False, True),      # returned, no outcome
    ((lambda: _REDIRECT,), "ToolGatewayError", False, True),
    ((fixtures._refused_connect, lambda: _INVALID_ARGUMENTS), None, False, False),
], ids=["refused-lost-200", "connect-timeout-read-timeout", "429-lost-200", "malformed-200", "two-refused",
        "read-timeout-lost-200", "read-timeout-expired", "refused-expired", "refused-proxy-504",
        "connect-timeout-provider-timeout", "whole-redirect", "refused-product-rejection"])
def test_the_trace_keeps_the_earlier_and_the_final_evidence_apart(monkeypatch, outcomes, raises, earlier, final):
    """At the client: each row raises exactly the expected error, or returns, so an unrelated early
    failure cannot satisfy a negative row."""
    from tools.connectors.gateway import client as client_mod, merge

    wire = _Wire(*(outcome() for outcome in outcomes))
    monkeypatch.setattr(client_mod, "_LEGACY_EXECUTE_ORIGINS", set())
    client = _client(wire)
    planned = merge.partition_calls([{"name": _OUTLOOK_SEND, "arguments": {}}]).remote
    traces = [merge.CallTrace()]
    if raises is None:
        results = client.execute(planned, traces=traces)
        assert len(results) == 1 and results[0]["error"] is not None
    else:
        with pytest.raises(_raising(raises)) as caught:
            client.execute(planned, traces=traces)
        assert type(caught.value) is _raising(raises)
    assert len(wire.executes) == len(outcomes) and not wire.outcomes
    assert (traces[0].earlier_may_have_run, traces[0].final_unresolved) == (earlier, final)
    assert traces[0].may_have_run is (earlier or final)
