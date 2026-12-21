"""One terminal-result policy for connector calls: when an earlier transmission of a request may have
run the call, its final failure (returned or raised, single-call or legacy, on every connection
surface) never asks the agent to repeat it. Synthetic gateway answers through the real dispatch,
bridge and client; positive controls keep ordinary recovery where nothing may have run."""

import json

import pytest

from tests.tools import test_connector_approval_effect as effect_tests
from tests.tools.test_connector_approval_effect import (
    _GATEWAY,
    _OUTLOOK_SEND,
    _PROVEN_FIRSTS,
    _REFUSED,
    _UNCERTAIN_FIRSTS,
    _Response,
    _Wire,
    _approved_send,
    _legacy,
    _read_timeout,
    _real_client,
    _recorded,
    _remember,
    _sent,
)

# The same isolated approval session and account records every connector effect test runs under.
_gateway_session = effect_tests._gateway_session

_LINK = "https://connect.test/synthetic-link"
_EXPIRED = _Response(409, {"code": "CONNECTION_EXPIRED", "message": "Reconnect outlook, then retry the call.",
                           "family": "product", "connectUrl": _LINK, "connectionId": "conn-1"})
_RETRY_HINTED = _Response(502, {"code": "PROVIDER_ERROR", "message": "upstream failed, please retry",
                                "family": "backend", "hint": "Retry the call."})
_ALIAS_CHOICE = _Response(422, {"code": "ALIAS_REQUIRED", "message": "pick one and retry", "family": "product",
                                "hint": "Retry with connector_alias.",
                                "details": {"kind": "account_choice", "accounts": ["work", "home"]}})
_EXHAUSTED_5XX = _Response(503, {"error": {"code": "UNAVAILABLE", "message": "busy, retry later"}})


def _legacy_failure(error, account=None):
    result = {"index": 0, "connector": "outlook", "tool": "OUTLOOK_OUTLOOK_SEND_EMAIL", "data": None, "error": error}
    if account:
        result["account"] = account
    return _Response(200, {"results": [result], "successCount": 0, "errorCount": 1})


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
    message = errors.EARLIER_SEND_UNCERTAIN_MESSAGE.format(failed=f" ({code})")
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


@pytest.mark.parametrize("first", list(_UNCERTAIN_FIRSTS))
def test_an_authoritative_success_after_a_send_that_may_have_run_is_kept(monkeypatch, first):
    wire = _Wire(_UNCERTAIN_FIRSTS[first](), _sent())
    _real_client(monkeypatch, wire)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 2 and wire.keys == [wire.keys[0]] * 2
    assert out == {"response": {"id": "m1"}, "account": "a@example.com"} and _recorded() == "a@example.com"


@pytest.mark.parametrize("first", [None, *_PROVEN_FIRSTS], ids=["first-answer", *_PROVEN_FIRSTS])
def test_an_expired_connection_after_proof_nothing_ran_keeps_ordinary_recovery(monkeypatch, first):
    """The positive control: no earlier transmission may have run, so the gateway's link and the
    standard reconnect-then-retry guidance reach the model unchanged."""
    from tools.connectors.gateway import errors

    wire = _Wire(*([_PROVEN_FIRSTS[first]()] if first else []), _EXPIRED)
    _real_client(monkeypatch, wire)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == (2 if first else 1) and not wire.outcomes and len(set(wire.keys)) == 1
    assert out == {"error": {"code": "CONNECTION_EXPIRED", "message": "Reconnect outlook, then retry the call.",
                             "connector": "outlook", "connect_url": _LINK, "hint": errors.EXPIRED_LINK_HINT,
                             "connection_id": "conn-1", "family": "product"}}
    assert _recorded() is None


@pytest.mark.parametrize("first", list(_PROVEN_FIRSTS))
@pytest.mark.parametrize("terminal", ["explicit-retry-hint", "alias-choice-details", "raised-exhausted-5xx"])
def test_other_failures_after_proof_nothing_ran_keep_their_own_guidance(monkeypatch, first, terminal):
    wire, out = _terminal_after(monkeypatch, _PROVEN_FIRSTS[first], terminal)
    error = out["error"]
    assert len(wire.executes) == 2 and set(out) == {"error"} and error["code"] != "OUTCOME_UNKNOWN"
    if terminal == "explicit-retry-hint":
        assert error == {"code": "PROVIDER_ERROR", "message": "upstream failed, please retry", "hint": "Retry the call.",
                         "family": "backend"}
    elif terminal == "alias-choice-details":
        assert error["details"] == {"kind": "account_choice", "accounts": ["work", "home"]}
        assert error["hint"] == "Retry with connector_alias."
    else:
        assert error == {"code": "PROVIDER_ERROR", "message": "The connector gateway request failed: busy, retry later"}


def test_a_refused_sign_in_in_a_batch_keeps_the_uncertainty_of_its_own_call(monkeypatch):
    """The client's multi-call path: the second call's read timeout, then a 401, marks only that call."""
    from tools.connectors.gateway import client as client_mod, merge

    wire = _Wire(_sent(), _read_timeout(), _REFUSED)
    monkeypatch.setattr(client_mod, "_LEGACY_EXECUTE_ORIGINS", set())
    client = client_mod.ConnectorClient(transport=wire, endpoint_resolver=lambda: _GATEWAY,
                                        header_provider=lambda url: {"Authorization": "Bearer synthetic"})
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
@pytest.mark.parametrize("first", list(_UNCERTAIN_FIRSTS))
def test_a_gateway_outcome_unknown_after_an_uncertain_send_is_rendered_by_hermes(monkeypatch, first, form):
    """The same-key retry is answered with a gateway failure spelled OUTCOME_UNKNOWN (an unknown code a
    newer gateway may send) carrying retry guidance. Only the trace decides, never the spelling: the
    model gets Hermes's own unknown-outcome rendering, not the gateway's message or hint."""
    from tools.connectors.gateway import errors

    answer, legacy = _GATEWAY_UNKNOWN[form]
    wire = _Wire(_UNCERTAIN_FIRSTS[first](), answer, _sent())
    _real_client(monkeypatch, wire, legacy=legacy)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 2 and len(wire.outcomes) == 1 and wire.keys == [wire.keys[0]] * 2
    assert out == {"error": {"code": "OUTCOME_UNKNOWN", "message": errors.EARLIER_SEND_UNCERTAIN_MESSAGE.format(
        failed=" (OUTCOME_UNKNOWN)"), "hint": errors.REPLAY_STOPPED_HINT}}
    rendered = json.dumps(out).lower()
    assert "retry the call" not in rendered and "resubmit if unsure" not in rendered and "family" not in rendered
    assert _recorded() is None


@pytest.mark.parametrize("form", list(_GATEWAY_UNKNOWN))
def test_a_gateway_outcome_unknown_with_nothing_earlier_keeps_the_gateways_answer(monkeypatch, form):
    """The control: the first transmission is the one answered, so nothing Hermes knows says an earlier
    one ran; the gateway's own answer is passed on as for any code."""
    answer, legacy = _GATEWAY_UNKNOWN[form]
    wire = _Wire(answer, _sent())
    _real_client(monkeypatch, wire, legacy=legacy)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 1
    assert out == {"error": {**_GATEWAY_UNKNOWN_TEXT, **({} if legacy else {"family": "backend"})}}


@pytest.mark.parametrize("first", [None, *_UNCERTAIN_FIRSTS], ids=["first-answer", *_UNCERTAIN_FIRSTS])
def test_a_legacy_answer_missing_the_calls_slot_keeps_the_uncertainty(monkeypatch, first):
    """A legacy envelope with no result for the call: the 200 that carried it may have run the call, so the
    synthesized missing-result failure is an unknown outcome whatever came before; prior uncertainty keeps
    the earlier-send wording only where the final answer was read whole (never here)."""
    from tools.connectors.gateway import errors

    empty = _Response(200, {"results": [], "successCount": 0, "errorCount": 0})
    wire = _Wire(*([_UNCERTAIN_FIRSTS[first]()] if first else []), empty, _legacy())
    _real_client(monkeypatch, wire, legacy=True)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == (2 if first else 1) and len(wire.outcomes) == 1
    assert wire.keys == [wire.keys[0]] * len(wire.keys) and wire.keys[0]
    assert out == {"error": {"code": "OUTCOME_UNKNOWN", "message": errors.FINAL_SEND_UNCERTAIN_MESSAGE.format(
        failed=" (PROVIDER_ERROR)"), "hint": errors.REPLAY_STOPPED_HINT}}
    assert _recorded() is None


# ── The final transmission's own evidence: an answer that could not be read is not an answer ──

def _lost_200():
    return effect_tests._response_bearing_connection_error(200)


def _reset():
    return ConnectionError("reset")


_RATE_LIMITED_SHORT = _Response(429, {"error": {"code": "RATE_LIMITED", "message": "slow"}}, {"Retry-After": "1"})
_MALFORMED_200 = _Response(200, "<html>truncated proxy page")  # a 2xx whose body is no JSON object
_EMPTY_LEGACY = _Response(200, {"results": [], "successCount": 0, "errorCount": 0})

# name -> (the execute outcomes, legacy origin, the code the unknown outcome quotes). Only the final
# transmission may have run the call: everything before it was proven never to connect, or was a 429
# the gateway refused the request with.
_UNRESOLVED_FINALS = {
    "refused-then-lost-200": ((effect_tests._refused_connect, _lost_200), False, "TRANSPORT_ERROR"),
    "connect-timeout-then-read-timeout": ((effect_tests._connect_timeout, _read_timeout), False, "TRANSPORT_ERROR"),
    "connect-timeout-then-reset": ((effect_tests._connect_timeout, _reset), False, "TRANSPORT_ERROR"),
    "429-then-lost-200": ((lambda: _RATE_LIMITED_SHORT, _lost_200), False, "TRANSPORT_ERROR"),
    "refused-then-malformed-200": ((effect_tests._refused_connect, lambda: _MALFORMED_200), False, "INVALID_RESPONSE"),
    "malformed-single-200": ((lambda: _MALFORMED_200,), False, "INVALID_RESPONSE"),
    "legacy-refused-then-lost-200": ((effect_tests._refused_connect, _lost_200), True, "TRANSPORT_ERROR"),
    "legacy-connect-timeout-then-read-timeout": ((effect_tests._connect_timeout, _read_timeout), True,
                                                 "TRANSPORT_ERROR"),
    "legacy-connect-timeout-then-reset": ((effect_tests._connect_timeout, _reset), True, "TRANSPORT_ERROR"),
    "legacy-refused-then-malformed-200": ((effect_tests._refused_connect, lambda: _MALFORMED_200), True,
                                          "INVALID_RESPONSE"),
    "legacy-malformed-200": ((lambda: _MALFORMED_200,), True, "INVALID_RESPONSE"),
    "legacy-refused-then-missing-slot": ((effect_tests._refused_connect, lambda: _EMPTY_LEGACY), True,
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


@pytest.mark.parametrize("first", list(_PROVEN_FIRSTS))
def test_a_definitive_legacy_expiry_after_a_proven_pre_connect_failure_keeps_ordinary_recovery(monkeypatch, first):
    """The legacy twin of the single-call control: the expired answer was read whole after a send that
    never connected, so its own link and reconnect-then-retry guidance stand."""
    wire, out = _send_through(monkeypatch, [_PROVEN_FIRSTS[first], lambda: _LEGACY_EXPIRED], True)
    assert len(wire.executes) == 2 and len(wire.outcomes) == 1 and wire.keys == [wire.keys[0]] * 2
    assert out == {"error": _LEGACY_EXPIRED_TEXT} and _recorded() is None


@pytest.mark.parametrize("legacy", [False, True], ids=["single-call", "legacy"])
@pytest.mark.parametrize("first", list(_PROVEN_FIRSTS))
def test_a_definitive_success_after_a_proven_pre_connect_failure_is_kept(monkeypatch, first, legacy):
    wire, out = _send_through(monkeypatch, [_PROVEN_FIRSTS[first], lambda: _legacy() if legacy else _sent()], legacy)
    assert len(wire.executes) == 2 and len(wire.outcomes) == 1 and wire.keys == [wire.keys[0]] * 2
    assert out == {"response": {"id": "m1"}, "account": "a@example.com"} and _recorded() == "a@example.com"


@pytest.mark.parametrize("legacy", [False, True], ids=["single-call", "legacy"])
@pytest.mark.parametrize("spelled", ["TRANSPORT_ERROR", "INVALID_RESPONSE"])
def test_a_whole_answer_spelling_a_transport_code_is_still_authoritative(monkeypatch, spelled, legacy):
    """Typed evidence, not wire names: after a proven pre-connect failure, a 500 read whole whose body
    names a transport-looking code is the gateway's definitive answer, shown as the ordinary failure."""
    answer = _Response(500, {"error": {"code": spelled, "message": "upstream sent junk"}})
    wire, out = _send_through(monkeypatch, [effect_tests._refused_connect, lambda: answer], legacy)
    assert len(wire.executes) == 2 and len(wire.outcomes) == 1 and wire.keys == [wire.keys[0]] * 2
    assert out == {"error": {"code": "PROVIDER_ERROR", "message": "The connector gateway request failed: upstream sent junk"}}
    assert _recorded() is None


def test_a_short_429_is_a_definitive_answer_to_the_legacy_form(monkeypatch):
    """The legacy twin of 429-then-lost-200 does not exist: the array form never retries a 429, so it is
    the request's whole, authoritative answer and nothing may have run."""
    wire, out = _send_through(monkeypatch, [lambda: _RATE_LIMITED_SHORT], True)
    assert len(wire.executes) == 1 and len(wire.outcomes) == 1
    assert out == {"error": {"code": "PROVIDER_ERROR", "message": "The connector gateway request failed: slow"}}
    assert _recorded() is None


@pytest.mark.parametrize(("outcomes", "earlier", "final"), [
    ((effect_tests._refused_connect, _lost_200), False, True),
    ((effect_tests._connect_timeout, _read_timeout), False, True),
    ((lambda: _RATE_LIMITED_SHORT, _lost_200), False, True),
    ((lambda: _MALFORMED_200,), False, True),
    ((effect_tests._refused_connect, effect_tests._refused_connect), False, False),
    ((_read_timeout, _lost_200), True, True),           # prior uncertainty stays, the final adds its own
    ((_read_timeout, lambda: _EXPIRED), True, False),   # a whole answer: only the earlier send is uncertain
    ((effect_tests._refused_connect, lambda: _EXPIRED), False, False),
], ids=["refused-lost-200", "connect-timeout-read-timeout", "429-lost-200", "malformed-200", "two-refused",
        "read-timeout-lost-200", "read-timeout-expired", "refused-expired"])
def test_the_trace_keeps_the_earlier_and_the_final_evidence_apart(monkeypatch, outcomes, earlier, final):
    from tools.connectors.gateway import client as client_mod, merge

    wire = _Wire(*(outcome() for outcome in outcomes))
    monkeypatch.setattr(client_mod, "_LEGACY_EXECUTE_ORIGINS", set())
    client = client_mod.ConnectorClient(transport=wire, endpoint_resolver=lambda: _GATEWAY, sleep=lambda s: None,
                                        header_provider=lambda url: {"Authorization": "Bearer synthetic"})
    planned = merge.partition_calls([{"name": _OUTLOOK_SEND, "arguments": {}}]).remote
    traces = [merge.CallTrace()]
    try:
        client.execute(planned, traces=traces)
    except Exception:
        pass
    assert (traces[0].earlier_may_have_run, traces[0].final_unresolved) == (earlier, final)
    assert traces[0].may_have_run is (earlier or final)


# ── A withheld fallback names no account: the old record is not kept for a grant ──

@pytest.mark.parametrize(("miss", "legacy", "recorded"), [
    (effect_tests._MISS, False, None),                                                    # no identity: A dropped
    (effect_tests._legacy("TOOL_NOT_FOUND", account=None), True, None),
    (effect_tests._legacy("TOOL_NOT_FOUND", account="a@example.com"), True, "a@example.com"),  # the miss says A
    (effect_tests._legacy("TOOL_NOT_FOUND", account="b@example.com"), True, "b@example.com"),  # newer B kept
], ids=["single-miss-no-account", "legacy-miss-no-account", "legacy-miss-reports-a", "legacy-miss-reports-b"])
def test_a_withheld_literal_fallback_keeps_only_reported_or_newer_identity(monkeypatch, miss, legacy, recorded):
    """A read timeout, then the same-key retry's miss: the literal-name fallback is withheld. The miss
    was an answer, so an old A it never confirmed is dropped (the next call asks again rather than
    reusing A's grant); an account the miss reported, or a newer record, is never erased."""
    wire = _Wire(_read_timeout(), miss, _legacy() if legacy else _sent())
    _real_client(monkeypatch, wire, legacy=legacy)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 2 and len(wire.outcomes) == 1 and wire.keys == [wire.keys[0]] * 2
    assert out["error"]["code"] == "OUTCOME_UNKNOWN" and set(out) == {"error"}
    assert _recorded() == recorded


@pytest.mark.parametrize("changed", [False, True], ids=["unchanged", "newer-b"])
def test_a_withheld_form_fallback_drops_only_an_unconfirmed_old_record(monkeypatch, changed):
    """A lost 200, then the retry's rejected single-call form: the array-form fallback is withheld. With
    the record still A it is dropped; a newer B recorded meanwhile stops the replay and stands."""
    wire = _Wire(_lost_200(), effect_tests._then(effect_tests._to_b if changed else (lambda: None),
                                                 effect_tests._SINGLE_FORM_REJECTED), _legacy())
    _real_client(monkeypatch, wire)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 2 and len(wire.outcomes) == 1 and wire.keys == [wire.keys[0]] * 2
    assert out["error"]["code"] == "OUTCOME_UNKNOWN"
    assert _recorded() == ("b@example.com" if changed else None)
