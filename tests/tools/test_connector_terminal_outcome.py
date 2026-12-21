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
    """A legacy envelope with no result for the call: after a send that may have run it, the synthesized
    missing-result failure is an unknown outcome too; as the first answer it stays the plain failure."""
    from tools.connectors.gateway import errors

    empty = _Response(200, {"results": [], "successCount": 0, "errorCount": 0})
    wire = _Wire(*([_UNCERTAIN_FIRSTS[first]()] if first else []), empty, _legacy())
    _real_client(monkeypatch, wire, legacy=True)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == (2 if first else 1) and len(wire.outcomes) == 1
    if first:
        assert out == {"error": {"code": "OUTCOME_UNKNOWN", "message": errors.EARLIER_SEND_UNCERTAIN_MESSAGE.format(
            failed=" (PROVIDER_ERROR)"), "hint": errors.REPLAY_STOPPED_HINT}}
    else:
        assert out == {"error": {"code": "PROVIDER_ERROR", "message": "The gateway returned no result for this call."}}
    assert _recorded() is None
