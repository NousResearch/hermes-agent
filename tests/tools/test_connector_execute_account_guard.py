"""The execution boundary: every execute transmission of an approved connector call rechecks the
account the card named, and a fallback (a fresh-key request) is never sent while an earlier send may
have run the call. Synthetic gateway answers through the real dispatch, bridge and client."""

import json
import time

import pytest

from tests.tools import _connector_effect_fixtures as fixtures
from tests.tools._connector_effect_fixtures import (
    _ANA,
    _BUSY,
    _GATEWAY,
    _LABELLED_502,
    _MISS,
    _NO_FILES,
    _OUTLOOK_SEND,
    _PROVEN_FIRSTS,
    _RATE_LIMITED,
    _REFUSED,
    _SEND,
    _SINGLE_FORM_REJECTED,
    _UNCERTAIN_FIRSTS,
    _Response,
    _Wire,
    _approved_send,
    _chunked,
    _client,
    _connect_timeout,
    _legacy,
    _plan,
    _read_timeout,
    _real_client,
    _recorded,
    _refused_connect,
    _remember,
    _response_bearing_connection_error,
    _sent,
    _sibling_call,
    _then,
    _to_b,
)
from tools.connectors import effects

# The isolated approval session and account records every connector effect test runs under.
_gateway_session = fixtures._gateway_session


def _retry_backoff(monkeypatch, change):
    wire = _Wire(_RATE_LIMITED, _sent())
    _real_client(monkeypatch, wire, sleep=lambda seconds: change())
    return wire


def _bearer_refresh(monkeypatch, change):
    wire = _Wire(_REFUSED, _sent())

    def provider(url):
        if not wire.executes:  # the schema lookup and the first execute
            return {"Authorization": "Bearer synthetic-old"}
        change()  # the sign-in is refreshed after the 401
        return {"Authorization": "Bearer synthetic-new"}
    _real_client(monkeypatch, wire, bearers=provider)
    return wire


def _first_then(first, then=_sent):
    """A first execute answered or failed with what *first* builds, then the resend *then* answers."""
    def build(monkeypatch, change):
        wire = _Wire(_then(change, first()), then())
        _real_client(monkeypatch, wire)
        return wire
    return build


# Each builds a wire whose first execute is answered and whose next transmission is a resend; the
# account *change* runs while the client waits to resend.
_RESENDS = {"retry-backoff": _retry_backoff, "retry-503": _first_then(lambda: _BUSY), "bearer-refresh": _bearer_refresh,
            "legacy-fallback": _first_then(lambda: _SINGLE_FORM_REJECTED, _legacy),
            "literal-retry": _first_then(lambda: _MISS),  # a miss answered without an account, then the literal name
            "transient-retry": _first_then(_chunked),
            "reset-retry": _first_then(lambda: ConnectionError("reset")),
            "timeout-retry": _first_then(_read_timeout),
            "oserror-retry": _first_then(lambda: OSError("broken pipe")),
            "lost-200-retry": _first_then(_response_bearing_connection_error),
            "refused-connect-retry": _first_then(_refused_connect),
            "connect-timeout-retry": _first_then(_connect_timeout)}
_RESEND_PATHS = list(_RESENDS)
# The resends whose earlier transmission was answered with a refusal of the request itself (a 429,
# a refused bearer, a rejected single-call form, a miss) or proven never to connect: the call never
# ran. Every other earlier transmission (cut off, reset, read timeout, answered 5xx, a 200 whose body
# was lost) may have run it.
_NEVER_RAN = {"retry-backoff", "bearer-refresh", "legacy-fallback", "literal-retry", "refused-connect-retry",
              "connect-timeout-retry"}


@pytest.mark.parametrize("path", _RESEND_PATHS)
def test_an_account_change_before_a_resend_sends_nothing_more(monkeypatch, path):
    from tools.connectors.gateway import errors

    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    wire = _RESENDS[path](monkeypatch, _to_b)
    out = _approved_send(monkeypatch)
    error = out["error"]
    assert len(wire.executes) == 1 and wire.outcomes  # the resend never left the client
    assert set(out) == {"error"} and "account_unreported" not in error
    if path in _NEVER_RAN:
        assert error["code"] == "APPROVAL_CHANGED" and "changed after it was approved and before it ran" in error["message"]
        assert "hint" not in error
    else:  # only the replay was stopped: never reported as a call that did not run
        assert error == {"code": errors.REPLAY_STOPPED_CODE, "message": errors.REPLAY_STOPPED_MESSAGE,
                         "hint": errors.REPLAY_STOPPED_HINT}
        assert "before it ran" not in error["message"] and "may have completed" in error["message"]
        assert "Do NOT retry or resubmit it" in error["message"]
        assert error["hint"].startswith("Check whether the original action took effect")
    assert _recorded() == "b@example.com"  # the refusal does not overwrite what the change recorded


@pytest.mark.parametrize("first", [_refused_connect, _connect_timeout], ids=["refused", "connect-timeout"])
@pytest.mark.parametrize("then", [_connect_timeout, _refused_connect], ids=["connect-timeout", "refused"])
def test_a_legacy_fallback_after_proof_nothing_ran_is_refused_as_changed_before_it_ran(monkeypatch, first, then):
    """Two single-call sends proven never to run, the legacy array send, then another call records B
    before the legacy retry: the guard refuses it, and the call never ran."""
    wire = _Wire(first(), _SINGLE_FORM_REJECTED, _then(_to_b, then()), _legacy())
    _real_client(monkeypatch, wire)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 3 and len(wire.outcomes) == 1  # the legacy retry never left the client
    assert set(out) == {"error"} and _recorded() == "b@example.com"  # the newer record stands
    assert out["error"]["code"] == "APPROVAL_CHANGED" and "hint" not in out["error"]
    assert "may have completed" not in json.dumps(out)


# ── A fallback is a fresh-key request: never sent while an earlier send may have run the call ──

def _tool(body):
    return (body.get("call") or body["tools"][0])["tool"]


# The answer that invites each fallback, whether the origin is already known to want the array form, and
# what the fallback would get.
_FALLBACKS = {"legacy-form": (_SINGLE_FORM_REJECTED, False, _legacy()),
              "literal": (_MISS, False, _sent()),
              "legacy-literal": (_legacy("TOOL_NOT_FOUND", account=None), True, _legacy())}


def _fallback_after(monkeypatch, first, fallback, change):
    invite, legacy, answer = _FALLBACKS[fallback]
    wire = _Wire(first(), _then(change, invite), answer)
    _real_client(monkeypatch, wire, legacy=legacy)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    return wire, _approved_send(monkeypatch)


@pytest.mark.parametrize("first", list(_UNCERTAIN_FIRSTS))
@pytest.mark.parametrize("fallback", list(_FALLBACKS))
@pytest.mark.parametrize("changed", [False, True], ids=["unchanged", "changed"])
def test_no_fallback_is_sent_after_a_send_that_may_have_run(monkeypatch, first, fallback, changed):
    """A lost 200, a reset, a read timeout or an answered 503, then the same-key retry answered with a
    miss or a rejected single-call form. That answer refused only its own transmission: the fallback
    (a different body under a fresh key) is never sent, and the outcome is reported unknown. Only an
    account change is blamed; the newer record stands. With the account unchanged, the answer that
    invited the fallback named no account, so the old record is dropped: it is not reused for a grant."""
    from tools.connectors.gateway import client as client_mod, errors

    wire, out = _fallback_after(monkeypatch, _UNCERTAIN_FIRSTS[first], fallback, _to_b if changed else lambda: None)
    assert len(wire.executes) == 2 and len(wire.outcomes) == 1  # the send and its retry; no fallback
    assert wire.keys[0] and wire.keys == [wire.keys[0]] * 2 and wire.executes[0] == wire.executes[1]
    message = errors.REPLAY_STOPPED_MESSAGE if changed else errors.FALLBACK_WITHHELD_MESSAGE
    assert out == {"error": {"code": "OUTCOME_UNKNOWN", "message": message, "hint": errors.REPLAY_STOPPED_HINT}}
    if not changed:  # nothing about the account changed, so nothing blames it
        assert "account" not in json.dumps(out).lower() and "approved" not in json.dumps(out)
    assert "earlier_send_uncertain" not in json.dumps(out) and "account_unreported" not in json.dumps(out)
    assert _recorded() == ("b@example.com" if changed else None)
    # A form rejection after an answer that may have run is no proof the origin is old: not remembered.
    assert client_mod._LEGACY_EXECUTE_ORIGINS == ({_GATEWAY} if _FALLBACKS[fallback][1] else set())


@pytest.mark.parametrize("first", list(_PROVEN_FIRSTS))
@pytest.mark.parametrize("fallback", list(_FALLBACKS))
@pytest.mark.parametrize("changed", [False, True], ids=["unchanged", "changed"])
def test_a_fallback_after_a_send_proven_never_to_run_is_sent_under_a_fresh_key(monkeypatch, first, fallback, changed):
    """The positive control: the first send never connected and the retry was refused outright, so
    nothing ran and the fallback goes under its own key. A change before it is refused as before it ran."""
    from tools.connectors.gateway import client as client_mod

    wire, out = _fallback_after(monkeypatch, _PROVEN_FIRSTS[first], fallback, _to_b if changed else lambda: None)
    assert wire.keys[0] and wire.keys[:2] == [wire.keys[0]] * 2 and wire.executes[0] == wire.executes[1]
    assert client_mod._LEGACY_EXECUTE_ORIGINS == ({_GATEWAY} if fallback != "literal" else set())
    if changed:
        assert len(wire.executes) == 2 and len(wire.outcomes) == 1  # the guard refused the fallback
        assert set(out) == {"error"} and out["error"]["code"] == "APPROVAL_CHANGED" and "hint" not in out["error"]
        assert _recorded() == "b@example.com"
        return
    assert len(wire.executes) == 3 and not wire.outcomes and wire.keys[2] not in wire.keys[:2]
    assert out == {"response": {"id": "m1"}, "account": "a@example.com"} and _recorded() == "a@example.com"
    if fallback == "legacy-form":
        assert "call" in wire.executes[0] and "tools" in wire.executes[2]
        assert _tool(wire.executes[2]) == _tool(wire.executes[0])
    else:  # the literal name, after the conventional prefix missed
        assert _tool(wire.executes[2]) == "OUTLOOK_SEND_EMAIL" != _tool(wire.executes[0])


@pytest.mark.parametrize("legacy", [False, True], ids=["single-call-miss", "legacy-miss"])
def test_an_unapproved_call_gets_no_fallback_after_an_uncertain_send_and_no_private_mark(monkeypatch, legacy):
    """No approval guard at all: the fallback is still withheld, and the bridge's own entries (before
    dispatch filters them) carry neither the uncertainty mark nor any fallback state."""
    from tools.connectors.gateway import bridge, errors, merge

    miss = _legacy("TOOL_NOT_FOUND", account=None) if legacy else _MISS
    wire = _Wire(_read_timeout(), miss, _legacy() if legacy else _sent())
    _real_client(monkeypatch, wire, legacy=legacy)
    planned = merge.partition_calls([{"name": _OUTLOOK_SEND, "arguments": {"to_email": "ana@example.com"}}]).remote
    entries = bridge.run_remote(planned, "call-1", availability=None, client_factory=None)
    assert len(wire.executes) == 2 and len(wire.outcomes) == 1 and wire.keys == [wire.keys[0]] * 2
    # The miss was answered and named no account: the withheld fallback is an answered failure for dispatch.
    assert entries == [{"index": 0, "name": _OUTLOOK_SEND, "error": {
        "code": "OUTCOME_UNKNOWN", "message": errors.FALLBACK_WITHHELD_MESSAGE, "hint": errors.REPLAY_STOPPED_HINT}}]


@pytest.mark.parametrize(("reported", "changed"), [("b@example.com", True), ("a@example.com", False)],
                         ids=["reports-another-account", "reports-the-approved-account"])
def test_an_account_bearing_miss_after_a_send_that_may_have_run_gets_no_literal_retry(monkeypatch, reported, changed):
    """A read timeout, then the same-key retry's array-form miss names an account. The miss's account
    is recorded first, so only a changed one is blamed; the literal retry is never sent either way."""
    from tools.connectors.gateway import errors

    wire = _Wire(_read_timeout(), _legacy("TOOL_NOT_FOUND", account=reported), _legacy())
    _real_client(monkeypatch, wire, legacy=True)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 2 and len(wire.outcomes) == 1 and wire.keys == [wire.keys[0]] * 2
    message = errors.REPLAY_STOPPED_MESSAGE if changed else errors.FALLBACK_WITHHELD_MESSAGE
    assert out == {"error": {"code": "OUTCOME_UNKNOWN", "message": message, "hint": errors.REPLAY_STOPPED_HINT}}
    assert _recorded() == reported


@pytest.mark.parametrize(("failure", "maybe_ran"), [
    (lambda: _response_bearing_connection_error(401), False),  # a refusal of the request itself, body lost
    (lambda: _response_bearing_connection_error(429), False),
    (lambda: _response_bearing_connection_error(200), True),   # answered as run, body lost
    (lambda: _response_bearing_connection_error(502), True),
    (_refused_connect, False),                      # proven never connected
    (_connect_timeout, False),
    (_read_timeout, True),                                     # connected, then cut off
    (lambda: ConnectionError("reset"), True),
], ids=["lost-401", "lost-429", "lost-200", "lost-502", "refused-connect", "connect-timeout", "read-timeout", "reset"])
@pytest.mark.parametrize("earlier", [False, True], ids=["first", "after-uncertain"])
def test_a_failed_transmission_may_have_run_only_without_a_4xx_or_proof_it_never_connected(
        failure, maybe_ran, earlier):
    from tools.connectors.gateway import client as client_mod
    from tools.connectors.gateway.errors import ToolGatewayError

    wire = _Wire(failure())
    attempts = client_mod._Attempts(maybe_ran=earlier)
    client = _client(wire, bearers=None, sleep=time.sleep)
    try:
        client._transmit("POST", f"{_GATEWAY}/v1/connectors/execute", {}, {}, timeout=1.0, retry_transport=True,
                         attempts=attempts)
    except ToolGatewayError:
        pass
    assert attempts.maybe_ran is (maybe_ran or earlier)  # earlier uncertainty is never cleared
    assert attempts.last_unresolved is maybe_ran  # this transmission's own evidence, whatever came before


@pytest.mark.parametrize("path", _RESEND_PATHS)
def test_an_unchanged_account_is_resent(monkeypatch, path):
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    wire = _RESENDS[path](monkeypatch, lambda: None)
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 2 and not wire.outcomes and out["response"] == {"id": "m1"}


@pytest.mark.parametrize(("change", "recorded"), [
    (_to_b, "b@example.com"),                             # another call recorded another account
    (lambda: effects.forget_accounts(["outlook"]), None),  # a reconnect invalidated it
], ids=["other-account", "reconnect"])
def test_an_account_change_during_staging_sends_nothing(monkeypatch, change, recorded):
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    wire = _Wire(_sent(), schema_outcomes=[_then(change, _Response(200, {"schemas": {
        "OUTLOOK_OUTLOOK_SEND_EMAIL": {"connector": "outlook", "tool": "OUTLOOK_OUTLOOK_SEND_EMAIL",
                                       "inputSchema": _NO_FILES}}}))])
    _real_client(monkeypatch, wire)
    error = _approved_send(monkeypatch)["error"]
    assert wire.routes == ["schemas"] and wire.executes == []
    assert error["code"] == "APPROVAL_CHANGED"
    assert _recorded() == recorded


# ── The literal-name retry keeps what its answered miss said about the account ──

def test_an_account_a_miss_reports_stops_the_literal_retry(monkeypatch):
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    wire = _Wire(_legacy("TOOL_NOT_FOUND", account="b@example.com"), _legacy())
    _real_client(monkeypatch, wire, legacy=True)
    error = _approved_send(monkeypatch)["error"]
    assert len(wire.executes) == 1 and error["code"] == "APPROVAL_CHANGED"
    assert _recorded() == "b@example.com"


@pytest.mark.parametrize(("miss", "legacy"), [
    (_MISS, False),                                    # a single-call miss answered with no account
    (_legacy("TOOL_NOT_FOUND", account=None), True),   # the array form's miss, no account either
], ids=["single-call-miss", "legacy-miss"])
@pytest.mark.parametrize("cut_off", ["lost-200", "chunked"])
def test_a_stopped_replay_of_the_literal_retry_keeps_the_newer_account(monkeypatch, miss, legacy, cut_off):
    """The miss was answered with no account, so an unanswered literal retry would drop the record. A
    stopped replay is not that: the guard refused it because account B was recorded meanwhile, so the
    record must stay B (clearing it would let the next card ask with no account, and B is the newest
    evidence), and the result must not read as a call that never ran."""
    from tools.connectors.gateway import errors

    failure = _response_bearing_connection_error() if cut_off == "lost-200" else _chunked()
    wire = _Wire(miss, _then(_to_b, failure), _legacy() if legacy else _sent())
    _real_client(monkeypatch, wire, legacy=legacy)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 2 and len(wire.outcomes) == 1  # the miss, the cut-off literal send; no replay
    assert out == {"error": {"code": errors.REPLAY_STOPPED_CODE, "message": errors.REPLAY_STOPPED_MESSAGE,
                             "hint": errors.REPLAY_STOPPED_HINT}}
    assert _recorded() == "b@example.com"


def _newer_dispatch():
    """A newer, unapproved dispatch of the same tool, run while the older approved one is in flight."""
    from tools.connectors import dispatch

    dispatch.dispatch_connector_call(_OUTLOOK_SEND, {"to_email": "ben@example.com"}, "newer")


# name -> (what the older call's first transmission meets, its miss's reported account, whether the
# literal retry is sent, the older call's error code, its message). The newer dispatch reports A, the
# approved account, while the older call's first send is in flight: the shared record keeps A at the
# newer order with its token unchanged, so the older miss's own report is not recorded there.
_OWN_REPORTS = {
    "another-account": ((), "b@example.com", False, "APPROVAL_CHANGED", None),
    "another-account-padded": ((), "  b@example.com ", False, "APPROVAL_CHANGED", None),
    "approved-account": ((), "a@example.com", True, None, None),
    "accountless": ((), None, True, None, None),
    # An earlier transmission may have run the call: the refusal stops the fallback as a replay.
    "another-account-after-cut-off": ((_chunked,), "b@example.com", False, "OUTCOME_UNKNOWN", "REPLAY_STOPPED"),
}


@pytest.mark.parametrize("report", list(_OWN_REPORTS))
def test_a_miss_reporting_another_account_stops_the_literal_retry_though_a_newer_dispatch_holds_the_approved_one(
        monkeypatch, report):
    """The approval named A. A newer dispatch reports A while the older call's first send is in flight,
    so the shared record stays A at the newer order (same token) and ignores the older miss's report
    of B. The literal retry is checked against the miss's own report, not only the shared record: it
    is refused before it is prepared or sent, and the shared record stays A. A miss reporting A, or no
    account, is retried; the final send guard still checks the shared record."""
    from tools.connectors.gateway import errors

    firsts, reported, retried, code, message = _OWN_REPORTS[report]
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    in_flight = [first() for first in firsts]
    wire = _Wire(*in_flight, _then(_newer_dispatch, _legacy("TOOL_NOT_FOUND", account=reported)), _legacy(),
                 _legacy())
    _real_client(monkeypatch, wire, legacy=True)
    out = _approved_send(monkeypatch)
    sent = len(in_flight) + 2  # any cut-off send, the older call's miss, the newer dispatch's send
    assert len(wire.executes) == sent + retried and len(wire.outcomes) == (0 if retried else 1)
    if retried:
        assert out == {"response": {"id": "m1"}, "account": "a@example.com"}
    else:
        assert set(out) == {"error"} and out["error"]["code"] == code
        if message:
            assert out["error"]["message"] == errors.REPLAY_STOPPED_MESSAGE
        else:
            assert "reported" in out["error"]["message"] and "Do NOT retry" in out["error"]["message"]
    assert _recorded() == "a@example.com"


def test_an_aliased_approval_names_no_account_for_a_miss_to_contradict(monkeypatch):
    """An approval of an aliased call names no account (which account the alias names is known only
    once it runs), so a miss reporting another one is retried; an aliased report moves no record."""
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    wire = _Wire(_legacy("TOOL_NOT_FOUND", account="b@example.com"), _legacy(account="b@example.com"))
    _real_client(monkeypatch, wire, legacy=True)
    out = _approved_send(monkeypatch, {"to_email": "ana@example.com", "connector_alias": "work"})
    assert len(wire.executes) == 2 and out["response"] == {"id": "m1"}
    assert _recorded() == "a@example.com"


def test_a_miss_reporting_the_approved_account_is_retried(monkeypatch):
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    wire = _Wire(_legacy("TOOL_NOT_FOUND"), _legacy())
    _real_client(monkeypatch, wire, legacy=True)
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 2 and out["response"] == {"id": "m1"} and _recorded() == "a@example.com"


@pytest.mark.parametrize(("miss", "legacy", "recorded"), [
    # The miss reported another account and the retry got no response: the record is the miss's.
    (_legacy("TOOL_NOT_FOUND", account="b@example.com"), True, "b@example.com"),
    # The miss was answered without an account: the request as a whole was, so the record is dropped.
    (_MISS, False, None),
], ids=["miss-reports-account", "miss-without-account"])
def test_an_answered_miss_then_a_silent_retry_keeps_the_miss_evidence(monkeypatch, miss, legacy, recorded):
    wire = _Wire(miss, _refused_connect(), _refused_connect())
    _real_client(monkeypatch, wire, legacy=legacy)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    card, out = _sibling_call(_OUTLOOK_SEND, {"to_email": "ben@example.com"})
    assert "error" in out and not wire.outcomes
    assert _recorded() == recorded and card.account_current() is False


# ── No-response proof through the real client transport ──

def _http_error(status):
    import requests

    return requests.HTTPError("answered", response=_Response(status, {}))


@pytest.mark.parametrize(("outcomes", "card_holds"), [
    ((_refused_connect(), _refused_connect()), True),                    # no attempt ever connected
    ((_connect_timeout(), _refused_connect()), True),
    # A reset or read timeout may cut off a status line already read: no proof of silence.
    ((ConnectionError("reset"), ConnectionError("reset again")), False),
    ((TimeoutError("read"), TimeoutError("read")), False),
    ((_connect_timeout(), _read_timeout()), False),
    ((_LABELLED_502, _LABELLED_502), False),                              # answered 502 carrying the code
    ((_LABELLED_502, _refused_connect()), False),                         # answered, then the retry was silent
    ((_REFUSED, _refused_connect(), _refused_connect()), False),          # a 401 the resend replaced
    ((_SINGLE_FORM_REJECTED, _refused_connect(), _refused_connect()), False),  # answered, then legacy silent
    ((RuntimeError("transport bug"),), False),                            # unexpected: no proof, not retried
    ((_http_error(502), _http_error(502)), False),                        # an exception carrying a response
    ((_response_bearing_connection_error(), _refused_connect()), False),
    ((_response_bearing_connection_error(401),), False),                  # a refused sign-in: not retried
    # Transient but ambiguous: retried once under the same key, and never proof of silence.
    ((_chunked(), _refused_connect()), False),
    ((OSError("broken pipe"), _refused_connect()), False),
    ((_refused_connect(), _chunked()), False),
], ids=["silent", "connect-timeout-then-silent", "reset", "timeout", "connect-then-read-timeout",
        "http-502-labelled-transport", "answered-then-silent", "refused-then-silent", "legacy-fallback-then-silent",
        "unexpected", "response-bearing", "response-bearing-connection-error", "response-bearing-401",
        "chunked-then-silent", "oserror-then-silent", "silent-then-chunked"])
def test_only_a_request_no_attempt_of_which_was_answered_keeps_the_card(monkeypatch, outcomes, card_holds):
    from tools.connectors.gateway import files

    # The file-schema lookup is a separate request with its own regression below.
    monkeypatch.setattr(files, "_schema", lambda client, plan: None)
    bearers = iter(["Bearer synthetic-old", "Bearer synthetic-new"])
    wire = _Wire(*outcomes)
    _real_client(monkeypatch, wire, bearers=lambda url: {"Authorization": next(bearers, "Bearer synthetic-new")})
    _remember(_SEND, {}, "a@example.com")
    card, out = _sibling_call(_SEND, {"to": "ben@example.com"}, card_args=_ANA)
    assert "error" in out and "response" not in out and set(out) <= {"error", "account"}
    assert wire.outcomes == [] and card.account_current() is card_holds


@pytest.mark.parametrize(("schema_outcomes", "card_holds"), [
    ((_refused_connect(), _refused_connect()), True),                   # proven silent: the card stands
    ((_LABELLED_502, _LABELLED_502), False),                             # answered
    ((RuntimeError("transport bug"),), False),                           # no proof of silence
], ids=["silent", "answered", "unexpected"])
def test_a_cold_schema_lookup_failure_treats_the_card_like_a_send_failure(monkeypatch, schema_outcomes, card_holds):
    wire = _Wire(_sent(), schema_outcomes=schema_outcomes)
    _real_client(monkeypatch, wire)
    _remember(_SEND, {}, "a@example.com")
    card, out = _sibling_call(_SEND, {"to": "ben@example.com"}, card_args=_ANA)
    assert out["error"]["code"] == "TRANSPORT_ERROR" and set(out) == {"error"}
    assert wire.executes == [] and wire.schema_outcomes == []
    assert card.account_current() is card_holds


_SILENT_LEGACY = {"refused-refused": (_refused_connect, _refused_connect),
                  "connect-timeout-refused": (_connect_timeout, _refused_connect),
                  "refused-connect-timeout": (_refused_connect, _connect_timeout),
                  "reset-refused": (lambda: ConnectionError("reset"), _refused_connect),
                  "refused-reset": (_refused_connect, lambda: ConnectionError("reset")),
                  "reset-reset": (lambda: ConnectionError("reset"), lambda: ConnectionError("reset"))}


@pytest.mark.parametrize("legacy", list(_SILENT_LEGACY))
def test_a_rejected_single_call_form_then_a_failed_legacy_send_is_still_an_answered_request(monkeypatch, legacy):
    """The 400 rejecting the single-call form is an answer, and the legacy array request that follows is
    part of the same request: however its transmissions fail (each proven never to connect, or reset),
    the request is never proven unanswered, so it never keeps the open card's account."""
    from tools.connectors.gateway import client as client_mod, errors

    monkeypatch.setattr(client_mod, "_LEGACY_EXECUTE_ORIGINS", set())
    first, then = _SILENT_LEGACY[legacy]
    wire = _Wire(_SINGLE_FORM_REJECTED, first(), then())
    with pytest.raises(errors.ToolGatewayError) as raised:
        _client(wire).execute([_plan()])
    assert len(wire.executes) == 3 and not wire.outcomes and "tools" in wire.executes[1]
    assert raised.value.status == 400 and not errors.proven_unanswered(raised.value)

    wire = _Wire(_SINGLE_FORM_REJECTED, first(), then())  # the same through the real dispatch
    _real_client(monkeypatch, wire)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    card, out = _sibling_call(_OUTLOOK_SEND, {"to_email": "ben@example.com"})
    assert set(out) == {"error"} and not wire.outcomes
    assert card.account_current() is False and _recorded() is None


def _origin_until_the_first_execute(wire):
    """The gateway origin resolves until *wire* has seen one execute transmission, then stops."""
    return lambda: None if wire.executes else _GATEWAY


def test_a_rejected_single_call_form_then_no_origin_for_the_legacy_send_is_still_an_answered_request(monkeypatch):
    """The 400 rejecting the single-call form is an answer; the origin then stops resolving, so Hermes
    refuses the legacy request itself (NO_ORIGIN, no status). That refusal ends a request already
    answered, so it carries the 400 and never keeps the open card's account. The same refusal before any
    request keeps it (``test_a_sibling_refused_on_this_computer_before_any_request_keeps_the_open_card``)."""
    from tools.connectors.gateway import client as client_mod, errors
    from tools.connectors.gateway.merge import CallTrace

    monkeypatch.setattr(client_mod, "_LEGACY_EXECUTE_ORIGINS", set())
    wire = _Wire(_SINGLE_FORM_REJECTED)
    traces = [CallTrace()]
    with pytest.raises(errors.GatewayUnavailable) as raised:
        _client(wire, origin=_origin_until_the_first_execute(wire)).execute([_plan()], traces=traces)
    assert (raised.value.code, raised.value.status, len(wire.executes)) == ("NO_ORIGIN", None, 1)
    assert errors.carries_gateway_answer(raised.value) and not errors.proven_unanswered(raised.value)
    assert not traces[0].may_have_run  # a rejected form ran nothing: only the account evidence is kept

    wire = _Wire(_SINGLE_FORM_REJECTED)  # the same through the real dispatch
    _real_client(monkeypatch, wire, origin=_origin_until_the_first_execute(wire))
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    card, out = _sibling_call(_OUTLOOK_SEND, {"to_email": "ben@example.com"})
    assert set(out) == {"error"} and "no tool gateway origin resolves" in out["error"]["message"]
    assert len(wire.executes) == 1 and card.account_current() is False and _recorded() is None


# Every status-less refusal Hermes makes on this computer, with the error type its raise site uses. A code
# added to or dropped from ``errors._LOCAL_FAILURES`` fails the first test until its provenance is checked.
_LOCAL_REFUSALS = {
    "NO_ORIGIN": "GatewayUnavailable", "not_set_up": "GatewayAuthError", "FILE_NOT_ALLOWED": "ToolGatewayError",
    "FILE_TOO_LARGE": "ToolGatewayError", "TREE_TOO_LARGE": "ToolGatewayError",
    "FILE_TYPE_NOT_ALLOWED": "ToolGatewayError", "PULL_TARGET_NOT_ALLOWED": "ToolGatewayError",
    "PULL_TARGET_NOT_EMPTY": "ToolGatewayError", "CHAT_NOT_SAVED": "ToolGatewayError",
}


def _local_refusal(code, status=None):
    from tools.connectors.gateway import errors

    return getattr(errors, _LOCAL_REFUSALS[code])("refused", code=code, status=status)


def test_the_local_refusal_codes_are_exactly_the_listed_ones():
    from tools.connectors.gateway import bridge, errors

    assert errors._LOCAL_FAILURES == frozenset(_LOCAL_REFUSALS)
    assert bridge.NOT_SET_UP is errors.NOT_SET_UP  # one spelling, imported by the bridge


@pytest.mark.parametrize("code", list(_LOCAL_REFUSALS))
def test_a_local_refusal_without_a_status_carries_no_answer(code):
    from tools.connectors.gateway import errors

    assert not errors.carries_gateway_answer(_local_refusal(code))


@pytest.mark.parametrize("status", [400])
@pytest.mark.parametrize("code", list(_LOCAL_REFUSALS))
def test_a_local_refusal_code_with_a_status_is_an_answer(code, status):
    from tools.connectors.gateway import errors

    assert errors.carries_gateway_answer(_local_refusal(code, status))


@pytest.mark.parametrize("code", list(_LOCAL_REFUSALS))
def test_a_local_refusal_code_after_a_gateway_answer_is_an_answer(code):
    from tools.connectors.gateway import errors

    refusal = _local_refusal(code)
    errors.mark_after_gateway_answer(refusal)
    assert errors.carries_gateway_answer(refusal)


@pytest.mark.parametrize("code", ["SOMETHING_NEW", "FILE_UPLOAD_FAILED", "FILE_CHECKSUM_MISMATCH", "INVALID_RESPONSE"])
def test_an_unknown_code_without_a_status_is_an_answer(code):
    from tools.connectors.gateway import errors

    assert errors.carries_gateway_answer(errors.ToolGatewayError("failed", code=code))


@pytest.mark.parametrize("after_answer", [False, True], ids=["alone", "after-an-answer"])
def test_proof_of_silence_holds_only_for_a_request_no_part_of_whose_operation_was_answered(after_answer):
    from tools.connectors.gateway import errors

    silent = errors.GatewayNoResponse("no connection")
    if after_answer:
        errors.mark_after_gateway_answer(silent)
    assert errors.proven_unanswered(silent) is not after_answer
    assert errors.carries_gateway_answer(silent) is after_answer


# A failure the client raises to the bridge: each local refusal code with and without a status, and codes
# no refusal list names. Only a status-less local refusal keeps the open card.
_RAISED = ([(code, None, True) for code in _LOCAL_REFUSALS] + [(code, 400, False) for code in _LOCAL_REFUSALS]
           + [("SOMETHING_NEW", None, False), ("FILE_UPLOAD_FAILED", None, False)])


@pytest.mark.parametrize(("code", "status", "card_holds"), _RAISED,
                         ids=[f"{code}-{status or 'no-status'}" for code, status, _ in _RAISED])
def test_a_raised_execute_failure_keeps_the_open_card_only_as_a_status_less_local_refusal(
        monkeypatch, code, status, card_holds):
    """The real dispatch and bridge, with the client's execute raising *code*: the bridge's account
    decision follows the failure's status and provenance, and an unknown code counts as an answer."""
    from tools.connectors.gateway import bridge, errors

    failure = (_local_refusal(code, status) if code in _LOCAL_REFUSALS
               else errors.ToolGatewayError("failed", code=code, status=status))

    def raising(*args, **kwargs):
        raise failure

    wire = _Wire()
    _real_client(monkeypatch, wire)
    client = _client(wire)
    monkeypatch.setattr(client, "execute", raising)
    monkeypatch.setattr(bridge, "_default_client_factory", lambda *a, **k: client)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    card, out = _sibling_call(_OUTLOOK_SEND, {"to_email": "ben@example.com"})
    assert set(out) == {"error"} and wire.executes == []
    assert card.account_current() is card_holds and _recorded() == ("a@example.com" if card_holds else None)


@pytest.mark.parametrize("failure", [lambda: RuntimeError("transport bug"), lambda: TypeError("bad argument"),
                                     lambda: ValueError("bad value"),
                                     lambda: __import__("requests").exceptions.InvalidHeader("bad header")],
                         ids=["runtime-error", "type-error", "value-error", "oserror-and-valueerror"])
def test_an_unexpected_transport_exception_is_never_retried_or_proof_of_silence(monkeypatch, failure):
    """An exception the transport cannot classify (a bug, a malformed argument, a ``ValueError`` even when
    it is also an ``OSError``) is not a transient failure to retry under the key, and not proof that
    nothing answered: the request fails conservatively, as a call that may have run."""
    from tools.connectors.gateway import errors

    wire = _Wire(failure(), _sent())
    with pytest.raises(errors.ToolGatewayError) as raised:
        _client(wire).execute([_plan()])
    assert len(wire.executes) == 1 and len(wire.outcomes) == 1  # not retried
    assert not isinstance(raised.value, errors.GatewayNoResponse) and not errors.proven_unanswered(raised.value)

    wire = _Wire(failure(), _sent())  # the same through the real dispatch
    _real_client(monkeypatch, wire)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    card, out = _sibling_call(_OUTLOOK_SEND, {"to_email": "ben@example.com"})
    assert len(wire.executes) == 1 and set(out) == {"error"} and out["error"]["code"] == "OUTCOME_UNKNOWN"
    assert card.account_current() is False and _recorded() is None


_REAL_CLIENT_FACTORY = __import__("tools.connectors.gateway.bridge", fromlist=["_"])._default_client_factory


def _unavailable(monkeypatch):
    from tools.connectors.gateway import bridge

    monkeypatch.setattr(bridge, "connectors_available", lambda: False)


def _turned_off_for_this_agent(monkeypatch):
    from tools.connectors.gateway import files

    monkeypatch.setattr(files, "agent_off", lambda: frozenset({"outlook"}))


def _no_nous_identity_yet(monkeypatch):
    from tools.connectors.gateway import bridge

    monkeypatch.setattr(bridge, "_default_client_factory", _REAL_CLIENT_FACTORY)  # it refuses before building one
    monkeypatch.setattr(bridge, "guest_identity_pending", lambda: True)


def _no_gateway_origin(monkeypatch):
    from tools.connectors.gateway import bridge

    monkeypatch.setattr(bridge, "_default_client_factory", lambda *a, **k: _client(
        _Wire(_sent()), origin=lambda: None, sleep=time.sleep))


# name -> (what refuses the call on this computer, the code the sibling reports)
_REFUSED_HERE = {"connectors-unavailable": (_unavailable, "TOOL_NOT_FOUND"),
                 "turned-off-for-this-agent": (_turned_off_for_this_agent, "CONNECTOR_OFF_FOR_AGENT"),
                 "no-nous-identity-yet": (_no_nous_identity_yet, "PROVIDER_ERROR"),
                 "no-gateway-origin": (_no_gateway_origin, "NO_ORIGIN")}


@pytest.mark.parametrize("refusal", list(_REFUSED_HERE))
def test_a_sibling_refused_on_this_computer_before_any_request_keeps_the_open_card(monkeypatch, refusal):
    """Hermes refuses the sibling call itself before any request leaves (connectors unavailable, the app
    turned off for this agent, no Nous identity yet, no gateway origin): no answer spoke for the account,
    so the record and the open card naming it stand."""
    wire = _Wire(_sent())
    _real_client(monkeypatch, wire)
    setup, code = _REFUSED_HERE[refusal]
    setup(monkeypatch)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    card, out = _sibling_call(_OUTLOOK_SEND, {"to_email": "ben@example.com"})
    assert set(out) == {"error"} and out["error"]["code"] == code and wire.routes == []
    assert card.account_current() is True and _recorded() == "a@example.com"
