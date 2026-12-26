"""Gateway wire model: the status vocabulary the gateway sends is typed, unknown values fail loud,
and the execute-path CONNECTION_REQUIRED error carries a link only where no card exists."""

import pytest
from pydantic import ValidationError

from tools.connectors.gateway import wire
from tools.connectors.gateway.merge import partition_calls, splice_remote_results
from tools.connectors.turn import CARD, LINK, SIDE, scoped_connection_surface


def test_connections_result_carries_status_reason_under_either_spelling():
    for key in ("statusReason", "status_reason"):
        row = wire.ConnectorConnectionResult.model_validate(
            {"connector": "gmail", "status": "failed", key: "vendor: bad scope"})
        assert row.status_reason == "vendor: bad scope"


ITEM = {"connector": "gmail", "connected": False}


def test_list_item_accepts_the_six_contract_states_and_absence():
    for value in ("pending", "active", "failed", "expired", "revoked", "inactive"):
        item = wire.ConnectorListItem.model_validate({**ITEM, "connectionStatus": value})
        assert item.connection_status == value
    assert wire.ConnectorListItem.model_validate({**ITEM, "connected": True}).connection_status is None


def test_list_item_rejects_an_unknown_status_loudly():
    with pytest.raises(ValidationError):
        wire.ConnectorListItem.model_validate({**ITEM, "connectionStatus": "weird"})


def _connection_required_entry():
    planned = partition_calls([{"name": "connectors__gmail__SEND_EMAIL"}]).remote
    remote = [{"data": None, "error": {
        "code": "CONNECTION_REQUIRED", "message": "connect gmail first",
        "connect_url": "https://example.test/connect/abc", "hint": "then retry"}}]
    (entry,) = splice_remote_results(planned, remote)
    return entry["error"]


def test_connection_required_with_a_card_or_in_a_side_agent_carries_no_link():
    with scoped_connection_surface(CARD):
        error = _connection_required_entry()
    assert error["connector"] == "gmail"
    assert error["connect_card_available"] is True
    assert "connect_url" not in error
    assert "manage_connections" in error["hint"]

    with scoped_connection_surface(SIDE):
        side = _connection_required_entry()
    assert "connect_url" not in side
    assert "connect_card_available" not in side
    assert "Only the main agent" in side["hint"]


def test_connection_required_without_a_card_keeps_the_url():
    with scoped_connection_surface(LINK):
        error = _connection_required_entry()
    assert error["connect_url"] == "https://example.test/connect/abc"
    assert error["hint"] == "then retry"
    assert "connect_card_available" not in error


def test_execute_failure_validates_account_choice_and_drops_unknown_or_misplaced_details():
    base = {"code": "ALIAS_REQUIRED", "family": "product", "message": "pick an account", "requestId": "req_1"}

    parsed = wire.ConnectorExecuteFailure.model_validate(
        {**base, "details": {"kind": "account_choice", "accounts": ["home", "work"]}})
    assert parsed.details == wire.AccountChoiceDetails(kind="account_choice", accounts=["home", "work"])

    future = wire.ConnectorExecuteFailure.model_validate(
        {**base, "code": "PROVIDER_ERROR", "family": "backend",
         "details": {"kind": "future_kind", "extra": 123}})
    assert future.details is None
    misplaced = wire.ConnectorExecuteFailure.model_validate(
        {**base, "code": "PROVIDER_TIMEOUT", "family": "backend",
         "details": {"kind": "account_choice", "accounts": ["home"]}})
    assert (misplaced.code, misplaced.details) == ("PROVIDER_TIMEOUT", None)

    for bad in (
        {**base, "details": {"kind": "account_choice", "accounts": []}},
        {**base, "details": {"kind": "account_choice", "accounts": [""]}},
        {**base, "details": {"extra": 123}},
        {**base, "details": "not-an-object"},
    ):
        with pytest.raises(ValidationError):
            wire.ConnectorExecuteFailure.model_validate(bad)


# Every contract execute code at its contract status: whether the failure says how the call ended.
_SETTLES = {"TOOL_NOT_ALLOWED": True, "CONNECTION_REQUIRED": True, "CONNECTION_EXPIRED": True, "ALIAS_REQUIRED": True,
            "ALIAS_UNKNOWN": True, "INVALID_ARGUMENTS": True, "TOOL_NOT_FOUND": True, "PROVIDER_ERROR": True,
            "PROVIDER_RATE_LIMITED": True, "POLICY_UNAVAILABLE": True, "PROVIDER_TIMEOUT": False, "GATEWAY_ERROR": False,
            "BACKEND_OFF": True, "DB_OUTCOME_UNKNOWN": False, "FEEDBACK_NOT_CONFIRMED": False}


def test_every_contract_execute_code_is_classified_for_its_outcome():
    """A code added to the contract table must be placed here on purpose; a backend code that does not
    say how the call ended (a timeout, the gateway's own failure) never settles it, at its contract
    status or inside a legacy slot."""
    assert set(_SETTLES) == set(wire.EXECUTE_ERROR_CODES)
    for code, (family, status) in wire.EXECUTE_ERROR_CODES.items():
        assert wire.failure_settles_call(code, family, status) is _SETTLES[code], code
        assert wire.failure_settles_call(code, None, None) is _SETTLES[code], code


@pytest.mark.parametrize(("code", "family", "status", "settles"), [
    ("HTTP_504", None, 504, False),            # a proxy's timeout page
    ("HTTP_502", None, 502, False),
    ("UNAVAILABLE", None, 503, False),         # a route-level 5xx
    ("HTTP_307", None, 307, False),            # a redirect read whole
    ("NEW_BACKEND_CODE", "backend", 502, False),
    ("OUTCOME_UNKNOWN", "backend", 500, False),
    ("OUTCOME_UNKNOWN", None, None, False),    # a legacy slot saying it does not know
    ("PROVIDER_TIMEOUT", None, 400, False),    # the code wins over a 4xx
    ("DB_OUTCOME_UNKNOWN", "backend", 422, False),
    ("FEEDBACK_NOT_CONFIRMED", "backend", 429, False),
    ("NEW_BACKEND_CODE", "backend", None, False),
    ("NEW_BACKEND_CODE", "backend", 409, False),  # accepted, then the service behind the gateway failed
    ("RATE_LIMITED", None, 429, True),         # a 4xx refuses the request itself
    ("TRANSPORT_ERROR", None, 422, True),
    ("NEW_PRODUCT_CODE", "product", 502, True),
    ("MAILBOX_FULL", None, None, True),        # a legacy slot's own failure
])
def test_a_whole_failure_settles_the_call_only_with_an_outcome(code, family, status, settles):
    assert wire.failure_settles_call(code, family, status) is settles


@pytest.mark.parametrize(("milliseconds", "seconds"), [
    (2500, 2.5), (2500.0, 2.5), (1, 0.001),
    (0, 1.0), (-5, 1.0), (True, 1.0), (False, 1.0), ("2500", 1.0), (None, 1.0),
    (float("nan"), 1.0), (float("inf"), 1.0), (10 ** 400, 1.0),
], ids=["int", "float", "one", "zero", "negative", "true", "false", "string", "absent", "nan", "inf",
        "overflowing-int"])
def test_a_429_without_a_retry_after_header_converts_its_milliseconds_safely(milliseconds, seconds):
    """``retryAfterMs`` is converted as milliseconds, not read as a seconds header: only a finite,
    positive number counts; anything else (a bool, a string, NaN, an integer too large for a float)
    falls back to one second, and the error keeps its 429."""
    from tools.connectors.gateway.errors import RateLimited, parse_gateway_error

    body = {"code": "RATE_LIMITED"} if milliseconds is None else {"code": "RATE_LIMITED", "retryAfterMs": milliseconds}
    error = parse_gateway_error(429, body, {})
    assert isinstance(error, RateLimited) and error.status == 429 and error.retry_after == seconds
