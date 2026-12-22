"""Gateway HTTP errors and envelope parsing.

Per-tool execute failures are result entries, not exceptions; connection links are intentionally unredacted for the model to relay.
"""

from __future__ import annotations

import math
import re
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Mapping, Optional

from agent.retry_utils import parse_retry_after_seconds
from tools.connectors.turn import CARD, LINK, SIDE

__all__ = [
    "AUTH_ENTRY_CODES",
    "EARLIER_SEND_UNCERTAIN_MESSAGE",
    "FALLBACK_WITHHELD_MESSAGE",
    "FINAL_SEND_UNCERTAIN_MESSAGE",
    "NOT_SET_UP",
    "REPLAY_STOPPED_CODE",
    "REPLAY_STOPPED_HINT",
    "REPLAY_STOPPED_MESSAGE",
    "SIDE_AGENT_HINT",
    "SIGN_IN_EXPIRED",
    "GatewayAuthError",
    "GatewayNoResponse",
    "GatewayUnavailable",
    "IdempotencyConflict",
    "SendRefused",
    "ToolGatewayError",
    "after_gateway_answer",
    "carries_gateway_answer",
    "gateway_auth_code",
    "mark_after_gateway_answer",
    "parse_gateway_error",
    "proven_unanswered",
    "refuse_fresh_request",
    "render_connection_required",
    "sign_in_failure",
    "uncertain_outcome",
]


class ToolGatewayError(RuntimeError):
    """HTTP-level gateway failure; ``retryable`` is decided by the envelope parser."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "GATEWAY_ERROR",
        status: Optional[int] = None,
        request_id: Optional[str] = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.request_id = request_id
        self.retryable = retryable
        # Seconds a Retry-After header named, where the parser keeps it (a 409, a 5xx); else None.
        self.retry_after: Optional[float] = None


class GatewayAuthError(ToolGatewayError):
    """Authentication or entitlement failure."""


class GatewayNoResponse(ToolGatewayError):
    """No attempt of the request could have been answered: each failed while opening the connection
    (a refused connect, a DNS failure, a connect timeout), before any request byte left. A read
    timeout or reset proves nothing (it may cut off a status line already read), so it and any other
    transport failure, including a transient one the client retried (a cut-off body, a
    ``ChunkedEncodingError``), is a plain :class:`ToolGatewayError`.

    Raised by the client, never by :func:`parse_gateway_error`: an answered error whose body carries
    ``TRANSPORT_ERROR`` is a plain :class:`ToolGatewayError` with a status, not this."""

    def __init__(self, message: str, *, code: str = "TRANSPORT_ERROR", retryable: bool = True) -> None:
        super().__init__(message, code=code, retryable=retryable)


# No Nous identity yet: the first hosted manage_connections action creates one.
NOT_SET_UP = "not_set_up"
SIGN_IN_EXPIRED = "sign_in_expired"
_TOKEN_REJECTED_CODES = frozenset({"UNAUTHORIZED", "INVALID_TOKEN", "TOKEN_EXPIRED"})
# The entry code of a call that failed on the sign-in itself, so a caller can tell it from an outage.
AUTH_ENTRY_CODES = {SIGN_IN_EXPIRED: "SIGN_IN_EXPIRED", NOT_SET_UP: "NOT_SET_UP"}


def sign_in_failure(exc: GatewayAuthError) -> Optional[str]:
    """NOT_SET_UP or SIGN_IN_EXPIRED when the profile's Portal sign-in itself failed; None for an access
    refusal, or a retryable error (only the token refresh failed)."""
    if exc.retryable:
        return None
    if exc.code == NOT_SET_UP:
        return NOT_SET_UP
    if exc.status == 401 or str(exc.code).upper() in _TOKEN_REJECTED_CODES:
        return SIGN_IN_EXPIRED
    return None


def gateway_auth_code(exc: GatewayAuthError) -> str:
    """The one sign-in vs access rule for a gateway auth rejection (tools listing, schema lookup, staging
    and execute alike): SIGN_IN_EXPIRED / NOT_SET_UP when the profile's Portal sign-in itself failed, else
    the wire's 403 code TOOL_NOT_ALLOWED (an entitlement or policy refusal such as FORBIDDEN), which no
    retry fixes."""
    return AUTH_ENTRY_CODES.get(sign_in_failure(exc) or "", "TOOL_NOT_ALLOWED")


# Set on an exception raised after the gateway answered an earlier part of the same operation.
_AFTER_ANSWER = "_after_gateway_answer"


def mark_after_gateway_answer(exc: BaseException) -> None:
    """Record that *exc* ended an operation part of which the gateway already answered (a rejected
    single-call form before the legacy request, a staging answer before its manifest is checked or
    uploaded, a 404 before the legacy staging route): it carries that answer, whatever its own code or
    status (:func:`carries_gateway_answer`)."""
    setattr(exc, _AFTER_ANSWER, True)


@contextmanager
def after_gateway_answer(answered: bool = True) -> Iterator[None]:
    """Mark every exception raised inside as following a gateway answer, when *answered*."""
    try:
        yield
    except Exception as exc:
        if answered:
            mark_after_gateway_answer(exc)
        raise


def proven_unanswered(exc: BaseException) -> bool:
    """True only for a request no attempt of which got an HTTP response, and no earlier part of whose
    operation was answered, so it says nothing about the account a call runs as. The error code alone
    is no proof: an answered body may carry it."""
    return (isinstance(exc, GatewayNoResponse) and exc.status is None and not isinstance(exc, GatewayAuthError)
            and not getattr(exc, _AFTER_ANSWER, False))


# Refusals Hermes makes on this computer before any answer: a path, size or type check, no gateway
# origin, no Nous identity yet. A gateway response with the same code still carries an HTTP status,
# and a check of an answer's content (a staging manifest's storage address) is marked as following it.
_LOCAL_FAILURES = frozenset({
    "NO_ORIGIN", NOT_SET_UP, "FILE_NOT_ALLOWED", "FILE_TOO_LARGE", "TREE_TOO_LARGE",
    "FILE_TYPE_NOT_ALLOWED", "PULL_TARGET_NOT_ALLOWED", "PULL_TARGET_NOT_EMPTY",
})


def carries_gateway_answer(exc: BaseException) -> bool:
    """Whether a call's failure may carry what the gateway answered, which may speak for the account the
    call runs as. Provenance decides first: a failure after the gateway answered part of the operation
    (:func:`mark_after_gateway_answer`) carries that answer. Otherwise not a request proven unanswered
    (:func:`proven_unanswered`), nor a status-less local refusal (:data:`_LOCAL_FAILURES`), nor any
    exception that is not a gateway error. Unknown gateway failures count as answered."""
    if getattr(exc, _AFTER_ANSWER, False):
        return True
    return (isinstance(exc, ToolGatewayError) and not proven_unanswered(exc)
            and (exc.status is not None or exc.code not in _LOCAL_FAILURES))


class SendRefused(Exception):
    """A transmission was refused (first send, retry, refreshed-bearer resend or fallback): it never
    left the client. Files staged for it may already be in storage.

    ``after_uncertain_send`` is set when an earlier transmission of the same operation may have run
    the call (it failed in transport after it may have connected, or was answered, whole or with its
    body lost, anything but 4xx): the refusal then stopped a replay, and the call itself may have
    completed. ``account_changed`` says whether the execute guard refused it (the approved account
    changed: :data:`REPLAY_STOPPED_MESSAGE`) or :func:`refuse_fresh_request` withheld a fallback with
    the account unchanged (:data:`FALLBACK_WITHHELD_MESSAGE`)."""

    def __init__(self, message: str, *, after_uncertain_send: bool = False, account_changed: bool = True) -> None:
        super().__init__(message)
        self.after_uncertain_send = after_uncertain_send
        self.account_changed = account_changed


# A refused resend after a transmission whose outcome is unknown: not "never ran".
REPLAY_STOPPED_CODE = "OUTCOME_UNKNOWN"
REPLAY_STOPPED_MESSAGE = (
    "STOPPED: the account this call acts as changed after it was approved, so Hermes did not send its "
    "automatic retry. An earlier attempt was already sent and its outcome is unknown: the action may "
    "have completed. Do NOT retry or resubmit it.")
REPLAY_STOPPED_HINT = (
    "Check whether the original action took effect (with a read-only call, or by asking the user) and "
    "tell the user before sending it again; a new call is a new request and could repeat it.")
# A fallback withheld after a transmission whose outcome is unknown, the account unchanged.
FALLBACK_WITHHELD_MESSAGE = (
    "STOPPED: Hermes did not send its automatic fallback request, because an earlier attempt was already "
    "sent and its outcome is unknown: the action may have completed. Do NOT retry or resubmit it.")
# A request that failed after an earlier transmission of it may have run the call.
EARLIER_SEND_UNCERTAIN_MESSAGE = (
    "STOPPED: an earlier attempt of this call was already sent and its outcome is unknown: the action may "
    "have completed. Hermes's automatic retry of it then failed{failed}, which does not show whether the "
    "earlier attempt ran. Do NOT retry or resubmit it.")
# A request whose final transmission may have run the call and got no answer saying how it ended.
FINAL_SEND_UNCERTAIN_MESSAGE = (
    "STOPPED: this call was sent, but no answer showed how it ended{failed}: the reply was lost or "
    "unreadable, or carried no result for the call (a timeout, a gateway failure or a redirect). Its "
    "outcome is unknown: the action may have completed. Do NOT retry or resubmit it.")


def refuse_fresh_request(guard: Optional[Callable[[], Optional[str]]], *, earlier_may_have_run: bool) -> None:
    """The operation invariant at every automatic fallback (the legacy array form, the literal tool
    name). A fallback is a different request under a fresh idempotency key, so the gateway cannot match
    it to an earlier transmission; it starts only when no earlier transmission of the operation may
    have run the call. The answer inviting it (a miss, a rejected single-call form) refused only its
    own transmission and is no proof an earlier one ran nothing.

    Otherwise it raises :class:`SendRefused` with ``after_uncertain_send``: the *guard*'s refusal when
    the approved account changed, else :data:`FALLBACK_WITHHELD_MESSAGE`."""
    if not earlier_may_have_run:
        return
    if guard is not None and (refusal := guard()):
        raise SendRefused(refusal, after_uncertain_send=True)
    raise SendRefused(FALLBACK_WITHHELD_MESSAGE, after_uncertain_send=True, account_changed=False)


class GatewayUnavailable(ToolGatewayError):
    """404 signals callers to degrade silently to local-only behavior."""


class IdempotencyConflict(ToolGatewayError):
    """409. On most routes: never retry a reused idempotency key with a different body. Its ``code``
    tells the account watch route's answers apart (``watch_busy``, ``connection_inactive``,
    ``watch_conflict``, ``watch_unsupported``); ``retry_after`` is the seconds its ``Retry-After``
    header named, else None."""


class RateLimited(ToolGatewayError):
    """429 with the gateway's retry hint in seconds; the caller decides whether to wait."""

    def __init__(self, message: str, *, retry_after: float, **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.retry_after = retry_after


def _retry_after_header(headers: Optional[Mapping[str, Any]]) -> Optional[float]:
    if not headers:
        return None
    raw = next((value for key, value in headers.items() if str(key).lower() == "retry-after"), None)
    try:
        wait = float(raw) if raw not in (None, "") else None
    except (TypeError, ValueError):
        return None
    return wait if wait is not None and wait >= 0 else None


def _milliseconds_as_seconds(raw: Any) -> Optional[float]:
    """A ``retryAfterMs`` count in seconds; None for anything but a finite, non-negative number (a bool,
    a string, NaN, or an integer too large for a float)."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    try:
        seconds = raw / 1000.0
    except OverflowError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def parse_gateway_error(status: int, body: Any, headers: Optional[Mapping[str, Any]] = None) -> ToolGatewayError:
    """Parse every gateway error envelope without raising on a malformed body.

    Three envelope shapes exist: ``{error: {code, message}}`` on most routes, ``{error: "<code>"}``
    on the account routes, and a flat ``{code, message, requestId, retryAfterMs}`` on a 429."""
    code = f"HTTP_{status}"
    message = ""
    request_id = None
    if isinstance(body, Mapping):
        envelope = body.get("error")
        if isinstance(envelope, Mapping):
            code = str(envelope.get("code") or code)
            message = str(envelope.get("message") or "")
        elif isinstance(envelope, str) and envelope:
            code = envelope
        elif body.get("code"):
            code = str(body["code"])
            message = str(body.get("message") or "")
        raw_request_id = body.get("requestId")
        if raw_request_id is not None:
            request_id = str(raw_request_id)
    elif body:
        message = str(body)[:500]
    if not message:
        message = f"tool gateway request failed with status {status}"

    if status in (401, 403):
        return GatewayAuthError(message, code=code, status=status, request_id=request_id)
    if status == 404:
        return GatewayUnavailable(message, code=code, status=status, request_id=request_id)
    if status == 409:
        conflict = IdempotencyConflict(message, code=code, status=status, request_id=request_id)
        # A 409 may name when to ask again (the account watch route's ``watch_busy``).
        conflict.retry_after = _retry_after_header(headers)
        return conflict
    if status == 429:
        # A bad delay must not turn an answered request into a local preparation failure.
        retry_after = parse_retry_after_seconds(headers)
        if retry_after is None:
            retry_after = _milliseconds_as_seconds(body.get("retryAfterMs") if isinstance(body, Mapping) else None) or 1.0
        return RateLimited(message, retry_after=retry_after, code=code, status=status, request_id=request_id)
    error = ToolGatewayError(message, retryable=status >= 500, code=code, status=status, request_id=request_id)
    if status >= 500:
        # A 5xx may name when to ask again (the watch route's 504 ``PROVIDER_TIMEOUT``).
        error.retry_after = _retry_after_header(headers)
    return error


SIDE_AGENT_HINT = (
    "This app is not connected. Only the main agent can connect it, so report that back "
    "instead of trying to connect it here."
)

CARD_HINT = (
    "This app is not connected. Call manage_connections to open a connection card for it; "
    "there is no link to show the user."
)

# CONNECTION_EXPIRED: the account exists but the vendor no longer accepts it.
EXPIRED_SIDE_AGENT_HINT = (
    "This app's connection expired. Only the main agent can reconnect it, so report that back "
    "instead of trying to reconnect it here."
)

EXPIRED_CARD_HINT = (
    "This app's connection expired. Call manage_connections with action 'reconnect' to open a "
    "connection card for it; there is no link to show the user."
)

EXPIRED_LINK_HINT = "The connection expired. Show the user the connect_url to reconnect, then retry the call."

_HINTS = {
    "CONNECTION_REQUIRED": {SIDE: SIDE_AGENT_HINT, CARD: CARD_HINT},
    "CONNECTION_EXPIRED": {SIDE: EXPIRED_SIDE_AGENT_HINT, CARD: EXPIRED_CARD_HINT, LINK: EXPIRED_LINK_HINT},
}


def render_connection_required(
    *,
    connector: Optional[str] = None,
    message: Optional[str] = None,
    connect_url: Optional[str] = None,
    hint: Optional[str] = None,
    surface: str = LINK,
    code: str = "CONNECTION_REQUIRED",
) -> dict[str, Any]:
    """The model-facing shape for an app the call cannot use until the user connects it.

    ``code`` is CONNECTION_REQUIRED or CONNECTION_EXPIRED; both keep the card and link behaviour,
    the expired one with reconnect wording."""
    hints = _HINTS.get(code, _HINTS["CONNECTION_REQUIRED"])
    payload: dict[str, Any] = {
        "code": code,
        "message": message or _default_message(code, connector),
    }
    if connector:
        payload["connector"] = connector
    if surface == SIDE:
        payload["hint"] = hints[SIDE]
        return payload
    if surface == CARD:
        payload["connect_card_available"] = True
        payload["hint"] = hints[CARD]
        return payload
    if connect_url:
        payload["connect_url"] = connect_url
        hint = hint or hints.get(LINK)
    if hint:
        payload["hint"] = hint
    return payload


def _default_message(code: str, connector: Optional[str]) -> str:
    app = f"The {connector} connector" if connector else "This connector"
    if code == "CONNECTION_EXPIRED":
        return f"{app} connection for this account has expired and must be reconnected."
    return f"{app} is not connected for this account."


# Connection repair after an uncertain send: the link or card, never an invitation to rerun the call.
_UNCERTAIN_LINK_HINTS = {
    "CONNECTION_REQUIRED": "This app is not connected. Show the user the connect_url to connect it.",
    "CONNECTION_EXPIRED": "The connection expired. Show the user the connect_url to reconnect.",
}
_UNCERTAIN_REPAIR_NOTE = "Reconnecting does not show whether the earlier attempt ran."
# Only a plain code is quoted from the failed answer; its message and hint may invite a resubmission.
_QUOTABLE_CODE = re.compile(r"[A-Z][A-Z0-9_]{0,63}")


def _opt_str(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and value else None


def uncertain_outcome(error: Mapping[str, Any], *, surface: str = LINK, final: bool = False) -> dict[str, Any]:
    """The one model-facing shape of a failed call a transmission of whose request may have run it,
    whatever the failure (returned or raised, single-call or legacy, link or not): the outcome is
    unknown, and nothing in it asks for the call again. *final* says the request's last transmission
    got no answer saying how it ended (:data:`FINAL_SEND_UNCERTAIN_MESSAGE`); otherwise only an
    earlier one may have run it (:data:`EARLIER_SEND_UNCERTAIN_MESSAGE`). The failure's message, hint, details and
    retry flags are dropped, since a "retry the call" was written for a request that never ran; only
    its plain code and the connector are kept. A connection failure keeps what repairs the connection
    (the account, and the link or card *surface* allows, as :func:`render_connection_required` renders
    it) with a repair hint that does not invite a rerun."""
    code = str(error.get("code") or "")
    failed = f" ({code})" if _QUOTABLE_CODE.fullmatch(code) else ""
    message = (FINAL_SEND_UNCERTAIN_MESSAGE if final else EARLIER_SEND_UNCERTAIN_MESSAGE).format(failed=failed)
    connector = _opt_str(error.get("connector"))
    if code in _HINTS:
        connect_url = _opt_str(error.get("connect_url"))
        payload = render_connection_required(
            connector=connector, message=message, connect_url=connect_url, surface=surface, code=code,
            hint=_UNCERTAIN_LINK_HINTS[code] if connect_url else None)
        payload["code"] = REPLAY_STOPPED_CODE
        if connection_id := _opt_str(error.get("connection_id")):
            payload["connection_id"] = connection_id
    else:
        payload = {"code": REPLAY_STOPPED_CODE, "message": message}
        if connector:
            payload["connector"] = connector
    repair = payload.pop("hint", None)
    payload["hint"] = f"{repair} {_UNCERTAIN_REPAIR_NOTE} {REPLAY_STOPPED_HINT}" if repair else REPLAY_STOPPED_HINT
    return payload
