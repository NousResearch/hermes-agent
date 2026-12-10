"""HTTP client for the external approval protocol (v1).

The transport is deliberately policy-free: it carries the host's immutable,
redacted :class:`~hermes_cli.approval_transport.ApprovalRequest` to the
operator's approval service and returns the service's correlated decision via
``request.respond(choice)``. The pending state lives in the service, so a
decision may arrive minutes after the request; ``present`` long-polls until
just short of the request deadline (``request.timeout_seconds``). Two
different statements bound that wait, and they are not interchangeable: the
plugin stops polling before its deadline, and the host rejects a decision
that completes after the host's deadline — neither means the host kills
the plugin's worker thread at the deadline.

Anything that is not a valid correlated decision — HTTP error, malformed body,
request-id/digest mismatch, a choice the host did not offer, expiry, deadline —
raises :class:`TransportUnavailable`. The host records a transport failure and
denies. The transport never answers "deny" itself: a service failure is not a
human refusal, and the audit trail keeps the two distinct.

Protocol (the service is any HTTP service; Hermes is the client):

- ``POST {endpoint}/v1/approval-requests`` with the request JSON → ``202``
  (stored as pending; the body may be empty or a bound ``pending`` payload)
  or ``200`` with an immediate decision body. The pairing is enforced: a
  decided body on a ``202``, or a pending or empty body on a ``200``, fails
  the transport — the two halves of the answer disagree about whether a
  decision exists, and the transport does not guess which to believe.
- ``GET {endpoint}/v1/approval-requests/{request_id}`` → ``200`` with
  ``{request_id, request_digest, status: pending|decided|expired,
  choice (when decided), decided_by (when decided)}``.

Every response body must echo the request id and digest exactly — including
a ``pending`` body: an unbound "pending" could park the gate on a request
the service never stored.

Authentication is never implicit and never silently dropped:

- ``token_env`` set to a secret name → that bearer token is REQUIRED. If
  the secret cannot be read (no profile secret scope is bound in this
  execution context) or is not set, the transport fails explicitly; it
  does not fall back to an unauthenticated call.
- ``token_env`` unset or empty → tokenless mode, which requires the
  explicit ``allow_unauthenticated: true`` opt-in AND a loopback
  endpoint, both enforced here. Loopback is reachability, not caller
  authentication: any process on the host can reach a loopback service,
  so a tokenless service must make its own decision about who may ask
  and who may answer.

The configured origin is the only trusted one: redirects are refused (a
redirect could carry the bearer token to a different origin), a loopback
endpoint is never routed through an environment proxy, and response
bodies are size-capped.

Configuration lives in this plugin's settings
(``plugins.entries.external-approval.settings``): ``endpoint`` (base URL;
https anywhere, http only for loopback), ``token_env`` (name of the
secret holding the bearer token — set it explicitly; there is no implicit
default), ``allow_unauthenticated`` (tokenless opt-in, loopback only)
and ``poll_interval_seconds`` (default 1).
"""

from __future__ import annotations

import ipaddress
import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request

# Credential reads go through agent.secret_scope — the path the plugin
# house rules prescribe for plugins, and a module listed for plugin
# imports in hermes_cli/data/plugin_api.json (a bare module entry allows
# its non-underscore names). Bundled precedent: plugins/browser/*,
# plugins/image_gen/* and the platform adapters import get_secret the
# same way. The ctx API offers no secret-read route; registration below
# is the only ctx surface this plugin uses.
from agent.secret_scope import UnscopedSecretError, get_secret

logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 1
_DEFAULT_POLL_INTERVAL_SECONDS = 1.0
_MAX_CALL_SECONDS = 10.0  # per HTTP call; the poll loop owns the overall deadline
_MAX_RESPONSE_BYTES = 64 * 1024  # a decision payload is a few hundred bytes


class TransportUnavailable(RuntimeError):
    """The approval service could not produce a valid correlated decision."""


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_endpoint(endpoint: str) -> str:
    """Normalize and vet the configured base URL: https anywhere, http only
    for loopback (a local approval service on the same host)."""
    parsed = urllib.parse.urlparse(endpoint)
    if parsed.scheme == "https" and parsed.hostname:
        return endpoint
    if parsed.scheme == "http" and parsed.hostname and _is_loopback(parsed.hostname):
        return endpoint
    raise TransportUnavailable(
        "external approval endpoint must be an https URL (http is allowed only for loopback)")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse redirects: the configured origin is the only trusted one, and
    a redirect could carry the Authorization header to a different origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _opener(endpoint: str) -> urllib.request.OpenerDirector:
    handlers: list = [_NoRedirectHandler()]
    host = urllib.parse.urlparse(endpoint).hostname or ""
    # A loopback approval service is on this host: never route it through an
    # environment proxy (the proxy would see the request and the bearer
    # token, and loopback-via-proxy is a common silent failure).
    handlers.append(urllib.request.ProxyHandler({} if _is_loopback(host) else None))
    return urllib.request.build_opener(*handlers)


def _poll_interval(ctx) -> float:
    try:
        poll = float(ctx.get_config("poll_interval_seconds", _DEFAULT_POLL_INTERVAL_SECONDS))
    except (TypeError, ValueError):
        poll = _DEFAULT_POLL_INTERVAL_SECONDS
    return min(max(poll, 0.05), 30.0)


def _resolve_token(ctx, endpoint: str) -> str | None:
    """The bearer token for the service, or None in explicit tokenless mode.

    See the module docstring: a configured token is required and its
    absence is an explicit failure; tokenless operation is an explicit
    opt-in restricted to loopback endpoints."""
    raw_env = ctx.get_config("token_env", None)
    token_env = str(raw_env).strip() if raw_env is not None else ""
    if token_env:
        try:
            token = get_secret(token_env, None)
        except UnscopedSecretError as exc:
            raise TransportUnavailable(
                f"approval token {token_env!r} cannot be read: no profile secret scope "
                "is bound in this execution context, so the configured credential is "
                "unavailable. The transport does not fall back to unauthenticated "
                "operation.") from exc
        if not token:
            raise TransportUnavailable(
                f"approval token {token_env!r} is not set in the secret scope; "
                "refusing to call the approval service unauthenticated")
        return token
    if ctx.get_config("allow_unauthenticated", None) is not True:
        raise TransportUnavailable(
            "no approval token is configured (token_env is unset): set token_env to "
            "the secret holding the bearer token, or set allow_unauthenticated: true "
            "to run tokenless against a loopback approval service")
    host = urllib.parse.urlparse(endpoint).hostname or ""
    if not _is_loopback(host):
        raise TransportUnavailable(
            "unauthenticated operation is loopback-only: configure a token "
            "(token_env) for a non-loopback approval endpoint")
    return None


def _settings(ctx) -> tuple[str, str | None, float]:
    """(endpoint, token, poll_interval_seconds) from plugin settings + secret scope."""
    raw_endpoint = str(ctx.get_config("endpoint", "") or "").strip().rstrip("/")
    if not raw_endpoint:
        # No endpoint: present() reports that; auth resolution is moot.
        return "", None, _poll_interval(ctx)
    endpoint = _validate_endpoint(raw_endpoint)
    return endpoint, _resolve_token(ctx, endpoint), _poll_interval(ctx)


def _request_body(request) -> dict:
    return {
        "schema_version": _SCHEMA_VERSION,
        "request_id": request.request_id,
        "request_digest": request.digest,
        "command": request.command,
        "description": request.description,
        "pattern_key": request.pattern_key,
        "pattern_keys": list(request.pattern_keys),
        "surface": request.surface,
        "allowed_choices": list(request.allowed_choices),
        "timeout_seconds": request.timeout_seconds,
    }


def _response_socket(resp):
    """Best-effort access to the response's socket, to re-arm its timeout.
    Returns None when the stack does not expose one (the deadline check
    in _read_bounded still bounds the total read between chunks)."""
    fp = getattr(resp, "fp", None)
    raw = getattr(fp, "raw", None)
    return getattr(raw, "_sock", None) or getattr(fp, "_sock", None)


def _read_bounded(resp, deadline: float) -> bytes:
    """Read at most _MAX_RESPONSE_BYTES + 1 bytes, bounded in TOTAL by
    *deadline* (monotonic). A per-recv timeout alone does not bound a
    response: a peer dribbling one byte just inside each recv timeout
    would hold this read — and the caller's transport worker slot —
    past the deadline. Re-arm the socket timeout from the remaining
    wall-clock time before each single underlying read (read1) and
    re-check the deadline after each chunk, so the read ends at the
    deadline whether the peer is fast, slow, or trickling."""
    chunks: list[bytes] = []
    total = 0
    sock = _response_socket(resp)
    while total <= _MAX_RESPONSE_BYTES:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TransportUnavailable(
                "approval deadline exceeded while reading the service response")
        if sock is not None:
            try:
                sock.settimeout(min(_MAX_CALL_SECONDS, remaining))
            except OSError:
                pass  # deadline re-check above still bounds the loop
        chunk = resp.read1(min(8192, _MAX_RESPONSE_BYTES + 1 - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks)


def _call(opener, method: str, url: str, *, token: str | None, body: dict | None,
          deadline: float) -> tuple[int, dict | None]:
    """One HTTP call → (status, parsed JSON body or None for an empty body)."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TransportUnavailable("approval deadline exceeded before the service answered")
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with opener.open(req, timeout=min(_MAX_CALL_SECONDS, remaining)) as resp:
            status = resp.status
            raw = _read_bounded(resp, deadline)
    except urllib.error.HTTPError as exc:
        raise TransportUnavailable(f"approval service answered HTTP {exc.code}") from exc
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise TransportUnavailable(f"approval service call failed: {exc}") from exc
    if len(raw) > _MAX_RESPONSE_BYTES:
        raise TransportUnavailable("approval service response exceeds the size limit")
    if not raw:
        return status, None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise TransportUnavailable("approval service returned a malformed body") from exc
    if not isinstance(payload, dict):
        raise TransportUnavailable("approval service returned a malformed body")
    return status, payload


def _log_safe(value) -> str:
    """A service-supplied string for the audit log. ``decided_by`` is the
    authority's self-declared identity — not an authenticated one — and the
    service is trusted to decide, not to write into the operator's logs:
    drop control characters and cap the length."""
    text = str(value)
    return "".join(ch for ch in text if ord(ch) >= 0x20 and ord(ch) != 0x7F)[:128]


def _check_binding(payload: dict, request) -> None:
    """Every response body must echo the request id and digest exactly —
    including a pending one: an unbound "pending" could park the gate on a
    request the service never stored."""
    if payload.get("request_id") != request.request_id or payload.get("request_digest") != request.digest:
        raise TransportUnavailable("approval service response is not bound to this request")


def _decision_from(payload: dict, request):
    """A validated decision for *payload*, None while pending. Raises on any
    binding failure, and a decision's choice must be one the host offered."""
    _check_binding(payload, request)
    status = payload.get("status")
    if status == "pending":
        return None
    if status == "expired":
        raise TransportUnavailable("approval service expired the request")
    if status != "decided":
        raise TransportUnavailable(f"approval service returned unknown status {status!r}")
    choice = payload.get("choice")
    if choice not in request.allowed_choices:
        raise TransportUnavailable("approval service returned a choice the host did not offer")
    if payload.get("decided_by"):
        logger.info("External approval %s decided by %s: %s",
                    request.request_id, _log_safe(payload["decided_by"]), choice)
    return request.respond(choice)


def _create_decision(status: int, payload: dict | None, request):
    """The create call's answer: a validated decision, or None while pending.

    The (HTTP status, body state) pair is the contract, not either half
    alone: ``200`` carries an immediate decision; ``202`` means the service
    stored the request as pending, and its body is empty or a bound
    ``pending`` payload. A decided body on a ``202``, or a pending or
    empty body on a ``200``, is a protocol violation and fails the
    transport."""
    if status == 202:
        if payload is None:
            return None
        _check_binding(payload, request)
        if payload.get("status") != "pending":
            raise TransportUnavailable(
                "approval service answered the create call with HTTP 202 "
                "but a non-pending body")
        return None
    if status == 200:
        if payload is None:
            raise TransportUnavailable(
                "approval service answered the create call with HTTP 200 "
                "but no decision body")
        decision = _decision_from(payload, request)
        if decision is None:
            raise TransportUnavailable(
                "approval service answered the create call with HTTP 200 "
                "but a pending body")
        return decision
    raise TransportUnavailable(
        f"approval service answered the create call with HTTP {status}")


def make_present(ctx):
    """Build the ``present`` callable registered as the ``external-http`` transport.

    Settings are read per request, so config edits apply without a reload.
    With no endpoint configured the transport raises immediately — the host
    records a transport failure and denies; nothing is ever auto-approved.
    """

    def present(request):
        endpoint, token, poll_interval = _settings(ctx)
        if not endpoint:
            raise TransportUnavailable("external approval endpoint is not configured")
        # Finish inside the host deadline: a result the host has already
        # discarded cannot authorize anything, so stop polling just short of it.
        margin = max(0.25, min(2.0, request.timeout_seconds * 0.1))
        deadline = time.monotonic() + max(request.timeout_seconds - margin, 0.1)
        opener = _opener(endpoint)
        status, payload = _call(opener, "POST", f"{endpoint}/v1/approval-requests",
                                token=token, body=_request_body(request), deadline=deadline)
        decision = _create_decision(status, payload, request)
        while decision is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TransportUnavailable("approval service did not decide before the deadline")
            time.sleep(min(poll_interval, remaining))
            status, payload = _call(opener, "GET", f"{endpoint}/v1/approval-requests/{request.request_id}",
                                    token=token, body=None, deadline=deadline)
            if status != 200 or payload is None:
                raise TransportUnavailable(
                    f"approval service answered the poll call with HTTP {status}")
            decision = _decision_from(payload, request)
        return decision

    return present
