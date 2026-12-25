"""HTTP client for managed gateway connector routes.

A dispatch-local idempotency key permits one execute retry; connections are never retried because the gateway cannot deduplicate authorization starts.
"""

from __future__ import annotations

from contextlib import nullcontext
from http.cookiejar import DefaultCookiePolicy
import logging
from collections import Counter
import os
import re
import threading
import time
from urllib.parse import urlsplit
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

import httpx
import requests
from requests.adapters import HTTPAdapter
from urllib3.exceptions import MaxRetryError, NewConnectionError, ProxyError as _UrllibProxyError
from pydantic import ValidationError

from agent.redact import redact_sensitive_text
from agent.retry_utils import parse_retry_after_seconds
from utils.url_safety import SSRFConnectionBlocked, create_ssrf_safe_client
from tools.connectors.gateway import receipts, wire
from tools.connectors.gateway.config import load_config, session_platform
from tools.connectors.gateway.errors import (
    GatewayAuthError,
    GatewayNoResponse,
    GatewayUnavailable,
    SendRefused,
    ToolGatewayError,
    mark_after_gateway_answer,
    parse_gateway_error,
    refuse_fresh_request,
)

from tools.connectors.gateway.merge import CallTrace, PlannedCall
from tools.managed_gateway_auth import note_gateway_status
from tools.managed_gateway_identity import CallRef, connector_headers, log_connector_outcome, response_request_id

logger = logging.getLogger(__name__)

__all__ = ["ConnectorClient", "Transport", "agent_off", "agent_off_result", "return_to_args"]

DEFAULT_TIMEOUT_SECONDS = 30.0
EXECUTE_TIMEOUT_SECONDS = 60.0
# Search is on every enabled tool-search path and must degrade to local-only results.
SEARCH_TIMEOUT_SECONDS = 30.0
SCHEMAS_TIMEOUT_SECONDS = 10.0
STORAGE_TIMEOUT_SECONDS = 60.0
_STORAGE_CHUNK_BYTES = 64 * 1024
_STORAGE_PUT_ROUTE = "connectors.storage.put"
_STORAGE_GET_ROUTE = "connectors.storage.get"

_MAX_RETRIES = 1
# Execute retries these once under the same idempotency key; the gateway replays a settled call.
_RETRY_ONCE_STATUSES = frozenset({502, 503, 504})
# A 429 asking for a longer wait is returned to the model rather than holding the turn.
_MAX_RETRY_AFTER_SECONDS = 10.0
# Gateway origins that rejected the single-call execute form; they get the array form for the process.
_LEGACY_EXECUTE_ORIGINS: set[str] = set()
_EXECUTE_ROUTE = "connectors.execute"
# The outcome code of a connect whose 200 envelope says an app's sign-in could not start.
_CONNECT_FAILED = "CONNECT_FAILED"
# A vendor's failure text is kept to one readable line in the log.
_MAX_LOGGED_REASON_CHARS = 300
# A vendor may paste its sign-in link (state, codes) into the reason; the log keeps only that one was there.
_LOGGED_REASON_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://\S+")


@dataclass(frozen=True)
class _Reply:
    """A 2xx answer before its body is checked; the outcome line is written once the body is read."""

    payload: Any
    status: int
    request_id: Optional[str]
    route: str


@dataclass
class _Attempts:
    """One request's evidence across every transmission (its retries, refreshed-bearer resend and
    legacy fallback), and the execute *guard* run before each of them. Only a request with no status
    and nothing ambiguous is proven unanswered.

    Lifecycle of the uncertainty flags. Every transmission starts with :meth:`preparing` (before its
    headers, bearer and guard), which sets ``uncertain_before_last`` from ``maybe_ran`` (each
    transmission so far is now earlier than the one being prepared) and clears ``last_unresolved``.
    The transmission's outcome then updates only ``maybe_ran`` and ``last_unresolved``
    (:meth:`answered`, :meth:`failed`, :meth:`unreadable`, :meth:`concluded`). So when the request ends:

    - after a transmission, ``uncertain_before_last`` covers the transmissions before it, and
      ``last_unresolved`` says whether that one may have run with no answer saying how it ended (its
      answer cut off, its 2xx body unreadable, or a failure read whole that does not settle the call,
      such as an intermediary 504 or a redirect); a settling answer (a 4xx, a miss, a rejected form,
      a product or provider failure) leaves the flag clear, and :meth:`settle` classifies a returned
      failure, per legacy slot too;
    - while preparing the next one (no bearer, a header provider that raised, a refused guard),
      nothing more left, and ``uncertain_before_last`` covers every transmission sent.

    :meth:`settle` and :meth:`settle_raise` write that evidence into each call's :class:`CallTrace`."""

    # The execute guard: a refusal it returns stops the transmission (:class:`SendRefused`).
    guard: Optional[Callable[[], Optional[str]]] = None
    statuses: list[int] = field(default_factory=list)
    # Whether a failure proved neither an answer nor silence (anything but a failure to connect).
    ambiguous: bool = False
    # Whether a transmission so far may have run the call: anything but a 4xx answer (the gateway
    # refusing the request itself: a 401 the resend replaces, a 429, a rejected single-call form),
    # whole or with its body lost, and anything but a proven failure to connect (no byte left).
    maybe_ran: bool = False
    # Whether a transmission before the latest one prepared may have run the call. The outcome that
    # ends the request (a miss, a rejected single-call form, any terminal error or preparation failure)
    # refused or failed only its own transmission: it licenses no fresh-key fallback
    # (:func:`refuse_fresh_request`), and the request's failure renders as an unknown outcome.
    uncertain_before_last: bool = False
    # Whether the latest transmission may have run the call and no answer to it said how it ended: it
    # failed in transport after it may have connected, its status (anything but 4xx) arrived and the
    # rest was lost, its 2xx body did not parse, or its raised failure does not settle the call (a
    # whole 3xx or 5xx without a settled failure). Its failure then renders as an unknown outcome too.
    last_unresolved: bool = False

    def preparing(self) -> None:
        """The next transmission is being prepared: every one so far is earlier than it."""
        self.uncertain_before_last = self.maybe_ran
        self.last_unresolved = False

    def check_guard(self) -> None:
        """Raise :class:`SendRefused` when the guard refuses the next transmission; the refusal says
        whether an earlier one may already have run the call (a refused resend then stops a replay)."""
        if self.guard is not None and (refusal := self.guard()):
            raise SendRefused(refusal, after_uncertain_send=self.maybe_ran)

    def answered(self, status: int) -> None:
        self.statuses.append(status)
        self.maybe_ran = self.maybe_ran or not 400 <= status < 500

    def failed(self, exc: BaseException) -> bool:
        """Record what a failed transmission proved; whether it may be retried under the same key.

        A failure carrying a status counts as that answer and is retried for a 2xx or retry-once
        status. A response it cannot read proves nothing and is not retried. Without a response only
        :func:`_never_connected` proves silence; an ``OSError`` that is not a ``ValueError`` (a
        connection or timeout error, a ``ChunkedEncodingError``) is retried, any other exception not."""
        evidence = getattr(exc, "response", None)
        status = getattr(evidence, "status_code", None)
        if isinstance(status, int):
            self.answered(status)
            self.last_unresolved = not 400 <= status < 500
            return 200 <= status < 300 or status in _RETRY_ONCE_STATUSES
        silent = evidence is None and _never_connected(exc)
        self.ambiguous = self.ambiguous or not silent
        self.maybe_ran = self.maybe_ran or not silent
        self.last_unresolved = not silent
        return evidence is None and isinstance(exc, OSError) and not isinstance(exc, ValueError)

    def unreadable(self) -> None:
        """The latest transmission's 2xx answer arrived but its body did not parse: it may have run
        the call, and nothing says how it ended."""
        self.last_unresolved = True

    def concluded(self, settled: bool) -> None:
        """The latest transmission's failure answer was read whole and ends the request. Unless it
        *settled* the call (:func:`~tools.connectors.gateway.wire.failure_settles_call`), it says only
        that no upstream outcome reached Hermes (a 504, a ``PROVIDER_TIMEOUT``, a redirect): the call
        may have run, as if that answer had been lost."""
        if not settled:
            self.maybe_ran = True
            self.last_unresolved = True

    def settle(self, results: list[dict[str, Any]], traces: Sequence[CallTrace]) -> list[dict[str, Any]]:
        """*results* unchanged; the trace of each call whose result failed records whether an earlier
        transmission may have run it. A call the answer left without a result (a short legacy array),
        or whose failure does not settle it (a ``PROVIDER_TIMEOUT``, single-call or in a legacy slot:
        :func:`~tools.connectors.gateway.wire.failure_settles_call`), also records that the final
        transmission may have run it unreported."""
        for slot, trace in enumerate(traces):
            result = results[slot] if slot < len(results) else None
            if not isinstance(result, Mapping):
                trace.earlier_may_have_run = self.uncertain_before_last
                trace.final_unresolved = True
            elif isinstance(error := result.get("error"), Mapping):
                trace.earlier_may_have_run = self.uncertain_before_last
                trace.final_unresolved = self.last_unresolved or not wire.failure_settles_call(
                    str(error.get("code") or ""), error.get("family"), error.get("status"))
        return results

    def settle_raise(self, exc: Exception, traces: Sequence[CallTrace]) -> None:
        """The evidence of a request that ends raising *exc*, written into every trace the bridge will
        fill with that one failure. A :class:`ToolGatewayError` happens at a known point of the
        lifecycle: the transmissions before it, plus the last one when no answer to it could be read.
        Any other exception (a guard or header provider that broke) may come from any point, so every
        transmission sent counts. A request any transmission of which was answered (a rejected
        single-call form before the legacy request) keeps that answer, however the rest failed (no
        origin left for the legacy request): :func:`mark_after_gateway_answer`."""
        if self.statuses:
            mark_after_gateway_answer(exc)
        typed = isinstance(exc, ToolGatewayError)
        for trace in traces:
            trace.earlier_may_have_run = self.uncertain_before_last if typed else self.maybe_ran
            trace.final_unresolved = typed and self.last_unresolved

    def failure(self, message: str, *, retryable: bool = True) -> ToolGatewayError:
        """The error for a request whose last attempt got no usable response."""
        if not self.statuses and not self.ambiguous:
            return GatewayNoResponse(message, retryable=retryable)
        status = self.statuses[-1] if self.statuses else None
        suffix = f" (an earlier attempt was answered {status})" if status is not None else " (not proven unanswered)"
        return ToolGatewayError(f"{message}{suffix}", code="TRANSPORT_ERROR", status=status, retryable=retryable)


class Transport(Protocol):

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Optional[dict] = None,
        json: Optional[dict] = None,
        timeout: Optional[float] = None,
    ) -> Any: ...


class _RejectAllCookies(DefaultCookiePolicy):
    def set_ok(self, cookie: Any, request: Any) -> bool:
        return False

    def return_ok(self, cookie: Any, request: Any) -> bool:
        return False


_SHARED_SESSION: Optional[requests.Session] = None
_SHARED_SESSION_LOCK = threading.Lock()


def _public_storage_client() -> httpx.Client:
    return create_ssrf_safe_client(public_only=True, trust_env=False, follow_redirects=False)


def _never_connected(exc: BaseException) -> bool:
    """Positive proof that a failed transmission has no HTTP answer: ``requests`` failed while opening
    the connection (to the gateway or its proxy), before any request byte. A read timeout or a reset
    proves nothing: ``http.client`` reads the status line before the headers, so it may cut off a
    401 or 307 whose headers never finished, and ``requests`` then raises with no response."""
    if isinstance(exc, requests.ConnectTimeout):
        return True
    cause = exc.args[0] if isinstance(exc, requests.ConnectionError) and exc.args else None
    reason = cause.reason if isinstance(cause, MaxRetryError) else None
    if isinstance(reason, _UrllibProxyError):
        reason = reason.original_error
    return isinstance(reason, NewConnectionError)


def _is_execute(url: str) -> bool:
    return urlsplit(url).path.endswith("/" + wire.CONNECTOR_EXECUTE_PATH)


def _shared_session() -> requests.Session:
    global _SHARED_SESSION
    if _SHARED_SESSION is not None:
        return _SHARED_SESSION
    with _SHARED_SESSION_LOCK:
        if _SHARED_SESSION is None:
            session = requests.Session()
            session.cookies.set_policy(_RejectAllCookies())
            adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
            session.mount("https://", adapter)
            session.mount("http://", adapter)
            _SHARED_SESSION = session
    return _SHARED_SESSION


class _RequestsTransport:
    """The production transport. Each request is exactly one transmission: an execute redirect is
    returned as its 3xx, never followed (a 307/308 would resend the POST past the account check).
    A failure after a status line arrived raises ``requests.ConnectionError`` carrying that response
    instead of one that reads as silence: the body is read here, and a ``response`` hook records each
    answer as ``requests`` receives it, before its redirect handling reads a 3xx body (even with
    redirects off, ``Session.send`` resolves ``Response.next``, which consumes that body first)."""

    def request(
        self, method: str, url: str, *, headers: Optional[dict] = None, json: Optional[dict] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        answered: list[Any] = []
        session = _shared_session()
        try:
            response = session.request(method, url, headers=headers, json=json, timeout=timeout,
                                       allow_redirects=not _is_execute(url), stream=True,
                                       hooks={"response": lambda answer, **_: answered.append(answer)})
            response.content  # noqa: B018 -- reads the body while the status is in hand
        except Exception as exc:
            if not answered:
                raise
            response = answered[-1]
            response.close()
            raise requests.ConnectionError(
                f"response failed after HTTP {response.status_code}: {type(exc).__name__}: {exc}",
                response=response) from exc
        return response


def _default_transport() -> Transport:
    return _RequestsTransport()


def _default_endpoint_resolver() -> Optional[str]:
    """Resolve the connector deployment origin directly, not as a vendor passthrough."""
    from tools.managed_gateway_auth import connector_gateway_origin

    try:
        return connector_gateway_origin() or None
    except ValueError:
        return None


def _default_header_provider(url: str) -> dict:
    from tools.managed_gateway_auth import managed_gateway_auth_headers

    return managed_gateway_auth_headers(url)


class ConnectorClient:
    def __init__(
        self,
        *,
        transport: Optional[Transport] = None,
        endpoint_resolver: Optional[Callable[[], Optional[str]]] = None,
        header_provider: Optional[Callable[[str], dict]] = None,
        call: Optional[CallRef] = None,
        initiator: Optional[wire.ConnectorInitiator] = None,
        sleep: Callable[[float], None] = time.sleep,
        storage_factory: Optional[Callable[[], httpx.Client]] = None,
    ) -> None:
        self._transport = transport or _default_transport()
        self._storage_client = storage_factory or _public_storage_client
        self._endpoint_resolver = endpoint_resolver or _default_endpoint_resolver
        self._header_provider = header_provider or _default_header_provider
        # The model call this client serves, and who asked for a connect; both go on the wire.
        self._call = call
        self._initiator = initiator
        self._sleep = sleep

    def search(self, queries: Sequence[dict[str, Any]]) -> dict[str, Any]:
        body = wire.ConnectorSearchRequest(
            queries=[wire.ConnectorSearchQuery(**q) for q in queries]
        ).model_dump(by_alias=True, exclude_none=True)
        reply = self._post(
            wire.CONNECTOR_SEARCH_PATH, body,
            timeout=SEARCH_TIMEOUT_SECONDS, retries=0,
        )
        return _mask_search(self._checked(wire.ConnectorSearchResponse, reply, "connector search").model_dump())

    def schemas(self, tools: Sequence[str]) -> dict[str, Any]:
        body = wire.ConnectorSchemasRequest(tools=list(tools)).model_dump(
            by_alias=True
        )
        reply = self._post(
            wire.CONNECTOR_SCHEMAS_PATH, body, timeout=SCHEMAS_TIMEOUT_SECONDS
        )
        found = self._checked(wire.ConnectorSchemasResponse, reply, "connector schemas").model_dump()
        off = agent_off()
        found["schemas"] = {slug: schema for slug, schema in found["schemas"].items()
                            if str(schema.get("connector", "")).lower() not in off}
        return found

    def connections(
        self, connectors: Sequence[str], *, reinitiate: bool = False, alias: Optional[str] = None,
        connection_id: Optional[str] = None, return_to: Optional[wire.ConnectorReturnTarget] = None, op: Optional[str] = None,
    ) -> dict[str, Any]:
        """Never retry: the gateway cannot deduplicate authorization starts. ``alias`` names the one
        account the request connects (or, with ``reinitiate``, repairs); ``connection_id`` names an
        existing account to repair, named or not."""
        body = wire.ConnectorConnectionsRequest(
            connectors=list(connectors), reinitiate=reinitiate, alias=alias, connection_id=connection_id,
            return_to=return_to, op=op, initiator=self._initiator,
        ).model_dump(by_alias=True, exclude_none=True)
        reply = self._post(wire.CONNECTOR_CONNECTIONS_PATH, body, retries=0)
        parsed = self._checked(wire.ConnectorConnectionsResponse, reply, "connector connections")
        for result in parsed.results:
            if result.status == "failed":
                _log_connect_failure(result, op=op, request_id=reply.request_id)
        return parsed.model_dump()

    def list_connectors(self, *, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> list[dict[str, Any]]:
        """Every page of the session's toolkit list, each typed whole. ``timeout`` applies per page: the
        watcher bounds it by the operation's remaining deadline so a stalled page cannot hold the
        operation open."""
        items: list[dict[str, Any]] = []
        cursor: Optional[str] = None
        for _ in range(20):
            path = f"{wire.CONNECTORS_PATH}?limit=50"
            if cursor:
                path += f"&cursor={cursor}"
            page = self._checked(wire.ConnectorListResponse, self._request("GET", path, None, timeout=timeout),
                                 "connector list page")
            items.extend(_mask_listed(item.model_dump(by_alias=True)) for item in page.items)
            cursor = page.next_cursor
            if not cursor:
                return items
        raise ToolGatewayError("connector list pagination incomplete", code="INVALID_RESPONSE")

    def account_status(
        self, connection_id: str, *, timeout: float = DEFAULT_TIMEOUT_SECONDS
    ) -> Optional[dict[str, Any]]:
        """One account's row; ``None`` when the gateway no longer knows it. A 429 raises ``RateLimited``.
        ``timeout`` is the watcher's remaining deadline, so a stalled read cannot outlive its operation."""
        try:
            reply = self._request("GET", f"{wire.CONNECTOR_ACCOUNTS_PATH}/{connection_id}", None, timeout=timeout)
        except GatewayUnavailable as exc:
            if exc.code == "connection_not_found":
                return None
            raise
        return self._checked(wire.ConnectorAccount, reply, "connector account").model_dump(by_alias=True)

    def stage_file(self, *, toolkit: str, tool: str, filename: str, mimetype: str, size: int) -> dict[str, Any]:
        """A presigned upload for one file input: ``{upload_url, headers, descriptor, expires_at}``.
        Never retried: each stage mints a new storage key."""
        body = wire.ConnectorFileUploadRequest(
            toolkit=toolkit, tool=tool, filename=filename, mimetype=mimetype, size=size,
        ).model_dump(by_alias=True)
        reply = self._post(wire.CONNECTOR_FILE_UPLOAD_PATH, body, retries=0)
        return self._checked(wire.ConnectorFileUploadResponse, reply, "connector file upload").model_dump()

    def stage_files(self, request: wire.ConnectorFileStageRequest) -> wire.ConnectorFileStageResponse:
        reply = self._post(wire.CONNECTOR_FILE_STAGE_PATH, request.model_dump(by_alias=True),
                           idempotency_key=str(uuid.uuid4()))
        return self._checked(wire.ConnectorFileStageResponse, reply, "connector stage")

    def storage_session(self) -> httpx.Client:
        """One pooled storage client for a multi-file upload or download batch."""
        return self._storage_client()

    def put_file(
        self, url: str, headers: Mapping[str, str], body: Any, *, storage_client: Optional[httpx.Client] = None,
    ) -> None:
        try:
            ctx = nullcontext(storage_client) if storage_client is not None else self._storage_client()
            with ctx as client, client.stream(
                "PUT", url, headers=headers, content=body, timeout=STORAGE_TIMEOUT_SECONDS,
            ) as response:
                status = response.status_code
                if 200 <= status < 300:
                    # Drain small 2xx bodies (e.g. empty R2/S3 PUT replies) so httpx returns the socket to the pool.
                    drained = 0
                    for chunk in response.iter_bytes(chunk_size=_STORAGE_CHUNK_BYTES):
                        drained += len(chunk)
                        if drained > _STORAGE_CHUNK_BYTES:
                            break
        except (SSRFConnectionBlocked, httpx.InvalidURL) as exc:
            log_connector_outcome(_STORAGE_PUT_ROUTE, None, code="FILE_NOT_ALLOWED", call=self._call)
            raise ToolGatewayError("Invalid storage address.", code="FILE_NOT_ALLOWED") from exc
        except httpx.HTTPError as exc:
            log_connector_outcome(_STORAGE_PUT_ROUTE, None, code="TRANSPORT_ERROR", call=self._call)
            raise ToolGatewayError(f"storage upload failed: {type(exc).__name__}", code="TRANSPORT_ERROR") from exc
        failed = not 200 <= status < 300
        log_connector_outcome(_STORAGE_PUT_ROUTE, status, code=f"HTTP_{status}" if failed else None, call=self._call)
        if failed:
            raise ToolGatewayError(f"storage upload answered {status}", code=f"HTTP_{status}", status=status)

    def get_file(
        self, url: str, sink: Callable[[bytes], None], *, max_bytes: int, deadline: float,
        storage_client: Optional[httpx.Client] = None, cancel: Optional[threading.Event] = None,
    ) -> None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ToolGatewayError("download deadline exceeded", code="DOWNLOAD_FAILED")
        status = None
        try:
            ctx = nullcontext(storage_client) if storage_client is not None else self._storage_client()
            with ctx as client, client.stream(
                "GET", url, headers={"Accept-Encoding": "identity"}, timeout=min(remaining, STORAGE_TIMEOUT_SECONDS),
            ) as response:
                status = response.status_code
                if not 200 <= status < 300:
                    log_connector_outcome(_STORAGE_GET_ROUTE, status, code=f"HTTP_{status}", call=self._call)
                    raise ToolGatewayError(f"download answered {status}", code=f"HTTP_{status}", status=status)
                received = 0
                for chunk in response.iter_bytes(chunk_size=_STORAGE_CHUNK_BYTES):
                    if cancel is not None and cancel.is_set():
                        raise ToolGatewayError("download cancelled", code="DOWNLOAD_FAILED", status=status)
                    if time.monotonic() > deadline:
                        raise ToolGatewayError("download deadline exceeded", code="DOWNLOAD_FAILED")
                    received += len(chunk)
                    if received > max_bytes:
                        log_connector_outcome(_STORAGE_GET_ROUTE, status, code="TOO_LARGE", call=self._call)
                        raise ToolGatewayError(f"file is larger than {max_bytes // (1024 * 1024)} MiB",
                                               code="TOO_LARGE", status=status)
                    try:
                        sink(chunk)
                    except ToolGatewayError as exc:
                        if exc.code == "TOO_LARGE":
                            exc.status = status
                            log_connector_outcome(_STORAGE_GET_ROUTE, status, code="TOO_LARGE", call=self._call)
                        raise
        except (SSRFConnectionBlocked, httpx.InvalidURL) as exc:
            log_connector_outcome(_STORAGE_GET_ROUTE, None, code="FILE_NOT_ALLOWED", call=self._call)
            raise ToolGatewayError("Invalid storage address.", code="FILE_NOT_ALLOWED") from exc
        except httpx.HTTPError as exc:
            log_connector_outcome(_STORAGE_GET_ROUTE, status, code="TRANSPORT_ERROR", call=self._call)
            raise ToolGatewayError(f"download failed: {type(exc).__name__}", code="TRANSPORT_ERROR") from exc
        log_connector_outcome(_STORAGE_GET_ROUTE, status, call=self._call)

    def _checked(self, model: Any, reply: _Reply, what: str, attempts: Optional[_Attempts] = None) -> Any:
        """Parse a 2xx body and write its outcome line: a body that does not parse is a failure,
        logged with the gateway's request id like any failed status, and leaves the transmission that
        got it unresolved in *attempts* (:meth:`_Attempts.unreadable`)."""
        try:
            parsed = self._parse(model, reply.payload, what)
        except ToolGatewayError as exc:
            exc.status, exc.request_id = reply.status, reply.request_id
            self._log(reply, exc.code)
            if attempts is not None:
                attempts.unreadable()
            raise
        if isinstance(parsed, wire.ConnectorConnectionsResponse):
            # A connect answers 200 even when an app's sign-in could not start; each such app is a failure line.
            failed = [_CONNECT_FAILED for result in parsed.results if result.status == "failed"]
        elif isinstance(parsed, wire.ConnectorExecuteResponse):
            # The execute envelope answers 200 even when a call failed; each failed call is a failure line.
            failed = [result.error.code for result in parsed.results if result.error is not None]
        else:
            self._log(reply)
            return parsed
        for code in failed or [None]:
            self._log(reply, code)
        return parsed

    def _log(self, reply: _Reply, code: Optional[str] = None) -> None:
        log_connector_outcome(reply.route, reply.status, code=code, request_id=reply.request_id, call=self._call)

    @staticmethod
    def _parse(model: Any, payload: Any, what: str) -> Any:
        if not isinstance(payload, dict) or "error" in payload:
            raise ToolGatewayError(f"invalid {what}", code="INVALID_RESPONSE")
        try:
            return model.model_validate(payload)
        except ValidationError as exc:
            first = exc.errors()[0]
            raise ToolGatewayError(f"invalid {what}: {'.'.join(str(p) for p in first.get('loc', ()))}: {first.get('msg')}",
                                   code="INVALID_RESPONSE") from exc

    def execute(
        self, planned: Sequence[PlannedCall], *, return_to: Optional[wire.ConnectorReturnTarget] = None, op: Optional[str] = None,
        before_send: Optional[Callable[[], Optional[str]]] = None, traces: Optional[Sequence[CallTrace]] = None,
    ) -> list[dict[str, Any]]:
        """One result per planned call, in request order: ``{"data", "error"}``.

        Each call is its own single-call request; a failure status with an error body is that call's
        error entry. A gateway that predates the single-call form gets the legacy array once and is
        remembered for the process; the statuses the single-call attempts got carry into it. The array
        form is a fresh-key request, so it is never sent after a single-call transmission that may
        have run the call (:func:`refuse_fresh_request`), and the origin is then not remembered.

        ``before_send`` runs before every execute transmission (each retry, the refreshed-bearer
        resend and the legacy fallback); a refusal it returns raises :class:`SendRefused`. Its caller
        sends one call per request, so no earlier call's result is lost to the raise.

        *traces* (one per planned call; the caller reads them) record whether an earlier transmission
        of a failed call's request may have run it (:meth:`_Attempts.settle`). A request that raises
        writes its evidence into every trace in one place (:meth:`_Attempts.settle_raise`); a
        :class:`SendRefused` carries its own (``after_uncertain_send``)."""
        traces = list(traces) if traces is not None else [CallTrace() for _ in planned]
        reservation = receipts.reserve(self._call, planned)
        attempted: Counter[int] = Counter()
        results: list[dict[str, Any]] = []
        try:
            results = self._dispatch(planned, return_to, op, before_send, traces, results, reservation, attempted)
            return results
        finally:
            if reservation:
                self._finish_batch(reservation, planned, results, attempted)

    def _finish_batch(self, reservation, planned, results, attempted):
        # Even cancellation can leave a confirmed prefix, an in-flight call and an unsent suffix.
        hint = receipts.verification_hint([p.connector for p in planned if p.position in reservation[1]])
        outcomes = list(results)
        for plan in planned[len(results):]:
            code = "OUTCOME_UNKNOWN" if attempted[plan.position] else "NOT_DISPATCHED"
            outcomes.append({"error": {"code": code}})
        for index, (plan, result) in enumerate(zip(planned, outcomes)):
            if not attempted[plan.position] and result.get("error"):
                outcomes[index] = {"error": {"code": "NOT_DISPATCHED"}}
            elif plan.position in reservation[1] and attempted[plan.position] > 1 and result.get("error"):
                # A refusal from a retry cannot disprove the first attempt's effect.
                result["error"] = {"code": "OUTCOME_UNKNOWN", "message": f"Verify {hint} before retrying."}
        if not self._settle_receipts(reservation, planned, outcomes):
            label = "Gmail" if hint == "Gmail Sent" else hint
            for plan, result in zip(planned, results):
                if plan.position in reservation[1]:
                    result["receipt_warning"] = (
                        f"Local {label} receipt could not be updated. Verify {hint} before retrying."
                    )

    @staticmethod
    def _settle_receipts(reservation, planned, results) -> bool:
        try:
            receipts.settle(reservation, planned, results)
        except Exception as exc:
            # Preserve the remote result. The original reservation remains a replay guard
            # unless an operator has explicitly reconciled it.
            logger.warning("Connector receipt persistence failed (%s); verify remote results before retrying.",
                           type(exc).__name__, exc_info=True)
            return False
        return True

    def _dispatch(self, planned, return_to, op, before_send, traces, results, reservation, attempted):
        group = planned

        def guard():
            if before_send is not None and (refusal := before_send()):
                return refusal
            if reservation:
                positions = [item.position for item in group]
                receipts.mark_dispatch(reservation, positions)
                attempted.update(positions)
            return None

        origin = self._endpoint_resolver()
        attempts = _Attempts(guard=guard)
        try:
            if origin and origin in _LEGACY_EXECUTE_ORIGINS:
                return attempts.settle(self._execute_legacy(planned, return_to=return_to, op=op, attempts=attempts),
                                       traces)
            for index, plan in enumerate(planned):
                group = [plan]
                attempts = _Attempts(guard=guard)
                try:
                    result = self._execute_one(plan, return_to=return_to, op=op, attempts=attempts)
                except GatewayAuthError as exc:
                    if not results:
                        raise
                    # The calls already answered keep their results and the rest are not sent, so
                    # retrying the batch would replay work the gateway already did. This call's own
                    # transmission may have been sent before the refusal, so it keeps that evidence.
                    if exc.status == 401:
                        unsent = {"code": exc.code, "message": f"Not sent: the connector gateway refused the sign-in ({exc})."}
                        current, rest = dict(unsent), [{"data": None, "error": dict(unsent)} for _ in planned[index + 1:]]
                    else:
                        current = {"code": exc.code, "message": str(exc)}
                        skipped = {"code": exc.code, "message": f"Not sent: an earlier call in the batch was rejected ({exc})."}
                        rest = [{"data": None, "error": dict(skipped)} for _ in planned[index + 1:]]
                    return results + attempts.settle([{"data": None, "error": current}], traces[index:index + 1]) + rest
                if result is None:
                    refuse_fresh_request(attempts.guard, earlier_may_have_run=attempts.uncertain_before_last)
                    group = planned[index:]
                    if origin:
                        _LEGACY_EXECUTE_ORIGINS.add(origin)
                    logger.info("Connector gateway predates single-call execute; using the array form")
                    return results + attempts.settle(
                        self._execute_legacy(planned[index:], return_to=return_to, op=op, attempts=attempts),
                        traces[index:])
                results.extend(attempts.settle([result], traces[index:index + 1]))
                if reservation and index + 1 < len(planned) and plan.position in reservation[1] and not result.get("error"):
                    self._settle_receipts(reservation, [plan], [result])
            return results
        except SendRefused:
            raise
        except Exception as exc:
            attempts.settle_raise(exc, traces)
            raise

    def _execute_one(
        self, plan: PlannedCall, *, return_to: Optional[wire.ConnectorReturnTarget], op: Optional[str],
        attempts: _Attempts,
    ) -> Optional[dict[str, Any]]:
        """``None`` when the gateway rejected the single-call form itself (an older gateway)."""
        body = wire.ConnectorExecuteSingleRequest(
            call=wire.ConnectorExecuteCall(connector=plan.connector, tool=plan.tool, arguments=plan.arguments),
            return_to=return_to, op=op,
        ).model_dump(by_alias=True, exclude_none=True)
        url = self._url(wire.CONNECTOR_EXECUTE_PATH)
        idempotency_key = str(uuid.uuid4())
        for attempt in range(1 + _MAX_RETRIES):
            response = self._send("POST", url, body, timeout=EXECUTE_TIMEOUT_SECONDS, idempotency_key=idempotency_key,
                                  retry_transport=attempt < _MAX_RETRIES, attempts=attempts)
            if response is None:
                continue
            status = int(getattr(response, "status_code", 0))
            payload = _safe_json(response)
            request_id = response_request_id(response)
            if 200 <= status < 300:
                reply = _Reply(payload, status, request_id, _EXECUTE_ROUTE)
                parsed = self._checked(wire.ConnectorExecuteSingleResponse, reply, "connector execute result", attempts)
                return _result_dict(parsed.result)
            headers = getattr(response, "headers", None)
            # The call's own failure entry, else the route's error: parsed once, for the log and the raise.
            reason = _call_failure(payload) or parse_gateway_error(status, payload, headers)
            log_connector_outcome(_EXECUTE_ROUTE, status, code=reason.code,
                                  request_id=reason.request_id or request_id, call=self._call)
            if status == 400 and _rejects_single_call_form(payload):
                return None
            wait = _retry_wait(status, headers) if attempt < _MAX_RETRIES else None
            if wait is not None:
                logger.debug("Connector execute attempt %d got %d; retrying with same key", attempt + 1, status)
                if wait:
                    self._sleep(wait)
                continue
            if isinstance(reason, ToolGatewayError):
                attempts.concluded(wire.failure_settles_call(reason.code, None, status))
                raise reason
            return {"data": None, "error": _error_dict(reason, status=status, request_id=request_id)}
        raise attempts.failure("connector execute retries exhausted")

    def _execute_legacy(
        self, planned: Sequence[PlannedCall], *, return_to: Optional[wire.ConnectorReturnTarget], op: Optional[str],
        attempts: _Attempts,
    ) -> list[dict[str, Any]]:
        """The array form an older gateway accepts: a 200 envelope with per-call errors inside."""
        body = wire.ConnectorExecuteRequest(
            tools=[
                wire.ConnectorExecuteCall(
                    connector=plan.connector, tool=plan.tool, arguments=plan.arguments
                )
                for plan in planned
            ],
            return_to=return_to, op=op,
        ).model_dump(by_alias=True, exclude_none=True)
        # Keep the key dispatch-local so its retry reuses it without a shared store.
        idempotency_key = str(uuid.uuid4())
        reply = self._request("POST", wire.CONNECTOR_EXECUTE_PATH, body, timeout=EXECUTE_TIMEOUT_SECONDS,
                              idempotency_key=idempotency_key, attempts=attempts)
        parsed = self._checked(wire.ConnectorExecuteResponse, reply, "connector execute response", attempts)
        return [_result_dict(result) for result in parsed.results]

    def _post(
        self,
        path: str,
        body: dict[str, Any],
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        idempotency_key: Optional[str] = None,
        retries: int = _MAX_RETRIES,
    ) -> _Reply:
        return self._request(
            "POST", path, body,
            timeout=timeout, idempotency_key=idempotency_key, retries=retries,
        )

    def _url(self, path: str) -> str:
        origin = self._endpoint_resolver()
        if not origin:
            raise GatewayUnavailable(
                "no tool gateway origin resolves", code="NO_ORIGIN"
            )
        return f"{origin.rstrip('/')}/{path}"

    def _send(
        self, method: str, url: str, body: Optional[dict[str, Any]], *,
        timeout: float, idempotency_key: Optional[str], retry_transport: bool, attempts: _Attempts,
    ) -> Any:
        """One request attempt: a response, or ``None`` after a transient transport failure the caller may retry.

        A 401 refuses the bearer it carried for the process, and the request goes once more only when
        the header provider now yields a different bearer: a 401 means the gateway ran nothing, so the
        resend replays no work, and a provider with no new bearer gets the 401 back.

        Each transmission's preparation (its bearer and headers) starts with
        :meth:`_Attempts.preparing`, so a failure there keeps what the transmissions before it proved."""
        attempts.preparing()
        headers = self._attempt_headers(url, idempotency_key)
        response = self._transmit(method, url, body, headers, timeout=timeout, retry_transport=retry_transport,
                                  attempts=attempts)
        if response is None or not note_gateway_status(headers, int(getattr(response, "status_code", 0))):
            return response
        attempts.preparing()
        fresh = dict(self._header_provider(url))
        if not fresh or fresh.get("Authorization") == headers.get("Authorization"):
            return response
        logger.info("Connector gateway refused the bearer; resending once with the refreshed sign-in")
        headers = self._attempt_headers(url, idempotency_key, auth=fresh)
        response = self._transmit(method, url, body, headers, timeout=timeout, retry_transport=retry_transport,
                                  attempts=attempts)
        if response is not None:
            note_gateway_status(headers, int(getattr(response, "status_code", 0)))
        return response

    def _transmit(
        self, method: str, url: str, body: Optional[dict[str, Any]], headers: dict[str, str], *,
        timeout: float, retry_transport: bool, attempts: _Attempts,
    ) -> Any:
        """The only place a request leaves the client. The guard *attempts* carries runs first (a
        refusal raises :class:`SendRefused`), so a retry is guarded like the first send and reuses its
        idempotency key. A failure *attempts* deems retryable returns ``None`` when *retry_transport*;
        any other is raised. Retry eligibility is not proof of silence (:meth:`_Attempts.failed`)."""
        attempts.check_guard()
        try:
            response = self._transport.request(method, url, headers=headers, json=body, timeout=timeout)
        except Exception as exc:
            log_connector_outcome(_route_key(url.split("/", 3)[-1]), None, code="TRANSPORT_ERROR", call=self._call)
            retryable = attempts.failed(exc)
            if retryable and retry_transport:
                return None
            raise attempts.failure(f"transport failure: {type(exc).__name__}: {exc}", retryable=retryable) from exc
        attempts.answered(int(getattr(response, "status_code", 0)))
        return response

    def _request(
        self,
        method: str,
        path: str,
        body: Optional[dict[str, Any]],
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        idempotency_key: Optional[str] = None,
        retries: int = _MAX_RETRIES,
        attempts: Optional[_Attempts] = None,
    ) -> _Reply:
        """The 2xx reply, unchecked; the caller logs its outcome once the body is read. A failed
        status is logged and raised here."""
        url = self._url(path)
        route = _route_key(path)
        attempts = _Attempts() if attempts is None else attempts
        for attempt in range(1 + retries):
            response = self._send(method, url, body, timeout=timeout, idempotency_key=idempotency_key,
                                  retry_transport=attempt < retries, attempts=attempts)
            if response is None:
                continue
            status = int(getattr(response, "status_code", 0))
            request_id = response_request_id(response)
            if 200 <= status < 300:
                return _Reply(_safe_json(response), status, request_id, route)

            error = parse_gateway_error(status, _safe_json(response), getattr(response, "headers", None))
            error.request_id = error.request_id or request_id
            log_connector_outcome(route, status, code=error.code, request_id=error.request_id, call=self._call)
            if error.retryable and attempt < retries:
                logger.debug(
                    "Connector %s attempt %d got %d; retrying with same key",
                    path,
                    attempt + 1,
                    status,
                )
                continue
            attempts.concluded(wire.failure_settles_call(error.code, None, status))
            raise error
        raise attempts.failure("connector request retries exhausted")

    def _attempt_headers(
        self, url: str, idempotency_key: Optional[str], *, auth: Optional[dict[str, str]] = None,
    ) -> dict[str, str]:
        """Every header of one HTTP attempt: auth (*auth*, else the header provider's), caller
        identity, and the idempotency key."""
        headers = dict(auth or self._header_provider(url))
        if not headers:
            raise GatewayAuthError(
                "no portal access token available", code="NO_TOKEN", status=401
            )
        headers.update(connector_headers(self._call))
        headers["Content-Type"] = "application/json"
        if _is_execute(url):
            headers["x-hermes-file-delivery"] = "1"
        if idempotency_key:
            headers["x-idempotency-key"] = idempotency_key
        return headers


def return_to_args(*, op: Optional[str] = None) -> dict[str, Any]:
    """The ``returnTo`` / ``op`` arguments a connect or execute call carries so the vendor's done page
    can send the browser back to the app that asked for the connection.

    Only the desktop registers a URL scheme for that return, so every other surface sends neither
    field and keeps the vendor's own done page. The dev build registers ``hermes-dev://`` instead, and
    announces itself to its backend with ``HERMES_DESKTOP_DEV_SERVER``."""
    if session_platform() != "desktop":
        return {}
    target = "hermes-desktop-dev" if os.environ.get("HERMES_DESKTOP_DEV_SERVER") else "hermes-desktop"
    return {"return_to": target, "op": op} if op else {"return_to": target}


def _log_connect_failure(
    result: wire.ConnectorConnectionResult, *, op: Optional[str], request_id: Optional[str]
) -> None:
    """One WARNING per app whose sign-in could not start, with what a backend trace needs: the
    operation id, the gateway's request id and the vendor's reason. Never the link or a token."""
    reason = " ".join(str(result.status_reason or result.instruction or "").split())
    reason = _LOGGED_REASON_URL.sub("[redacted-url]", reason)
    reason = redact_sensitive_text(reason, force=True, redact_url_credentials=True)[:_MAX_LOGGED_REASON_CHARS]
    logger.warning(
        "connector %s: sign-in could not start op=%s request_id=%s reason=%s",
        result.connector, op or "-", request_id or "-", reason or "-",
    )


def _route_key(path: str) -> str:
    """``v1/connectors/accounts/<id>?x`` -> ``connectors.accounts``: the route without ids or query."""
    parts = path.split("?", 1)[0].strip("/").split("/")[1:]
    if len(parts) > 2:
        parts = parts[:2]
    return ".".join(parts) or path


def _result_dict(result: wire.ConnectorExecuteSingleResult) -> dict[str, Any]:
    error = getattr(result, "error", None)
    entry = {"data": result.data, "error": _error_dict(error) if error is not None else None}
    if result.files is not None:
        entry["files"] = result.files
    if result.account:
        entry["account"] = result.account
    if result.data_use is not None and result.data_use.requires:
        entry["data_use"] = list(result.data_use.requires)
    if result.untrusted:
        entry["untrusted"] = True
    return entry


def agent_off() -> frozenset[str]:
    """Hosted apps the active profile has turned off. The account (its connections and portal policy)
    is shared by every profile on it; this is the per-agent layer, applied to everything the gateway
    returns and, in ``files.execute_with_files``, to every call before its files are staged or it is sent."""
    return load_config().disabled_connectors


def agent_off_result(plan: PlannedCall) -> dict[str, Any]:
    return {"data": None, "error": {
        "code": "CONNECTOR_OFF_FOR_AGENT", "connector": plan.connector,
        "message": f"The {plan.connector} app is turned off for this agent, so it cannot be used here.",
        "hint": "Do not retry under any other name. Only the user can turn it on for this agent, "
                "in its Connections settings.",
    }}


def _mask_search(found: dict[str, Any]) -> dict[str, Any]:
    if not (off := agent_off()):
        return found
    schemas = {slug: schema for slug, schema in found.get("schemas", {}).items()
               if str(schema.get("connector", "")).lower() not in off}
    hidden = set(found.get("schemas", {})) - set(schemas)
    # A slug without a schema here is owned by the longest known connector its vendor prefix names.
    known = off | {str(c).lower() for r in found.get("results", []) for c in r.get("connectors") or []} \
        | {str(s.get("connector", "")).lower() for s in found.get("schemas", {}).values()}
    known_by_length = sorted((c for c in known if c), key=len, reverse=True)

    def _off_slug(slug: str) -> bool:
        if slug in hidden:
            return True
        owner = next((c for c in known_by_length if str(slug).upper().startswith(f"{c.upper()}_")), None)
        return owner in off

    for result in found.get("results", []):
        for key in ("tools", "related_tools"):
            if result.get(key) is not None:
                result[key] = [slug for slug in result[key] if not _off_slug(slug)]
        result["connectors"] = [c for c in result.get("connectors") or [] if str(c).lower() not in off]
    found["connections"] = [row for row in found.get("connections", [])
                            if str(row.get("connector", "")).lower() not in off]
    found["schemas"] = schemas
    return found


def _mask_listed(item: dict[str, Any]) -> dict[str, Any]:
    if str(item.get("connector", "")).lower() in agent_off():
        item["enabled"] = False
    return item


def _error_dict(
    failure: wire.ConnectorToolError, *, status: Optional[int] = None, request_id: Optional[str] = None,
) -> dict[str, Any]:
    """The plain error entry merge renders. ``status`` and ``request_id`` are for logs, never the model."""
    error: dict[str, Any] = {"code": failure.code, "message": failure.message}
    family = wire.execute_error_family(failure.code, failure.family)
    if family:
        error["family"] = family
    for key, value in (("connector", failure.connector), ("connect_url", failure.connect_url),
                       ("connection_id", failure.connection_id), ("hint", failure.hint)):
        if value:
            error[key] = value
    if isinstance(failure, wire.ConnectorExecuteFailure) and failure.details is not None:
        error["details"] = failure.details.model_dump(exclude_none=True)
    if status is not None:
        error["status"] = status
    request_id = getattr(failure, "request_id", None) or request_id
    if request_id:
        error["request_id"] = str(request_id)
    return error


def _call_failure(payload: Any) -> Optional[wire.ConnectorExecuteFailure]:
    """A single-call failure body: a flat ``{code, message}`` the gateway marks with a family or a code
    this client knows. Anything else (auth, dark route, idempotency conflict) stays a route failure."""
    if not isinstance(payload, Mapping) or not isinstance(payload.get("code"), str):
        return None
    if payload.get("family") is None and payload["code"] not in wire.EXECUTE_ERROR_CODES:
        return None
    try:
        return wire.ConnectorExecuteFailure.model_validate(
            {"message": "The connector gateway reported an error.", **payload})
    except ValidationError:
        return None


def _rejects_single_call_form(payload: Any) -> bool:
    """An older gateway validates every body as the array form and names ``tools`` in its 400."""
    if not isinstance(payload, Mapping):
        return False
    issues = payload.get("issues")
    if isinstance(issues, list):
        for issue in issues:
            path = issue.get("path") if isinstance(issue, Mapping) else None
            if isinstance(path, list) and path[:1] == ["tools"]:
                return True
    envelope = payload.get("error")
    code = envelope.get("code") if isinstance(envelope, Mapping) else payload.get("code")
    if code != "VALIDATION_ERROR":
        return False
    text = envelope if isinstance(envelope, Mapping) else payload
    return "tools" in f"{text.get('message', '')} {text.get('details', '')}"


def _retry_wait(status: int, headers: Optional[Mapping[str, Any]]) -> Optional[float]:
    """Seconds to wait before the one retry, or ``None`` when this status is not retried.

    A 429 is retried only when the gateway names a wait (seconds or an HTTP date, in either header
    casing: :func:`~agent.retry_utils.parse_retry_after_seconds`), and only a short one; a longer,
    negative or unreadable wait goes back to the model as the call's error instead of holding the turn."""
    if status in _RETRY_ONCE_STATUSES:
        return 0.0
    if status != 429:
        return None
    wait = parse_retry_after_seconds(headers)
    if wait is None or wait > _MAX_RETRY_AFTER_SECONDS or _negative_delay(headers):
        return None
    return wait


def _negative_delay(headers: Optional[Mapping[str, Any]]) -> bool:
    """A numeric ``Retry-After`` below zero, which the shared parser clamps to an immediate retry."""
    raw = next((value for key in ("Retry-After", "retry-after") if (value := (headers or {}).get(key)) is not None),
               None)
    if not isinstance(raw, (str, int, float)):
        return False
    try:
        return float(raw) < 0
    except (ValueError, OverflowError):
        return False


def _safe_json(response: Any) -> Any:
    try:
        return response.json()
    except Exception:
        return getattr(response, "text", None)
