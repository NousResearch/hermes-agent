from __future__ import annotations

from dataclasses import dataclass
import re
import threading
import time
from typing import Any, Callable, Mapping, Protocol
from urllib.parse import quote

import requests
from pydantic import ValidationError
from requests.adapters import HTTPAdapter
from urllib3.exceptions import ProtocolError

from hermes_cli.nous_account import resolve_nous_portal_base_url
from tools.connectors.gateway.errors import (
    GatewayAuthError,
    GatewayUnavailable,
    ToolGatewayError,
    parse_gateway_error,
)
from tools.connectors.effects import forget_accounts
from tools.connectors.gateway.wire import ConnectorAccount, ConnectorAccountsResponse, RemovedConnectorAccount
from tools.connectors.portal.errors import InvalidConnectorSlug, PortalConnectorUnavailable, PortalToolsUnavailable
from tools.connectors.portal.wire import (
    ConnectorCatalogResponse,
    ConnectorPolicyResponse,
    ConnectorPolicyWriteResponse,
    ConnectorToolsListing,
)
from tools.managed_tool_gateway import read_nous_access_token_outcome
from tools.managed_gateway_identity import connector_headers, log_connector_outcome, response_request_id


DEFAULT_TIMEOUT_SECONDS = 30.0
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


class Transport(Protocol):
    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        json: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any: ...


@dataclass(frozen=True)
class NotModified:
    pass


def validate_slug(slug: str) -> None:
    if not _SLUG_RE.fullmatch(slug):
        raise InvalidConnectorSlug("connector must be a slug")


class _ReadConnections:
    """Keep-alive connections shared by every GET in the process. Only sockets are shared: the pool
    holds no headers, cookies or credentials, and it is keyed by origin, proxy and TLS settings.

    The whole pool is replaced once it is ``MAX_AGE_SECONDS`` old, so no request starts on a socket
    left from before a sleep or a network change, which would hang until the read timeout. Wall clock,
    because a monotonic one may stop while the machine sleeps; a clock set back replaces the pool too.

    A replaced pool is only let go of: a request already using it finishes on it, and urllib3 closes
    its sockets once the last such request is done."""

    MAX_AGE_SECONDS = 30.0

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._adapter: HTTPAdapter | None = None
        self._opened_at = 0.0

    def current(self) -> HTTPAdapter:
        with self._lock:
            now = self._clock()
            if self._adapter is None or not 0 <= now - self._opened_at < self.MAX_AGE_SECONDS:
                self._adapter = HTTPAdapter(pool_connections=4, pool_maxsize=16)
                self._opened_at = now
            return self._adapter


_READ_CONNECTIONS = _ReadConnections()


class _RequestsTransport:
    """The production transport. A GET takes a pooled connection under a ``Session`` of its own, so
    cookies and auth never outlive the call that got them. Anything else opens a fresh connection: a
    write sent into a connection the server is closing fails without saying whether it ran."""

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        json: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> requests.Response:
        if method == "GET":
            # Not closed: closing a Session closes its adapters, and these outlive the call. The body
            # is read before this returns, which hands the connection back to the pool.
            session = requests.Session()
            adapter = _READ_CONNECTIONS.current()
            session.mount("https://", adapter)
            session.mount("http://", adapter)
            started = time.monotonic()
            try:
                return session.request(method, url, headers=headers, json=json, timeout=timeout)
            except requests.ConnectionError as exc:
                if not (exc.args and isinstance(exc.args[0], ProtocolError)):
                    raise
                # Dropped before an answer, as when the server closes an idle connection just as it
                # is reused. A GET is safe to repeat: once, below, on a fresh connection, in what is
                # left of the timeout. A read timeout is not a ConnectionError and is never repeated.
                if timeout is not None:
                    timeout -= time.monotonic() - started
                    if timeout <= 0:
                        raise
        return requests.request(method, url, headers=headers, json=json, timeout=timeout)


def _default_transport() -> Transport:
    return _RequestsTransport()


def _default_endpoint_resolver() -> str:
    return resolve_nous_portal_base_url()


def _default_header_provider(_url: str) -> dict[str, str]:
    token, refresh_retryable = read_nous_access_token_outcome()
    if refresh_retryable:
        # No token only because its refresh failed for a reason that may pass (an outage): the same
        # NO_TOKEN answer, marked retryable so a caller does not report the sign-in as broken.
        raise GatewayAuthError("portal authorization required", code="NO_TOKEN", status=401, retryable=True)
    return {"Authorization": f"Bearer {token}"} if isinstance(token, str) and token.strip() else {}


class PortalConnectorClient:

    def __init__(
        self,
        *,
        transport: Transport | None = None,
        endpoint_resolver: Callable[[], str] | None = None,
        header_provider: Callable[[str], dict[str, str]] | None = None,
    ) -> None:
        self._transport = transport or _default_transport()
        self._endpoint_resolver = endpoint_resolver or _default_endpoint_resolver
        self._header_provider = header_provider or _default_header_provider

    def origin(self) -> str:
        return self._endpoint_resolver().rstrip("/")

    def require_authentication(self) -> None:
        self._authorized_headers(self.origin())

    def authorization_token(self) -> str | None:
        authorization = self._authorized_headers(self.origin()).get("Authorization")
        if not isinstance(authorization, str):
            return None
        scheme, _, token = authorization.partition(" ")
        return token.strip() if scheme.lower() == "bearer" and token.strip() else None

    def _authorized_headers(self, url: str, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {"Accept": "application/json", **(extra or {}), **connector_headers(), **self._header_provider(url)}
        if not isinstance(headers.get("Authorization"), str) or not headers["Authorization"].strip():
            raise GatewayAuthError("portal authorization required", code="NO_TOKEN", status=401)
        return headers

    def tools(self, slug: str, *, if_none_match: str | None = None) -> ConnectorToolsListing | NotModified:
        validate_slug(slug)
        headers = {"If-None-Match": if_none_match} if if_none_match else None
        try:
            response, status, route = self._request("GET", f"/api/v1/connectors/{slug}/tools", headers=headers)
        except ToolGatewayError as exc:
            missing_route = isinstance(exc, GatewayUnavailable) and exc.code != "connector_not_found"
            if type(exc) is not ToolGatewayError and not missing_route:
                raise
            raise PortalToolsUnavailable(
                "portal tools unavailable",
                code=exc.code,
                status=exc.status,
                request_id=exc.request_id,
                retryable=exc.retryable,
            ) from exc
        if status == 304:
            return NotModified()
        listing = self._parse(ConnectorToolsListing, response, status, route, PortalToolsUnavailable, "portal tools unavailable")
        etag = getattr(response, "headers", {}).get("etag")
        return listing.model_copy(update={"etag": etag}) if isinstance(etag, str) and etag else listing

    def catalog(self) -> ConnectorCatalogResponse:
        response, status, route = self._request("GET", "/api/v1/connectors/catalog")
        return self._parse(ConnectorCatalogResponse, response, status, route, PortalConnectorUnavailable, "portal catalog unavailable")

    def public_catalog(self) -> ConnectorCatalogResponse:
        """The catalog a new guest would get, for a caller with no token yet. Sent without a bearer so
        every caller gets the one cached answer."""
        response, status, route = self._request("GET", "/api/v1/connectors/catalog/public", public=True)
        return self._parse(ConnectorCatalogResponse, response, status, route, PortalConnectorUnavailable, "portal catalog unavailable")

    def list_accounts(self) -> list[dict[str, Any]]:
        response, status, route = self._request("GET", "/api/v1/connectors/accounts")
        inventory = self._parse(ConnectorAccountsResponse, response, status, route, PortalConnectorUnavailable, "portal accounts unavailable")
        return [account.model_dump(by_alias=True) for account in inventory.accounts]

    def rename_account(self, connection_id: str, alias: str) -> dict[str, Any]:
        # Every account change (Desktop, CLI, agent) passes here: whatever the outcome, the next
        # connector call may run as another account than the approval cards last named. Forget
        # again once it settles: a call that reported while the request ran named the old account.
        forget_accounts()
        try:
            path = f"/api/v1/connectors/accounts/{quote(connection_id, safe='')}"
            response, status, route = self._request("PATCH", path, {"alias": alias})
            account = self._parse(ConnectorAccount, response, status, route, PortalConnectorUnavailable, "portal accounts unavailable")
            return account.model_dump(by_alias=True)
        finally:
            forget_accounts()

    def delete_account(self, connection_id: str) -> dict[str, Any]:
        forget_accounts()
        try:
            path = f"/api/v1/connectors/accounts/{quote(connection_id, safe='')}"
            response, status, route = self._request("DELETE", path)
            removed = self._parse(RemovedConnectorAccount, response, status, route, PortalConnectorUnavailable, "portal accounts unavailable")
            return removed.model_dump(by_alias=True)
        finally:
            forget_accounts()

    def policy(self) -> ConnectorPolicyResponse:
        response, status, route = self._request("GET", "/api/v1/connectors/policy")
        return self._parse(ConnectorPolicyResponse, response, status, route, PortalConnectorUnavailable, "portal policy unavailable")

    def set_policy(self, body: dict[str, Any]) -> ConnectorPolicyWriteResponse:
        response, status, route = self._request("PUT", "/api/v1/connectors/policy", body)
        return self._parse(ConnectorPolicyWriteResponse, response, status, route, PortalConnectorUnavailable, "portal policy unavailable")

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        headers: dict[str, str] | None = None,
        public: bool = False,
    ) -> tuple[Any, int, str]:
        """The answer, its status and route key. A failed status is logged and raised here; a 2xx is
        logged by ``_parse`` once its body is checked. ``public`` routes get no Authorization."""
        url = f"{self.origin()}{path}"
        if public:
            headers = {"Accept": "application/json", **(headers or {}), **connector_headers()}
        else:
            headers = self._authorized_headers(url, headers)
        try:
            response = self._transport.request(method, url, headers=headers, json=body, timeout=DEFAULT_TIMEOUT_SECONDS)
        except Exception as exc:
            log_connector_outcome(_route_key(path), None, code="TRANSPORT_ERROR")
            raise PortalConnectorUnavailable("portal connector metadata unavailable", code="TRANSPORT_ERROR", retryable=True) from exc
        status = int(getattr(response, "status_code", 0))
        request_id = response_request_id(response)
        if not 200 <= status < 300 and status != 304:
            error = parse_gateway_error(status, _safe_json(response), getattr(response, "headers", None))
            error.request_id = error.request_id or request_id
            log_connector_outcome(_route_key(path), status, code=error.code, request_id=error.request_id)
            raise error
        if status == 304:
            log_connector_outcome(_route_key(path), status, request_id=request_id)
        return response, status, _route_key(path)

    @staticmethod
    def _parse(model, response: Any, status: int, route: str, error_type, message: str):
        request_id = response_request_id(response)
        try:
            payload = response.json()
            if not isinstance(payload, Mapping):
                raise ValueError("response must be an object")
            parsed = model.model_validate(payload)
        except (AttributeError, TypeError, ValueError, ValidationError) as exc:
            log_connector_outcome(route, status, code="INVALID_RESPONSE", request_id=request_id)
            raise error_type(message, code="INVALID_RESPONSE", status=status, request_id=request_id) from exc
        log_connector_outcome(route, status, request_id=request_id)
        return parsed


def _route_key(path: str) -> str:
    """``/api/v1/connectors/gmail/tools`` -> ``portal.connectors.tools``: no slugs or ids."""
    parts = path.strip("/").split("/")[2:]
    named = [part for part in parts if part in _PORTAL_ROUTE_WORDS]
    return ".".join(["portal", *named]) or "portal"


_PORTAL_ROUTE_WORDS = frozenset({"connectors", "tools", "catalog", "public", "accounts", "policy"})


def _safe_json(response: Any) -> Any:
    try:
        return response.json()
    except Exception:
        return None
