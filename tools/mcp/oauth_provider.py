"""Shared ``OAuthClientProvider`` customizations for Hermes MCP OAuth.

``tools.mcp.auth.coordinator.MCPOAuthManager`` builds the SDK provider; this module holds its
real-world fixes and config → constructor-kwargs plumbing, and the manager keeps its own
subclass (logger name, disk-watch hooks) on top of it.
"""

from __future__ import annotations

import contextvars
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

from tools.mcp.oauth import force_interactive_oauth

if TYPE_CHECKING:
    from tools.mcp.oauth import HermesTokenStorage
logger = logging.getLogger(__name__)

# Authorization servers that advertise ``authorization_response_iss_parameter_supported`` and then
# omit ``iss`` from the redirect (#111135). Exact issuer match, nothing else is relaxed.
_ISS_OMITTING_ISSUERS = frozenset({"https://api.figma.com"})

# Path-scoped issuers whose redirect ``iss`` is their bare origin (monday.com, #96107). Exact issuer
# match; every other path issuer keeps the SDK's strict RFC 9207 comparison.
_ORIGIN_ISS_ISSUERS = frozenset({"https://auth.monday.com/mcp"})

# Authorization-server metadata documents the SDK tries in its 401 branch (RFC 8414 / OIDC discovery).
_ASM_DISCOVERY_PATHS = ("/.well-known/oauth-authorization-server", "/.well-known/openid-configuration")
_DISCOVERY_CONTEXT_LEAD = "Could not read authorization-server metadata"

# A concrete Entra tenant endpoint as it appears in an RFC 9207 ``iss``: same front door and ``/v2.0``
# path shape as the ``{tenantid}`` template, with the tenant spelled out (a GUID on the tenant-specific
# endpoint, or the encoded placeholder itself).
_ENTRA_TENANT_ENDPOINT_RE = re.compile(r"^https://login\.microsoftonline\.com/[^/]+/v2\.0/?$")

# Set for the duration of an explicit browser login (``hermes mcp login``): a resource response that
# succeeds without a token is answered as a 401 challenge so the SDK runs its authorization flow.
_authorization_requested = contextvars.ContextVar("_mcp_oauth_authorization_requested", default=False)


@contextmanager
def request_authorization() -> Iterator[None]:
    """Authorize even when the server never challenges: Google's hosted Gmail/Calendar/Drive MCP servers
    answer ``initialize`` and ``tools/list`` anonymously and only want a token for ``tools/call``, so the
    login probe never saw the 401 that starts the SDK flow and ended with no token (#89412, #137289).

    Inside this block the first anonymous 2xx resource response is handed to the SDK as a bare 401, so
    the full SDK flow (PRM/ASM discovery, issuer checks, registration, consent, token exchange) runs
    unchanged. A ContextVar, like ``force_interactive_oauth``, so it reaches the MCP event-loop thread;
    background connects never set it."""
    token = _authorization_requested.set(True)
    try:
        yield
    finally:
        _authorization_requested.reset(token)


@contextmanager
def interactive_login() -> Iterator[None]:
    """The login mode of every interactive MCP sign-in: ``hermes mcp login``, the dashboard's
    ``/api/mcp/{name}/oauth/start`` worker and the Desktop/TUI gateway's ``mcp.oauth.*`` sessions.
    The user is present (no TTY needed) and the sign-in starts even on a server that never
    challenges; one seam, so no surface can drift back to waiting for a 401 (#89412)."""
    with force_interactive_oauth(), request_authorization():
        yield


def _default_auth_request_user_agent() -> str:
    """``Hermes-Agent/<version>`` for SDK-built OAuth requests that would otherwise carry no User-Agent at
    all; versioned so an operator debugging a WAF block can tell which client they are looking at."""
    from hermes_cli.version_info import get_version_info
    return f"Hermes-Agent/{get_version_info().base_version}"


DEFAULT_AUTH_REQUEST_USER_AGENT = _default_auth_request_user_agent()


def stamp_default_user_agent(request):
    """Give an SDK-built OAuth request (discovery, registration, token) a User-Agent if it has none.

    The SDK builds those as bare ``httpx.Request`` objects and sends them through ``client.send()``,
    which never merges the client's default headers, so they leave with NO ``User-Agent`` at all.
    WAF-fronted authorization servers (www.tradingview.com, coda.io) answer 403 to header-less
    requests while curl and a plain ``client.get()`` get 200 — the metadata document is then "not
    found", the SDK falls back to guessing ``/register`` and ``/authorize`` on the MCP host, and the
    user sees ``Registration failed: 404`` (#113771). Only an absent header is filled, so a
    configured ``oauth.user_agent`` (token requests) still wins."""
    if "user-agent" not in request.headers:
        request.headers["User-Agent"] = DEFAULT_AUTH_REQUEST_USER_AGENT
    return request


def _asm_discovery_failure(response) -> str | None:
    """``"<status> from <url>"`` when *response* is a failed authorization-server metadata fetch."""
    req = getattr(response, "request", None)
    status = getattr(response, "status_code", None)
    if req is None or status is None or 200 <= status < 300:
        return None
    url = str(req.url)
    return f"{status} from {url}" if any(p in url for p in _ASM_DISCOVERY_PATHS) else None


def _with_discovery_context(exc: Exception, failures: list[str]):
    """Re-shape a registration error raised after every metadata fetch failed: lead with the discovery
    failure, since the 404 on the guessed ``/register`` URL is only its consequence (#113771)."""
    return type(exc)(f"{_DISCOVERY_CONTEXT_LEAD} ({'; '.join(failures)}); dynamic client registration "
                     f"then fell back to a guessed endpoint on the MCP host and failed: {exc}")



class _RefreshCompletedByPeer(Exception):
    """Restart the SDK auth flow: a peer rotated the grant we were about to present."""

class HermesProviderMixin:
    """Token-endpoint fixes layered over the SDK's ``OAuthClientProvider`` (must precede it in
    the MRO; subclasses set ``_hermes_logger`` to keep their own logger name).

    - Supabase-style dynamic registration returns a ``client_secret`` but omits
      ``token_endpoint_auth_method``; the SDK then treats the client as public and the token
      endpoint rejects the exchange (looping the browser page) — coerce ``client_secret_post``.
    - ``token_user_agent`` (``oauth.user_agent``) is stamped onto token-endpoint requests only
      (some authorization servers/WAFs reject httpx's default); unset falls back to the shared
      ``Hermes-Agent/<version>`` default, since a header-less token POST is 403'd by WAF-fronted
      authorization servers (#115329).
    - Any 2xx token/refresh response is accepted; token bodies never leak into errors/logs."""

    _hermes_logger: logging.Logger = logger

    def __init__(self, *args: Any, token_user_agent: str | None = None, oauth_flow: str = "browser", **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._hermes_oauth_flow = oauth_flow
        # oauth.user_agent — stamped onto token-endpoint requests only; some authorization servers/WAFs
        # reject httpx's default (#75576).
        self._hermes_token_user_agent = token_user_agent
        # oauth.scope is the operator's least-privilege choice: before every authorization the SDK replaces
        # client_metadata.scope with the challenge scope or the server's whole scopes_supported (and unions
        # step-up challenges into it), so the configured value is kept here and re-applied (#93719, #101467).
        self._hermes_configured_scope = getattr(self.context.client_metadata, "scope", None) or None
        self._hermes_challenge_scope: str | None = None
        # The challenge's status distinguishes an advertisement (401: the resource states what it
        # accepts) from a demand (403 insufficient_scope: the resource wants more than the grant
        # carries). RFC 6750 section 3.1.
        self._hermes_challenge_status: int | None = None

    def _hermes_pin_configured_scope(self) -> None:
        """Request exactly ``oauth.scope`` when it is set. Scopes the SDK would add from ``scopes_supported``
        are dropped (logged); scopes the server's 403 ``insufficient_scope`` challenge *demands* beyond it fail
        closed, so a step-up never opens a broader consent screen than the operator configured.

        A 401 challenge is an *advertisement*, not a demand: per RFC 9728 the resource's protected-resource
        metadata lists every scope the resource accepts, so a server exposing read and write tools on one
        endpoint advertises their union. Failing closed on it makes such a server unreachable with any
        narrower scope than that union -- the operator's configured ``oauth.scope`` is still what is
        requested, and the consent screen stays read-only. Only a 403 ``insufficient_scope`` (RFC 6750
        section 3.1) states that the authenticated grant itself is insufficient, and that still fails closed.
        """
        pinned, challenge = self._hermes_configured_scope, self._hermes_challenge_scope
        status = self._hermes_challenge_status
        self._hermes_challenge_scope = None
        self._hermes_challenge_status = None
        if not pinned:
            return
        demanded = sorted(set((challenge or "").split()) - set(pinned.split()))
        # A 401 challenge is the resource stating what it *accepts*; a 403
        # ``insufficient_scope`` is a genuine demand for more (RFC 6750 section 3.1). And a
        # challenge that does not even cover the configured scope is a demand whatever the
        # status. So a challenge is an advertisement only when it is a 401 whose scope is a
        # superset of the configured scope -- the server listing its full capability set,
        # which necessarily includes what the operator asked for.
        advertisement = status == 401 and set(pinned.split()) <= set((challenge or "").split())
        if demanded and not advertisement:
            from mcp.client.auth.exceptions import OAuthFlowError  # health: allow PLC0415 -- the MCP SDK is imported lazily across this module
            raise OAuthFlowError(f"MCP server demands scopes outside the configured oauth.scope ({' '.join(demanded)}); "
                                 "not requesting them. Add them to oauth.scope if you mean to grant them.")
        dropped = sorted(set((self.context.client_metadata.scope or "").split()) - set(pinned.split()))
        if dropped:
            self._hermes_logger.info("MCP OAuth: requesting the configured oauth.scope only; not requesting %s",
                                     " ".join(dropped))
        self.context.client_metadata.scope = pinned

    async def _perform_authorization(self):
        info = self.context.client_info
        grants = getattr(info, "grant_types", None) or []
        if (getattr(self, "_hermes_oauth_flow", "browser") == "device"
                or ("urn:ietf:params:oauth:grant-type:device_code" in grants and "authorization_code" not in grants)):
            from tools.mcp.oauth import OAuthNonInteractiveError
            raise OAuthNonInteractiveError(
                "MCP device authorization requires `hermes mcp login <server> --flow device`; "
                "background reconnects cannot start a device login")
        self._hermes_pin_configured_scope()
        self._tolerate_missing_iss_for_known_server()
        self._normalize_redirect_iss()
        self._request_google_offline_access()
        return await super()._perform_authorization()

    def _normalize_redirect_iss(self) -> None:
        """Rewrite a redirect ``iss`` that names the discovered issuer in a shape the SDK's RFC 9207
        string check refuses, before that check runs. One wrapper, installed once per provider; the
        rules (``redirect_iss_for_issuer``) read the discovered metadata at call time:

        - monday.com's metadata names the path-scoped issuer ``https://auth.monday.com/mcp`` and its
          redirect carries ``iss=https://auth.monday.com``, so the code the user just consented to was
          rejected (#96107). For the documented issuers in ``_ORIGIN_ISS_ISSUERS`` only, an ``iss``
          that is exactly the issuer's origin is accepted.
        - Entra's multi-tenant documents name the ``{tenantid}`` template (``entra_issuer_template_matches``)
          while a redirect ``iss`` would carry the concrete tenant endpoint (#132730).

        The mix-up defense RFC 9207 exists for is between authorization servers on different origins;
        any other issuer, an ``iss`` on another origin or path, and a missing ``iss`` keep the strict rule."""
        inner = self.context.callback_handler
        if inner is None or getattr(inner, "_hermes_redirect_iss", False):
            return

        async def _with_normalized_iss():
            result = await inner()
            iss = getattr(result, "iss", None)
            issuer = redirect_iss_for_issuer(self.context, iss)
            if issuer is not None:
                self._hermes_logger.warning("MCP OAuth: redirect iss %s names the discovered issuer %s in another "
                                            "shape; accepting it for that issuer", iss, issuer)
                result = result.model_copy(update={"iss": issuer})
            return result

        _with_normalized_iss._hermes_redirect_iss = True  # type: ignore[attr-defined]
        self.context.callback_handler = _with_normalized_iss

    async def _perform_authorization_code_grant(self):
        return await _perform_authorization_code_grant_with_compatible_query(
            self,
            super()._perform_authorization_code_grant,
        )

    def _tolerate_missing_iss_for_known_server(self) -> None:
        """Figma advertises ``authorization_response_iss_parameter_supported`` and then omits ``iss``
        from the redirect, so the SDK's RFC 9207 check rejects every valid code (#111135). For that
        one issuer only, fill a missing ``iss`` with the discovered issuer and warn; a present-but-
        different ``iss`` still fails the SDK check, and every other server keeps the strict rule."""
        issuer = _metadata_issuer(self.context)
        if issuer not in _ISS_OMITTING_ISSUERS:
            return
        inner = self.context.callback_handler

        async def _fill_iss():
            result = await inner()
            if getattr(result, "iss", None) is None and getattr(result, "code", None):
                self._hermes_logger.warning(
                    "MCP OAuth: %s omitted the iss parameter it advertises; accepting the redirect for that issuer only", issuer)
                result = result.model_copy(update={"iss": str(self.context.oauth_metadata.issuer)})
            return result

        self.context.callback_handler = _fill_iss

    def _request_google_offline_access(self) -> None:
        """Wrap the redirect handler so Google's authorization URL asks for a refresh token (#117510).

        ``access_type=offline`` is what makes Google issue one at all, and ``prompt=consent`` is what
        makes it re-issue one on repeat logins (the first consent already spent the grant); MCP
        discovery advertises neither. The SDK builds the URL itself, so the two parameters are
        appended here — never overwriting values already present in the query. Wraps once: every
        authorization runs through here, and the wrapper reads the issuer at call time."""
        inner = self.context.redirect_handler
        if inner is None or getattr(inner, "_hermes_offline_access", False):
            return
        from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

        async def _with_offline_access(authorization_url: str) -> None:
            params = google_offline_access_params(self.context)
            if not params:
                await inner(authorization_url)
                return
            parts = urlsplit(authorization_url)
            query = dict(parse_qsl(parts.query, keep_blank_values=True))
            query.update(params)
            query.setdefault("prompt", "consent")
            await inner(urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment)))

        _with_offline_access._hermes_offline_access = True  # type: ignore[attr-defined]
        self.context.redirect_handler = _with_offline_access

    async def _hermes_accept_origin_issued_metadata(self, response):
        """Accept an authorization server's metadata document whose ``issuer`` differs from the advertised
        identifier only in a shape the SDK's exact-string check (RFC 8414 §3.3) refuses: a path-scoped
        server naming its origin (see ``metadata_issued_by_origin``, Strava #116233), a root issuer
        spelled with the trailing slash on one side only (Otter.ai advertises ``https://otter.ai/`` and its
        document names ``https://otter.ai``, #132233), which the SDK's own ``issuers_match`` treats as
        one server but applies only on the legacy no-PRM path, or the ``{tenantid}`` template of a known
        Entra multi-tenant endpoint (see ``entra_issuer_template_matches``, Sentinel #132730).

        The SDK validates inside its Step 2 loop right after reading the response, so the document is
        installed on the context here and the SDK is handed an empty 204: ``handle_auth_metadata_response``
        reads that as "stop trying", leaving the installed document in place. ``auth_server_url`` is left
        untouched, so the SEP-2352 credential binding still uses the advertised identifier (stable across
        runs), while the RFC 9207 ``iss`` check and Hermes' refresh-token binding use the document's issuer.
        Every other response goes back to the SDK unchanged, including its issuer check."""
        # This compatibility shim is only for authorization-server metadata
        # responses. Never consume arbitrary 200 responses here: MCP resource
        # responses may be long-lived SSE streams (for example GET /v2/mcp),
        # and response.aread() would wait for that stream to end while holding
        # the OAuth state semaphore.
        req = getattr(response, "request", None)
        request_path = urlsplit(str(req.url)).path if req is not None else ""
        # The SDK's last discovery URL appends OIDC's suffix to a path issuer; Entra serves only that form.
        advertised_server = getattr(getattr(self, "context", None), "auth_server_url", None)  # tests build via __new__
        oidc_appended = f"{str(advertised_server or '').rstrip('/')}/.well-known/openid-configuration"
        if not (any(request_path == base or request_path.startswith(f"{base}/") for base in _ASM_DISCOVERY_PATHS)
                or (req is not None and str(req.url) == oidc_appended)):
            return response

        from mcp.shared.auth import OAuthMetadata
        from pydantic import ValidationError
        try:
            metadata = OAuthMetadata.model_validate_json(await response.aread())
        except ValidationError:
            return response
        from mcp.client.auth.utils import issuers_match
        advertised, issuer = self.context.auth_server_url, str(metadata.issuer)
        if metadata_issued_by_origin(metadata, advertised, response):
            relation = "is the origin of"
        elif advertised and issuer != advertised and issuers_match(issuer, advertised):
            relation = "differs only by the root trailing slash from"
        elif entra_issuer_template_matches(metadata, advertised):
            relation = "is the Entra {tenantid} template of"
        else:
            return response
        self._hermes_logger.info("MCP OAuth: accepting authorization-server metadata from %s whose issuer %s %s "
                                 "the advertised server %s", response.url, issuer, relation, advertised)
        self.context.oauth_metadata = metadata
        return type(response)(204, request=response.request)

    async def _hermes_challenge_unauthenticated(self, response):
        """Inside ``request_authorization``, answer an anonymous 2xx resource response as a bare 401 so
        the SDK authorizes a server that never challenges; every other response passes unchanged.

        httpx reads the replaced response to the end before it sends the SDK's next request, and an
        anonymous ``text/event-stream`` answer may stay open indefinitely, which would hold discovery
        until the server hangs up. Its body is discarded here, so the connection is released now and
        httpx reads an empty body."""
        status = getattr(response, "status_code", None)
        if (not _authorization_requested.get() or status is None or not 200 <= status < 300
                or self.context.is_token_valid()):
            return response
        self._hermes_logger.info("MCP OAuth: %s answered without requiring a token; starting the requested "
                                 "authorization anyway", self.context.server_url)
        from tools.mcp.client import sdk_httpx  # health: allow PLC0415 -- tools.mcp.client imports the MCP SDK lazily
        await response.stream.aclose()
        response.stream = sdk_httpx().ByteStream(b"")
        return type(response)(401, request=response.request)

    def _hermes_pin_registration_scope(self, out):
        """Dynamic client registration sends ``client_metadata.scope`` as the SDK's scope selection just
        set it (the challenge or the server's whole ``scopes_supported``), before ``_perform_authorization``
        pins it, so the registered client would claim every scope. The SDK's registration request is
        rebuilt with ``oauth.scope``; a challenge demanding more fails closed before anything registers."""
        if not self._hermes_configured_scope or self.context.client_info is not None or out.method != "POST":
            return out
        from mcp.client.auth.utils import create_client_registration_request  # health: allow PLC0415 -- the MCP SDK is imported lazily across this module

        base = self.context.get_authorization_base_url(self.context.server_url)

        def registration():
            return create_client_registration_request(self.context.oauth_metadata, self.context.client_metadata, base)

        if registration().url != out.url:
            return out
        self._hermes_pin_configured_scope()
        return registration()

    async def _hermes_inspect_response(self, request, out, sent, discovery_failures: list[str]):
        """The response the SDK sees for *out*: a resource challenge records its scope demand, a
        discovery failure is collected for the error message, an anonymous resource success may become
        a synthetic 401, and a metadata document may be accepted in a tolerated issuer shape."""
        if out is request and getattr(sent, "status_code", None) in (401, 403):
            # Only the resource's own challenge is a scope demand; discovery errors are not.
            from mcp.client.auth.utils import extract_scope_from_www_auth  # health: allow PLC0415 -- the MCP SDK is imported lazily across this module
            self._hermes_challenge_scope = extract_scope_from_www_auth(sent)
            self._hermes_challenge_status = getattr(sent, "status_code", None)
        failure = _asm_discovery_failure(sent)
        if failure:
            discovery_failures.append(failure)
        elif out is request:
            sent = await self._hermes_challenge_unauthenticated(sent)
        elif getattr(sent, "status_code", None) == 200:
            sent = await self._hermes_accept_origin_issued_metadata(sent)
        return sent

    def _prepare_token_request(self, request):
        """Stamp a token/refresh request's User-Agent: the configured ``oauth.user_agent`` when set,
        else the shared ``Hermes-Agent/<version>`` default. These requests are built by hand — the
        SDK's ``_exchange_token_authorization_code``/``_refresh_token`` and ``tools.mcp.auth.device``
        — and travel through ``client.send()``, which never merges the client's default headers, so
        without a stamp the POST leaves with NO ``User-Agent`` at all and a WAF-fronted authorization
        server answers 403 (#115329)."""
        ua = getattr(self, "_hermes_token_user_agent", None)  # tests build via __new__
        if ua:
            request.headers["User-Agent"] = ua
        return stamp_default_user_agent(request)

    def _coerce_client_secret_post(self) -> None:
        """Same rule as ``HermesTokenStorage._coerce_secret_auth_method``, applied to the
        in-memory client info BEFORE the SDK builds a token-endpoint request from it."""
        info = self.context.client_info
        if not info:
            return
        from mcp.shared.auth import OAuthClientInformationFull
        from tools.mcp.oauth import HermesTokenStorage
        data = info.model_dump(mode="json", exclude_none=True)
        if HermesTokenStorage._coerce_secret_auth_method(data):
            self.context.client_info = OAuthClientInformationFull.model_validate(data)

    async def _exchange_token_authorization_code(self, *args: Any, **kwargs: Any):
        self._coerce_client_secret_post()
        return self._prepare_token_request(await super()._exchange_token_authorization_code(*args, **kwargs))

    # Locked descriptor while this provider owns the refresh fence; cleared by
    # _hermes_release_refresh_fence. Never shared across instances.
    _hermes_fence: int | None = None

    async def async_auth_flow(self, request):
        """Guarantee fence release even if the auth generator is abandoned.

        The SDK drives the refresh as a generator: ``_refresh_token`` yields a
        request and ``_handle_refresh_response`` consumes the response. If the
        caller cancels in between (timeout, task cancellation, transport
        teardown), GeneratorExit/CancelledError is raised at the yield and
        ``_handle_refresh_response`` never runs. Without this wrapper the fence
        file would stay locked for the life of the process and every later
        refresh would fail closed -- trading a race for a deadlock.

        When a peer already rotated the grant while we waited for the fence,
        ``_refresh_token`` adopts it and raises ``_RefreshCompletedByPeer``;
        the SDK flow is then restarted so it re-evaluates validity and sends
        the original request with the winner's access token, never POSTing
        the burned refresh token.
        """
        from mcp.client.auth.exceptions import OAuthFlowError  # health: allow PLC0415 -- the MCP SDK is imported lazily across this module

        while True:
            inner = super().async_auth_flow(request)
            discovery_failures: list[str] = []
            try:
                sent, thrown = None, None
                while True:
                    try:
                        if thrown is not None:
                            exc, thrown = thrown, None
                            out = await inner.athrow(exc)
                        else:
                            out = await inner.asend(sent)
                    except StopAsyncIteration:
                        return
                    except _RefreshCompletedByPeer:
                        break
                    except Exception as exc:
                        from mcp.client.auth.oauth2 import OAuthRegistrationError
                        if (isinstance(exc, OAuthRegistrationError) and discovery_failures
                                and self.context.oauth_metadata is None):
                            raise _with_discovery_context(exc, discovery_failures) from exc
                        raise
                    if out is not request:
                        try:
                            out = self._hermes_pin_registration_scope(out)
                        except OAuthFlowError as exc:  # thrown into the SDK flow so it unwinds and releases its lock
                            thrown = exc
                            continue
                        stamp_default_user_agent(out)
                    # Full bidirectional delegation: the SDK drives this flow with
                    # asend(response), so `async for` would swallow the response and
                    # feed the inner generator None. Async generators have no
                    # `yield from`, hence the manual pump.
                    try:
                        sent = yield out
                    except GeneratorExit:
                        await inner.aclose()
                        raise
                    except BaseException as exc:
                        sent, thrown = None, exc
                    else:
                        sent = await self._hermes_inspect_response(request, out, sent, discovery_failures)
            finally:
                await self._hermes_release_refresh_fence()

    async def _refresh_token(self):
        """Take the refresh fence, then build the request from the token we own.

        The fence is acquired BEFORE the final read of the refresh token and is
        released only after _handle_refresh_response has persisted the
        replacement, so one refresh generation is consumed by exactly one
        process. See tools.mcp.oauth.acquire_refresh_fence for the interleaving this
        closes.

        Holding a lock across ``yield`` in the SDK's generator-based auth flow
        is safe here because the SDK already serializes the whole flow under
        ``self.context.lock``: the generator is always driven to completion (or
        aborted) by one task, and async_auth_flow cannot interleave two
        refreshes inside one process.
        """
        self._coerce_client_secret_post()
        await self._hermes_acquire_refresh_fence()
        try:
            # Re-read under the fence: a peer may have rotated while we waited
            # for it, in which case the token we were about to POST is dead.
            # If disk already holds a different refresh token, the peer that held
            # the fence before us won this generation; its value is the only one
            # the provider will still accept, so install it even when its access
            # token has already expired (the POST we build needs the new grant).
            candidate = await self._hermes_rotated_candidate()
            if candidate is not None:
                if not self._hermes_install_disk_pair(candidate):
                    # Issuer binding stripped the peer's refresh token: nothing
                    # left to POST. Restart the flow so the SDK lands in 401 ->
                    # full authorization instead of raising over a dead grant.
                    raise _RefreshCompletedByPeer
                if self._hermes_live_ttl() and self.context.is_token_valid():
                    # The peer's access token is live: presenting our copy of the
                    # refresh token would only burn a generation on a single-use
                    # provider. Skip the POST and let the flow restart.
                    raise _RefreshCompletedByPeer
            return self._prepare_token_request(await super()._refresh_token())
        except BaseException:
            # Never hold the fence when no POST will follow.
            await self._hermes_release_refresh_fence()
            raise

    def _hermes_live_ttl(self) -> bool:
        """True when the installed token is not known to be past due.

        Storage clamps a past-due token to ``expires_in == 0`` on read (see
        HermesTokenStorage.get_tokens); the SDK's is_token_valid() compares
        ``time.time() <= expiry`` and still reports True for that boundary,
        which would make us adopt a token the server rejects immediately.
        ``expires_in`` is optional in RFC 6749: None means no expiry was
        issued, which the SDK treats as valid, so it counts as live here too.
        """
        if self.context.current_tokens is None:
            return False
        exp = getattr(self.context.current_tokens, "expires_in", None)
        return exp is None or int(exp) > 0

    async def _hermes_acquire_refresh_fence(self) -> None:
        """Enter the fence, or let RefreshFenceTimeout abort this attempt.

        Fails closed on purpose: a refresh we are not certain we own must not
        be POSTed. A stale fence from an aborted attempt is replaced rather
        than stacked, so a crashed generator cannot leak ownership.
        """
        from tools.mcp.oauth import acquire_refresh_fence

        await self._hermes_release_refresh_fence()
        storage = self.context.storage
        tokens_path = getattr(storage, "_tokens_path", None)
        if tokens_path is None:  # pragma: no cover - non-Hermes storage
            return
        self._hermes_fence = await acquire_refresh_fence(tokens_path())

    async def _hermes_release_refresh_fence(self) -> None:
        """Release the fence if held. Idempotent and never raises."""
        from tools.mcp.oauth import release_refresh_fence

        fd, self._hermes_fence = self._hermes_fence, None
        if fd is not None:
            release_refresh_fence(fd)

    async def _hermes_rotated_candidate(self):
        """The on-disk pair, if a peer rotated it past the one we hold.

        A candidate must carry a refresh token different from ours (same
        token: disk has nothing newer) and a non-empty access token. A disk
        entry with no refresh token is never adopted: its access token may
        still be inside its TTL, but taking it trades an explicit reauth now
        for a silent one at expiry with no way to refresh in between.
        ``get_tokens`` already returns None for absent or corrupt files.
        """
        stored = await self.context.storage.get_tokens()
        if stored is None:
            return None
        current = self.context.current_tokens
        stored_refresh = getattr(stored, "refresh_token", None)
        if not stored_refresh or not getattr(stored, "access_token", None):
            return None
        if stored_refresh == getattr(current, "refresh_token", None):
            return None
        return stored

    def _hermes_install_disk_pair(self, tokens) -> bool:
        """Publish a disk pair to the context and re-run issuer binding on it.

        Returns False when the enforcer strips the refresh token (the pair was
        minted by a different issuer): there is nothing left to refresh with,
        and each caller decides what that means for its own flow.
        """
        self.context.current_tokens = tokens
        self.context.update_token_expiry(tokens)
        enforce_refresh_token_issuer(self.context)
        return bool(getattr(self.context.current_tokens, "refresh_token", None))

    async def _initialize(self) -> None:
        """Load stored state, restore persisted server metadata when the SDK has none (so the issuer
        check and any refresh see the discovered ``issuer``/``token_endpoint`` instead of SDK guesses),
        then enforce refresh-token issuer binding."""
        await super()._initialize()
        storage = self.context.storage
        from tools.mcp.oauth import HermesTokenStorage
        if isinstance(storage, HermesTokenStorage) and self.context.oauth_metadata is None:
            meta = storage.load_oauth_metadata()
            if meta is not None:
                self.context.oauth_metadata = meta
        enforce_refresh_token_issuer(self.context)

    async def _store_tokens(self, token_response) -> None:
        self.context.current_tokens = token_response
        self.context.update_token_expiry(token_response)
        bind_issuer_from_context(self.context)
        await self.context.storage.set_tokens(token_response)

    async def _handle_token_response(self, response):
        """Accept any 2xx token response; a 2xx body (it carries the tokens) never reaches an error.

        A non-2xx body carries no tokens and is the only clue to WHY the exchange failed — a WAF's
        HTML "Request blocked" page vs the issuer's ``invalid_grant`` JSON (#115329) — so a short,
        tag-stripped, redacted excerpt rides along with the status."""
        from mcp.client.auth.oauth2 import OAuthTokenError
        if not (200 <= response.status_code < 300):
            from tools.mcp.common import _sanitize_error
            excerpt = " ".join(re.sub(r"<[^>]+>", " ", response.text).split())[:200]
            raise OAuthTokenError(f"Token exchange failed ({response.status_code}): {_sanitize_error(excerpt)}".rstrip(": "))
        from httpx import HTTPError
        from mcp.client.auth.utils import handle_token_response_scopes
        try:
            token_response = await handle_token_response_scopes(response)
        except (HTTPError, OAuthTokenError):
            raise OAuthTokenError("Invalid token response") from None
        await self._store_tokens(token_response)

    async def _handle_refresh_response(self, response) -> bool:
        """Accept any 2xx refresh response; never log the body.

        Always releases the refresh fence: this is the single exit point of the
        fenced section, whatever the outcome.
        """
        try:
            return await self._hermes_handle_refresh_response(response)
        finally:
            await self._hermes_release_refresh_fence()

    async def _hermes_handle_refresh_response(self, response) -> bool:
        if not (200 <= response.status_code < 300):
            self._hermes_logger.warning("Token refresh failed: %s", response.status_code)
            # A writer outside the fence (interactive `hermes mcp login`, or a
            # pre-fence Hermes sharing this HERMES_HOME) may have rotated the
            # grant and persisted the replacement. Providers issuing single-use
            # refresh tokens reject our stale copy with a 400. Re-read disk
            # before destroying the session.
            if await self._hermes_reload_tokens_after_refresh_failure():
                self._hermes_logger.info(
                    "Recovered a peer-rotated refresh token instead of clearing the session"
                )
                return True
            self.context.clear_tokens()
            return False
        from httpx import HTTPError
        from mcp.shared.auth import OAuthToken
        from pydantic import ValidationError
        try:
            token_response = OAuthToken.model_validate_json(await response.aread())
        except (HTTPError, ValidationError):
            self._hermes_logger.warning("Invalid refresh response: %s", response.status_code)
            self.context.clear_tokens()
            return False
        # RFC 6749 §6: a refresh response may omit refresh_token (AS does not rotate) and scope
        # (unchanged). The SDK's own _handle_refresh_response carries both forward; this override
        # must too, or every non-rotating refresh erases the stored refresh_token and the server
        # dies at the NEXT expiry with a forced browser re-auth (#62333).
        prior = self.context.current_tokens
        if prior is not None:
            if token_response.refresh_token is None:
                token_response.refresh_token = prior.refresh_token
            if token_response.scope is None:
                token_response.scope = prior.scope
        await self._store_tokens(token_response)
        return True

    async def _hermes_reload_tokens_after_refresh_failure(self) -> bool:
        """Re-read tokens from disk after a rejected refresh.

        Returns True only when disk holds a pair that is BOTH different from
        the one we just failed with AND still live. That is the signature of
        a writer outside the fence (an interactive ``hermes mcp login`` or a
        pre-fence Hermes) having rotated the grant between our read and our
        POST -- a recoverable race, not a dead credential.

        Returns False for the genuinely-expired case (nobody wrote a newer
        pair), so the caller still clears state and surfaces the reauth
        prompt.
        """
        candidate = await self._hermes_rotated_candidate()
        if candidate is None:
            return False
        # Publish, then restore on rejection. is_token_valid() reads the
        # context rather than taking a token argument, so the candidate has
        # to be installed to be tested; a losing probe must leave the context
        # exactly as it found it.
        previous_tokens = self.context.current_tokens
        if (
            self._hermes_install_disk_pair(candidate)
            and self._hermes_live_ttl()
            and self.context.is_token_valid()
        ):
            return True
        self.context.current_tokens = previous_tokens
        self.context.update_token_expiry(previous_tokens)
        return False


def _metadata_issuer(context: Any) -> str | None:
    """Discovered authorization-server issuer from the SDK auth context, without trailing slash."""
    meta = getattr(context, "oauth_metadata", None)
    issuer = getattr(meta, "issuer", None) if meta is not None else None
    return (str(issuer).rstrip("/") or None) if issuer else None


def metadata_issued_by_origin(metadata: Any, auth_server_url: str | None, response: Any) -> bool:
    """Whether *metadata* may stand in for the exact-issuer match of RFC 8414 §3.3 because it is the
    document of the path-scoped authorization server *auth_server_url* and names that server's origin.

    The issuer check stops a party controlling a path or a sibling host from making the client accept
    endpoints of a different authorization server (RFC 8414 §3.3, RFC 9728 §3.3). This narrow shape keeps
    that boundary: *response* must be the document fetched directly (no redirect) from the RFC 8414 §3.1
    well-known URL DERIVED from the advertised identifier, ``<origin>/.well-known/oauth-authorization-server
    <path>`` — a location only the origin's operator controls — and its ``issuer`` must be exactly that
    origin, i.e. the advertised server is ``issuer + path``. ``response.url`` is the URL the body was
    actually read from (the final request after any followed redirect), so a redirected document never
    matches. Whoever can publish that document already
    controls the origin's well-known tree, so accepting it grants a path-controlling attacker nothing.
    Strava's MCP connector publishes exactly this pair (#116233). Anything else (another origin, a
    different path, the root or OIDC fallback documents, a redirect target) still goes through the
    exact-string check."""
    from urllib.parse import urlsplit
    if not auth_server_url:
        return False
    parts = urlsplit(auth_server_url)
    path = parts.path.rstrip("/")
    if (not path or ".." in path.split("/") or parts.username is not None or parts.query or parts.fragment
            or response.status_code != 200):
        return False
    origin = f"{parts.scheme}://{parts.netloc}"
    derived = f"{origin}/.well-known/oauth-authorization-server{path}"
    return str(response.url) == derived and str(metadata.issuer).rstrip("/") == origin


_ENTRA_MULTI_TENANT_SERVERS = frozenset({
    "https://login.microsoftonline.com/common/v2.0",
    "https://login.microsoftonline.com/organizations/v2.0",
})
_ENTRA_TENANT_TEMPLATE_ISSUER = "https://login.microsoftonline.com/{tenantid}/v2.0"


def entra_issuer_template_matches(metadata: Any, auth_server_url: str | None) -> bool:
    """Whether *metadata* is the document of a known Entra multi-tenant endpoint whose ``issuer``
    is the documented ``{tenantid}`` template instead of a concrete identifier.

    Entra's ``/common`` and ``/organizations`` endpoints return
    ``https://login.microsoftonline.com/{tenantid}/v2.0`` as the issuer of their OIDC metadata — the
    placeholder is only substituted on the tenant-specific endpoint — so the exact-string comparison
    of RFC 8414 §3.3 rejects Microsoft-hosted MCP servers (Sentinel, #132730) that advertise one of
    these authorization servers. The boundary stays as narrow as the document's own claim: the
    advertised server must be exactly one of the two Entra multi-tenant endpoints, and the issuer
    must be exactly the template on that same host — ``str(AnyHttpUrl)`` percent-encodes the braces
    (``%7Btenantid%7D``), so the comparison decodes one level and accepts both spellings. A
    different host, port, path or placeholder still fails the exact-string check, and whoever can
    publish the document on ``login.microsoftonline.com`` already controls that origin."""
    if not auth_server_url or str(auth_server_url).rstrip("/") not in _ENTRA_MULTI_TENANT_SERVERS:
        return False
    issued = unquote(str(getattr(metadata, "issuer", "") or ""))
    return issued.rstrip("/") == _ENTRA_TENANT_TEMPLATE_ISSUER


def _join_authorization_endpoint_query(
    authorization_endpoint: str,
    authorization_url: str,
) -> str:
    """Join SDK-generated OAuth parameters onto a discovered endpoint.

    MCP SDK 2.0 appends ``?`` unconditionally. Preserve the endpoint's raw
    query and fragment while moving generated parameters into the query. An
    identical RFC 8707 ``resource`` already supplied by the endpoint wins;
    distinct resource values remain repeated as the RFC permits.
    """
    generated_prefix = f"{authorization_endpoint}?"
    if not authorization_url.startswith(generated_prefix):
        return authorization_url

    generated_query = authorization_url[len(generated_prefix):]
    endpoint = urlsplit(authorization_endpoint)
    existing_resources = {
        value
        for key, value in parse_qsl(endpoint.query, keep_blank_values=True)
        if key == "resource"
    }
    generated_params = [
        (key, value)
        for key, value in parse_qsl(generated_query, keep_blank_values=True)
        if key != "resource" or value not in existing_resources
    ]
    encoded_generated = urlencode(generated_params)
    # A single-value OAuth field (scope, state, client_id, ...) the endpoint already carries is replaced
    # by the generated one, so the server never sees two; vendor fields keep their raw encoding.
    replaced = {key for key, _ in generated_params if key != "resource"}
    merged_query = "&".join(segment for segment in endpoint.query.split("&")
                            if segment and unquote(segment.split("=", 1)[0].replace("+", " ")) not in replaced)
    if merged_query and encoded_generated:
        merged_query += "&"
    merged_query += encoded_generated
    return urlunsplit(
        (endpoint.scheme, endpoint.netloc, endpoint.path, merged_query, endpoint.fragment)
    )


async def _perform_authorization_code_grant_with_compatible_query(
    provider: Any,
    parent_method: Any,
):
    """Run the SDK grant while repairing its authorization URL."""
    original_redirect_handler = provider.context.redirect_handler
    metadata = provider.context.oauth_metadata
    authorization_endpoint = (
        str(metadata.authorization_endpoint)
        if metadata is not None and metadata.authorization_endpoint
        else None
    )
    if original_redirect_handler is None or authorization_endpoint is None:
        return await parent_method()

    async def redirect_handler(authorization_url: str) -> None:
        await original_redirect_handler(
            _join_authorization_endpoint_query(
                authorization_endpoint,
                authorization_url,
            )
        )

    provider.context.redirect_handler = redirect_handler
    try:
        return await parent_method()
    finally:
        if provider.context.redirect_handler is redirect_handler:
            provider.context.redirect_handler = original_redirect_handler


def redirect_iss_for_issuer(context: Any, iss: str | None) -> str | None:
    """The discovered issuer when redirect *iss* names it in a tolerated other shape, else None (the
    SDK's strict check then decides): the origin of a documented path-scoped issuer (monday.com, #96107), or a
    concrete Entra tenant endpoint for the ``{tenantid}`` template (#132730)."""
    meta = getattr(context, "oauth_metadata", None)
    issuer = str(getattr(meta, "issuer", "") or "")
    if not iss or not issuer or iss == issuer:
        return None
    if entra_issuer_template_matches(meta, str(getattr(context, "auth_server_url", "") or "")):
        return issuer if _ENTRA_TENANT_ENDPOINT_RE.match(str(iss)) else None
    parts = urlsplit(issuer)
    if issuer.rstrip("/") in _ORIGIN_ISS_ISSUERS and iss.rstrip("/") == f"{parts.scheme}://{parts.netloc}":
        return issuer
    return None


def google_offline_access_params(context: Any) -> dict[str, str]:
    """Parameters that ask the authorization server for a refresh token Google-style: Google issues
    one only when the authorization request carries ``access_type=offline`` — its idiom where OIDC
    servers use the ``offline_access`` scope that MCP discovery would advertise — so without the
    parameter the grant ends with the short-lived access token and every later reconnect (a gateway
    process, cron) fails back to an interactive login it cannot perform (#117510). Empty for every
    other issuer, whose requests keep the SDK-built parameters untouched."""
    from urllib.parse import urlsplit
    issuer = _metadata_issuer(context)
    if issuer is None or urlsplit(issuer).netloc != "accounts.google.com":
        return {}
    return {"access_type": "offline"}


def bind_issuer_from_context(context: Any) -> None:
    """Record the discovered issuer so the next ``storage.set_tokens`` (exchange or refresh) carries
    it. No-op when metadata is not discovered yet or storage is not Hermes'."""
    from tools.mcp.oauth import HermesTokenStorage
    storage = getattr(context, "storage", None)
    issuer = _metadata_issuer(context)
    if isinstance(storage, HermesTokenStorage) and issuer:
        storage.bind_issuer(issuer)


def enforce_refresh_token_issuer(context: Any) -> None:
    """Refuse to reuse a refresh token minted by a different issuer.

    The authorization server discovered for an MCP server can change (DNS takeover, protected-resource
    metadata edit, server migration); sending the stored refresh token to the new issuer hands it a
    long-lived credential. On mismatch the refresh token is stripped (memory + disk) while an unexpired
    access token stays usable; full re-authorization happens at expiry. Token files predating the field
    adopt the current issuer once rather than forcing a re-login. Runs after ``_initialize`` restored
    tokens + metadata, before the SDK's ``can_refresh_token()`` decision."""
    from tools.mcp.oauth import HermesTokenStorage
    storage = getattr(context, "storage", None)
    tokens = getattr(context, "current_tokens", None)
    if not isinstance(storage, HermesTokenStorage) or tokens is None or not getattr(tokens, "refresh_token", None):
        return
    current = _metadata_issuer(context)
    if current is None:  # not discovered yet; the SDK's 401-branch discovery + _store_tokens stamp it later
        return
    stored = (storage.loaded_issuer or "").rstrip("/") or None
    if stored is None:
        storage.stamp_issuer(current)
        return
    if stored != current:
        logger.warning("MCP OAuth: authorization server issuer changed (%s -> %s); dropping the stored "
                       "refresh token rather than sending it to a different issuer", stored, current)
        storage.strip_refresh_token()
        tokens.refresh_token = None


def prepare_oauth_config(server_name: str, server_url: str, oauth_config: dict | None) -> tuple[dict, HermesTokenStorage]:
    """Copy the ``oauth:`` block, apply provider defaults, open its token storage. The copy
    matters: later steps record ``_resolved_port`` / ``_cimd_url`` in the dict, which must
    never leak back into the caller's config."""
    from tools.mcp import oauth as mo
    cfg = dict(oauth_config or {})
    mo.apply_oauth_provider_defaults(cfg, server_name=server_name, server_url=server_url)
    return cfg, mo.HermesTokenStorage(server_name)


def build_provider_kwargs(cfg: dict, storage: HermesTokenStorage, *, ssh_proxy_hint: bool) -> dict[str, Any]:
    """Resolve the callback port and return the shared provider constructor kwargs. Order
    matters: metadata needs the resolved port, pre-registration needs the metadata.
    ``ssh_proxy_hint`` lets the redirect handler tailor its remote-session hint to a configured
    proxy ``redirect_uri``. Helpers are looked up on ``tools.mcp.oauth`` so tests can patch them."""
    from tools.mcp import oauth as mo
    port = mo._configure_callback_port(cfg, storage)
    client_metadata = mo._build_client_metadata(cfg)
    mo._maybe_preregister_client(storage, cfg, client_metadata)
    redirect_uri = (cfg.get("redirect_uri") or None) if ssh_proxy_hint else None
    return {
        "client_metadata": client_metadata,
        "storage": storage,
        "redirect_handler": mo._make_redirect_handler(port, redirect_uri=redirect_uri, redirect_host=cfg.get("redirect_host")),
        # mcp 2.0 dropped OAuthClientProvider's own `timeout`; the configured
        # `oauth.timeout` bounds the callback waiter's poll loop instead.
        "callback_handler": mo._make_callback_waiter(port, cfg.get("_cimd_url"), timeout=float(cfg.get("timeout", 300))),
        "token_user_agent": mo.token_request_user_agent(cfg),
        "oauth_flow": cfg.get("flow", "browser"),
        **mo.cimd_provider_kwargs(cfg)}
