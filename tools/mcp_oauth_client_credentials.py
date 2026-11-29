"""Headless ``client_credentials`` (machine-to-machine) OAuth for HTTP MCP servers.

Selected with ``oauth.grant: client_credentials``; absent keeps the interactive flow in
``tools.mcp_oauth``. The client authenticates with ``client_id`` + ``client_secret`` through the
SDK's ``ClientCredentialsOAuthProvider``: no browser, no callback listener, no interactivity gate.
The provider mints on the first 401 and mints again on expiry inside the SDK's own auth flow.

``oauth`` keys for this grant: ``client_id``, ``client_secret`` (a ``${VAR}`` reference),
``token_endpoint_auth_method`` (``client_secret_basic`` default, or ``client_secret_post``),
``scope``, ``issuer``, ``token_endpoint``, ``user_agent``. ``issuer`` and ``token_endpoint`` both
decide where the credentials go and are mutually exclusive; see :func:`build_client_credentials_provider`.
"""

from __future__ import annotations

import inspect
import ipaddress
import re
import warnings
from typing import Any
from urllib.parse import urlsplit

from tools.mcp_oauth_provider import stamp_default_user_agent

try:
    from mcp.client.auth.extensions.client_credentials import ClientCredentialsOAuthProvider
    _AVAILABLE = True
except ImportError:  # mcp extra not installed, or an SDK older than the extension (1.26)
    ClientCredentialsOAuthProvider = None  # type: ignore[assignment,misc]
    _AVAILABLE = False

GRANT_CLIENT_CREDENTIALS = "client_credentials"
# Spelling the interactive grant out is allowed and simply means "the default".
_INTERACTIVE_GRANTS = frozenset({"authorization_code"})
# Mirrors mcp_tool._ENV_VAR_PATTERN: an unset ${VAR} keeps its placeholder.
_UNRESOLVED_ENV_REF = re.compile(r"\$\{[^}]+\}")
_AUTH_METHODS = ("client_secret_basic", "client_secret_post")
# The SDK's warning for a provider built without ``issuer`` (mcp>=2.3). Silenced only when
# ``token_endpoint`` is configured, which pins the credentials' destination by other means.
_ISSUER_OMITTED_WARNING = r"Omitting `issuer`"


class OAuthGrantUnavailableError(RuntimeError):
    """A configured OAuth grant needs SDK support that is absent.

    Deliberately fatal: returning no provider would connect with no ``Authorization`` header at
    all, which fails later and further away, or, against a server that lists tools
    unauthenticated, appears to succeed."""


def _grant_of(oauth_config: dict | None) -> str:
    return str((oauth_config or {}).get("grant", "")).strip().lower()


def is_m2m_grant(oauth_config: dict | None) -> bool:
    """True when the ``oauth`` block requests the headless grant.

    Raises ValueError for a ``grant`` that is present but unrecognised. Falling through to the
    interactive flow would answer a typo'd headless config with "run `hermes mcp login`
    interactively first", which is impossible on the deployment being configured."""
    grant = _grant_of(oauth_config)
    if not grant or grant in _INTERACTIVE_GRANTS:
        return False
    if grant == GRANT_CLIENT_CREDENTIALS:
        return True
    supported = ", ".join(sorted(_INTERACTIVE_GRANTS | {GRANT_CLIENT_CREDENTIALS}))
    raise ValueError(f"Unknown MCP OAuth grant {grant!r}. Supported: {supported}. "
                     "Omit 'oauth.grant' for the interactive flow.")


def _sdk_kwargs(scope: str | None, issuer: str | None) -> dict[str, Any]:
    """Constructor keywords for the installed SDK, read from its signature rather than inferred
    from a version (the posture of ``tools.mcp_tool_common`` for the 1.x/2.x split).

    mcp 2.0 renamed ``scopes`` to ``scope``; the wrong spelling is a ``TypeError`` at
    construction, so every headless server would fail at startup. ``issuer`` arrived in 2.3; a
    configured issuer the SDK cannot enforce is refused rather than dropped, since dropping it
    would send the credentials wherever discovery leads."""
    try:
        params = inspect.signature(ClientCredentialsOAuthProvider.__init__).parameters
    except (TypeError, ValueError):  # pragma: no cover - defensive
        params = {"scope": None, "issuer": None}
    kwargs: dict[str, Any] = {"scopes" if "scopes" in params else "scope": scope}
    if issuer is not None:
        if "issuer" not in params:
            raise OAuthGrantUnavailableError(
                "'oauth.issuer' needs an MCP SDK that can pin the authorization server (mcp>=2.3).")
        kwargs["issuer"] = issuer
    return kwargs


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validated_token_endpoint(server_name: str, value: Any) -> str:
    """``oauth.token_endpoint`` receives the client secret, so it must be https (plain http only
    on loopback, for local test servers) and carry a host. Userinfo is refused: credentials in the
    URL would sit in config.yaml, next to a secret kept out of it on purpose."""
    url = str(value).strip()
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.username is not None or parts.password is not None:  # never echo it: it may hold a password
        raise ValueError(f"MCP OAuth 'oauth.token_endpoint' for '{server_name}' must not carry userinfo "
                         "(user:password@); the client authenticates with client_id and client_secret.")
    secure = parts.scheme == "https" or (parts.scheme == "http" and _is_loopback(host))
    if not host or not secure:
        raise ValueError(f"MCP OAuth 'oauth.token_endpoint' for '{server_name}' must be an https:// URL "
                         f"(http:// only on loopback), got {url!r}.")
    return url


def _retarget(request, url: str):
    """Rebuild *request* for *url*. Assigning ``request.url`` would keep the old ``Host`` header."""
    headers = [(k, v) for k, v in request.headers.multi_items() if k.lower() not in ("host", "content-length")]
    return type(request)(request.method, url, headers=headers, content=request.content)


if _AVAILABLE:

    class HermesClientCredentialsProvider(ClientCredentialsOAuthProvider):
        """SDK provider with three Hermes rules on the requests that carry the credentials.

        - **Configured scope wins.** The SDK's flow runs a scope-selection strategy before every
          authorization (``WWW-Authenticate`` scope, else the protected-resource metadata's
          ``scopes_supported``, else the authorization server's) and assigns it over
          ``client_metadata.scope``; it never consults the scope given at construction. For a
          machine client the operator's scope must not be silently widened, and the exchange is
          the only seam left downstream of that assignment.
        - **Configured token endpoint wins**, for the exchange and for any refresh. The SDK
          builds the exchange from ``_get_token_endpoint()`` but its ``_refresh_token`` reads the
          discovered metadata directly, so overriding the former alone would still send a
          refresh, with the client credentials, to the discovered server.
        - **User-Agent.** Token requests are built by hand and sent through ``client.send()``,
          which merges no default headers; WAF-fronted servers answer 403 to a POST with none
          (#115329). ``oauth.user_agent`` is used when set, else the shared Hermes default."""

        def __init__(self, *args: Any, scope: str | None = None, issuer: str | None = None,
                     token_endpoint: str | None = None, token_user_agent: str | None = None,
                     **kwargs: Any) -> None:
            with warnings.catch_warnings():
                if token_endpoint and issuer is None:
                    warnings.filterwarnings("ignore", message=_ISSUER_OMITTED_WARNING)
                super().__init__(*args, **_sdk_kwargs(scope, issuer), **kwargs)
            self._configured_scope = scope
            self._configured_token_endpoint = token_endpoint
            self._token_user_agent = token_user_agent

        def _stamp(self, request):
            if self._token_user_agent:
                request.headers["User-Agent"] = self._token_user_agent
            return stamp_default_user_agent(request)

        def _get_token_endpoint(self) -> str:
            return self._configured_token_endpoint or super()._get_token_endpoint()

        async def _exchange_token_client_credentials(self):
            if self._configured_scope:
                self.context.client_metadata.scope = self._configured_scope
            return self._stamp(await super()._exchange_token_client_credentials())

        async def _refresh_token(self):
            request = await super()._refresh_token()
            if self._configured_token_endpoint:
                request = _retarget(request, self._configured_token_endpoint)
            return self._stamp(request)


def build_client_credentials_provider(server_name: str, server_url: str, oauth_config: dict | None):
    """Build the headless provider for an MCP server whose ``oauth.grant`` is ``client_credentials``.

    Where the credentials go:

    - default: wherever discovery leads (the MCP server's protected-resource metadata, then its
      authorization server). The SDK warns about this from mcp 2.3 on.
    - ``issuer``: only to the authorization server with exactly this issuer, among those the MCP
      server advertises; the SDK stops the flow otherwise.
    - ``token_endpoint``: only to this URL, whatever discovery returns. For servers whose
      discovered authorization server does not offer the grant while another one, which the MCP
      server accepts tokens from, does.

    Raises OAuthGrantUnavailableError when the SDK lacks the extension, ValueError for an invalid
    configuration."""
    if not _AVAILABLE:
        raise OAuthGrantUnavailableError(
            f"MCP server '{server_name}' is configured for the 'client_credentials' grant, but this "
            "MCP SDK has no client_credentials extension. Install 'mcp>=1.26.0'.")
    from tools import mcp_oauth as mo

    cfg = dict(oauth_config or {})
    client_id = cfg.get("client_id")
    if not client_id:
        raise ValueError("MCP OAuth grant 'client_credentials' requires 'oauth.client_id'.")
    client_secret = cfg.get("client_secret")
    if not client_secret:
        raise ValueError("MCP OAuth grant 'client_credentials' requires 'oauth.client_secret' "
                         "(resolve it from a secret via ${VAR}; do not inline a literal).")
    # An unresolved ${VAR} survives interpolation as its own literal, which is truthy: the
    # placeholder would be sent as the secret, disclosing the variable name off-host.
    if _UNRESOLVED_ENV_REF.search(str(client_secret)):
        raise ValueError(f"MCP OAuth 'oauth.client_secret' for '{server_name}' still contains an unresolved "
                         f"placeholder ({client_secret}). Set that variable in the Hermes .env file.")
    auth_method = str(cfg.get("token_endpoint_auth_method") or "client_secret_basic").strip()
    if auth_method not in _AUTH_METHODS:
        raise ValueError(f"MCP OAuth 'token_endpoint_auth_method' must be one of {', '.join(_AUTH_METHODS)} "
                         f"(got {auth_method!r}).")
    flow = str(cfg.get("flow") or "browser").strip().lower()
    if flow != "browser":
        raise ValueError(f"MCP OAuth 'oauth.flow: {flow}' selects an interactive login flow and does not apply "
                         "to grant 'client_credentials'. Remove one of them.")
    issuer = str(cfg["issuer"]).strip() if cfg.get("issuer") else None
    token_endpoint = (_validated_token_endpoint(server_name, cfg["token_endpoint"])
                      if cfg.get("token_endpoint") else None)
    if issuer and token_endpoint:
        raise ValueError(f"MCP OAuth for '{server_name}': set 'oauth.issuer' or 'oauth.token_endpoint', not "
                         "both. The issuer check applies to discovered metadata, which a configured "
                         "token endpoint bypasses.")
    return HermesClientCredentialsProvider(
        server_url=server_url,
        storage=mo.HermesTokenStorage(server_name),
        client_id=client_id,
        client_secret=client_secret,
        token_endpoint_auth_method=auth_method,
        scope=cfg.get("scope") or None,
        issuer=issuer,
        token_endpoint=token_endpoint,
        token_user_agent=mo.token_request_user_agent(cfg))
