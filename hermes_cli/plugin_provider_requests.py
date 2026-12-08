"""Signed-in provider requests that core makes FOR plugins; the token never reaches plugin code.

A plugin that needs the user's subscription sign-in (Codex / ChatGPT, or xAI Grok) must not read, refresh
or rewrite Hermes's auth store or ``~/.codex/auth.json``. Codex refresh tokens are single-use, so a
second refresher races Hermes's locked refresh and can sign the user out. Instead the plugin declares
``requires_auth: [openai-codex]`` in its ``plugin.yaml`` and calls :func:`credentialed_provider_request`.
Hermes resolves the credential through its own locked-refresh path, attaches ``Authorization``
itself, sends only to that provider's origins, never follows a redirect, and hands back
status, headers and body. :func:`credentialed_provider_websocket` does the same for a websocket
(realtime and streaming endpoints): Hermes attaches the sign-in to the opening handshake only and
hands back the open connection, scrubbed of that header.

The caller is identified by file location: the nearest stack frame inside an installed plugin
directory. Like capabilities this is consent and visibility, not a sandbox. In-process plugin code
can still read any file the user can.
"""

from __future__ import annotations

import json as _json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from hermes_cli.urllib_security import url_origin

# websockets logs every handshake header at DEBUG, Authorization included. Connections opened here
# log through this logger, pinned above DEBUG so a debug-level root logger never records the sign-in.
_WS_LOGGER = logging.getLogger("hermes_cli.plugin_provider_websocket")
_WS_LOGGER.setLevel(logging.INFO)


class ProviderNotSignedIn(RuntimeError):
    """The user has no usable sign-in for the provider in this Hermes profile."""


@dataclass(frozen=True)
class ProviderResponse:
    status: int
    headers: dict[str, str]
    body: bytes

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", "replace")

    def json(self) -> Any:
        return _json.loads(self.body)


def _codex_auth(url: str) -> tuple[dict[str, str], str]:
    """``(auth headers, credential base URL)`` from Hermes's own locked-refresh resolver."""
    from agent.codex_headers import codex_account_headers
    from agent.turn_failure_copy import oauth_relogin_command
    from hermes_cli.auth_codex import resolve_codex_runtime_credentials
    from hermes_cli.auth_constants import AuthError

    try:
        creds = resolve_codex_runtime_credentials()
    except AuthError as exc:
        if not exc.relogin_required:
            raise
        creds = {}
    token = str(creds.get("api_key") or "").strip()
    if not token:
        raise ProviderNotSignedIn(
            f"Not signed in to Codex in Hermes. Run `{oauth_relogin_command('openai-codex')}` "
            "or sign in to OpenAI Codex under Providers in the Hermes desktop app.")
    headers = codex_account_headers(token) if url_origin(url)[1] == "chatgpt.com" else {}
    headers["Authorization"] = f"Bearer {token}"
    return headers, str(creds.get("base_url") or "")


def _xai_auth(url: str) -> tuple[dict[str, str], str]:
    """``(auth headers, credential base URL)`` for the xAI Grok sign-in (``hermes auth add xai-oauth``).

    Uses the resolver core's own direct xAI calls use (credential pool, locked refresh, origin-pinned
    base URL). Its ``XAI_API_KEY`` fallback is refused: a plugin that declared the subscription sign-in
    must never bill a metered key by surprise."""
    from hermes_cli.auth_xai import resolve_xai_http_credentials

    creds = resolve_xai_http_credentials()  # its errors are detached by the callers, like Codex's
    token = str(creds.get("api_key") or "").strip()
    if creds.get("provider") != "xai-oauth" or not token:
        raise ProviderNotSignedIn(
            "Not signed in to xAI (Grok) in Hermes. Run `hermes auth add xai-oauth` "
            "or sign in to xAI under Providers in the Hermes desktop app.")
    return {"Authorization": f"Bearer {token}"}, str(creds.get("base_url") or "")


# provider -> (origins its token may be sent to, auth resolver). chatgpt.com is the Codex backend
# core itself calls; api.openai.com hosts the Realtime client-secret endpoint Codex clients use and
# the live-call control socket. api.x.ai serves xAI's realtime voice, client secrets, STT and TTS.
_PROVIDERS: dict[str, tuple[frozenset, Callable[[str], tuple[dict[str, str], str]]]] = {
    "openai-codex": (frozenset({("https", "chatgpt.com", 443), ("https", "api.openai.com", 443)}), _codex_auth),
    "xai-oauth": (frozenset({("https", "api.x.ai", 443)}), _xai_auth),
}


def _plugin_roots() -> set[Path]:
    """Every plugins directory an installed plugin can live under, as given and resolved."""
    from hermes_cli.plugins import get_bundled_plugins_dir
    from hermes_constants import get_default_hermes_root, get_hermes_home, get_process_hermes_home

    bases = (get_hermes_home() / "plugins", get_process_hermes_home() / "plugins",
             get_default_hermes_root() / "plugins", get_bundled_plugins_dir())
    return {r for base in bases for r in (base.absolute(), base.resolve())}


def _calling_plugin_dir() -> Optional[Path]:
    """Directory of the plugin whose code is nearest on the calling stack, or None."""
    roots = _plugin_roots()
    frame = sys._getframe(2)
    while frame is not None:
        raw = Path(frame.f_code.co_filename)
        for path in (raw.absolute(), raw.resolve()):
            root = next((r for r in roots if path.is_relative_to(r) and path != r), None)
            if root is None:
                continue
            for parent in path.parents:
                if parent == root:
                    break
                if (parent / "plugin.yaml").is_file() or (parent / "plugin.yml").is_file():
                    return parent
            return root / path.relative_to(root).parts[0]
        frame = frame.f_back
    return None


def _detached(exc: BaseException) -> BaseException:
    """*exc* without traceback or chain: those frames hold the token, refresh token or client secret."""
    exc.__cause__ = exc.__context__ = None
    return exc.with_traceback(None)


def declared_auth_providers(manifest: Mapping[str, Any]) -> list[str]:
    """``requires_auth`` from a manifest dict: the providers whose sign-in the plugin uses."""
    raw = (manifest or {}).get("requires_auth")
    return [str(p).strip() for p in raw if str(p).strip()] if isinstance(raw, list) else []


def requires_auth_notice(manifest: Mapping[str, Any]) -> str:
    """One line for install/show surfaces; empty when the plugin declares no sign-in use."""
    from hermes_cli.plugin_oauth import oauth_notice

    providers = declared_auth_providers(manifest)
    sign_in = (f"Uses your sign-in for: {', '.join(providers)} (Hermes sends the requests; "
               "the plugin never receives the token)") if providers else ""
    return "; ".join(part for part in (sign_in, oauth_notice(manifest)) if part)


def _declared_providers(plugin_dir: Path) -> list[str]:
    from pm.plugin_declarations import native_manifest_file, read_native_manifest

    manifest = native_manifest_file(plugin_dir)
    return declared_auth_providers(read_native_manifest(manifest)) if manifest else []


def _authorized(provider: str, url: str, plugin_dir: Optional[Path]):
    """``(origins, resolver)`` once the caller, its declaration and the URL's origin all check out."""
    from hermes_cli.plugin_oauth import _plugin_oauth_spec

    if plugin_dir is None:
        raise PermissionError("credentialed provider requests must be made from an installed plugin's code")
    # The plugin's own oauth: entry first, so a core provider added later under the same id cannot take it over.
    spec = _plugin_oauth_spec(plugin_dir, provider)
    if spec is None:
        spec = _PROVIDERS.get(provider)
        if spec is None:
            raise ValueError(f"No signed-in requests for provider {provider!r} (supported: {', '.join(_PROVIDERS)}, "
                             "or an id the plugin declares under oauth: in plugin.yaml)")
        if provider not in _declared_providers(plugin_dir):
            raise PermissionError(
                f"Plugin '{plugin_dir.name}' must declare `requires_auth: [{provider}]` in plugin.yaml")
    origins, resolve = spec
    if url_origin(url) not in origins:
        raise PermissionError(f"Refusing to send the {provider} sign-in to {url_origin(url)[1] or url!r}")
    return origins, resolve


def credentialed_provider_request(
    provider: str, method: str, url: str, *, json: Any = None,
    headers: Optional[Mapping[str, str]] = None, timeout: float = 30.0,
) -> ProviderResponse:
    """Send ``method url`` with the user's *provider* sign-in attached by Hermes.

    *provider* is a Hermes sign-in (listed under ``requires_auth``) or an ``id`` the calling plugin
    declares under ``oauth:`` (:mod:`hermes_cli.plugin_oauth`); the plugin's own entry wins.
    Refuses (``PermissionError``) a caller outside an installed plugin, a plugin whose ``plugin.yaml``
    does not list *provider* under ``requires_auth``, and any origin outside the provider's
    allowlist; raises :class:`ProviderNotSignedIn` when this profile has no sign-in. Redirects are
    returned as-is, never followed. The result carries no credential.
    """
    origins, resolve = _authorized(provider, url, _calling_plugin_dir())
    import httpx

    # Every error the plugin receives past this point is rebuilt without traceback, chain or request: those
    # reach the frames and httpx objects that hold the token, refresh token or client secret.
    refusal: Optional[BaseException] = None
    with httpx.Client(timeout=timeout, follow_redirects=False) as client:
        request = client.build_request(method, url, json=json, headers=dict(headers or {}))  # no credential yet
        try:
            auth_headers, credential_base = resolve(url)
        except httpx.HTTPError as exc:  # a resolver's own refresh POST failed: its request holds the refresh token
            refusal = type(exc)(str(exc))
        except (RuntimeError, OSError, ValueError, LookupError, TypeError) as exc:
            refusal = _detached(exc)
        else:
            if url_origin(credential_base) not in origins:
                # A pooled gateway key belongs to its own host only (#121486).
                refusal = PermissionError(
                    f"This profile's {provider} credential routes to a custom endpoint; refusing")
            else:
                for name in auth_headers:
                    request.headers.pop(name, None)
                request.headers.update(auth_headers)
                try:
                    response = client.send(request)
                except httpx.HTTPError as exc:
                    refusal = type(exc)(str(exc))
            auth_headers = request = None
    if refusal is not None:
        raise refusal
    return ProviderResponse(response.status_code, dict(response.headers), response.content)


def credentialed_provider_websocket(
    provider: str, url: str, *, headers: Optional[Mapping[str, str]] = None, timeout: float = 30.0,
    subprotocols: Optional[list[str]] = None, max_size: Optional[int] = 2**20,
    ping_interval: Optional[float] = 20.0,
):
    """Open ``wss://`` *url* with the user's *provider* sign-in on the handshake, attached by Hermes.

    The websocket counterpart of :func:`credentialed_provider_request`, with the same caller,
    ``requires_auth`` and origin checks (``wss`` is checked as the websocket form of ``https``; ``ws``
    is refused). Returns an open :class:`websockets.sync.client.ClientConnection` the plugin sends on,
    receives from and closes. Its recorded handshake request no longer carries the headers Hermes
    attached, and the handshake is never logged at DEBUG. Redirects fail the handshake and are never
    followed; proxies from the environment are not used. Errors reach the plugin without traceback,
    cause or context. Raises :class:`ProviderNotSignedIn` when this profile has no sign-in.
    """
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(url)
    if parts.scheme != "wss":
        raise PermissionError(f"Refusing to send the {provider} sign-in over {parts.scheme or 'no'} scheme; use wss://")
    if parts.username is not None or parts.password is not None:
        raise PermissionError(f"Refusing to send the {provider} sign-in to a URL with user info")
    as_https = urlunsplit(("https",) + tuple(parts)[1:])
    origins, resolve = _authorized(provider, as_https, _calling_plugin_dir())
    from websockets.exceptions import WebSocketException
    from websockets.sync.client import connect
    from websockets.typing import Subprotocol

    refusal: Optional[BaseException] = None
    connection = None
    auth_headers: dict[str, str] = {}
    try:
        auth_headers, credential_base = resolve(as_https)
    except (RuntimeError, OSError, ValueError, LookupError, TypeError) as exc:
        refusal = _detached(exc)
    else:
        if url_origin(credential_base) not in origins:
            refusal = PermissionError(f"This profile's {provider} credential routes to a custom endpoint; refusing")
        else:
            attached = {name.lower() for name in auth_headers}
            merged = {k: v for k, v in dict(headers or {}).items() if k.lower() not in attached}
            merged.update(auth_headers)
            try:
                connection = connect(url, additional_headers=merged, proxy=None,
                                     subprotocols=[Subprotocol(p) for p in subprotocols or ()] or None,
                                     open_timeout=timeout, max_size=max_size, ping_interval=ping_interval,
                                     logger=_WS_LOGGER)
            except (WebSocketException, OSError, ValueError) as exc:  # handshake refusals (3xx too), network, TLS
                refusal = _detached(exc)
            merged = None
    finally:
        # The open connection keeps its handshake request: drop what Hermes attached from it.
        if connection is not None and connection.request is not None:
            for name in auth_headers:
                try:
                    del connection.request.headers[name]
                except KeyError:
                    pass
        auth_headers = {}
    if refusal is not None:
        raise refusal
    return connection


__all__ = [
    "ProviderNotSignedIn", "ProviderResponse", "credentialed_provider_request", "credentialed_provider_websocket",
    "declared_auth_providers", "requires_auth_notice",
]
