"""Signed-in provider requests that core makes FOR plugins, without handing them the credential.

A plugin that needs the user's subscription sign-in (Codex / ChatGPT, xAI Grok, or Nous Portal) must not read,
refresh or rewrite Hermes's auth store or ``~/.codex/auth.json``. Refresh tokens are single-use, so a
second refresher races Hermes's locked refresh and can sign the user out. Instead the plugin declares
``requires_auth: [openai-codex]`` (or ``[xai-oauth]``, ``[nous]``) in its ``plugin.yaml`` and calls
:func:`credentialed_provider_request`.
Hermes resolves the credential through its own locked-refresh path, attaches ``Authorization``
itself, sends only to that provider's origins, never follows a redirect, and hands back
status, headers and body. A plaintext ``http`` request (loopback only) ignores environment proxies, so
the bearer cannot reach a proxy in clear text; the Nous resolver's own token refresh and guest mint dial a
plaintext loopback Portal directly too (``auth_nous._nous_http_client``).
Hermes never hands the plugin its auth objects, and replaces the exact credential it attached with
``[REDACTED]`` wherever the response or a request error echoes it; encoded or derived forms of the
credential are not detected.

The caller is identified by file location: the nearest stack frame inside an installed plugin
directory. Like capabilities this is consent and visibility, not a sandbox. In-process plugin code
can still read any file the user can.
"""

from __future__ import annotations

import json as _json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional
from urllib.parse import urlsplit

from agent.proxy_bypass import is_loopback_host
from hermes_cli.urllib_security import url_origin


class ProviderNotSignedIn(RuntimeError):
    """The user has no usable sign-in for the provider in this Hermes profile."""


class ProviderRequestNotSent(RuntimeError):
    """Hermes could not authenticate or connect, so the request never reached the provider."""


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
    """The profile's xAI Grok sign-in, through the same resolver core's own xAI speech-to-text uses."""
    from agent.turn_failure_copy import oauth_relogin_command
    from hermes_cli.auth_xai import resolve_xai_http_credentials

    creds = resolve_xai_http_credentials()
    token = str(creds.get("api_key") or "").strip()
    # The resolver falls back to XAI_API_KEY. A plugin that asked for the subscription sign-in must not
    # silently bill the user's API key instead.
    if creds.get("provider") != "xai-oauth" or not token:
        raise ProviderNotSignedIn(
            f"Not signed in to xAI Grok in Hermes. Run `{oauth_relogin_command('xai-oauth')}`. "
            "An XAI_API_KEY is never used for plugin requests.")
    return {"Authorization": f"Bearer {token}"}, str(creds.get("base_url") or "")


def _nous_portal_url() -> str:
    """The Portal this profile's Nous sign-in belongs to (operator override, else the stored one).

    Core routing falls back to production when a stored Portal is not on the allowlist (a sign-in
    made against a staging override that has since been removed). For a plugin request that fallback
    would send the staging-issued token to production, so this refuses instead and asks for a new
    sign-in."""
    from hermes_cli.auth import get_provider_auth_state, nous_portal_base_url

    state = get_provider_auth_state("nous") or {}
    portal = nous_portal_base_url(state)
    stored = str(state.get("portal_base_url") or "").strip()
    if stored and url_origin(stored) != url_origin(portal):
        from agent.turn_failure_copy import oauth_relogin_command

        raise ProviderNotSignedIn(
            "This profile's Nous sign-in belongs to a different Portal. "
            f"Run `{oauth_relogin_command('nous')}` to sign in again, or restore the original "
            "HERMES_PORTAL_BASE_URL setting.")
    return portal


def _nous_auth(url: str) -> tuple[dict[str, str], str]:
    """``(auth headers, credential base URL)`` from Hermes's own locked-refresh Nous resolver."""
    from agent.turn_failure_copy import oauth_relogin_command
    from hermes_cli.auth import resolve_nous_access_token
    from hermes_cli.auth_constants import AuthError

    try:
        token = resolve_nous_access_token(expected_portal_origin=url_origin(url))
    except AuthError as exc:
        if not exc.relogin_required:
            from hermes_cli.anon_auth import ANON_FAILURE_COPY, anon_failure_copy
            from hermes_cli.auth_constants import MODEL_RATE_LIMITED_CODE

            # The message and even an unknown OAuth error code can be supplied by the server.
            code = exc.code or "refresh_failed"
            if code in ANON_FAILURE_COPY:
                message = anon_failure_copy(code, retry_after=exc.retry_after)
            else:
                if code not in {"invalid_request", "invalid_scope", "invalid_client", "unauthorized_client",
                                "temporarily_unavailable", "upstream_blocked", MODEL_RATE_LIMITED_CODE}:
                    code = "refresh_failed"
                message = f"Refreshing the Nous sign-in failed ({code})"
            raise AuthError(message, provider="nous", code=code, retryable=exc.retryable,
                            retry_after=exc.retry_after) from None
        token = ""
    if not str(token or "").strip():
        raise ProviderNotSignedIn(
            f"Not signed in to Nous Portal in Hermes. Run `{oauth_relogin_command('nous')}` "
            "or sign in to Nous Portal in the Hermes desktop app.")
    # The resolver checked this origin under lock; do not pair the token with another store read.
    return {"Authorization": f"Bearer {token}"}, url


_CODEX_ORIGINS = frozenset({("https", "chatgpt.com", 443), ("https", "api.openai.com", 443)})
_XAI_ORIGINS = frozenset({("https", "api.x.ai", 443)})

# provider -> (origins its token may be sent to, auth resolver). The origins are read per call: a
# Nous token belongs to the one Portal that issued it (production, or an operator's staging
# override), so it is never sent to any other Portal. chatgpt.com is the Codex backend core itself
# calls; api.openai.com hosts the Realtime client-secret endpoint Codex clients use.
_PROVIDERS: dict[str, tuple[Callable[[], frozenset], Callable[[str], tuple[dict[str, str], str]]]] = {
    "openai-codex": (lambda: _CODEX_ORIGINS, _codex_auth),
    "xai-oauth": (lambda: _XAI_ORIGINS, _xai_auth),
    "nous": (lambda: frozenset({url_origin(_nous_portal_url())}), _nous_auth),
}

# Sign-ins with the strict contract: a caller-set auth/routing header is refused instead of overwritten,
# and every failure is a fresh exception that says whether the request left Hermes. The other sign-ins
# keep the contract their existing plugins were written against.
_STRICT_PROVIDERS = frozenset({"xai-oauth"})
_HOST_OWNED_HEADERS = frozenset({"authorization", "proxy-authorization", "cookie", "host"})


def provider_request_capabilities() -> dict[str, Any]:
    """What :func:`credentialed_provider_request` supports in this Hermes, for feature detection.

    ``providers`` are the Hermes sign-ins it can attach (not whether this profile is signed in);
    ``multipart`` means it accepts ``data=``/``files=``. Reads no auth store, refreshes nothing and
    makes no request, so a settings screen can call it freely.
    """
    return {"providers": sorted(_PROVIDERS), "multipart": True}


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


def _refuse_unsafe_transport(provider: str, url: str) -> None:
    """Refuse before any credential is resolved: plaintext ``http`` off loopback, and URL userinfo.

    An operator's Portal override may name any HTTPS host (staging, dev), so the origin allowlist alone
    does not keep the bearer off the network in clear text. Userinfo would make httpx replace the
    attached bearer with Basic auth, so it is refused for predictable semantics."""
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if parts.username is not None or parts.password is not None:
        raise PermissionError(f"Refusing to send the {provider} sign-in to a URL with userinfo")
    if not (scheme == "https" or (scheme == "http" and is_loopback_host(parts.hostname))):
        raise PermissionError(
            f"Refusing to send the {provider} sign-in to {scheme or '(no scheme)'}://{parts.hostname or ''}: "
            "use https:// (plaintext http:// only for localhost)")


_REDACTED = "[REDACTED]"


def _credential_strings(auth_headers: Mapping[str, str]) -> list[str]:
    """The exact ``Authorization`` value Hermes attached and its credential part, longest first.

    Also their JSON string-escaped forms, which differ only for a token holding quotes, backslashes,
    control or non-ASCII characters. Other encodings or values derived from the token (base64 of it,
    a hash) are not detected. Values shorter than eight characters are not redacted on their own."""
    values: set[str] = set()
    for name, value in auth_headers.items():
        if name.lower() == "authorization" and value:
            values.add(value)
            values.add(value.split(" ", 1)[-1])
    forms: set[str] = {f for v in values for f in (v, _json.dumps(v)[1:-1]) if len(f) >= 8}
    return sorted(forms, key=lambda text: len(text), reverse=True)


def _scrub(text: str, secrets: list[str]) -> str:
    for secret in secrets:
        text = text.replace(secret, _REDACTED)
    return text


def _redacted(response: Any, secrets: list[str]) -> ProviderResponse:
    """*response* with every known credential string replaced in its header names and values and body."""
    body = response.content
    for secret in secrets:
        body = body.replace(secret.encode(), _REDACTED.encode())
    headers = {_scrub(name, secrets): _scrub(value, secrets) for name, value in response.headers.items()}
    return ProviderResponse(response.status_code, headers, body)


def _http_error(exc: Exception, message: str) -> Exception:
    """Rebuild without a request, response, traceback or chain, retaining transport error types."""
    import httpx

    # HTTPStatusError requires both credential-bearing objects, unlike transport exceptions.
    if isinstance(exc, httpx.HTTPStatusError):
        return httpx.HTTPError(message)
    return type(exc)(message)


def _refuse_caller_credentials(provider: str, headers: Optional[Mapping[str, str]]) -> None:
    """Strict sign-ins: the plugin may not bring its own credential, cookie or routing."""
    if owned := sorted(name for name in (headers or {}) if str(name).lower() in _HOST_OWNED_HEADERS):
        raise PermissionError(f"Hermes sets {', '.join(owned)} for {provider} requests; remove it from headers")


def _strict_send_error(provider: str, exc: Exception) -> Exception:
    """What the plugin receives when sending with a strict sign-in failed: did the request leave Hermes?"""
    import httpx

    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
        return ProviderRequestNotSent(f"Could not connect to {provider} ({type(exc).__name__}); the request was not sent")
    # Bytes may have reached the provider, so a non-idempotent request (an upload, a paid job) is not retried.
    return RuntimeError(f"The {provider} request failed ({type(exc).__name__}) after it may have reached the "
                        "provider; Hermes did not retry it")


def _can_resend(files: Any) -> bool:
    """Whether every upload in *files* can be read again; a consumed stream would be resent empty."""
    for value in (files.values() if isinstance(files, Mapping) else [value for _name, value in files or ()]):
        content = value[1] if isinstance(value, tuple) else value
        if not isinstance(content, (str, bytes)) and not (hasattr(content, "seekable") and content.seekable()):
            return False
    return True


def declared_auth_providers(manifest: Mapping[str, Any]) -> list[str]:
    """``requires_auth`` from a manifest dict: the providers whose sign-in the plugin uses."""
    raw = (manifest or {}).get("requires_auth")
    return [str(p).strip() for p in raw if str(p).strip()] if isinstance(raw, list) else []


def requires_auth_notice(manifest: Mapping[str, Any]) -> str:
    """One line for install/show surfaces; empty when the plugin declares no sign-in use."""
    from hermes_cli.plugin_oauth import oauth_notice

    providers = declared_auth_providers(manifest)
    sign_in = (f"Uses your sign-in for: {', '.join(providers)} (Hermes sends the requests; "
               "the plugin is not handed the token)") if providers else ""
    return "; ".join(part for part in (sign_in, oauth_notice(manifest)) if part)


def _declared_providers(plugin_dir: Path) -> list[str]:
    from pm.plugin_declarations import native_manifest_file, read_native_manifest

    manifest = native_manifest_file(plugin_dir)
    return declared_auth_providers(read_native_manifest(manifest)) if manifest else []


def credentialed_provider_request(
    provider: str, method: str, url: str, *, json: Any = None,
    data: Optional[Mapping[str, str]] = None, files: Any = None,
    headers: Optional[Mapping[str, str]] = None, timeout: float = 30.0,
) -> ProviderResponse:
    """Send ``method url`` with the user's *provider* sign-in attached by Hermes.

    *provider* is a Hermes sign-in (listed under ``requires_auth``) or an ``id`` the calling plugin
    declares under ``oauth:`` (:mod:`hermes_cli.plugin_oauth`); the plugin's own entry wins.
    Refuses (``PermissionError``) a caller outside an installed plugin, a plugin whose ``plugin.yaml``
    does not list *provider* under ``requires_auth``, and any origin outside the provider's
    allowlist; raises :class:`ProviderNotSignedIn` when this profile has no sign-in. Redirects are
    returned as-is, never followed; a plaintext loopback request ignores environment proxies. The
    exact credential Hermes attached is redacted from the returned headers and body and from the
    message of a request error. A failed Nous refresh is reported by type or known code.
    Hermes's own resolver errors (not signed in, re-login required) are its own text.

    The body is ``json=`` or a multipart form (``data=`` fields, then ``files=`` in httpx's format),
    never both. For ``xai-oauth`` a failure before the request leaves Hermes raises
    :class:`ProviderRequestNotSent`; a failure after it may have reached the provider raises
    ``RuntimeError`` and is never retried.
    """
    plugin_dir = _calling_plugin_dir()
    if plugin_dir is None:
        raise PermissionError("credentialed_provider_request must be called from an installed plugin's code")
    return plugin_provider_request(plugin_dir, provider, method, url, json=json, data=data, files=files,
                                   headers=headers, timeout=timeout)


def plugin_provider_request(
    plugin_dir: Path, provider: str, method: str, url: str, *, json: Any = None, content: Optional[bytes] = None,
    data: Optional[Mapping[str, str]] = None, files: Any = None,
    headers: Optional[Mapping[str, str]] = None, timeout: float = 30.0,
) -> ProviderResponse:
    """:func:`credentialed_provider_request` for the plugin installed at *plugin_dir*, which the caller
    identified itself (the SDK binds it at activation)."""
    from hermes_cli.plugin_oauth import _plugin_oauth_spec

    if (json is not None or content is not None) and (data is not None or files is not None):
        raise ValueError("Pass json= or a multipart body (data=/files=), not both")
    _refuse_unsafe_transport(provider, url)
    # The plugin's own oauth: entry first, so a core provider added later under the same id cannot take it over.
    signer = _plugin_oauth_spec(plugin_dir, provider)
    if signer is None:
        core = _PROVIDERS.get(provider)
        if core is None:
            raise ValueError(f"No signed-in requests for provider {provider!r} (supported: {', '.join(_PROVIDERS)}, "
                             "or an id the plugin declares under oauth: in plugin.yaml)")
        if provider not in _declared_providers(plugin_dir):
            raise PermissionError(
                f"Plugin '{plugin_dir.name}' must declare `requires_auth: [{provider}]` in plugin.yaml")
        core_origins, core_resolve = core
        try:  # reads the auth store: its frames hold the stored tokens
            signer = _Signer(core_origins(), core_resolve, strict=provider in _STRICT_PROVIDERS)
        except (RuntimeError, OSError, ValueError, LookupError, TypeError) as exc:
            raise _detached(exc) from None
    return _send_signed(provider, signer, method, url, json=json, content=content, data=data, files=files,
                        headers=headers, timeout=timeout)


@dataclass(frozen=True)
class _Signer:
    """The origins a sign-in may reach and how Hermes attaches it. ``resolve(url)`` returns the auth headers
    and the credential's base URL; ``renew(url, rejected)``, for grants Hermes can refresh, does the same
    after the API answered 401 to the bearer *rejected*. *strict* is the ``_STRICT_PROVIDERS`` contract."""

    origins: frozenset
    resolve: Callable[[str], tuple[dict[str, str], str]]
    renew: Optional[Callable[[str, str], tuple[dict[str, str], str]]] = None
    strict: bool = False


def _attach(request: Any, provider: str, signer: _Signer, url: str, rejected: Optional[str]) -> list[str] | BaseException:
    """Put the credential on *request* and return its redaction strings, or the refusal to raise instead."""
    import httpx

    try:
        if rejected is not None and signer.renew is not None:
            auth_headers, credential_base = signer.renew(url, rejected)
        else:
            auth_headers, credential_base = signer.resolve(url)
    except ProviderNotSignedIn as exc:
        return _detached(exc)
    except Exception as exc:  # health: allow BLE001 -- strict reports any type; otherwise unlisted types re-raise
        if signer.strict:
            return ProviderRequestNotSent(
                f"Resolving the {provider} sign-in failed ({type(exc).__name__}); the request was not sent")
        if isinstance(exc, (RuntimeError, OSError, ValueError, LookupError, TypeError)):
            return _detached(exc)
        if not isinstance(exc, httpx.HTTPError):
            raise
        # A resolver's own refresh POST failed. Its request holds the refresh token and its text may
        # quote the token endpoint's reply, before Hermes knows what to redact: keep only the type.
        return _http_error(exc, f"Refreshing the {provider} sign-in failed ({type(exc).__name__})")
    if url_origin(credential_base) not in signer.origins:
        # A pooled gateway key belongs to its own host only (#121486).
        return PermissionError(f"This profile's {provider} credential routes to a custom endpoint; refusing")
    for name in auth_headers:
        request.headers.pop(name, None)
    request.headers.update(auth_headers)
    return _credential_strings(auth_headers)


def _send_signed(
    provider: str, signer: _Signer, method: str, url: str, *, json: Any = None, content: Optional[bytes] = None,
    data: Optional[Mapping[str, str]] = None, files: Any = None,
    headers: Optional[Mapping[str, str]] = None, timeout: float = 30.0,
) -> ProviderResponse:
    """Send ``method url`` with *signer*'s credential, after the transport and origin checks. A 401 to a
    renewable grant is sent once more with the renewed bearer; every credential sent is redacted."""
    _refuse_unsafe_transport(provider, url)
    if url_origin(url) not in signer.origins:
        raise PermissionError(f"Refusing to send the {provider} sign-in to {url_origin(url)[1] or url!r}")
    if signer.strict:
        _refuse_caller_credentials(provider, headers)
    import httpx

    # Raise outside the frame that held the signed request and redaction strings.
    plaintext = urlsplit(url).scheme.lower() == "http"
    with httpx.Client(timeout=timeout, follow_redirects=False, trust_env=not plaintext) as client:
        result = _send_attempts(client, provider, signer, method, url, json, content, headers, data, files)
    if isinstance(result, BaseException):
        raise result
    return result


def _send_attempts(client: Any, provider: str, signer: _Signer, method: str, url: str, payload: Any,
                   content: Optional[bytes], headers: Optional[Mapping[str, str]],
                   data: Optional[Mapping[str, str]] = None, files: Any = None) -> ProviderResponse | BaseException:
    import httpx

    secrets: list[str] = []
    rejected: Optional[str] = None
    while True:
        request = client.build_request(method, url, json=payload, content=content, data=data, files=files,
                                       headers=dict(headers or {}))
        attached = _attach(request, provider, signer, url, rejected)
        if isinstance(attached, BaseException):
            return attached
        secrets = sorted({*secrets, *attached}, key=lambda secret: -len(secret))
        try:
            response = client.send(request)
        except Exception as exc:  # health: allow BLE001 -- strict reports any type; otherwise only HTTPError is mapped
            if signer.strict:
                return _strict_send_error(provider, exc)
            if not isinstance(exc, httpx.HTTPError):
                raise
            return _http_error(exc, _scrub(str(exc), secrets))
        if response.status_code != 401 or signer.renew is None or rejected is not None or not _can_resend(files):
            return _redacted(response, secrets)
        rejected = request.headers.get("Authorization", "").removeprefix("Bearer ")


__all__ = [
    "ProviderNotSignedIn", "ProviderRequestNotSent", "ProviderResponse", "credentialed_provider_request",
    "declared_auth_providers", "plugin_provider_request", "provider_request_capabilities", "requires_auth_notice",
]
