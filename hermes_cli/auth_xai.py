"""xAI Grok OAuth: token store, discovery, refresh, device-code login.

Split out of ``hermes_cli/auth.py``; origin helpers are imported lazily per function so
``hermes_cli.auth.<helper>`` patches still intercept and no cycle forms.
"""

from __future__ import annotations

import logging
import base64
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, TYPE_CHECKING
from urllib.parse import urlparse
from hermes_cli.auth_codex import _load_auth_store_maybe_locked, _refresh_payload_access_token
from hermes_cli.auth_constants import (
    AUTH_LOCK_TIMEOUT_SECONDS, AuthError, DEFAULT_XAI_API_BASE_URL, DEFAULT_XAI_GROK_CLIENT_VERSION,
    DEFAULT_XAI_OAUTH_BASE_URL, DEVICE_CODE_GRANT_TYPE, XAI_ACCESS_TOKEN_REFRESH_SKEW_SECONDS,
    XAI_GROK_PROXY_HOST, XAI_OAUTH_CLIENT_ID, XAI_OAUTH_DEVICE_CODE_URL, XAI_OAUTH_DISCOVERY_URL,
    XAI_OAUTH_SCOPE, _FORM_JSON_HEADERS, _xai_err, httpx,
)
from utils import env_float

if TYPE_CHECKING:  # annotation-only; the runtime import would be a cycle
    from hermes_cli.auth import ProviderConfig
logger = logging.getLogger("hermes_cli.auth")

_RELOGIN = "Re-authenticate with `hermes model`."


def _clean(value: Any) -> str:
    return str(value or "").strip()


def _token_pair(tokens: Any) -> tuple[str, str]:
    """``(access_token, refresh_token)`` stripped; empty strings when *tokens* is not a dict."""
    if not isinstance(tokens, dict):
        return "", ""
    return _clean(tokens.get("access_token")), _clean(tokens.get("refresh_token"))


class _XaiGrantSource(NamedTuple):
    root: Optional[Path] = None
    pool_index: Optional[int] = None


def _xai_oauth_pool_state(
    auth_store: dict[str, Any], state: Optional[dict[str, Any]],
) -> tuple[Optional[dict[str, Any]], Optional[int]]:
    """Return state filled from the exact eligible pool row, if any."""
    from agent.credential_pool import STATUS_DEAD  # health: allow PLC0415 -- credential_pool imports hermes_cli.auth at module top
    from hermes_cli.auth_oauth_grants import _pool_rows

    _, entries = _pool_rows(auth_store, "xai-oauth")
    for index, entry in enumerate(entries):
        access_token, refresh_token = _token_pair(entry)
        if not access_token or not refresh_token:
            continue
        # Raw-store fallback must not resurrect a grant the pool marked terminally dead;
        # exhausted and other nonterminal rows keep their existing behavior.
        if entry.get("last_status") == STATUS_DEAD:
            continue
        merged = dict(state or {})
        merged["tokens"] = {
            "access_token": access_token, "refresh_token": refresh_token,
            "token_type": str(entry.get("token_type") or "Bearer"),
        }
        if entry.get("last_refresh"):
            merged["last_refresh"] = entry.get("last_refresh")
        merged.setdefault("auth_mode", "oauth_pkce")
        return merged, index

    return state, None


def _xai_oauth_state_has_usable_tokens(state: Optional[dict[str, Any]]) -> bool:
    return isinstance(state, dict) and all(_token_pair(state.get("tokens")))


def _read_xai_grant(
    *, lock: bool, locked_root: Optional[Path] = None,
) -> tuple[dict[str, Any], _XaiGrantSource]:
    from hermes_cli.auth import _global_auth_file_path, _load_auth_store, _load_global_auth_store, _provider_state_in

    local = _load_auth_store_maybe_locked(lock)
    state = _provider_state_in(local, "xai-oauth")
    source = _XaiGrantSource()
    if not _xai_oauth_state_has_usable_tokens(state):
        root = locked_root or _global_auth_file_path()
        root_store = _load_auth_store(locked_root) if locked_root is not None else _load_global_auth_store()
        root_state = _provider_state_in(root_store, "xai-oauth")
        if state is None and root is not None and _xai_oauth_state_has_usable_tokens(root_state):
            state, source = root_state, _XaiGrantSource(root)
        else:
            state, index = _xai_oauth_pool_state(local, state)
            if index is not None:
                source = _XaiGrantSource(pool_index=index)
            elif root is not None:
                root_index = None
                if not _xai_oauth_state_has_usable_tokens(root_state):
                    root_state, root_index = _xai_oauth_pool_state(root_store, root_state)
                if _xai_oauth_state_has_usable_tokens(root_state):
                    state, source = root_state, _XaiGrantSource(root, root_index)
    if not state:
        raise _xai_err(
            "No xAI OAuth credentials stored. Select xAI Grok OAuth (SuperGrok / Premium+) in `hermes model`.",
            "xai_auth_missing", relogin=True,
        )
    tokens = state.get("tokens")
    if not isinstance(tokens, dict):
        raise _xai_err(f"xAI OAuth state is missing tokens. {_RELOGIN}", "xai_auth_invalid_shape", relogin=True)
    access_token, refresh_token = _token_pair(tokens)
    for value, field in ((access_token, "access_token"), (refresh_token, "refresh_token")):
        if not value:
            raise _xai_err(
                f"xAI OAuth state is missing {field}. {_RELOGIN}", f"xai_auth_missing_{field}", relogin=True,
            )
    return {
        "tokens": tokens, "last_refresh": state.get("last_refresh"),
        "discovery": state.get("discovery") or {}, "redirect_uri": state.get("redirect_uri"),
    }, source


def _read_xai_oauth_tokens(*, _lock: bool = True) -> dict[str, Any]:
    return _read_xai_grant(lock=_lock)[0]


def _write_through_xai_oauth_to_global_root(state: dict[str, Any]) -> None:
    """Best-effort persist of a rotated xAI grant into the global-root auth.json.

    xAI rotates refresh_token on every refresh, so a profile that refreshed a root-resolved grant
    must write the chain back to root. Touches only root ``providers.xai-oauth``; swallows all
    errors (root-stale is better than breaking the profile's own save).
    """
    from hermes_cli.auth import _global_auth_file_path, _persist_provider_state_to_store
    global_path = _global_auth_file_path()
    if global_path is None:  # classic mode (profile == root); the profile save already hit root
        return
    # Seat belt: under pytest never write the real ~/.hermes/auth.json (mirrors the read-side guard
    # in _load_global_auth_store). Uses raw HOME, not Path.home(), which fixtures may monkeypatch.
    real_home_env = os.environ.get("HOME", "") if os.environ.get("PYTEST_CURRENT_TEST") else ""
    if real_home_env:
        real_root = Path(real_home_env) / ".hermes" / "auth.json"
        try:
            if global_path.resolve(strict=False) == real_root.resolve(strict=False):
                return
        except Exception:
            return
    try:
        _persist_provider_state_to_store("xai-oauth", state, global_path, set_active=False)
    except Exception as exc:  # pragma: no cover - best effort
        logger.debug("xAI OAuth: write-through to global root failed: %s", exc)


def _save_xai_oauth_tokens(
    tokens: dict[str, Any], *, discovery: Optional[dict[str, Any]] = None, redirect_uri: str = "",
    last_refresh: Optional[str] = None, auth_mode: str = "oauth_device_code",
    set_active: bool = True,
) -> None:
    """Persist xAI OAuth tokens; *set_active* also promotes ``xai-oauth`` to ``active_provider``.

    Pass ``set_active=False`` for side-tool bootstrap (TTS/setup, tools config, dashboard, refresh)
    so inference routing is unchanged.
    """
    from hermes_cli.auth import _auth_store_lock, _global_auth_file_path, _load_auth_store, _load_provider_state_with_source, _same_path, _save_auth_store, _store_provider_state, _utc_now_z, _write_through_xai_oauth_to_global_root
    if last_refresh is None:
        last_refresh = _utc_now_z()
    with _auth_store_lock():
        auth_store = _load_auth_store()
        # A profile lacking its own xai-oauth block reads root's grant via fallback; refreshing it
        # must write the rotated chain back to root or root keeps a revoked refresh token. Decide by
        # where the grant was resolved FROM (key presence lies: _store_provider_state creates it).
        state, source_path = _load_provider_state_with_source(auth_store, "xai-oauth")
        state = state if state is not None else {}
        state.update(tokens=tokens, last_refresh=last_refresh, auth_mode=auth_mode)
        if discovery:
            state["discovery"] = discovery
        if redirect_uri:
            state["redirect_uri"] = redirect_uri
        global_root = _global_auth_file_path()
        if source_path is not None and global_root is not None and _same_path(source_path, global_root):
            # Root-only write-back: a profile copy would shadow root and disable write-through.
            _write_through_xai_oauth_to_global_root(state)
        else:
            _store_provider_state(auth_store, "xai-oauth", state, set_active=set_active)
            _save_auth_store(auth_store)


def _xai_jwt_exp(access_token: Any) -> Optional[float]:
    """``exp`` claim of a JWT-shaped access token, or None when absent/undecodable."""
    if not isinstance(access_token, str) or "." not in access_token:
        return None
    try:
        parts = access_token.split(".")
        if len(parts) < 2:
            return None
        payload_b64 = parts[1] + "=" * (-len(parts[1]) % 4)
        exp = json.loads(base64.urlsafe_b64decode(payload_b64.encode("ascii")).decode("utf-8")).get("exp")
        return float(exp) if isinstance(exp, (int, float)) else None
    except Exception:
        return None


def _xai_access_token_is_expiring(access_token: str, skew_seconds: int = 0) -> bool:
    exp = _xai_jwt_exp(access_token)
    return exp is not None and exp <= time.time() + max(0, int(skew_seconds))


def _xai_proactive_refresh_skew_seconds(access_token: str) -> int:
    """Proactive-refresh lead time before JWT ``exp``.

    Device-code logins often return ~15-minute JWTs; the full hour-long skew would refresh on every
    resolution, burning single-use refresh tokens and racing callers into ``invalid_grant``.
    """
    max_skew = XAI_ACCESS_TOKEN_REFRESH_SKEW_SECONDS
    exp = _xai_jwt_exp(access_token)
    if exp is None:
        return max_skew
    remaining = exp - time.time()
    return min(120, max_skew) if 0 < remaining <= 45 * 60 else max_skew


def _is_xai_origin_host(host: str) -> bool:
    """``x.ai`` is the bare apex, so an exact match or any ``.x.ai`` suffix is accepted."""
    return host == "x.ai" or host.endswith(".x.ai")


def _xai_url_problem(url: Any, *, allow_grok_proxy: bool = False) -> tuple[Optional[str], str]:
    """``(problem, host)`` — problem is ``"malformed"``, ``"authority"``, ``"scheme"``, ``"host"``,
    ``"port"``, ``"origin"`` or None when *url* is HTTPS on x.ai (or ``cli-chat-proxy.grok.com``
    when *allow_grok_proxy* is True). Only ``"origin"``/``"port"`` report a host; every other
    diagnostic stays URL-free, since a string that fails to parse as a URL can still hold a password."""
    if not isinstance(url, str):  # auth.json is hand-editable: a cached endpoint can be any JSON value
        return "malformed", ""
    try:
        parsed = urlparse(url)
        hostname = parsed.hostname
        port = parsed.port  # a non-numeric or out-of-range port only raises when read
    except ValueError:  # e.g. an unclosed IPv6 bracket after ``user:pass@``, or ``https://x.ai:abc``
        return "malformed", ""
    # HTTP clients disagree on where a backslash or userinfo ends the authority (Requests sends
    # ``https://evil\\@api.x.ai`` to ``evil``), so an ambiguous authority is never on-origin. Checked
    # first so no diagnostic echoes a URL whose userinfo can be a credential.
    if "\\" in url or "@" in parsed.netloc:
        return "authority", ""
    host = (hostname or "").lower()
    if parsed.scheme != "https":
        return "scheme", host
    if not host:
        return "host", host
    if allow_grok_proxy and host == XAI_GROK_PROXY_HOST:
        if port not in (None, 443):
            return "port", host
        return None, host
    if not _is_xai_origin_host(host):
        return "origin", host
    return None, host


def _xai_validate_oauth_endpoint(url: str, *, field: str) -> str:
    """Refuse a discovery endpoint that isn't HTTPS on the xAI origin.

    Discovery is cached in auth.json, so one MITM at login could plant a ``token_endpoint`` that
    receives the refresh_token forever; pinning scheme + host (RFC 8414 §2) removes that.
    """
    problem, host = _xai_url_problem(url)
    if problem is None:
        return url
    message = {
        "authority": (
            f"xAI OIDC discovery {field} has userinfo or a backslash in its authority, so it is "
            f"not on the xAI origin; re-authenticate with `hermes model` to re-fetch."
        ),
        "malformed": f"xAI OIDC discovery {field} is not a valid URL.",
        "scheme": f"xAI OIDC discovery returned a non-HTTPS {field}.",
        "host": f"xAI OIDC discovery {field} is missing a hostname.",
        "origin": (
            f"xAI OIDC discovery {field} host {host!r} is not on the xAI origin "
            f"(expected x.ai or a *.x.ai subdomain). Refusing to use a cached "
            f"endpoint that may have been substituted by a MITM during initial "
            f"discovery; re-authenticate with `hermes model` to re-fetch."
        ),
    }[problem]
    raise _xai_err(message, "xai_discovery_invalid")


# Only the origin warning names the target, as scheme + host: its authority parsed cleanly with no
# userinfo, and the path or query can still carry a secret (``?api_key=``).
_XAI_BASE_URL_REJECTIONS = {
    "malformed": "Ignoring malformed xAI base_url override; using %(fallback)s instead.",
    "authority": ("Refusing xAI base_url override with userinfo or a backslash in its authority "
                  "(the xai-oauth bearer could reach another host); falling back to %(fallback)s."),
    "scheme": ("Refusing non-HTTPS xAI base_url override (xai-oauth bearer would "
               "be sent in cleartext); falling back to %(fallback)s."),
    "host": "Ignoring xAI base_url override with no hostname; using %(fallback)s instead.",
    "port": ("Refusing xAI base_url override https://%(host)s with non-443 port; "
             "falling back to %(fallback)s."),
    "origin": ("Refusing xAI base_url override https://%(host)s — not on the xAI origin "
               "(expected %(expected)s). The xai-oauth bearer is only valid against xAI's "
               "API; sending it elsewhere would leak the credential. Falling back to %(fallback)s."),
}


def _xai_validate_inference_base_url(
    value: str, *, fallback: str, allow_grok_proxy: bool = True,
) -> str:
    """Pin the xAI base_url to ``*.x.ai`` (plus ``cli-chat-proxy.grok.com`` when *allow_grok_proxy*
    is True); warn and use *fallback* on rejection.

    Warn-not-raise: a bad env var must not deadlock auth, but the bearer must never leak elsewhere.
    """
    candidate = (value or "").strip().rstrip("/")
    if not candidate:
        return fallback
    problem, host = _xai_url_problem(candidate, allow_grok_proxy=allow_grok_proxy)
    if problem is None:
        return candidate
    expected = "x.ai, a *.x.ai subdomain, or cli-chat-proxy.grok.com" if allow_grok_proxy else "x.ai or a *.x.ai subdomain"
    logger.warning(_XAI_BASE_URL_REJECTIONS[problem], {"host": host, "fallback": fallback, "expected": expected})
    return fallback


# Headers required by xAI's Grok Build proxy (cli-chat-proxy.grok.com); without them the proxy
# rejects requests with HTTP 426.
XAI_GROK_PROXY_REQUIRED_HEADERS: dict[str, str] = {
    "X-XAI-Token-Auth": "xai-grok-cli",
    "x-authenticateresponse": "authenticate-response",
    "x-grok-client-mode": "headless",
    "x-grok-client-version": DEFAULT_XAI_GROK_CLIENT_VERSION,
    "x-grok-client-identifier": "grok-shell",
}


def _is_xai_grok_proxy_url(base_url: Any) -> bool:
    """True only for exact HTTPS ``cli-chat-proxy.grok.com`` (no userinfo, no non-443 port)."""
    problem, host = _xai_url_problem(base_url, allow_grok_proxy=True)
    return problem is None and host == XAI_GROK_PROXY_HOST


def _configured_xai_grok_client_version() -> str:
    """Read configured ``x-grok-client-version`` from ``model.extra_headers`` / ``model.default_headers``."""
    try:
        from hermes_cli.config import cfg_get, load_config
        cfg = load_config()
        for key in ("extra_headers", "default_headers"):
            hdrs = cfg_get(cfg, "model", key)
            if isinstance(hdrs, dict):
                for k, v in hdrs.items():
                    if str(k).lower() == "x-grok-client-version" and v is not None and (val := str(v).strip()):
                        return val
    except Exception:
        logger.debug("xAI Grok client-version config lookup skipped", exc_info=True)
    return ""


def xai_grok_proxy_headers_for(base_url: str) -> dict[str, str]:
    """Return required Grok Build proxy headers when *base_url* targets ``cli-chat-proxy.grok.com``."""
    if not _is_xai_grok_proxy_url(base_url):
        return {}
    headers = dict(XAI_GROK_PROXY_REQUIRED_HEADERS)
    if configured_version := _configured_xai_grok_client_version():
        headers["x-grok-client-version"] = configured_version
    return headers


def apply_xai_grok_proxy_headers(client_kwargs: dict[str, Any], *, base_url: str = "") -> None:
    """Add missing Grok Build proxy headers when targeting ``cli-chat-proxy.grok.com``.

    Add-only (case-insensitive): caller- and user-supplied headers (such as a newer
    ``x-grok-client-version`` via ``model.default_headers``) always win.
    """
    required = xai_grok_proxy_headers_for(base_url or str(client_kwargs.get("base_url") or ""))
    if not required:
        return
    existing = dict(client_kwargs.get("default_headers") or {})
    existing_lower = {str(k).lower() for k in existing}
    for key, value in required.items():
        if key.lower() not in existing_lower:
            existing[key] = value
    client_kwargs["default_headers"] = existing


def _xai_oauth_discovery(timeout_seconds: float = 15.0) -> dict[str, str]:
    try:
        response = httpx.get(XAI_OAUTH_DISCOVERY_URL, headers={"Accept": "application/json"}, timeout=timeout_seconds)
    except Exception as exc:
        raise _xai_err(f"xAI OIDC discovery failed: {exc}", "xai_discovery_failed") from exc
    if response.status_code != 200:
        raise _xai_err(f"xAI OIDC discovery returned status {response.status_code}.", "xai_discovery_failed")
    try:
        payload = response.json()
    except Exception as exc:
        raise _xai_err(f"xAI OIDC discovery returned invalid JSON: {exc}", "xai_discovery_invalid_json") from exc
    if not isinstance(payload, dict):
        raise _xai_err("xAI OIDC discovery response was not a JSON object.", "xai_discovery_incomplete")
    endpoints = {k: _clean(payload.get(k)) for k in ("authorization_endpoint", "token_endpoint")}
    if not all(endpoints.values()):
        raise _xai_err("xAI OIDC discovery response was missing required endpoints.", "xai_discovery_incomplete")
    for field, url in endpoints.items():
        _xai_validate_oauth_endpoint(url, field=field)
    return endpoints


def _xai_is_retired_token_endpoint(endpoint: str) -> bool:
    """True for the pre-OIDC ``https://auth.x.ai/oauth/token``; *endpoint* must already parse."""
    parsed = urlparse(endpoint)
    return (
        parsed.scheme == "https" and parsed.netloc.lower() in {"auth.x.ai", "auth.x.ai:443"}
        and parsed.path in {"/oauth/token", "/oauth/token/"}
        and not (parsed.params or parsed.query or parsed.fragment)
    )


def _xai_resolve_token_endpoint(token_endpoint: Any, timeout_seconds: float) -> str:
    """Validated token endpoint; a missing, malformed or retired cached value is re-discovered.

    Older auth.json files cache ``https://auth.x.ai/oauth/token``, which now answers every refresh
    with a Cloudflare HTML 403; trusting it would strand the login until a manual re-auth. A cached
    value that isn't a parseable URL string (hand edit, bad port) carries no origin to refuse, so it
    is replaced the same way instead of crashing the refresh; an off-origin value is still refused.
    """
    from hermes_cli.auth import _xai_oauth_discovery
    endpoint = token_endpoint.strip() if isinstance(token_endpoint, str) else ""
    if not endpoint or _xai_url_problem(endpoint)[0] == "malformed" or _xai_is_retired_token_endpoint(endpoint):
        endpoint = _xai_oauth_discovery(timeout_seconds)["token_endpoint"]
    return _xai_validate_oauth_endpoint(endpoint, field="token_endpoint")


def _xai_tokens_from_payload(payload: dict[str, Any], access_token: str, fallback_refresh: str) -> dict[str, Any]:
    """Token block persisted for xAI OAuth; falls back to *fallback_refresh* when none is rotated in."""
    return {
        "access_token": access_token,
        "refresh_token": str(payload.get("refresh_token") or fallback_refresh).strip(),
        "id_token": _clean(payload.get("id_token")), "expires_in": payload.get("expires_in"),
        "token_type": _clean(payload.get("token_type") or "Bearer") or "Bearer",
    }


def refresh_xai_oauth_pure(
    access_token: str, refresh_token: str, *, token_endpoint: str = "",
    timeout_seconds: float = 20.0,
) -> dict[str, Any]:
    from hermes_cli.auth import _nonempty_str, _utc_now_z
    del access_token
    if not _nonempty_str(refresh_token):
        raise _xai_err(
            f"xAI OAuth is missing refresh_token. {_RELOGIN}", "xai_auth_missing_refresh_token", relogin=True,
        )
    # Re-validate cached endpoints: an old/hand-edited auth.json may carry a non-xAI token_endpoint
    # that would otherwise receive every future refresh_token.
    endpoint = _xai_resolve_token_endpoint(token_endpoint, timeout_seconds)
    timeout = httpx.Timeout(max(5.0, float(timeout_seconds)))
    with httpx.Client(timeout=timeout, headers={"Accept": "application/json"}) as client:
        response = client.post(
            endpoint, headers={"Content-Type": "application/x-www-form-urlencoded"},
            data={"grant_type": "refresh_token", "client_id": XAI_OAUTH_CLIENT_ID, "refresh_token": refresh_token},
        )
    if response.status_code != 200:
        detail = response.text.strip()
        suffix = f" Response: {detail}" if detail else ""
        # 403 is almost always a tier/entitlement gate; re-login won't fix it, so use a separate
        # code and format_auth_error skips the re-authenticate hint.
        # ``403`` from xAI's token endpoint is almost always a tier / entitlement gate (the OAuth grant
        # exists but the account isn't on the allowlist for API access). Re-running ``hermes model`` won't
        # fix that — surface a separate error code so ``format_auth_error`` doesn't append a misleading
        # re-authenticate hint, and point users at the ``XAI_API_KEY`` fallback. See #26847.
        if response.status_code == 403:
            raise _xai_err(
                "xAI token refresh failed with HTTP 403." + suffix
                + " This OAuth account is not authorized for xAI API"
                  " access — xAI may be restricting API/OAuth use to"
                  " specific SuperGrok tiers despite the in-app"
                  " subscription being active. Re-logging in won't"
                  " change that; set ``XAI_API_KEY`` and switch to"
                  " ``provider: xai`` (API-key path) if available, or"
                  " upgrade your subscription at https://x.ai/grok.",
                "xai_oauth_tier_denied", relogin=False,
            )
        raise _xai_err(
            "xAI token refresh failed." + suffix, "xai_refresh_failed", relogin=response.status_code in {400, 401},
        )
    payload, refreshed_access = _refresh_payload_access_token(
        response, provider="xai-oauth",
        invalid_json=("xAI token refresh returned invalid JSON: {exc}", "xai_refresh_invalid_json"),
        invalid_json_relogin=False, strict_str=False,
        invalid_response=("xAI token refresh response was not a JSON object.", "xai_refresh_invalid_response"),
        missing_access=("xAI token refresh response was missing access_token.", "xai_refresh_missing_access_token"),
    )
    return {**_xai_tokens_from_payload(payload, refreshed_access, refresh_token), "last_refresh": _utc_now_z()}


def _refresh_xai_oauth_tokens(
    tokens: dict[str, Any], *, token_endpoint: str, redirect_uri: str = "", timeout_seconds: float,
    source_path: Optional[Path] = None, pool_index: Optional[int] = None,
) -> dict[str, Any]:
    # Keep the stored auth_mode (legacy logins may carry ``oauth_pkce``): refresh must not relabel it.
    from hermes_cli.auth import _load_auth_store, _load_provider_state, refresh_xai_oauth_pure
    refreshed = refresh_xai_oauth_pure(
        _clean(tokens.get("access_token")), _clean(tokens.get("refresh_token")),
        token_endpoint=token_endpoint, timeout_seconds=timeout_seconds,
    )
    updated_tokens = dict(tokens)
    updated_tokens["access_token"] = refreshed["access_token"]
    updated_tokens["refresh_token"] = refreshed["refresh_token"]
    if refreshed.get("id_token"):
        updated_tokens["id_token"] = refreshed["id_token"]
    if refreshed.get("expires_in") is not None:
        updated_tokens["expires_in"] = refreshed["expires_in"]
    if refreshed.get("token_type"):
        updated_tokens["token_type"] = refreshed["token_type"]
    if source_path is not None:
        _write_xai_grant(source_path, pool_index, tokens, rotation=updated_tokens,
                         last_refresh=refreshed["last_refresh"], token_endpoint=token_endpoint,
                         redirect_uri=redirect_uri)
        return updated_tokens
    try:
        state = _load_provider_state(_load_auth_store(), "xai-oauth") or {}
        auth_mode = str(state.get("auth_mode") or "oauth_device_code")
    except (AuthError, OSError, ValueError):
        auth_mode = "oauth_device_code"
    # set_active=False: side tools (TTS) refresh xAI tokens while chat routes elsewhere.
    _save_xai_oauth_tokens(
        updated_tokens, discovery={"token_endpoint": token_endpoint}, redirect_uri=redirect_uri,
        last_refresh=refreshed["last_refresh"], auth_mode=auth_mode, set_active=False,
    )
    return updated_tokens


def _write_xai_grant(
    path: Path, pool_index: Optional[int], observed: dict[str, Any], *,
    rotation: Optional[dict[str, Any]] = None, last_refresh: Optional[str] = None,
    token_endpoint: Optional[str] = None, redirect_uri: str = "", failure: Optional[AuthError] = None,
) -> None:
    """Update only the grant re-read under the selected store's lock."""
    from agent.credential_pool import STATUS_DEAD, _MARK_OK
    from hermes_cli.auth import (
        _last_auth_error_marker, _load_auth_store, _provider_state_in, _save_auth_store, _store_provider_state,
    )
    from hermes_cli.auth_oauth_grants import _pool_rows, legacy_pool_row_id

    store = _load_auth_store(path)
    _, rows = _pool_rows(store, "xai-oauth")
    if pool_index is None:
        record = _provider_state_in(store, "xai-oauth")
        tokens = record.get("tokens") if isinstance(record, dict) else None
    else:
        record = rows[pool_index] if pool_index < len(rows) else None
        tokens = record
    pair = _token_pair(observed)
    if not isinstance(tokens, dict) or not isinstance(record, dict) or not all(pair) or _token_pair(tokens) != pair:
        raise _xai_err("xAI OAuth credential changed during refresh.", "xai_auth_pool_changed")

    def update(target: dict[str, Any], token_fields: dict[str, Any], *, is_row: bool) -> None:
        if is_row and not target.get("id"):
            target["id"] = legacy_pool_row_id("xai-oauth", target)
        if failure is not None:
            target["last_auth_error"] = _last_auth_error_marker(
                "xai-oauth", failure, reason="runtime_refresh_failure", default_code="xai_refresh_failed",
            )
            if is_row:
                target.update(last_status=STATUS_DEAD, last_status_at=time.time())
            token_fields.pop("access_token", None)
            token_fields.pop("refresh_token", None)
        elif rotation is not None:
            if not is_row:
                token_fields.update(rotation)
            else:
                fields = ("access_token", "refresh_token", "id_token", "token_type", "expires_in")
                token_fields.update({key: rotation[key] for key in fields if key in rotation})
            target["last_refresh"] = last_refresh
            if is_row and target is record:
                target.update(_MARK_OK)
                target.pop("last_auth_error", None)
            if not is_row:
                target["discovery"] = {"token_endpoint": token_endpoint}
                if redirect_uri:
                    target["redirect_uri"] = redirect_uri

    update(record, tokens, is_row=pool_index is not None)
    # Legacy pool rows can be aliases of the same singleton grant. Update only exact matches;
    # a source label alone is not authority to overwrite another account.
    for row in rows:
        if row is not record and isinstance(row, dict) and _token_pair(row) == pair:
            update(row, row, is_row=True)
    if pool_index is None:
        _store_provider_state(store, "xai-oauth", record, set_active=False)
    _save_auth_store(store, target_path=path)


def _quarantine_xai_oauth_tokens(
    exc: AuthError, source_path: Path, pool_index: Optional[int], observed_tokens: dict[str, Any],
) -> None:
    """Best-effort quarantine of the same failed grant, not a different profile's login."""
    try:
        _write_xai_grant(source_path, pool_index, observed_tokens, failure=exc)
    except Exception as save_exc:
        logger.debug("xAI OAuth: failed to persist quarantined state: %s", save_exc)


def _xai_oauth_inference_base_url() -> str:
    """Singleton/refresh inference URL, from the same profile-scoped, ``model.base_url``-aware source as
    pool rows so a token refresh never moves an active route (staging.x.ai, scoped escape hatch)."""
    from hermes_cli.runtime_provider import pool_row_route_override  # runtime_provider imports hermes_cli.auth
    try:
        return pool_row_route_override("xai-oauth", "") or DEFAULT_XAI_OAUTH_BASE_URL
    except Exception:
        logger.debug("xAI OAuth route override lookup failed; using the Grok proxy default", exc_info=True)
        return DEFAULT_XAI_OAUTH_BASE_URL


def resolve_xai_oauth_runtime_credentials(
    *, force_refresh: bool = False, refresh_if_expiring: bool = True,
    refresh_skew_seconds: Optional[int] = None,
) -> dict[str, Any]:
    from agent.credential_pool import _guarded_global_root
    from hermes_cli.auth import _auth_file_path, _auth_store_lock, _is_terminal_xai_oauth_refresh_error, _refresh_xai_oauth_tokens

    def _should_refresh(data: dict[str, Any]) -> bool:
        access_token = _clean(data["tokens"].get("access_token"))
        skew = (
            int(refresh_skew_seconds) if refresh_skew_seconds is not None
            else _xai_proactive_refresh_skew_seconds(access_token)
        )
        return bool(force_refresh) or bool(
            refresh_if_expiring and _xai_access_token_is_expiring(access_token, skew)
        )

    data, observed_source = _read_xai_grant(lock=True)
    tokens = dict(data["tokens"])
    refresh_timeout_seconds = env_float("HERMES_XAI_REFRESH_TIMEOUT_SECONDS", 20)
    if _should_refresh(data):
        observed = _token_pair(tokens)
        timeout = max(float(AUTH_LOCK_TIMEOUT_SECONDS), refresh_timeout_seconds + 5.0)
        with _auth_store_lock(timeout_seconds=timeout), ExitStack() as locks:
            data, source = _read_xai_grant(lock=False)
            if source.root is not None:
                root = _guarded_global_root(source.root)
                if root is None:
                    raise _xai_err("The owning xAI OAuth store is unavailable.", "xai_auth_missing")
                locks.enter_context(_auth_store_lock(timeout_seconds=timeout, target_path=root))
                data, source = _read_xai_grant(lock=False, locked_root=root)
            source_path = source.root or _auth_file_path()
            tokens = dict(data["tokens"])
            # Adopt a peer's still-usable rotation even inside the proactive skew, but not a
            # changed selection or a bearer that is already expired.
            peer_rotated = (source == observed_source and _token_pair(tokens) != observed
                            and not _xai_access_token_is_expiring(_clean(tokens.get("access_token"))))
            if not peer_rotated and _should_refresh(data):
                discovery = data.get("discovery")
                token_endpoint = _xai_resolve_token_endpoint(
                    discovery.get("token_endpoint") if isinstance(discovery, dict) else None, refresh_timeout_seconds,
                )
                try:
                    tokens = _refresh_xai_oauth_tokens(
                        tokens, token_endpoint=token_endpoint, redirect_uri=_clean(data.get("redirect_uri")),
                        timeout_seconds=refresh_timeout_seconds, source_path=source_path, pool_index=source.pool_index,
                    )
                except AuthError as exc:
                    if _is_terminal_xai_oauth_refresh_error(exc):
                        _quarantine_xai_oauth_tokens(exc, source_path, source.pool_index, tokens)
                    raise

    return {
        "provider": "xai-oauth",
        "base_url": _xai_oauth_inference_base_url(),
        "api_key": _clean(tokens.get("access_token")),
        "source": "hermes-auth-store",
        "last_refresh": data.get("last_refresh"),
        # Display only; auth.json may still carry a legacy ``oauth_pkce`` label.
        "auth_mode": "oauth_device_code",
    }


def _login_xai_oauth(args, pconfig: ProviderConfig, *, force_new_login: bool = False) -> None:
    from hermes_cli.auth import _is_remote_session, _offer_existing_oauth_credentials, _print_login_success, _update_config_for_provider, _xai_oauth_device_code_login, resolve_xai_oauth_runtime_credentials, unsuppress_credential_source
    del pconfig

    if not force_new_login and _offer_existing_oauth_credentials(
        "xai-oauth",
        resolve=resolve_xai_oauth_runtime_credentials,
        is_expiring=_xai_access_token_is_expiring,
        display_name="xAI OAuth",
        default_base_url=DEFAULT_XAI_OAUTH_BASE_URL,
    ):
        return

    print()
    print("Signing in to xAI Grok OAuth (SuperGrok / Premium+)...")
    print("(Hermes creates its own local OAuth session)")
    print()

    timeout_seconds = float(getattr(args, "timeout", None) or 20.0)
    open_browser = not getattr(args, "no_browser", False)
    if _is_remote_session():
        open_browser = False

    creds = _xai_oauth_device_code_login(timeout_seconds=timeout_seconds, open_browser=open_browser)
    _save_xai_oauth_tokens(
        creds["tokens"], discovery=creds.get("discovery"),
        redirect_uri=creds.get("redirect_uri", ""), last_refresh=creds.get("last_refresh"),
        auth_mode="oauth_device_code",
    )
    # Explicit re-login re-enables the credential: clear the ``device_code`` suppression marker left
    # by ``hermes auth remove xai-oauth``. Deliberately NOT inside _save_xai_oauth_tokens — the
    # refresh hot path shares that helper and must never mutate suppression state.
    unsuppress_credential_source("xai-oauth", "device_code")
    config_path = _update_config_for_provider("xai-oauth", creds.get("base_url", DEFAULT_XAI_OAUTH_BASE_URL))
    _print_login_success("xai-oauth", config_path, show_auth_state=True)


def _xai_oauth_request_device_code(client: httpx.Client, *, scope: str = XAI_OAUTH_SCOPE) -> dict[str, Any]:
    response = client.post(
        XAI_OAUTH_DEVICE_CODE_URL, headers=_FORM_JSON_HEADERS, data={"client_id": XAI_OAUTH_CLIENT_ID, "scope": scope},
    )
    if response.status_code != 200:
        raise _xai_err(
            f"xAI device-code request failed (HTTP {response.status_code})."
            + (f" Response: {response.text.strip()}" if response.text else ""),
            "device_code_request_failed",
        )
    payload = response.json()
    required = ("device_code", "user_code", "verification_uri", "verification_uri_complete", "expires_in", "interval")
    missing = [key for key in required if key not in payload]
    if missing:
        raise _xai_err(f"xAI device-code response missing fields: {', '.join(missing)}", "device_code_invalid")
    return payload


def _xai_oauth_poll_device_token(
    client: httpx.Client, *, token_endpoint: str, device_code: str, expires_in: int,
    poll_interval: int,
) -> dict[str, Any]:
    from hermes_cli.auth import _poll_device_token_generic
    def _validate(payload: dict[str, Any]) -> None:
        for field_name, article in (("access_token", "an"), ("refresh_token", "a")):
            if not payload.get(field_name):
                raise _xai_err(
                    f"xAI device-code token response did not include {article} {field_name}.",
                    "xai_device_token_invalid",
                )

    def _error(response, error_payload) -> Exception:
        description = error_payload.get("error_description") or error_payload.get("error") or response.text
        err = _xai_err(f"xAI device-code token polling failed: {description}", "xai_device_token_failed")
        err.oauth_error_code = str(error_payload.get("error") or "")  # a declined or expired code is a walk-away
        return err

    return _poll_device_token_generic(
        lambda: client.post(
            token_endpoint, headers=_FORM_JSON_HEADERS,
            data={"grant_type": DEVICE_CODE_GRANT_TYPE, "client_id": XAI_OAUTH_CLIENT_ID, "device_code": device_code},
        ),
        expires_in=int(expires_in),
        poll_interval=max(1, int(poll_interval)),
        validate_success=_validate,
        on_non_json_error=lambda _r: _xai_err(
            "xAI device-code token polling returned a non-JSON error response.", "xai_device_token_failed",
        ),
        on_error=_error,
        on_timeout=lambda: _xai_err("Timed out waiting for xAI device authorization.", "device_code_timeout"),
    )


def _xai_oauth_device_code_login(*, timeout_seconds: float = 20.0, open_browser: bool = True) -> dict[str, Any]:
    from hermes_cli.auth import _can_open_graphical_browser, _is_remote_session, _print_device_code_instructions, _utc_now_z, _xai_oauth_discovery, _xai_oauth_poll_device_token
    discovery = _xai_oauth_discovery(timeout_seconds)
    timeout = httpx.Timeout(max(20.0, timeout_seconds))
    with httpx.Client(timeout=timeout, headers={"Accept": "application/json"}) as client:
        device_data = _xai_oauth_request_device_code(client)
        interval = int(device_data["interval"])
        _print_device_code_instructions(
            str(device_data.get("verification_uri_complete") or device_data["verification_uri"]),
            str(device_data["user_code"]),
            open_browser=open_browser and not _is_remote_session() and _can_open_graphical_browser(),
            swallow_open_errors=True,
        )
        print(f"Waiting for approval (polling every {max(1, interval)}s)...")
        payload = _xai_oauth_poll_device_token(
            client, token_endpoint=discovery["token_endpoint"],
            device_code=str(device_data["device_code"]), expires_in=int(device_data["expires_in"]),
            poll_interval=interval,
        )

    access_token, refresh_token = _token_pair(payload)
    if not access_token or not refresh_token:
        raise _xai_err("xAI device-code token response was missing required tokens.", "xai_device_token_invalid")
    return {
        "tokens": _xai_tokens_from_payload(payload, access_token, refresh_token),
        "discovery": discovery, "redirect_uri": "", "base_url": _xai_oauth_inference_base_url(),
        "last_refresh": _utc_now_z(), "source": "oauth-device-code",
    }


def _dict_get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else None


def has_xai_credentials() -> bool:
    """Cheap probe: True when xAI credentials are *likely* usable.

    Deliberately avoids :func:`resolve_xai_http_credentials` (disk locks, OAuth network
    refresh) — hot-paint callers and ``WebSearchProvider.is_available()`` must not do network
    I/O. Checks, fast-to-slow: ``XAI_API_KEY``; ``providers.xai-oauth.tokens.access_token`` in
    ``auth.json``; any ``credential_pool.xai-oauth`` entry with an ``access_token`` (pool-only
    multi-account grants never write the providers singleton). Returns False on any exception
    so a corrupted auth store can't block other availability scans.
    """
    from agent.secret_scope import get_secret

    if (get_secret("XAI_API_KEY", "") or "").strip():
        return True
    try:
        from hermes_constants import get_hermes_home
        auth_path = get_hermes_home() / "auth.json"
        if not auth_path.exists():
            return False
        store = json.loads(auth_path.read_text(encoding="utf-8-sig"))
        tokens = _dict_get(_dict_get(_dict_get(store, "providers"), "xai-oauth"), "tokens")
        if str(_dict_get(tokens, "access_token") or "").strip():
            return True
        entries = _dict_get(_dict_get(store, "credential_pool"), "xai-oauth")
        return isinstance(entries, list) and any(
            isinstance(e, dict) and str(e.get("access_token", "") or "").strip() for e in entries
        )
    except Exception:
        return False


def _resolve_explicit_xai_api_key() -> str:
    """Read ``XAI_API_KEY`` via ``resolve_provider_secret`` (config → profile scope → env/.env → pool).

    Both the preferred-key and the no-OAuth fallback paths go through here so scope policy
    (incl. failing closed in a multiplexed gateway turn) is never re-implemented per caller.
    """
    from tools.tool_backend_helpers import resolve_provider_secret
    return resolve_provider_secret("XAI_API_KEY", "xai")


def _xai_base_url_override() -> str:
    """``HERMES_XAI_BASE_URL`` then ``XAI_BASE_URL``, stripped; '' when unset."""
    from hermes_cli.config import get_env_value
    return str(get_env_value("HERMES_XAI_BASE_URL") or get_env_value("XAI_BASE_URL") or "").strip().rstrip("/")


def resolve_xai_http_credentials(
    *, force_refresh: bool = False, api_key_hint: Optional[str] = None, prefer_api_key: bool = False,
) -> dict[str, str]:
    """Resolve bearer credentials for direct xAI HTTP endpoints.

    Default order: Hermes-managed xAI OAuth, then ``XAI_API_KEY`` (via ``get_env_value`` so
    ``~/.hermes/.env`` keys count). ``prefer_api_key=True`` inverts that for API-metered
    endpoints where the subscription OAuth bearer authorizes but misbehaves (x_search answers
    without citations, TTS 403s). Both branches honor ``HERMES_XAI_BASE_URL``/``XAI_BASE_URL``
    behind the same origin-pinning validation. ``force_refresh=True`` forces an OAuth refresh;
    pass the rejected bearer as ``api_key_hint`` so a multi-account pool refreshes the issuing
    entry, not whichever its strategy selects first.

    Prefers Hermes-managed xAI OAuth credentials when available, then falls back to ``XAI_API_KEY`` resolved
    via ``hermes_cli.config.get_env_value`` so keys stored in ``~/.hermes/.env`` (the standard Hermes
    location) are honored — not just ones already exported into ``os.environ``. This keeps direct xAI
    endpoints (images, TTS, STT, etc.) aligned with the main runtime auth model and preserves the regression
    contract from PR #17140 / #17163.
    The key is read through :func:`tools.tool_backend_helpers.resolve_provider_secret` so profile secret
    scoping is identical to the fallback branch, and the base URL honors ``HERMES_XAI_BASE_URL`` /
    ``XAI_BASE_URL`` behind the same origin-pinning validation as the OAuth branch. See #87045, #88040.
    """
    import hermes_cli.auth as auth_mod
    if prefer_api_key and (explicit_key := str(_resolve_explicit_xai_api_key() or "").strip()):
        # Origin-pinned so a tampered env override can't exfiltrate the bearer; rejection -> default URL.
        override = _xai_base_url_override()
        base_url = auth_mod._xai_validate_inference_base_url(
            override, fallback=DEFAULT_XAI_API_BASE_URL, allow_grok_proxy=False,
        )
        return {"provider": "xai", "api_key": explicit_key, "base_url": base_url}

    try:
        from agent.credential_pool import load_pool
        pool = load_pool("xai-oauth")
        entry = pool.try_refresh_matching(api_key_hint) if force_refresh else pool.select()
        if force_refresh and entry is None:
            # A rejected refresh may quarantine the issuing entry; continue with
            # the next healthy account rather than resurrecting the stale row.
            entry = pool.select()
        access_token = getattr(entry, "runtime_api_key", None) or getattr(entry, "access_token", "")
        # The stored row URL comes from auth.json: pin it too so a stale or tampered row can't
        # receive the bearer. Direct media/search REST endpoints live on api.x.ai, not the chat proxy.
        raw_entry_url = str(getattr(entry, "runtime_base_url", None) or getattr(entry, "base_url", "") or "")
        if _is_xai_grok_proxy_url(raw_entry_url):
            raw_entry_url = ""
        fallback_base_url = auth_mod._xai_validate_inference_base_url(
            raw_entry_url, fallback=DEFAULT_XAI_API_BASE_URL, allow_grok_proxy=False,
        )
        base_url = auth_mod._xai_validate_inference_base_url(
            _xai_base_url_override(), fallback=fallback_base_url, allow_grok_proxy=False,
        )
        if str(access_token).strip():
            return {"provider": "xai-oauth", "api_key": str(access_token).strip(), "base_url": base_url}
    except Exception:
        pass

    api_key = _resolve_explicit_xai_api_key()
    base_url = auth_mod._xai_validate_inference_base_url(
        _xai_base_url_override(), fallback=DEFAULT_XAI_API_BASE_URL, allow_grok_proxy=False,
    )
    return {"provider": "xai", "api_key": api_key, "base_url": base_url}
