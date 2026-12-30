"""OpenAI Codex OAuth: token store, refresh, quota probe, device-code login.

Tokens live in ~/.hermes/auth.json, NOT ~/.codex/: Hermes keeps its own Codex OAuth session
separate from the Codex CLI / VS Code extension so one app's refresh-token rotation cannot
invalidate the other's session.

Split out of ``hermes_cli/auth.py``; origin helpers are imported lazily inside each function
so ``hermes_cli.auth.<name>`` patches still intercept (and no import cycle).
"""

from __future__ import annotations

import importlib
import logging
import hashlib
import json
import math
import os
import threading
import time
from contextlib import suppress
from enum import Enum, auto
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Collection, Dict, Iterator, List, NamedTuple, Optional, Tuple
from hermes_cli.auth_constants import (
    _decode_jwt_claims, AUTH_LOCK_TIMEOUT_SECONDS, AuthError,
    CODEX_ACCESS_TOKEN_REFRESH_SKEW_SECONDS, CODEX_OAUTH_CLIENT_ID, CODEX_OAUTH_TOKEN_URL,
    CODEX_RATE_LIMITED_CODE, DEFAULT_CODEX_BASE_URL, _codex_err, httpx, refresh_outage)
from hermes_cli.version_info import hermes_user_agent
from utils import env_float, normalize_proxy_env_vars


def _unavailable_probe_atomic_write(_path: str | Path, _size: int = 0) -> None:
    """Fail closed: defer single-use refresh rotation when cached utils.files lacks probe_atomic_write."""
    raise OSError("atomic-write preflight unavailable until restart")


# v0.23.6 processes cache utils.files at boot before probe_atomic_write existed.
probe_atomic_write = getattr(
    importlib.import_module("utils.files"),
    "probe_atomic_write",
    _unavailable_probe_atomic_write,
)

if TYPE_CHECKING:  # annotation-only; the runtime import would be a cycle
    from hermes_cli.auth import ProviderConfig

# Log-record parity with the origin module (caplog tests pin "hermes_cli.auth").
logger = logging.getLogger("hermes_cli.auth")

# ``{relogin}`` is filled at raise time with the profile-aware sign-in command: a bare
# ``hermes auth`` from a named profile re-signs the ROOT store (93889b770da, #114012).
_MISSING_ACCESS_TOKEN_MSG = "Codex auth is missing access_token. Run `{relogin}` to re-authenticate."
_MISSING_REFRESH_TOKEN_MSG = "Codex auth is missing refresh_token. Run `{relogin}` to re-authenticate."
_NO_CREDENTIALS_MSG = "No Codex credentials stored. Run `{relogin}` to authenticate."


def _codex_relogin_command() -> str:
    from agent.turn_failure_copy import oauth_relogin_command

    return oauth_relogin_command("openai-codex")


def _parse_retry_after_seconds(headers: Any) -> Optional[int]:
    """Best-effort parse of a ``Retry-After`` header into whole seconds."""
    from agent.retry_utils import parse_retry_after_seconds
    seconds = parse_retry_after_seconds(headers)
    return None if seconds is None else int(seconds)


def _stripped(value: Any) -> str:
    return str(value or "").strip()


def _clear_pool_entry_status(entry: dict[str, Any]) -> None:
    """Reset a pool entry's cooldown / last-error metadata to healthy."""
    from hermes_cli.auth import _POOL_STATUS_FIELDS
    for status_field in _POOL_STATUS_FIELDS:
        entry[status_field] = None
    entry.pop("refresh_retry_at", None)


def _codex_access_token_is_expiring(access_token: Any, skew_seconds: int) -> bool:
    exp = _decode_jwt_claims(access_token).get("exp")
    return isinstance(exp, (int, float)) and float(exp) <= (time.time() + max(0, int(skew_seconds)))


def _codex_base_url() -> str:
    """The owning profile's ``HERMES_CODEX_BASE_URL`` override, else canonical chatgpt.com (the
    singleton route itself goes through ``_codex_pool_route_base_url``, which adds ``model.base_url``).

    Read through the profile scope, never ``os.environ``, for the same reason the pooled route does
    (#121486): on a multiplexed gateway the raw process env is the *launch* profile's gateway, so a
    routed sibling's token would be addressed to it. Outside multiplexing ``get_secret_str`` still
    falls through to the process env, so single-profile deployments are unaffected.

    An unscoped read while multiplexing is on cannot name the owning profile, so it degrades to the
    canonical host — the same answer ``_codex_pool_route_base_url`` already produces in that state,
    rather than a new failure mode on the credential path.
    """
    from agent.secret_scope import UnscopedSecretError, get_secret_str
    try:
        override = get_secret_str("HERMES_CODEX_BASE_URL", "").strip().rstrip("/")
    except UnscopedSecretError:
        logger.debug("No profile secret scope bound; Codex base URL falls back to canonical", exc_info=True)
        override = ""
    return override or DEFAULT_CODEX_BASE_URL


def _codex_pool_route_base_url(entry_base_url: Optional[str] = "") -> str:
    """Base URL the chat route sends a pooled Codex credential to — the same rule
    ``runtime_provider._pool_entry_mode_and_url`` applies (``HERMES_CODEX_BASE_URL`` > ``model.base_url``
    while the row still carries the canonical URL > the row's own URL). A pooled gateway key belongs to
    that host only; composing it with the ambient default sends it to chatgpt.com (#121486)."""
    base = _stripped(entry_base_url).rstrip("/")
    try:
        from hermes_cli.config import load_config_readonly
        from hermes_cli.runtime_provider import _pool_entry_mode_and_url
        model_cfg = load_config_readonly().get("model")
        return _pool_entry_mode_and_url(
            "openai-codex", None, model_cfg if isinstance(model_cfg, dict) else {}, "", base)[1]
    except Exception:
        logger.debug("Codex pool route base resolution failed", exc_info=True)
        # Profile-scoped override only (never the raw process env: a multiplexed sibling's gateway).
        with suppress(Exception):
            from agent.secret_scope import get_secret_str
            base = _stripped(get_secret_str("HERMES_CODEX_BASE_URL", "")).rstrip("/") or base
        return base or DEFAULT_CODEX_BASE_URL


def _codex_runtime_result(
    api_key: str, *, source: str, last_refresh: Optional[str], base_url: Optional[str] = None) -> dict[str, Any]:
    return {
        "provider": "openai-codex",
        "base_url": base_url or _codex_pool_route_base_url(DEFAULT_CODEX_BASE_URL), "api_key": api_key,
        "source": source, "last_refresh": last_refresh, "auth_mode": "chatgpt"}


def _load_auth_store_maybe_locked(lock: bool) -> dict[str, Any]:
    """Load the auth store, taking the cross-process lock unless the caller already holds it."""
    from hermes_cli.auth import _auth_store_lock, _load_auth_store
    if lock:
        with _auth_store_lock():
            return _load_auth_store()
    return _load_auth_store()


def _read_codex_tokens(*, _lock: bool = True) -> dict[str, Any]:
    """Read Codex OAuth tokens from Hermes auth store (~/.hermes/auth.json)."""
    from hermes_cli.auth import _load_provider_state, _nonempty_str
    auth_store = _load_auth_store_maybe_locked(_lock)
    state = _load_provider_state(auth_store, "openai-codex")
    if not state:
        raise _codex_err(_NO_CREDENTIALS_MSG.format(relogin=_codex_relogin_command()),
                         "codex_auth_missing", relogin=True)
    tokens = state.get("tokens")
    if not isinstance(tokens, dict):
        raise _codex_err(
            f"Codex auth state is missing tokens. Run `{_codex_relogin_command()}` to re-authenticate.",
            "codex_auth_invalid_shape", relogin=True)
    if not _nonempty_str(tokens.get("access_token")):
        raise _codex_err(_MISSING_ACCESS_TOKEN_MSG.format(relogin=_codex_relogin_command()),
                         "codex_auth_missing_access_token", relogin=True)
    if not _nonempty_str(tokens.get("refresh_token")):
        raise _codex_err(_MISSING_REFRESH_TOKEN_MSG.format(relogin=_codex_relogin_command()),
                         "codex_auth_missing_refresh_token", relogin=True)
    return {"tokens": tokens, "last_refresh": state.get("last_refresh")}


def _sync_codex_pool_entries(
    auth_store: dict[str, Any], tokens: dict[str, str], last_refresh: Optional[str],
    previous_singleton_tokens: Optional[dict[str, str]] = None) -> None:
    """Mirror a fresh Codex re-auth into the credential_pool OAuth entries.

    ``device_code`` (the singleton-seeded entry from ``hermes setup`` / the model picker) is always
    synced. ``manual:device_code`` (``hermes auth add openai-codex``) is synced only when its
    access_token equals the PREVIOUS singleton token — a legacy alias of the singleton; an entry
    with its own token material is an independent account and must be left alone. ``manual:api_key``
    and any other source are independent credentials and are never overwritten by a re-auth.

    See #33000, #39236.
    The original #33538 fix refreshed every ``manual:device_code`` entry unconditionally. That worked when
    ``manual:device_code`` only meant "legacy alias of the singleton", but the same source string is now
    also produced by independent-account additions, and the broad sync silently clobbered distinct accounts
    with the latest-authenticated token pair. The access_token-match check distinguishes the two cases
    without changing the source-string contract.
    """
    access_token = tokens.get("access_token")
    if not access_token:
        return
    refresh_token = tokens.get("refresh_token")
    entries = _pool_entries(auth_store, "openai-codex")
    if entries is None:
        return
    # None/empty prev_at → no manual entry can be an alias (right default for a first-ever save).
    prev_at = (previous_singleton_tokens or {}).get("access_token") or None
    for entry in _codex_pool_dicts(entries):
        source = entry.get("source")
        is_alias = source == "manual:device_code" and bool(
            prev_at and entry.get("access_token") == prev_at)
        if not (source == "device_code" or is_alias):
            continue
        entry["access_token"] = access_token
        if refresh_token:
            entry["refresh_token"] = refresh_token
        if last_refresh:
            entry["last_refresh"] = last_refresh
        _clear_pool_entry_status(entry)


def _save_codex_tokens(
    tokens: dict[str, str], last_refresh: str | None = None, label: str | None = None, *,
    set_active: bool = True, write_through: bool = False,
) -> None:
    """Save Codex OAuth tokens to the auth store the grant was resolved FROM.

    Codex refresh tokens are single-use with rotation-family reuse detection. A profile without its
    own ``providers.openai-codex`` block reads root's grant via the fallback, so a refresh under that
    profile must rotate ROOT's chain — singleton AND ``credential_pool`` entries — or root keeps the
    consumed refresh token, the next process replays it and OpenAI revokes the whole family
    (#87503). Root-only write-back: a profile copy would shadow root and disable the write-through
    on the next refresh (#74339). Mirrors the xAI source-aware save.

    Only a token REFRESH passes ``write_through=True``: a fresh login or import under a profile
    is the profile's own grant and must not overwrite the root account it was borrowing.
    ``set_active=False`` stores credentials for a side tool (image gen) without making Codex the
    active inference provider.
    """
    from hermes_cli.auth import (
        _auth_file_path, _load_auth_store, _provider_state_transaction, _same_path,
        _save_auth_store, _store_provider_state, _utc_now_z)
    if last_refresh is None:
        last_refresh = _utc_now_z()
    with _provider_state_transaction("openai-codex") as (auth_store, state, source_path):
        state = dict(state) if state else {}
        # Capture the previous singleton tokens BEFORE overwriting: the pool sync uses them to
        # tell legacy singleton-aliases (refresh) from independent ``auth add`` accounts (keep).
        previous_singleton_tokens = (
            state.get("tokens") if isinstance(state.get("tokens"), dict) else None)
        state.update(tokens=tokens, last_refresh=last_refresh, auth_mode="chatgpt")
        if label and str(label).strip():
            state["label"] = str(label).strip()
        target_store, target_path = auth_store, None
        if write_through and source_path is not None and not _same_path(source_path, _auth_file_path()):
            # Root-borrowed grant: the transaction already holds root's lock, so write the rotated
            # chain into ROOT's store (never set_active — a refresh is not a provider choice).
            target_store, target_path, set_active = _load_auth_store(source_path), source_path, False
        _store_provider_state(target_store, "openai-codex", state, set_active=set_active)
        _sync_codex_pool_entries(
            target_store, tokens, last_refresh, previous_singleton_tokens=previous_singleton_tokens)
        _save_auth_store(target_store, target_path=target_path)


def _recover_codex_tokens_from_cli(
        reason: str, observed_access_token: Optional[str] = None) -> Optional[dict[str, str]]:
    """Adopt a valid Codex CLI token pair into Hermes auth, if available.

    Automatic adoption only; the interactive import offer in ``_login_openai_codex`` asks first and is
    not subject to ``auth.adopt_external_logins``.

    ``observed_access_token`` is the singleton access_token (or None) the caller saw when it decided
    the credential needs repair. Recovery repairs THAT credential and nothing else (#73667): a Codex
    Desktop/CLI login into another ChatGPT workspace must not replace it silently, and a concurrent
    explicit re-auth must not be overwritten, so the save is a compare-and-swap under the store lock.
    """
    from agent.credential_pool import _codex_principal_identity
    from agent.credential_sources import adopt_external_logins_enabled
    from hermes_cli.auth import _import_codex_cli_tokens, _provider_state_transaction, _save_codex_tokens
    if not adopt_external_logins_enabled():
        return None
    imported = _import_codex_cli_tokens()
    # Require BOTH tokens before adopting: persisting a payload without a usable refresh_token
    # would only break the next refresh cycle.
    if not (imported and _stripped(imported.get("access_token"))
            and _stripped(imported.get("refresh_token"))):
        return None
    observed = _stripped(observed_access_token) or None
    with _provider_state_transaction("openai-codex") as (_store, state, _source):
        stored = (state or {}).get("tokens")
        stored = stored if isinstance(stored, dict) else {}
        if (_stripped(stored.get("access_token")) or None) != observed:
            logger.info("Codex CLI recovery skipped (%s): the credential was re-authenticated meanwhile.", reason)
            return None
        known = _codex_principal_identity(observed)
        if known and _codex_principal_identity(imported["access_token"]) not in (None, known):
            logger.warning(
                "Codex CLI recovery refused (%s): the Codex CLI login belongs to a different ChatGPT "
                "workspace than the Hermes credential. Run `%s` to re-authenticate it.",
                reason, _codex_relogin_command())
            return None
        logger.info("Codex auth recovered from Codex CLI auth.json (%s).", reason)
        _save_codex_tokens(imported)  # nested: the per-path lock is reentrant
    return dict(imported)


def _refresh_payload_access_token(
    response: httpx.Response, *, provider: str, invalid_json: tuple[str, str],
    invalid_response: Optional[tuple[str, str]], missing_access: tuple[str, str],
    relogin_required: bool = True, invalid_json_relogin: Optional[bool] = None,
    strict_str: bool = True) -> tuple[dict[str, Any], str]:
    """Parse a 200 token-refresh response; return ``(payload, stripped access_token)``.

    Each ``(message, code)`` pair keeps the provider's historical wording; ``{exc}`` in
    *invalid_json*'s message is formatted with the JSON error. *strict_str* rejects non-string
    access tokens; otherwise they are ``str()``-coerced.
    """
    def _err(message: str, code: str, relogin: bool = relogin_required) -> AuthError:
        return AuthError(message, provider=provider, code=code, relogin_required=relogin)

    try:
        payload = response.json()
    except Exception as exc:
        relogin = relogin_required if invalid_json_relogin is None else invalid_json_relogin
        raise _err(invalid_json[0].format(exc=exc), invalid_json[1], relogin) from exc
    if not isinstance(payload, dict):
        if invalid_response is not None:
            raise _err(*invalid_response)
        payload = {}
    access = payload.get("access_token")
    if strict_str:
        access = access.strip() if isinstance(access, str) else ""
    else:
        access = _stripped(access)
    if not access:
        raise _err(*missing_access)
    return payload, access


_SSL_TROUBLE_MARKERS = ("[SSL:", "_ssl.c", "UNEXPECTED_EOF")


def _ssl_interop_hint(exc: BaseException) -> str:
    """Actionable hint for device-login transport errors that look like TLS middlebox interference.

    OpenSSL 3.5+ advertises post-quantum hybrid groups (e.g. X25519MLKEM768) by default, and some
    intercepting middleboxes reject the resulting larger TLS 1.3 ClientHello — while curl, using a
    different TLS stack, still works, so the failure masquerades as a Codex outage (#106384).
    httpx wraps the ``ssl.SSLError`` in a ``ConnectError``/``ConnectTimeout`` whose text usually
    repeats the OpenSSL message; the cause chain is checked too in case it doesn't.
    """
    import ssl

    chain = (exc, exc.__cause__, exc.__context__)
    if not any(
        isinstance(err, ssl.SSLError) or any(marker in str(err) for marker in _SSL_TROUBLE_MARKERS)
        for err in chain if err is not None
    ):
        return ""
    return (
        " This looks like a TLS handshake failure rather than a Codex outage: some networks reject"
        " the larger TLS 1.3 ClientHello that OpenSSL 3.5+ sends by default (post-quantum hybrid"
        " groups). Workaround: point OPENSSL_CONF at a config restricting Groups to classic curves"
        " (x25519:secp256r1:secp384r1:x448), or test with TLS 1.2 — see the Codex note in"
        " https://hermes-agent.nousresearch.com/docs/integrations/providers"
    )


def _is_transient_transport_error(exc: BaseException) -> bool:
    """True when *exc* is transport-level (connection/TLS/socket) and safe to retry.

    httpx raises ``httpx.TransportError`` subclasses wrapping the original ``ssl``/``socket``
    error as ``__cause__``, so both spellings count. Anything else (decode errors, bugs) is
    not a network blip and must surface immediately.
    """
    err: Optional[BaseException] = exc
    seen: set[int] = set()
    while err is not None and id(err) not in seen:
        if isinstance(err, (httpx.TransportError, OSError)):
            return True
        seen.add(id(err))
        err = err.__cause__
    return False


def _codex_login_post(url: str, *, failure: tuple[str, str], **kwargs: Any) -> httpx.Response:
    """One 15s POST for the device-login flow; transport errors become ``_codex_err(*failure)``.

    A transient transport blip (a dropped connection mid-flow) is retried twice with a small
    linear backoff before failing: losing the token exchange to a single SSL EOF wastes a
    device-code approval the user already completed in the browser (#114610).
    """
    attempt, attempts = 1, 3
    while True:
        try:
            with _codex_http_client(timeout=httpx.Timeout(15.0)) as client:
                return client.post(url, **kwargs)
        except Exception as exc:
            if attempt == attempts or not _is_transient_transport_error(exc):
                raise _codex_err(
                    f"{failure[0]}: {exc}{_ssl_interop_hint(exc)}", failure[1]) from exc
            time.sleep(attempt)
            attempt += 1


_CODEX_AUTH_BODY_MAX_BYTES = 1024 * 1024  # real OAuth/device-auth payloads are a few hundred bytes


def _capped_byte_stream_class() -> type:
    """Build the capped stream subclass on first use.

    The base class is ``httpx.SyncByteStream``; naming it at module scope would resolve the
    lazy ``httpx`` proxy at import time and put httpx back on the interactive-CLI startup path
    (see ``auth_constants``).
    """
    cached = getattr(_capped_byte_stream_class, "cls", None)
    if cached is not None:
        return cached

    class _CappedByteStream(httpx.SyncByteStream):
        """Body stream that raises once more than ``_CODEX_AUTH_BODY_MAX_BYTES`` came off the wire.

        httpx type-checks ``response.stream`` against ``SyncByteStream``, so the cap has to be a
        stream subclass rather than a bare generator.
        """

        def __init__(self, response: httpx.Response) -> None:
            self._response, self._raw = response, response.stream

        def __iter__(self) -> Iterator[bytes]:
            total = 0
            for chunk in self._raw:  # type: ignore[union-attr]  # sync client only
                total += len(chunk)
                if total > _CODEX_AUTH_BODY_MAX_BYTES:
                    self.close()
                    raise _codex_err(
                        f"Codex auth response from {self._response.url.host} exceeded "
                        f"{_CODEX_AUTH_BODY_MAX_BYTES // 1024} KiB; refusing to parse it.",
                        "codex_auth_response_too_large", relogin=False)
                yield chunk

        def close(self) -> None:
            self._raw.close()  # type: ignore[union-attr]

    _capped_byte_stream_class.cls = _CappedByteStream  # type: ignore[attr-defined]
    return _CappedByteStream


def _cap_codex_response_body(response: httpx.Response) -> None:
    """httpx response hook: refuse to buffer an auth body above ``_CODEX_AUTH_BODY_MAX_BYTES``.

    Runs before ``client.post()`` reads the body, so a hostile or broken endpoint/proxy answering
    200 with megabytes of "JSON" is cut off at the cap instead of being fully buffered and parsed
    (#55253). Same cap for every status: error bodies are small diagnostics too.
    """
    response.stream = _capped_byte_stream_class()(response)


def _codex_http_client(**kwargs: Any) -> httpx.Client:
    """Build an ``httpx.Client`` for Codex OAuth/probe endpoints with Happy-Eyeballs racing and a
    1 MiB response-body cap (``_cap_codex_response_body``).

    A host advertising AAAA records but blackholing IPv6 makes each serial connect eat the full
    timeout before IPv4 is tried (same failure mode as the chat transport). Best-effort: if the
    racing backend can't be installed (mocked client in tests), serial connect behavior remains.

    Same broken-IPv6 failure mode as the chat transport (#13834): a host that advertises AAAA records but
    blackholes IPv6 makes each serial connect attempt eat the full connect timeout before IPv4 is tried, so
    token refresh / device login / usage probes time out where the official Codex CLI (which races families
    per RFC 8305) works.
    """
    normalize_proxy_env_vars()  # a bracketed-IPv6 NO_PROXY entry ([::1], Clash Verge/mihomo) makes the bare
    # trust_env client below raise InvalidURL at construction (#118159) — sanitize before building it.
    client = httpx.Client(event_hooks={"response": [_cap_codex_response_body]}, **kwargs)
    with suppress(Exception):
        from agent.process_bootstrap import enable_happy_eyeballs_on_client
        enable_happy_eyeballs_on_client(client)
    return client


def _codex_quota_exhausted_error(retry_after: Optional[float]) -> AuthError:
    message = (
        f"Codex provider quota exhausted (429); retry after {math.ceil(retry_after)}s. "
        "Credentials are still valid."
        if retry_after is not None else
        "Codex provider quota exhausted (429). Credentials are still valid; "
        "retry after the usage limit resets.")
    return AuthError(message, provider="openai-codex", code=CODEX_RATE_LIMITED_CODE, retry_after=retry_after)


def _codex_refresh_failure_error(response: httpx.Response) -> AuthError:
    """Decode a non-200 Codex token-refresh response into a shaped AuthError."""
    from hermes_cli.auth import _nonempty_str
    code = "codex_refresh_failed"
    message = f"Codex token refresh failed with status {response.status_code}."
    try:
        err = response.json()
        if isinstance(err, dict):
            err_obj = err.get("error")
            # OpenAI shape: {"error": {"code": "...", "message": "...", "type": "..."}}
            if isinstance(err_obj, dict):
                nested_code = err_obj.get("code") or err_obj.get("type")
                if _nonempty_str(nested_code):
                    code = nested_code.strip()
                nested_msg = err_obj.get("message")
                if _nonempty_str(nested_msg):
                    message = f"Codex token refresh failed: {nested_msg.strip()}"
            # OAuth spec shape: {"error": "code_str", "error_description": "..."}
            elif _nonempty_str(err_obj):
                code = err_obj.strip()
                err_desc = err.get("error_description") or err.get("message")
                if _nonempty_str(err_desc):
                    message = f"Codex token refresh failed: {err_desc.strip()}"
    except Exception:
        pass
    if code == "refresh_token_reused":
        message = (
            "Codex refresh token was already consumed by another client "
            "(e.g. Codex CLI or VS Code extension). "
            "Run `codex` in your terminal to generate fresh tokens, "
            f"then run `{_codex_relogin_command()}` to re-authenticate.")
    # A 401/403 from the token endpoint always means the refresh token is invalid/expired —
    # force relogin even if the body error code wasn't one of the known strings.
    relogin_required = (
        code in {"invalid_grant", "invalid_token", "invalid_request", "refresh_token_reused"}
        or response.status_code in {401, 403})
    # A 5xx is the token endpoint failing, not a verdict on the grant: a later refresh can succeed.
    if response.status_code >= 500 and not relogin_required:
        return refresh_outage("openai-codex", "Codex sign-in refresh", response)
    error = _codex_err(message, code, relogin=relogin_required)
    error.retryable = False
    return error


def refresh_codex_oauth_pure(
    access_token: str, refresh_token: str, *, timeout_seconds: float = 20.0) -> dict[str, Any]:
    """Refresh Codex OAuth tokens without mutating Hermes auth state."""
    from hermes_cli.auth import _nonempty_str, _utc_now_z
    del access_token  # Access token is only used by callers to decide whether to refresh.
    if not _nonempty_str(refresh_token):
        raise _codex_err(_MISSING_REFRESH_TOKEN_MSG.format(relogin=_codex_relogin_command()),
                         "codex_auth_missing_refresh_token", relogin=True)
    with _codex_http_client(
        timeout=httpx.Timeout(max(5.0, float(timeout_seconds))),
        headers={"Accept": "application/json", "User-Agent": hermes_user_agent()}) as client:
        try:
            response = client.post(
                CODEX_OAUTH_TOKEN_URL, headers={"Content-Type": "application/x-www-form-urlencoded"},
                data={"grant_type": "refresh_token", "refresh_token": refresh_token,
                      "client_id": CODEX_OAUTH_CLIENT_ID})
        except httpx.TransportError as exc:
            raise refresh_outage("openai-codex", "Codex sign-in refresh") from exc
    if response.status_code == 429:
        # Quota exhaustion on the token endpoint: the refresh token is still valid and re-auth
        # cannot lift a quota cap, so classify distinctly from auth failures ("retry later").
        from agent.retry_utils import parse_retry_after_seconds
        raise _codex_quota_exhausted_error(parse_retry_after_seconds(getattr(response, "headers", None)))
    if response.status_code != 200:
        raise _codex_refresh_failure_error(response)
    refresh_payload, refreshed_access = _refresh_payload_access_token(
        response, provider="openai-codex", invalid_response=None,
        invalid_json=("Codex token refresh returned invalid JSON.", "codex_refresh_invalid_json"),
        # A 200 with a non-JSON body is an edge/proxy misfire, not a revoked grant: never relogin.
        invalid_json_relogin=False,
        missing_access=(
            "Codex token refresh response was missing access_token.",
            "codex_refresh_missing_access_token"))
    updated = {
        "access_token": refreshed_access, "refresh_token": refresh_token.strip(),
        "last_refresh": _utc_now_z()}
    next_refresh = refresh_payload.get("refresh_token")
    if _nonempty_str(next_refresh):
        updated["refresh_token"] = next_refresh.strip()
    return updated


def _refresh_codex_auth_tokens(tokens: dict[str, str], timeout_seconds: float) -> dict[str, str]:
    """Refresh Codex access token using the refresh token.

    The whole re-read -> endpoint POST -> write-back runs inside the SOURCE store's transaction:
    two profiles borrowing the same root grant otherwise both submit the same single-use refresh
    token (each holds only its own profile lock) and OpenAI revokes the family. A waiter that
    finds root already rotated by its peer adopts the stored pair instead of replaying the
    consumed token. Both locks wait out a full endpoint timeout so the waiter adopts, not times out.
    """
    from hermes_cli.auth import _provider_state_transaction, _save_codex_tokens, refresh_codex_oauth_pure
    lock_timeout = max(float(AUTH_LOCK_TIMEOUT_SECONDS), float(timeout_seconds) + 5.0)
    with _provider_state_transaction("openai-codex", lock_timeout) as (_store, state, _source):
        stored = (state or {}).get("tokens")
        stored = stored if isinstance(stored, dict) else {}
        stored_at, stored_rt = _stripped(stored.get("access_token")), _stripped(stored.get("refresh_token"))
        if stored_at and stored_rt and stored_rt != _stripped(tokens.get("refresh_token")):
            logger.info("Codex refresh token already rotated by a peer — adopting the stored pair.")
            return {**tokens, "access_token": stored_at, "refresh_token": stored_rt}
        try:
            refreshed = refresh_codex_oauth_pure(
                str(tokens.get("access_token", "") or ""), str(tokens.get("refresh_token", "") or ""),
                timeout_seconds=timeout_seconds)
        except AuthError as exc:
            # Self-heal cross-store rotation: refresh_tokens are single-use, so when the Codex CLI
            # (or another Hermes process) rotates the shared token this frozen copy fails with a
            # relogin-required error (invalid_grant / refresh_token_reused / 401). Adopt the
            # canonical fresh token from ~/.codex/auth.json before surfacing a hard 401. Transient
            # failures (429 quota) keep relogin_required=False — the stored token is still valid —
            # re-raise.
            if not getattr(exc, "relogin_required", False):
                raise
            imported = _recover_codex_tokens_from_cli(
                f"refresh_token rejected: {getattr(exc, 'code', None) or 'auth_error'}",
                observed_access_token=stored_at or None)
            if not imported:
                raise
            return imported
        updated_tokens = {
            **tokens, "access_token": refreshed["access_token"],
            "refresh_token": refreshed["refresh_token"]}
        # Nested transaction: the per-path lock is reentrant, and it re-reads under the held locks.
        _save_codex_tokens(updated_tokens, write_through=True)
    return updated_tokens


def _import_codex_cli_tokens() -> Optional[dict[str, str]]:
    """Read ~/.codex/auth.json (Codex CLI file) tokens if valid and not expired; never writes."""
    from hermes_cli.auth import _codex_access_token_is_expiring
    codex_home = os.getenv("CODEX_HOME", "").strip() or str(Path.home() / ".codex")
    auth_path = Path(codex_home).expanduser() / "auth.json"
    if not auth_path.is_file():
        return None
    try:
        tokens = json.loads(auth_path.read_text(encoding="utf-8-sig")).get("tokens")
        if not (isinstance(tokens, dict) and tokens.get("access_token")
                and tokens.get("refresh_token")):
            return None
        # Importing stale tokens that can't be refreshed would leave the user with
        # "Login successful!" but no working credentials.
        if _codex_access_token_is_expiring(tokens["access_token"], 0):
            logger.debug("Codex CLI tokens at %s are expired — skipping import.", auth_path)
            return None
        return dict(tokens)
    except Exception:
        return None


# SHA-256 of singleton refresh tokens the endpoint rejected terminally in this process. Keyed by the
# token itself, so it needs no profile scope and a re-login (a new token) is never shadowed.
_TERMINALLY_REJECTED_CODEX_GRANTS: set[str] = set()


def _refresh_grant_fingerprint(refresh_token: Any) -> str:
    return hashlib.sha256(_stripped(refresh_token).encode("utf-8")).hexdigest()


def _resolve_rejected_grant(
        dead_access: str, pool_fallback: Callable[..., Optional[dict[str, Any]]]) -> Optional[dict[str, Any]]:
    """What a terminal singleton refresh rejection leads to, without re-sending the rejected token:
    a fresh Codex CLI login, else a healthy pool row; ``None`` when neither exists."""
    imported = _recover_codex_tokens_from_cli("refresh_token already rejected", observed_access_token=dead_access)
    if imported:
        return _codex_runtime_result(_stripped(imported.get("access_token")), source="hermes-auth-store",
                                     last_refresh=imported.get("last_refresh"))
    return pool_fallback(exclude_access_token=dead_access)


def _codex_pool_failure(
    cooling: list[dict[str, Any]], read_error: Optional[AuthError], *, read_only: bool,
) -> AuthError:
    """Diagnose only after trying spares and early recovery. Never probe another row here."""
    from agent.credential_pool_refresh_failure import refresh_unavailable_error
    # A read-only catalog caller can still list with an inference-limited account. Don't
    # hide that account behind another login's refresh error or consult the live probe.
    if not read_only:
        for row in cooling:
            outcome = _recent_codex_probe(row["access_token"])
            if isinstance(outcome, CodexRefreshFailure):
                return outcome.error()
    if not (read_only and cooling):
        if failure := refresh_unavailable_error("openai-codex"):
            return failure
    if cooling:
        reset_at = cooling[0].get("reset_at")
        now = time.time()
        in_future = isinstance(reset_at, (int, float)) and reset_at > now
        return _codex_quota_exhausted_error(reset_at - now if in_future else None)
    if read_error is not None:
        return read_error
    return _codex_err(_NO_CREDENTIALS_MSG.format(relogin=_codex_relogin_command()),
                      "codex_auth_missing", relogin=True)


def resolve_codex_runtime_credentials(
    *, force_refresh: bool = False, refresh_if_expiring: bool = True,
    refresh_skew_seconds: int = CODEX_ACCESS_TOKEN_REFRESH_SKEW_SECONDS,
    read_only: bool = False, expected_access_token: Optional[str] = None) -> dict[str, Any]:
    """Resolve runtime credentials from Hermes's own Codex token store.

    ``read_only=True`` (status / doctor / pickers) reports the stored state as-is: no Codex CLI
    adoption, no token refresh, no auth-store write — and it wins over ``force_refresh``. A
    diagnostic that silently imports another program's rotating refresh token or spends one is a
    mutation the user never asked for (#68004).

    Falls back to the credential pool when the singleton (``providers.openai-codex.tokens``) has no
    usable access_token but the pool (``credential_pool.openai-codex``) does.

    This closes the divergence between the chat path (singleton-only via this function) and the auxiliary
    path (pool-first via ``auxiliary_client._resolve_codex_credential_and_base``). Without this fallback, a user whose tokens live only
    in the pool — for example after a manual pool seed, a partial re-auth, or pool-only restoration from a
    backup — gets a bare HTTP 401 ``Missing Authentication header`` from the wire instead of a usable
    credential. See issue #32992.
    """
    from hermes_cli.auth import (
        _auth_store_lock, _codex_access_token_is_expiring, _probe_codex_quota_restored,
        _read_codex_tokens)
    read_error: Optional[AuthError] = None
    data = None
    observed: Optional[str] = None
    try:
        if read_only:
            # A read-only report takes no store lock: ``_save_auth_store`` replaces auth.json
            # atomically, and materialising ``auth.lock`` is itself a write a diagnostic must not
            # make. No recovery follows a read-only read, so no observed token is needed.
            data = _read_codex_tokens(_lock=False)
        else:
            with _auth_store_lock():
                # Observe the singleton in the same locked snapshot the read validates, so recovery
                # can compare-and-swap against exactly the credential it is repairing (#73667).
                from hermes_cli.auth import _load_auth_store, _load_provider_state
                raw = (_load_provider_state(_load_auth_store(), "openai-codex") or {}).get("tokens")
                observed = raw.get("access_token") if isinstance(raw, dict) else None
                data = _read_codex_tokens(_lock=False)
    except AuthError as exc:
        read_error = exc
        if not read_only and exc.relogin_required and exc.code in {
            "codex_auth_missing_access_token", "codex_auth_missing_refresh_token",
            "codex_auth_invalid_shape"}:
            imported = _recover_codex_tokens_from_cli(
                str(exc.code or "auth_error"), observed_access_token=observed)
            if imported:
                data = {"tokens": imported, "last_refresh": imported.get("last_refresh")}
    def _pool_fallback(exclude_access_token: str = "") -> Optional[dict[str, Any]]:
        """The runtime result of a usable pool row, refreshed first when forced or expiring (never when
        read-only): a forced refresh must rotate the row, not resend its token, and an expiring survivor
        must not reach the wire expired. Reports the host the row routes to, not the ambient default: a
        pooled gateway key paired with chatgpt.com leaks to every consumer of this result (#121486).
        A row whose refresh fails is skipped for the next eligible one, each tried once: stopping at the
        first left a healthy later login unused while the caller swapped providers."""
        tried = {exclude_access_token} - {""}
        while True:
            pool_token, pool_base = _pool_codex_credential(exclude_access_tokens=tried)
            if not pool_token:
                return None
            if not read_only and (force_refresh or (
                    refresh_if_expiring and _codex_access_token_is_expiring(pool_token, refresh_skew_seconds))):
                from agent.credential_pool import load_pool
                tried.add(pool_token)
                refreshed = load_pool("openai-codex").try_refresh_matching(api_key_hint=pool_token)
                if refreshed is None or not refreshed.runtime_api_key:
                    continue
                pool_token = refreshed.runtime_api_key
            return _codex_runtime_result(pool_token, source="credential_pool", last_refresh=None,
                                         base_url=_codex_pool_route_base_url(pool_base))

    if data is None:
        if (pooled := _pool_fallback()) is not None:
            return pooled
        cooling = _codex_pool_cooling_rows()
        if cooling and not read_only:
            # Before surfacing the persisted cooldown, ask the usage endpoint whether the quota
            # reset early (banked reset redeemed, plan upgraded): ``last_error_reset_at`` can be
            # days in the future while the account is already usable again. Never from a
            # read-only caller: the picker fingerprint resolves on every cache-only read.
            if _probe_codex_pool_entry_quota_restored(cooling[0]):
                logger.info("Codex quota restored upstream — clearing stale pool cooldown(s).")
                clear_codex_pool_quota_cooldowns(access_token=cooling[0]["access_token"])
                if (pooled := _pool_fallback()) is not None:
                    return pooled
        raise _codex_pool_failure(cooling, read_error, read_only=read_only)
    tokens = dict(data["tokens"])
    access_token = _stripped(tokens.get("access_token"))
    # Setup mirrors its login into the pool. Falling through after selection must not
    # hand the caller the very bearer the quota check just rejected.
    if not read_only and not force_refresh:
        _check_codex_mirrored_probe(access_token)
    refresh_timeout_seconds = env_float("HERMES_CODEX_REFRESH_TIMEOUT_SECONDS", 20)

    def _should_refresh(token: str) -> bool:
        if read_only:
            return False
        return bool(force_refresh) or (
            refresh_if_expiring and _codex_access_token_is_expiring(token, refresh_skew_seconds))

    if _should_refresh(access_token):
        # Re-read under lock to avoid racing with other Hermes processes
        lock_timeout = max(float(AUTH_LOCK_TIMEOUT_SECONDS), refresh_timeout_seconds + 5.0)
        with _auth_store_lock(timeout_seconds=lock_timeout):
            data = _read_codex_tokens(_lock=False)
            tokens = dict(data["tokens"])
            if expected_access_token and _stripped(tokens.get("access_token")) != _stripped(expected_access_token):
                raise _codex_err(
                    "Codex OAuth singleton changed before refresh; refusing cross-account swap.",
                    "account_changed", relogin=False,
                )
            if _should_refresh(_stripped(tokens.get("access_token"))):
                from agent.credential_pool_refresh_failure import refresh_unavailable_error
                dead_access = _stripped(tokens.get("access_token"))
                # Pool selection may have just tried this exact grant. Don't POST it again
                # through the setup mirror. An explicit refresh or a new grant is independent.
                if not force_refresh and (failure := refresh_unavailable_error(
                        "openai-codex", matching_grant=(dead_access, _stripped(tokens.get("refresh_token"))))):
                    raise failure
                grant = _refresh_grant_fingerprint(tokens.get("refresh_token"))
                # This process already saw the endpoint reject this exact refresh token: re-sending it
                # cannot succeed, so do what a rejection leads to without the POST (Codex CLI adoption,
                # then a healthy pool row). A new login writes a new refresh token, which misses the
                # memo; with neither available, retry as before so the rejection still surfaces.
                if grant in _TERMINALLY_REJECTED_CODEX_GRANTS and (
                        known := _resolve_rejected_grant(dead_access, _pool_fallback)) is not None:
                    return known
                try:
                    tokens = _refresh_codex_auth_tokens(tokens, refresh_timeout_seconds)
                except AuthError as exc:
                    if not getattr(exc, "relogin_required", False):
                        raise
                    _TERMINALLY_REJECTED_CODEX_GRANTS.add(grant)
                    # Terminal singleton refresh failure — CLI adoption already failed inside
                    # _refresh_codex_auth_tokens. Before the error propagates and the gateway
                    # swaps providers, try an eligible independent pool credential, skipping the
                    # row mirroring this dead singleton (its token is equally expired). The
                    # singleton itself is left for the next explicit login (#136151).
                    # A survivor whose refresh fails leaves none, so the singleton rejection propagates.
                    pooled = _pool_fallback(exclude_access_token=dead_access)
                    if pooled is None:
                        raise
                    logger.warning("Codex singleton token refresh failed (%s) — resolving a healthy "
                                   "credential_pool entry instead.", exc)
                    return pooled
            access_token = _stripped(tokens.get("access_token"))
    return _codex_runtime_result(
        access_token, source="hermes-auth-store", last_refresh=data.get("last_refresh"))


def _is_codex_rate_limit_shaped(code: Any, reason: Any, message: Any, failure_reason: Any = None) -> bool:
    """True when persisted pool-entry error metadata describes a 429/quota stop.

    A row the classifier recorded as an auth failure never is, whatever the provider's text says:
    the quota probe would pre-refresh it and POST the grant a capped 401 just refused to spend."""
    if failure_reason in ("auth", "auth_permanent"):
        return False
    reason_l, message_l = str(reason or "").lower(), str(message or "").lower()
    return (
        code == 429
        or any(k in reason_l for k in ("rate_limit", "usage_limit", "quota"))
        or any(k in message_l for k in ("rate limit", "usage limit", "quota")))


def _entry_is_rate_limit_exhausted(entry: dict[str, Any]) -> bool:
    """Pool entry frozen by a 429/quota stop (as opposed to an auth failure)."""
    return entry.get("last_status") == "exhausted" and _is_codex_rate_limit_shaped(
        entry.get("last_error_code"), entry.get("last_error_reason"),
        entry.get("last_error_message"), entry.get("failure_reason"))


# Throttle for the live Codex quota probe. It runs on the hot credential-selection path while the
# pool is exhausted, so without a floor a busy gateway would hammer the usage endpoint per call.
CODEX_QUOTA_PROBE_MIN_INTERVAL_SECONDS = 300  # 5 minutes


class _ProbeAuth(Enum):
    REJECTED = auto()  # refresh this token even before exp
    RETRY = auto()  # allow one immediate GET with the rotated token
    DENIED = auto()  # no more rotations during this throttle window
    UNAVAILABLE = auto()  # transient refresh failure, not proof the grant is dead


class CodexRefreshFailure(NamedTuple):
    """Diagnostic only. Neither the exception (with its request) nor a new quota cooldown."""
    status: Optional[int]
    retry_at: Optional[float]

    @classmethod
    def from_error(cls, exc: AuthError) -> CodexRefreshFailure:
        status = 429 if exc.code == CODEX_RATE_LIMITED_CODE else exc.http_status
        return cls(status, time.time() + exc.retry_after if exc.retry_after is not None else None)

    def error(self) -> AuthError:
        from hermes_cli.auth_constants import TEMPORARILY_UNAVAILABLE_CODE
        now, at = time.time(), self.retry_at
        wait = at - now if isinstance(at, (int, float)) and now < at < math.inf else None
        if self.status == 429:
            return _codex_quota_exhausted_error(wait)
        detail = f"HTTP {self.status}" if self.status else "network error"
        return AuthError(f"Codex sign-in refresh is temporarily unavailable ({detail}); your sign-in is kept.",
                         provider="openai-codex", code=TEMPORARILY_UNAVAILABLE_CODE, retryable=True,
                         http_status=self.status, retry_after=wait)


_ProbeOutcome = bool | _ProbeAuth | CodexRefreshFailure | None
_codex_quota_probe_cache: dict[str, tuple[float, _ProbeOutcome]] = {}
_codex_quota_probe_lock = threading.Lock()


def _codex_quota_probe_cache_key(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]


def _mark_adopted_codex_retry(token: str) -> None:
    """A replacement from another process is already the retry, not a new refresh budget."""
    if not token:
        return
    key = _codex_quota_probe_cache_key(token)
    with _codex_quota_probe_lock:
        cached = _codex_quota_probe_cache.get(key)
        now = time.monotonic()
        if not cached or now - cached[0] >= CODEX_QUOTA_PROBE_MIN_INTERVAL_SECONDS:
            _codex_quota_probe_cache[key] = (now, _ProbeAuth.RETRY)
        elif cached[1] is _ProbeAuth.REJECTED:
            _codex_quota_probe_cache[key] = (cached[0], _ProbeAuth.DENIED)


def _codex_usage_probe_url(base_url: Optional[str]) -> str:
    """Resolve the Codex usage endpoint for a probe.

    Mirrors the Codex CLI's PathStyle split: base URLs containing ``/backend-api`` use the ChatGPT
    ``/wham/usage`` path, everything else ``/api/codex/usage``. Kept local so this low-level auth
    module does not import the auxiliary account-usage module.
    """
    normalized = _stripped(base_url).rstrip("/") or _codex_base_url()
    normalized = normalized.removesuffix("/codex")
    prefix = normalized + ("/wham" if "/backend-api" in normalized else "/api/codex")
    return prefix + "/usage"


def _record_codex_quota_exhausted(entry: Any) -> None:
    """Pin a pool entry's cached probe verdict to "not restored" after a live quota 429 (#134327).

    The 429 is first-hand and newer than any cached probe: a "restored" verdict cached minutes before the
    account hit its cap (or a probe still in flight) would otherwise lift the fresh bench on the next selection.
    """
    from hermes_cli.auth import _codex_quota_probe_cache
    token = _stripped(getattr(entry, "access_token", None))
    if token and _is_codex_rate_limit_shaped(
            getattr(entry, "last_error_code", None), getattr(entry, "last_error_reason", None),
            getattr(entry, "last_error_message", None)):
        with _codex_quota_probe_lock:
            _codex_quota_probe_cache[_codex_quota_probe_cache_key(token)] = (time.monotonic(), False)


def _probe_codex_quota_restored(
    access_token: Any, *, base_url: Optional[str] = None,
    min_interval_seconds: float = CODEX_QUOTA_PROBE_MIN_INTERVAL_SECONDS) -> _ProbeOutcome:
    """Only True releases a hold. False means usage-limited, not a failed token refresh.

    Probes are throttled per access token (module-local cache) so the hot selection path can fire
    this freely.
    """
    from hermes_cli.auth import _codex_quota_probe_cache, _nonempty_str
    token = _stripped(access_token)
    # Real Codex access tokens are JWTs. Refusing to probe non-JWT tokens avoids pointless
    # network calls for corrupt/placeholder entries (and keeps hermetic test fixtures offline).
    if not token or not _decode_jwt_claims(token):
        return None
    cache_key = _codex_quota_probe_cache_key(token)
    now = time.monotonic()
    with _codex_quota_probe_lock:
        cached = _codex_quota_probe_cache.get(cache_key)
        retry = False
        if cached is not None and now - cached[0] < min_interval_seconds:
            retry = cached[1] is _ProbeAuth.RETRY
            if not retry:
                return cached[1]
        # Reserve the slot immediately so concurrent selectors don't stampede the endpoint.
        reservation = (now, None)
        _codex_quota_probe_cache[cache_key] = reservation
    result: _ProbeOutcome = None
    try:
        # Account/residency headers from the JWT (required for some account shapes).
        from agent.codex_headers import codex_account_headers
        headers = {
            "Authorization": f"Bearer {token}", "Accept": "application/json",
            "User-Agent": "codex-cli", **codex_account_headers(token)}
        with _codex_http_client(timeout=10.0) as client:
            response = client.get(_codex_usage_probe_url(base_url), headers=headers)
        if response.status_code == 200:
            payload = response.json() or {}
            # A model-scoped allowance (``additional_rate_limits``) at 100% still 429s that
            # model, so it counts against "restored" like the account-wide windows (#97315).
            windows = [payload.get("rate_limit") or {}] + [
                extra.get("rate_limit") or {}
                for extra in (payload.get("additional_rate_limits") or [])
                if isinstance(extra, dict)]
            worst_used: Optional[float] = None
            for rate_limit in windows:
                for key in ("primary_window", "secondary_window"):
                    used = (rate_limit.get(key) or {}).get("used_percent")
                    if isinstance(used, (int, float)):
                        worst_used = max(worst_used or 0.0, float(used))
            if worst_used is not None:
                result = worst_used < 100.0
        elif response.status_code == 401:
            result = _ProbeAuth.DENIED if retry else _ProbeAuth.REJECTED
        elif response.status_code == 429:
            result = False
    except Exception:
        logger.debug("Codex quota probe failed", exc_info=True)
        result = None
    with _codex_quota_probe_lock:
        current = _codex_quota_probe_cache.get(cache_key)
        if current is not reservation:  # a live 429 replaced the slot while this probe was in flight
            result = current[1] if current is not None else None
        else:
            _codex_quota_probe_cache[cache_key] = (now, result)
    return result


def _refresh_expired_codex_probe_token(
    access_token: Any, refresh_token: Any, *,
    min_interval_seconds: float = CODEX_QUOTA_PROBE_MIN_INTERVAL_SECONDS) -> Optional[dict[str, Any]]:
    """Refresh an expired or rejected access token so the quota probe can get a real answer.

    Exhausted pool entries are skipped by the proactive refresh chain (#44799), so by the time
    anything probes with the stored token it has expired; the usage endpoint answers
    ``401 token_expired``, the probe returns None, and the cooldown is kept until
    ``last_error_reset_at`` no matter what happened upstream (top-up, plan upgrade) — #89415.
    Returns the rotated token pair (callers MUST persist it: refresh tokens are single-use) or
    None when no refresh was needed/possible. The cooldown itself is left untouched.

    Shares the probe's per-token throttle: a refresh that keeps failing (revoked grant, network
    down) would otherwise POST to the token endpoint on every credential selection, while the
    probe itself is capped at one call per ``min_interval_seconds``. A failed attempt reserves
    the stale token's probe slot, so neither the refresh nor the doomed 401 probe fire again
    until the interval has elapsed.
    """
    from hermes_cli.auth import _codex_quota_probe_cache
    if not _codex_probe_refresh_due(access_token, refresh_token, min_interval_seconds=min_interval_seconds):
        return None
    token, refresh = _stripped(access_token), _stripped(refresh_token)
    now = time.monotonic()
    key = _codex_quota_probe_cache_key(token)
    with _codex_quota_probe_lock:
        before = _codex_quota_probe_cache.get(key)
    rejected = before is not None and before[1] is _ProbeAuth.REJECTED
    try:
        fresh = refresh_codex_oauth_pure(token, refresh)
    except Exception as exc:
        logger.debug("Codex pre-probe token refresh failed", exc_info=True)
        failure = None
        if isinstance(exc, AuthError) and exc.relogin_required:
            failure = _ProbeAuth.DENIED
        elif isinstance(exc, AuthError) and (exc.code == CODEX_RATE_LIMITED_CODE or exc.retryable):
            failure = CodexRefreshFailure.from_error(exc)
        elif rejected:
            failure = _ProbeAuth.UNAVAILABLE
        with _codex_quota_probe_lock:
            if _codex_quota_probe_cache.get(key) is before:
                _codex_quota_probe_cache[key] = (now, failure)
        return None
    with _codex_quota_probe_lock:
        new_key = _codex_quota_probe_cache_key(fresh["access_token"])
        # Don't replace a newer 429 recorded while the refresh POST was in flight.
        latest = _codex_quota_probe_cache.get(key)
        if latest is not before and latest and latest[1] is False:
            _codex_quota_probe_cache[new_key] = latest
        elif _codex_quota_probe_cache.get(new_key) is (before if new_key == key else None):
            _codex_quota_probe_cache[new_key] = (time.monotonic(), _ProbeAuth.RETRY)
    return fresh


def _codex_probe_refresh_due(
    access_token: Any, refresh_token: Any, *,
    min_interval_seconds: float = CODEX_QUOTA_PROBE_MIN_INTERVAL_SECONDS) -> bool:
    """Whether ``_refresh_expired_codex_probe_token`` would POST: an expired or rejected token with a grant."""
    from hermes_cli.auth import _codex_quota_probe_cache
    token = _stripped(access_token)
    if not token or not _stripped(refresh_token):
        return False
    with _codex_quota_probe_lock:
        cached = _codex_quota_probe_cache.get(_codex_quota_probe_cache_key(token))
    if cached is not None and time.monotonic() - cached[0] < min_interval_seconds:
        return cached[1] is _ProbeAuth.REJECTED
    return _codex_access_token_is_expiring(token, 0)


def _codex_pool_owner_store() -> Optional[Path]:
    """Store that owns the openai-codex pool rows (None = the active profile's).

    Same owner rule as ``persist_pool_entries``: a profile with no Codex rows of its own
    borrows the global-root pool, so writes to those rows must land where they live."""
    from agent.credential_pool import _borrowed_single_use_pool_root, _profile_owns_pool_provider
    return None if _profile_owns_pool_provider("openai-codex") else _borrowed_single_use_pool_root()


def _rotate_expired_codex_pool_entry(entry: dict[str, Any]) -> Optional[str]:
    """Refresh an expired or rejected pool row's grant in the store that owns it; return the row's new token.

    Owner lookup, re-read, single-use POST and write-back are one transaction. The active store's
    lock pins ownership (a profile gaining Codex rows of its own writes under it), and the owner's
    lock serialises peers holding the same grant. Resolving the owner after the POST could write
    the rotated pair to a store that no longer holds the row. A row a peer already rotated is
    adopted, never re-POSTed. None = nothing to refresh, or the refresh failed."""
    from hermes_cli.auth import _auth_file_path, _auth_store_lock, _load_auth_store, _save_auth_store
    grant = (_stripped(entry.get("access_token")), _stripped(entry.get("refresh_token")))
    if not _codex_probe_refresh_due(*grant):
        return None
    lock_timeout = max(float(AUTH_LOCK_TIMEOUT_SECONDS), 25.0)  # outlive a peer's 20 s POST
    fresh: Optional[dict[str, Any]] = None
    try:
        with _auth_store_lock(lock_timeout):
            target = _codex_pool_owner_store()
            with _auth_store_lock(lock_timeout, target_path=target):
                auth_store = _load_auth_store(target)
                disk_entry = next((row for row in _codex_pool_dicts(_pool_entries(auth_store, "openai-codex"))
                                   if row.get("id") == entry.get("id")), None)
                if disk_entry is None:
                    return None
                disk_grant = (_stripped(disk_entry.get("access_token")),
                              _stripped(disk_entry.get("refresh_token")))
                if disk_grant != grant:
                    _mark_adopted_codex_retry(disk_grant[0])
                    return disk_grant[0] or None  # a peer rotated it: newer than ours, and spent
                probe_atomic_write(target or _auth_file_path(), 4096)  # never spend a token it can't save
                fresh = _refresh_expired_codex_probe_token(*grant)
                if fresh:
                    disk_entry.update(fresh)
                    _save_auth_store(auth_store, target_path=target)
    except Exception:
        logger.debug("Failed to rotate the expired Codex pool row", exc_info=True)
    return fresh["access_token"] if fresh else None


def _probe_codex_pool_entry_quota_restored(entry: dict[str, Any]) -> Optional[bool]:
    """``_probe_codex_quota_restored`` for a pool entry; rotate once on expiry or rejection."""
    token = _stripped(entry.get("access_token"))
    rotated = _rotate_expired_codex_pool_entry(entry)
    if rotated:
        # Keep the caller's metadata in sync with the persisted row: the scoped cooldown clear
        # below must match the row's current token, not the stale one that entered here.
        token = entry["access_token"] = rotated
    if not token:
        return None
    # The row keeps the canonical URL; a gateway key belongs to its route host (#121486).
    base = _codex_pool_route_base_url(entry.get("base_url"))
    result = _probe_codex_quota_restored(token, base_url=base)
    if not rotated and result is _ProbeAuth.REJECTED:
        rotated = _rotate_expired_codex_pool_entry(entry)
        if rotated:
            token = entry["access_token"] = rotated
        # A failed POST also records its verdict in the throttled probe slot.
        result = _probe_codex_quota_restored(token, base_url=base)
    _raise_codex_probe_auth_error(result)
    return result if isinstance(result, bool) else None


def _recent_codex_probe(token: str) -> _ProbeOutcome:
    """Read a recent verdict without starting a probe or extending its throttle."""
    from hermes_cli.auth import _codex_quota_probe_cache
    with _codex_quota_probe_lock:
        cached = _codex_quota_probe_cache.get(_codex_quota_probe_cache_key(token))
    if cached and time.monotonic() - cached[0] < CODEX_QUOTA_PROBE_MIN_INTERVAL_SECONDS:
        return cached[1]
    return None


def _check_codex_mirrored_probe(token: str) -> None:
    outcome = _recent_codex_probe(token)
    if outcome is not False and not isinstance(outcome, (_ProbeAuth, CodexRefreshFailure)):
        return
    for row in _codex_pool_cooling_rows():
        if row["access_token"] == token:
            _raise_codex_probe_auth_error(outcome)
            if outcome is False:
                reset = row.get("reset_at")
                raise _codex_quota_exhausted_error(max(0.0, reset - time.time()) if reset else None)


def _raise_codex_probe_auth_error(auth: _ProbeOutcome) -> None:
    if isinstance(auth, CodexRefreshFailure):
        raise auth.error()
    if auth is _ProbeAuth.UNAVAILABLE:
        raise AuthError("Could not refresh the Codex sign-in. Try again later.", provider="openai-codex",
                        code="codex_refresh_unavailable", retryable=True)
    if auth in (_ProbeAuth.REJECTED, _ProbeAuth.DENIED):
        raise _codex_err(
            f"Codex authentication failed (401). Sign in again with `{_codex_relogin_command()}`.",
            "codex_auth_failed", relogin=True)


def clear_codex_pool_quota_cooldowns(access_token: Optional[str] = None) -> int:
    """Clear rate-limit cooldowns on persisted openai-codex pool entries.

    Called after the upstream quota is KNOWN to be restored (a ``/usage reset`` redemption or a
    positive live probe) so auth.json stops freezing credentials behind a stale
    ``last_error_reset_at``. With *access_token* only the matching entry clears; otherwise every
    rate-limited entry does. Account-specific reset and probe callers must pass the token so an
    unrelated exhausted pool entry cannot be reactivated.
    """
    from hermes_cli.auth import _auth_store_lock, _load_auth_store, _save_auth_store
    cleared = 0
    try:
        target = _codex_pool_owner_store()
        with _auth_store_lock(target_path=target):
            auth_store = _load_auth_store(target)
            for entry in _codex_pool_dicts(_pool_entries(auth_store, "openai-codex")):
                if access_token and str(entry.get("access_token") or "") != access_token:
                    continue
                if _entry_is_rate_limit_exhausted(entry):
                    _clear_pool_entry_status(entry)
                    cleared += 1
            if cleared:
                _save_auth_store(auth_store, target_path=target)
    except Exception:
        logger.debug("Failed to clear Codex pool quota cooldowns", exc_info=True)
    return cleared


def _codex_pool_dicts(entries: Optional[list[Any]]) -> Iterator[dict[str, Any]]:
    for entry in entries or ():
        if isinstance(entry, dict):
            yield entry


def _codex_pool_rate_limit_status() -> Optional[dict[str, Any]]:
    """Return metadata for a pool-only Codex credential in quota cooldown.

    Reads through ``read_credential_pool`` so a named profile with no Codex rows of its own sees
    the global-root pool (the per-provider fallback every other pool read uses)."""
    return next(iter(_codex_pool_cooling_rows()), None)


def _pool_entry_exhausted_until(entry: dict[str, Any], *, sole_credential: bool = False) -> Optional[float]:
    """Cooldown deadline matching ``CredentialPool._exhausted_until`` (None when not exhausted or undated)."""
    from agent.credential_pool import PooledCredential, _exhausted_until
    return _exhausted_until(
        PooledCredential.from_dict("openai-codex", entry),
        sole_credential=sole_credential,
    )


def _pool_entry_is_unusable(entry: dict[str, Any], now: float, *, sole_credential: bool = False) -> bool:
    """True when *entry* is dead or still inside a non-quota (auth/error) exhaustion window."""
    status = entry.get("last_status")
    if status == "dead":
        return True
    if status == "exhausted" and not _entry_is_rate_limit_exhausted(entry):
        until = _pool_entry_exhausted_until(entry, sole_credential=sole_credential)
        return until is None or until > now
    return False


def _pool_entry_in_cooldown(entry: dict[str, Any], now: float, *, sole_credential: bool = False) -> bool:
    """True when *entry* is inside an explicit future cooldown or active quota-exhaustion TTL."""
    from agent.credential_pool import _parse_absolute_timestamp
    reset_at = _parse_absolute_timestamp(entry.get("last_error_reset_at"))
    if reset_at is not None:
        return reset_at > now
    if _entry_is_rate_limit_exhausted(entry):
        until = _pool_entry_exhausted_until(entry, sole_credential=sole_credential)
        return until is None or until > now
    return False


def _codex_pool_cooling_rows() -> list[dict[str, Any]]:
    """Status metadata of every pool-only Codex credential in quota cooldown, in pool order."""
    from hermes_cli.auth import _nonempty_str, read_credential_pool
    from agent.credential_pool import _parse_absolute_timestamp
    rows: list[dict[str, Any]] = []
    try:
        now = time.time()
        entries = list(_codex_pool_dicts(read_credential_pool("openai-codex")))
        sole = sum(1 for e in entries if e.get("last_status") != "dead") <= 1
        for entry in entries:
            token = entry.get("access_token")
            if not _nonempty_str(token) or not _entry_is_rate_limit_exhausted(entry):
                continue
            if _pool_entry_in_cooldown(entry, now, sole_credential=sole):
                reset_at = _parse_absolute_timestamp(entry.get("last_error_reset_at"))
                rows.append({
                    "label": entry.get("label"), "last_refresh": entry.get("last_refresh"),
                    "reset_at": reset_at, "reason": entry.get("last_error_reason"),
                    "message": entry.get("last_error_message"), "access_token": token.strip(),
                    "refresh_token": entry.get("refresh_token"), "id": entry.get("id"),
                    "base_url": entry.get("base_url")})
    except Exception:
        logger.debug("Codex pool rate-limit lookup failed", exc_info=True)
    return rows


def _pool_entries(auth_store: dict[str, Any], provider_id: str) -> Optional[list[Any]]:
    """``auth_store["credential_pool"][provider_id]`` when it is a list, else None."""
    pool = auth_store.get("credential_pool")
    entries = pool.get(provider_id) if isinstance(pool, dict) else None
    return entries if isinstance(entries, list) else None


def _pool_codex_credential(exclude_access_tokens: Collection[str] = ()) -> tuple[str, str]:
    """``(access_token, row base_url)`` of the first pool entry with a non-empty access_token that is
    not dead or in an active exhaustion cooldown window, so the caller routes the token to the host
    that row belongs to; ``("", "")`` when none is usable.

    ``exclude_access_tokens`` skips the entry mirroring a dead singleton (after a terminal singleton
    refresh failure that row carries the same expired token, so returning it would replay the
    failure instead of finding a healthy survivor, #136151) and rows whose refresh already failed.

    Fallback for ``resolve_codex_runtime_credentials`` when the singleton has no creds; reads
    through ``read_credential_pool`` so a profile inherits the global-root pool (#34143)."""
    from hermes_cli.auth import _nonempty_str, read_credential_pool
    now = time.time()
    try:
        entries = list(_codex_pool_dicts(read_credential_pool("openai-codex")))
        sole = sum(1 for e in entries if e.get("last_status") != "dead") <= 1
        for entry in entries:
            token = entry.get("access_token")
            if (
                _nonempty_str(token)
                and not _pool_entry_is_unusable(entry, now, sole_credential=sole)
                and not _pool_entry_in_cooldown(entry, now, sole_credential=sole)
            ):
                if token.strip() in exclude_access_tokens:
                    continue
                return token.strip(), _stripped(entry.get("base_url"))
    except Exception:
        logger.debug("Codex pool fallback lookup failed", exc_info=True)
    return "", ""

def _codex_singleton_is_refreshable() -> bool:
    """True when the stored singleton has a refresh grant runtime has not terminally rejected."""
    from hermes_cli.auth import _load_auth_store, _load_provider_state, _nonempty_str
    try:
        raw = (_load_provider_state(_load_auth_store(), "openai-codex") or {}).get("tokens")
    except (OSError, ValueError, AuthError):
        return False
    if not isinstance(raw, dict) or not _nonempty_str(raw.get("refresh_token")):
        return False
    return _refresh_grant_fingerprint(raw.get("refresh_token")) not in _TERMINALLY_REJECTED_CODEX_GRANTS


def _pool_row_is_refreshable(entry: dict[str, Any]) -> bool:
    from hermes_cli.auth import _nonempty_str
    rt = entry.get("refresh_token")
    return _nonempty_str(rt) and _refresh_grant_fingerprint(rt) not in _TERMINALLY_REJECTED_CODEX_GRANTS

def resolve_codex_catalog_credentials() -> tuple[str, str]:
    """``(access_token, base_url)`` for read-only model-catalog discovery; ``("", "")`` when none.

    A usage-limit cooldown gates inference, not listing: the Codex ``/models`` endpoint still
    answers for an exhausted account, so the picker must not fall back to a stale or hardcoded
    catalog for the days a weekly limit can last. Never borrow another account's catalog when the
    runtime path will refresh and select an expired primary instead, and never pick dead or
    auth-failed exhausted rows ahead of valid quota-cooled ones. Every row is routed to its own
    host (#121486). Never refreshes or writes.
    """
    from hermes_cli import auth  # call-time lookup: the facade name callers and tests patch
    from hermes_cli.auth import _nonempty_str, read_credential_pool

    primary: tuple[str, str] = ("", "")
    primary_source = ""
    try:
        creds = auth.resolve_codex_runtime_credentials(read_only=True)
        primary = str(creds.get("api_key") or ""), str(creds.get("base_url") or "")
        primary_source = str(creds.get("source") or "")
        if primary[0] and not _codex_access_token_is_expiring(primary[0], 0):
            return primary
        # Runtime refreshes and selects a refreshable singleton, so never list another account's
        # gated models in its place.
        if primary[0] and primary_source == "hermes-auth-store" and _codex_singleton_is_refreshable():
            return primary
    except AuthError as exc:
        # A missing singleton is not fatal to discovery: its credential pool may still list.
        if exc.code != CODEX_RATE_LIMITED_CODE and not exc.relogin_required:
            return "", ""

    now = time.time()
    non_cooling: list[dict[str, Any]] = []
    cooling: list[dict[str, Any]] = []
    try:
        entries = list(_codex_pool_dicts(read_credential_pool("openai-codex")))
        sole = sum(1 for e in entries if e.get("last_status") != "dead") <= 1
        for entry in entries:
            token = entry.get("access_token")
            if not _nonempty_str(token) or _pool_entry_is_unusable(entry, now, sole_credential=sole):
                continue
            (cooling if _pool_entry_in_cooldown(entry, now, sole_credential=sole) else non_cooling).append(entry)
    except Exception:
        logger.debug("Codex catalog pool lookup failed", exc_info=True)

    # When the expired primary pool row can still refresh, direct runtime resolution refreshes
    # and selects it — so do not advertise another account's gated models in its place.
    if primary[0] and primary_source == "credential_pool" and any(
        _stripped(e.get("access_token")) == primary[0] and _pool_row_is_refreshable(e)
        for e in non_cooling
    ):
        return primary
    for entry in (*non_cooling, *cooling):
        token = _stripped(entry.get("access_token"))
        if not _codex_access_token_is_expiring(token, 0):
            return token, _codex_pool_route_base_url(_stripped(entry.get("base_url")))
    if primary[0]:
        return primary
    # Nothing live anywhere: an expired token is still the principal's state (its picker view is
    # the static fallback), which the cache fingerprint distinguishes from "no credentials".
    for entry in (*non_cooling, *cooling):
        token = _stripped(entry.get("access_token"))
        if token:
            return token, _codex_pool_route_base_url(_stripped(entry.get("base_url")))
    return "", ""

def _login_openai_codex(args, pconfig: ProviderConfig, *, force_new_login: bool = False) -> None:
    """OpenAI Codex login: device code by default, browser PKCE when opted in (``--browser`` /
    ``auth.codex_login_flow``). Tokens stored in ~/.hermes/auth.json."""
    from hermes_cli.auth import (
        _codex_access_token_is_expiring, _import_codex_cli_tokens,
        _offer_existing_oauth_credentials, _print_login_success, _prompt_yes_no, _save_codex_tokens,
        _update_config_for_provider, resolve_codex_runtime_credentials)
    from hermes_cli.auth_codex_browser import codex_oauth_login
    del pconfig  # kept for parity with other provider login helpers
    if not force_new_login:
        if _offer_existing_oauth_credentials(
            "openai-codex", resolve=resolve_codex_runtime_credentials,
            is_expiring=_codex_access_token_is_expiring, display_name="Codex",
            default_base_url=DEFAULT_CODEX_BASE_URL,
            expired_notice="Existing Codex credentials are expired. Starting fresh login..."):
            return
        cli_tokens = _import_codex_cli_tokens()
        if cli_tokens:
            print("Found existing Codex CLI credentials at ~/.codex/auth.json")
            print("Hermes will create its own session to avoid conflicts with Codex CLI / VS Code.")
            if _prompt_yes_no(
                "Import these credentials? (a separate login is recommended) [y/N]: ", default="n"):
                _save_codex_tokens(cli_tokens)
                config_path = _update_config_for_provider("openai-codex", _codex_base_url())
                print()
                print("Credentials imported. Note: if Codex CLI refreshes its token,")
                print("Hermes will keep working independently with its own session.")
                print(f"  Config updated: {config_path} (model.provider=openai-codex)")
                return

    # Run a fresh OAuth flow — Hermes gets its own session (device code unless the user opted in
    # to the browser flow).
    print()
    creds = codex_oauth_login(args)
    _save_codex_tokens(creds["tokens"], creds.get("last_refresh"))
    config_path = _update_config_for_provider(
        "openai-codex", creds.get("base_url", DEFAULT_CODEX_BASE_URL))
    _print_login_success("openai-codex", config_path, show_auth_state=True)


def _codex_login_rate_limited_error(response: httpx.Response, *, during: str = "") -> AuthError:
    """AuthError for a 429 from OpenAI's device-auth endpoints (throttle, not credential fault)."""
    # Upstream rate-limit / usage-quota exhaustion on the token endpoint. The stored refresh token is still
    # valid here — re-authenticating cannot lift a quota cap. Classify distinctly from auth failures so
    # callers surface a "retry later" notice instead of a misleading "run hermes auth" prompt (see issue
    # #32790).
    retry_after = _parse_retry_after_seconds(getattr(response, "headers", None))
    wait_hint = (
        f" Try again in about {retry_after}s." if retry_after is not None
        else " Wait a minute and run the login again.")
    return _codex_err(
        f"OpenAI is rate-limiting Codex login requests (HTTP 429){during}. "
        f"This is a temporary throttle on OpenAI's side, not a credential problem.{wait_hint}",
        CODEX_RATE_LIMITED_CODE)


def _codex_request_device_code(issuer: str, client_id: str) -> dict[str, Any]:
    """Step 1 of the Codex device flow: request a user code, retrying capped on HTTP 429.

    OpenAI rate-limits this request when login is attempted too often from one IP/account — retry
    with capped backoff (honoring ``Retry-After``) before surfacing an actionable message.
    """
    max_attempts = 4
    for attempt in range(1, max_attempts + 1):
        resp = _codex_login_post(
            f"{issuer}/api/accounts/deviceauth/usercode", json={"client_id": client_id},
            headers={"Content-Type": "application/json"},
            failure=("Failed to request device code", "device_code_request_failed"))
        if resp.status_code != 429:
            break
        if attempt < max_attempts:
            # Exponential backoff (2s, 4s, 8s) capped, preferring the server's Retry-After.
            retry_after = _parse_retry_after_seconds(getattr(resp, "headers", None))
            delay = max(1, min(int(retry_after if retry_after is not None else 2 ** attempt), 60))
            print(f"OpenAI is rate-limiting login requests (429); retrying in {delay}s...")
            time.sleep(delay)
    if resp.status_code == 429:
        raise _codex_login_rate_limited_error(resp)
    if resp.status_code != 200:
        raise _codex_err(
            f"Device code request returned status {resp.status_code}.", "device_code_request_error")
    device_data = resp.json()
    device_data["interval"] = max(3, int(device_data.get("interval", "5")))
    if not device_data.get("user_code", "") or not device_data.get("device_auth_id", ""):
        raise _codex_err("Device code response missing required fields.", "device_code_incomplete")
    return device_data


def _codex_poll_authorization_code(
    issuer: str, *, device_auth_id: str, user_code: str, poll_interval: int) -> dict[str, Any]:
    """Step 3 of the Codex device flow: poll until sign-in completes (403/404 = still pending)."""
    max_wait = 15 * 60  # 15 minutes
    max_consecutive_blips = 6  # survives transient drops, still fails fast on a dead network
    start = time.monotonic()
    code_resp = None
    try:
        with _codex_http_client(timeout=httpx.Timeout(15.0)) as client:
            consecutive_blips = 0
            while time.monotonic() - start < max_wait:
                time.sleep(poll_interval)
                try:
                    poll_resp = client.post(
                        f"{issuer}/api/accounts/deviceauth/token",
                        json={"device_auth_id": device_auth_id, "user_code": user_code},
                        headers={"Content-Type": "application/json"})
                except Exception as exc:
                    if not _is_transient_transport_error(exc):
                        raise _codex_err(
                            f"Device auth polling request failed: {exc}{_ssl_interop_hint(exc)}",
                            "device_code_poll_error") from exc
                    consecutive_blips += 1
                    if consecutive_blips >= max_consecutive_blips:
                        raise _codex_err(
                            f"Device auth polling request failed after {consecutive_blips} consecutive"
                            f" transport errors: {exc}{_ssl_interop_hint(exc)}",
                            "device_code_poll_error") from exc
                    print("Transient network error while waiting for sign-in; retrying...")
                    continue
                consecutive_blips = 0
                if poll_resp.status_code == 200:
                    code_resp = poll_resp.json()
                    break
                if poll_resp.status_code not in {403, 404}:  # 403/404 = user hasn't finished yet
                    raise _codex_err(
                        f"Device auth polling returned status {poll_resp.status_code}.",
                        "device_code_poll_error")
    except KeyboardInterrupt:
        print("\nLogin cancelled.")
        raise SystemExit(130)
    if code_resp is None:
        raise _codex_err("Login timed out after 15 minutes.", "device_code_timeout")
    return code_resp


def _codex_exchange_authorization_code(
    issuer: str, client_id: str, code_resp: dict[str, Any]) -> dict[str, Any]:
    """Step 4 of the Codex device flow: swap the authorization code for tokens."""
    authorization_code = code_resp.get("authorization_code", "")
    code_verifier = code_resp.get("code_verifier", "")
    if not authorization_code or not code_verifier:
        raise _codex_err(
            "Device auth response missing authorization_code or code_verifier.",
            "device_code_incomplete_exchange")
    token_resp = _codex_login_post(
        CODEX_OAUTH_TOKEN_URL,
        data={
            "grant_type": "authorization_code", "code": authorization_code,
            "redirect_uri": f"{issuer}/deviceauth/callback", "client_id": client_id,
            "code_verifier": code_verifier},
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        failure=("Token exchange failed", "token_exchange_failed"))
    if token_resp.status_code == 429:
        raise _codex_login_rate_limited_error(token_resp, during=" during token exchange")
    if token_resp.status_code != 200:
        raise _codex_err(
            f"Token exchange returned status {token_resp.status_code}.", "token_exchange_error")
    tokens = token_resp.json()
    if not tokens.get("access_token", ""):
        raise _codex_err(
            "Token exchange did not return an access_token.", "token_exchange_no_access_token")
    return tokens


def _codex_device_code_login() -> dict[str, Any]:
    """Run the OpenAI device code login flow and return credentials dict."""
    from hermes_cli.auth import _utc_now_z
    issuer, client_id = "https://auth.openai.com", CODEX_OAUTH_CLIENT_ID
    device_data = _codex_request_device_code(issuer, client_id)
    user_code = device_data["user_code"]

    # Step 2: Show user the code
    print("To continue, follow these steps:\n")
    print("  1. Open this URL in your browser:")
    print(f"     \033[94m{issuer}/codex/device\033[0m\n")
    print("  2. Enter this code:")
    print(f"     \033[94m{user_code}\033[0m\n")
    print("Waiting for sign-in... (press Ctrl+C to cancel)")
    code_resp = _codex_poll_authorization_code(
        issuer, device_auth_id=device_data["device_auth_id"], user_code=user_code,
        poll_interval=device_data["interval"])
    tokens = _codex_exchange_authorization_code(issuer, client_id, code_resp)
    # Return tokens for the caller to persist (never writes to ~/.codex/)
    return {
        "tokens": {
            "access_token": tokens.get("access_token", ""),
            "refresh_token": tokens.get("refresh_token", "")},
        "base_url": _codex_base_url(), "last_refresh": _utc_now_z(), "auth_mode": "chatgpt",
        "source": "device-code"}
