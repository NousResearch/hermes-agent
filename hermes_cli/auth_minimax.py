"""MiniMax OAuth (user-code grant) login, refresh and runtime credentials.

Split out of ``hermes_cli/auth.py``; origin helpers are imported lazily per function so
``hermes_cli.auth.<helper>`` patches still intercept and no cycle forms.
"""

from __future__ import annotations

import logging
import base64
import contextvars
import hashlib
import json
import threading
import time
import uuid
from concurrent.futures import Future
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any, Callable, Dict, Optional, TYPE_CHECKING
from urllib.parse import urlparse
from hermes_cli.auth_constants import (
    AUTH_LOCK_TIMEOUT_SECONDS, AuthError, MINIMAX_OAUTH_GRANT_TYPE, MINIMAX_OAUTH_REFRESH_SKEW_SECONDS, MINIMAX_OAUTH_SCOPE,
    _FORM_JSON_HEADERS, _minimax_err, httpx,
)
from hermes_cli.auth_codex import probe_atomic_write

if TYPE_CHECKING:  # annotation-only; the runtime import would be a cycle
    from hermes_cli.auth import ProviderConfig
logger = logging.getLogger("hermes_cli.auth")

_MINIMAX_OAUTH_ERROR_BODY_LIMIT = 16 * 1024

_REFRESH_WAIT_SECONDS = 15.0  # how long a caller waits for a refresh, its own or another process's
# How long the refresh itself waits for the answer. MiniMax may have replaced the single-use refresh token when
# the request arrived, so an answer that comes after the caller left holds the only usable one.
_LATE_ANSWER_SECONDS = 120.0


def _minimax_response_error_text(response: httpx.Response, *, limit: int = _MINIMAX_OAUTH_ERROR_BODY_LIMIT) -> str:
    """Return a bounded error body from a streamed MiniMax OAuth response."""
    limit = max(0, int(limit))
    try:
        if getattr(response, "is_stream_consumed", False):
            text = response.text
            return text[:limit] + ("...[truncated]" if len(text) > limit else "")
        # Read at most limit+1 bytes so truncation can be detected without buffering the whole body.
        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_bytes():
            if not chunk:
                continue
            chunks.append(chunk[: limit + 1 - total])
            total += len(chunks[-1])
            if total > limit:
                break
        raw = b"".join(chunks)
        text = raw[:limit].decode(response.encoding or "utf-8", errors="replace")
        return text + ("...[truncated]" if len(raw) > limit else "")
    finally:
        response.close()


def _minimax_post_form(client: httpx.Client, url: str, *, data: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
    """POST a MiniMax OAuth form without eagerly reading error bodies."""
    response = client.send(client.build_request("POST", url, data=data, headers=headers), stream=True)
    if response.status_code == 200:
        response.read()
    return response


def _minimax_pkce_pair() -> tuple:
    """Generate (code_verifier, code_challenge_S256, state) for MiniMax OAuth."""
    import secrets
    verifier = secrets.token_urlsafe(64)[:96]
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    return verifier, challenge, secrets.token_urlsafe(16)


def _normalize_minimax_verification_uri(uri: str) -> str:
    """Rewrite the stale ``www.minimax.io/oauth-authorize`` approval URL, keeping the query.

    MiniMax still returns that host, which now redirects to its marketing page; the approval page
    lives on ``platform.minimax.io``. Any other URL is returned unchanged.
    """
    parsed = urlparse(uri)
    if (parsed.scheme in {"http", "https"} and parsed.netloc.lower() == "www.minimax.io"
            and parsed.path.rstrip("/") == "/oauth-authorize"):
        return parsed._replace(netloc="platform.minimax.io").geturl()
    return uri


def _minimax_request_user_code(
    client: httpx.Client, *, portal_base_url: str, client_id: str, code_challenge: str, state: str
) -> dict[str, Any]:
    response = _minimax_post_form(
        client,
        f"{portal_base_url}/oauth/code",
        data={
            "response_type": "code", "client_id": client_id, "scope": MINIMAX_OAUTH_SCOPE,
            "code_challenge": code_challenge, "code_challenge_method": "S256", "state": state,
        },
        headers={**_FORM_JSON_HEADERS, "x-request-id": str(uuid.uuid4())},
    )
    if response.status_code != 200:
        body = _minimax_response_error_text(response)
        raise _minimax_err(f"MiniMax OAuth authorization failed: {body or response.reason_phrase}", "authorization_failed")
    payload = response.json()
    for field in ("user_code", "verification_uri", "expired_in"):
        if field not in payload:
            raise _minimax_err(f"MiniMax OAuth response missing field: {field}", "authorization_incomplete")
    if payload.get("state") != state:
        raise _minimax_err("MiniMax OAuth state mismatch (possible CSRF).", "state_mismatch")
    payload["verification_uri"] = _normalize_minimax_verification_uri(str(payload["verification_uri"]))
    return payload


def _minimax_expired_in_looks_like_unix_ms(expired_in: int, *, now_ms: int) -> bool:
    """True if ``expired_in`` is plausibly a unix-ms absolute time (vs TTL seconds)."""
    return int(expired_in) > (now_ms // 2)


def _minimax_resolve_token_expiry_unix(expired_in: int, *, now: datetime) -> float:
    """Return access-token expiry as unix seconds (MiniMax uses ms epoch or TTL seconds)."""
    raw = int(expired_in)
    if _minimax_expired_in_looks_like_unix_ms(raw, now_ms=int(now.timestamp() * 1000)):
        return raw / 1000.0
    return now.timestamp() + max(1, raw)


def _minimax_expiry_fields(expired_in: Any) -> dict[str, Any]:
    """``obtained_at`` / ``expires_at`` / ``expires_in`` derived from a MiniMax ``expired_in``."""
    now = datetime.now(UTC)
    expires_at_unix = _minimax_resolve_token_expiry_unix(int(expired_in), now=now)
    return {
        "obtained_at": now.isoformat(),
        "expires_at": datetime.fromtimestamp(expires_at_unix, tz=UTC).isoformat(),
        "expires_in": max(0, int(expires_at_unix - now.timestamp())),
    }


def _minimax_poll_token(
    client: httpx.Client, *, portal_base_url: str, client_id: str,
    user_code: str, code_verifier: str, expired_in: int, interval_ms: Optional[int],
) -> dict[str, Any]:
    # expired_in is a unix-ms timestamp upstream (OpenClaw) but small values are TTL seconds.
    deadline = _minimax_resolve_token_expiry_unix(expired_in, now=datetime.now(UTC))
    interval = max(2.0, (interval_ms or 2000) / 1000.0)

    while time.time() < deadline:
        response = _minimax_post_form(
            client,
            f"{portal_base_url}/oauth/token",
            data={
                "grant_type": MINIMAX_OAUTH_GRANT_TYPE, "client_id": client_id,
                "user_code": user_code, "code_verifier": code_verifier,
            },
            headers=_FORM_JSON_HEADERS,
        )
        if response.status_code != 200:
            error_text = _minimax_response_error_text(response)
            try:
                payload = json.loads(error_text) if error_text else {}
            except Exception:
                payload = {}
            msg = (payload.get("base_resp", {}) or {}).get("status_msg") or error_text
            raise _minimax_err(f"MiniMax OAuth error: {msg or 'unknown'}", "token_exchange_failed")
        try:
            payload = response.json() if response.text else {}
        except Exception:
            payload = {}

        status = payload.get("status")
        if status == "error":
            raise _minimax_err("MiniMax OAuth reported an error. Please try again later.", "authorization_denied")
        if status == "success":
            if not all(payload.get(k) for k in ("access_token", "refresh_token", "expired_in")):
                raise _minimax_err("MiniMax OAuth success payload missing required token fields.", "token_incomplete")
            return payload
        # "pending" or any other status -> keep polling
        time.sleep(interval)

    raise _minimax_err("MiniMax OAuth timed out before authorization completed.", "timeout")


def _minimax_save_auth_state(
        auth_state: dict[str, Any], *, set_active: bool = True, source_path: Optional[Path] = None,
        replaces: Optional[str] = None) -> dict[str, Any]:
    """Persist MiniMax OAuth state to Hermes auth store (~/.hermes/auth.json).

    ``set_active=False`` rewrites credentials without making minimax-oauth the
    active provider (``_save_provider_state_to_source``'s rule: a token refresh
    rewrites credentials, not the user's choice of provider); only
    ``_minimax_oauth_login`` — the user just chose the provider — sets active.

    ``source_path`` is the store a rewritten grant was read from (default: the active profile's). A
    named profile may be using the root's grant: saving the rotated single-use pair in the profile
    would leave the root, and every other profile reading it, with a spent refresh token.

    ``replaces`` is the refresh token the new state came from: when the store no longer holds it, a sign-in or
    sign-out happened meanwhile and nothing is written. That save waits long for the lock: the state holds the
    only usable token. Returns the state the store holds afterwards.
    """
    from hermes_cli.auth import (
        _auth_store_lock, _load_auth_store, _provider_state_in, _save_auth_store, _save_provider_state_to_source,
        _store_provider_state)
    wait = AUTH_LOCK_TIMEOUT_SECONDS if replaces is None else _LATE_ANSWER_SECONDS
    with _auth_store_lock(wait), _auth_store_lock(wait, target_path=source_path):
        if replaces is not None:
            stored = _provider_state_in(_load_auth_store(source_path), "minimax-oauth") or {}
            if stored.get("refresh_token") != replaces:
                return stored
        auth_store = _load_auth_store()
        if source_path is not None:
            _save_provider_state_to_source(auth_store, "minimax-oauth", auth_state, source_path)
            return auth_state
        _store_provider_state(auth_store, "minimax-oauth", auth_state, set_active=set_active)
        _save_auth_store(auth_store)
        return auth_state


def _minimax_oauth_login(*, region: str = "global", open_browser: bool = True, timeout_seconds: float = 15.0) -> dict[str, Any]:
    """Run MiniMax OAuth flow, persist tokens, return auth state dict."""
    from hermes_cli.auth import PROVIDER_REGISTRY, _can_open_graphical_browser, _is_remote_session, _minimax_pkce_pair, _minimax_request_user_code, _minimax_save_auth_state, _print_device_code_instructions
    pconfig = PROVIDER_REGISTRY["minimax-oauth"]
    if region == "cn":
        portal_base_url = pconfig.extra["cn_portal_base_url"]
        inference_base_url = pconfig.extra["cn_inference_base_url"]
    else:
        portal_base_url = pconfig.portal_base_url
        inference_base_url = pconfig.inference_base_url

    verifier, challenge, state = _minimax_pkce_pair()

    if _is_remote_session():
        open_browser = False

    print(f"Starting Hermes login via MiniMax ({region}) OAuth...")
    print(f"Portal: {portal_base_url}")

    with httpx.Client(timeout=httpx.Timeout(timeout_seconds), headers={"Accept": "application/json"},
                      follow_redirects=True) as client:
        code_data = _minimax_request_user_code(
            client, portal_base_url=portal_base_url, client_id=pconfig.client_id, code_challenge=challenge, state=state,
        )
        _print_device_code_instructions(
            str(code_data["verification_uri"]), str(code_data["user_code"]),
            open_browser=open_browser and _can_open_graphical_browser(),
        )

        interval_raw = code_data.get("interval")
        print("Waiting for approval...")

        token_data = _minimax_poll_token(
            client, portal_base_url=portal_base_url, client_id=pconfig.client_id,
            user_code=str(code_data["user_code"]), code_verifier=verifier,
            expired_in=int(code_data["expired_in"]),
            interval_ms=int(interval_raw) if interval_raw is not None else None,
        )

    auth_state = {
        "provider": "minimax-oauth",
        "region": region,
        "portal_base_url": portal_base_url,
        "inference_base_url": inference_base_url,
        "client_id": pconfig.client_id,
        "scope": MINIMAX_OAUTH_SCOPE,
        "token_type": token_data.get("token_type", "Bearer"),
        "access_token": token_data["access_token"],
        "refresh_token": token_data["refresh_token"],
        "resource_url": token_data.get("resource_url"),
        **_minimax_expiry_fields(token_data["expired_in"]),
    }

    _minimax_save_auth_state(auth_state)
    print("\u2713 MiniMax OAuth login successful.")
    if msg := token_data.get("notification_message"):
        print(f"Note from MiniMax: {msg}")
    return auth_state


def _minimax_token_is_fresh(state: dict[str, Any]) -> bool:
    """True while the access token outlives the refresh skew; an unreadable expiry counts as expired."""
    try:
        expires_at = datetime.fromisoformat(state.get("expires_at", "")).timestamp()
    except (TypeError, ValueError, OverflowError, OSError):
        return False
    return (expires_at - time.time()) > MINIMAX_OAUTH_REFRESH_SKEW_SECONDS


def _refresh_minimax_oauth_state(
        state: dict[str, Any], *, timeout_seconds: float | httpx.Timeout = 15.0, force: bool = False,
        source_path: Optional[Path] = None) -> dict[str, Any]:
    """Refresh MiniMax OAuth access token if close to expiry (or forced); saved to *source_path*, where it was read."""
    from hermes_cli.auth import _auth_file_path, _minimax_save_auth_state
    if not state.get("refresh_token"):
        raise _minimax_err("MiniMax OAuth state has no refresh_token; please re-login.", "no_refresh_token", relogin=True)
    if not force and _minimax_token_is_fresh(state):
        return state

    probe_atomic_write(source_path or _auth_file_path(), 4096)  # never spend a token it can't save
    with httpx.Client(timeout=httpx.Timeout(timeout_seconds), follow_redirects=True) as client:
        response = _minimax_post_form(
            client,
            f"{state['portal_base_url']}/oauth/token",
            data={"grant_type": "refresh_token", "client_id": state["client_id"], "refresh_token": state["refresh_token"]},
            headers=_FORM_JSON_HEADERS,
        )
        # Non-200 reads a STREAMED body, so it must run inside the client context (iter_bytes()
        # after close raises StreamClosed); the 200 body was already read by _minimax_post_form.
        if response.status_code != 200:
            body = _minimax_response_error_text(response)
            body_lower = body.lower()
            relogin = any(m in body_lower for m in ("invalid_grant", "refresh_token_reused", "invalid_refresh_token"))
            raise _minimax_err(
                f"MiniMax OAuth refresh failed: {body or response.reason_phrase}", "refresh_failed", relogin=relogin,
            )
    payload = response.json()
    if payload.get("status") != "success":
        raise _minimax_err("MiniMax OAuth refresh did not return success.", "refresh_failed", relogin=True)
    new_state = {
        **state,
        "access_token": payload["access_token"],
        "refresh_token": payload.get("refresh_token", state["refresh_token"]),
        **_minimax_expiry_fields(payload["expired_in"]),
    }
    # set_active=False: an aux-triggered refresh rewrites credentials, not the user's
    # choice of provider (same rule as _save_provider_state_to_source).
    return _minimax_save_auth_state(
        new_state, set_active=False, source_path=source_path, replaces=state["refresh_token"])


def _minimax_oauth_quarantine_on_terminal_refresh(
        state: dict[str, Any], exc: AuthError, source_path: Optional[Path]) -> None:
    """Wipe dead tokens from the auth.json they were read from after a terminal refresh failure (fail fast, no network retry)."""
    from hermes_cli.auth import _minimax_save_auth_state, _quarantine_flat_oauth_state
    if not (exc.relogin_required and state.get("refresh_token")):
        return
    rejected = state["refresh_token"]
    _quarantine_flat_oauth_state(state, "minimax-oauth", exc)
    try:
        # set_active=False: wiping dead tokens is hygiene, not a provider choice.
        _minimax_save_auth_state(state, set_active=False, source_path=source_path, replaces=rejected)
    except Exception as _save_exc:
        logger.debug("MiniMax OAuth: failed to persist quarantined state: %s", _save_exc)


def _require_minimax_login(state: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not state or not state.get("access_token"):
        raise _minimax_err(
            "Not logged into MiniMax OAuth. Run `hermes model` and select MiniMax (OAuth).",
            "not_logged_in", relogin=True,
        )
    return state


def _renew_minimax_login(source_path: Path) -> dict[str, Any]:
    """Refresh the login stored in *source_path* under a lock of its own; quarantine on terminal failure.

    MiniMax refresh tokens are single-use and rotate, so two consumers (main agent + an aux task, two processes,
    two profiles reading the root's login) must not both send the same one: the loser gets
    ``refresh_token_reused`` and the quarantine wipes the winner's tokens. The lock file sits beside the owning
    store, and the state is re-read under it, so a waiter adopts the pair its peer saved.

    It is not the auth-store lock: every provider needs that one, and gives up on it after 15 seconds.
    """
    from hermes_cli.auth import _auth_store_lock, _provider_state_transaction, _refresh_minimax_oauth_state
    from hermes_cli.auth_store_paths import store_lock_path
    lock_target = store_lock_path(source_path).with_name("auth.minimax-oauth.json")
    with _auth_store_lock(_REFRESH_WAIT_SECONDS, target_path=lock_target):
        with _provider_state_transaction("minimax-oauth") as (_store, state, owner):
            # A profile's own login removed meanwhile uncovers the root's, which has a lock of its own.
            state = _require_minimax_login(state if owner in (None, source_path) else None)
        try:
            return _require_minimax_login(_refresh_minimax_oauth_state(
                state, source_path=owner,
                timeout_seconds=httpx.Timeout(_REFRESH_WAIT_SECONDS, read=_LATE_ANSWER_SECONDS)))
        except AuthError as exc:
            _minimax_oauth_quarantine_on_terminal_refresh(state, exc, owner)
            raise


def _minimax_fresh_state() -> dict[str, Any]:
    """Load the MiniMax OAuth state and refresh it if near expiry.

    The refresh runs on its own thread: a caller leaves after ``_REFRESH_WAIT_SECONDS``, the refresh stays and
    saves a late answer for the next caller. A login that needs no refresh is returned under this profile's lock
    alone: a profile may be able to read the root's store but not create its lock file.
    """
    from hermes_cli.auth import _auth_file_path, _auth_store_lock, _load_auth_store, _load_provider_state_with_source
    with _auth_store_lock():
        state, source_path = _load_provider_state_with_source(_load_auth_store(), "minimax-oauth")
    state = _require_minimax_login(state)
    if state.get("refresh_token") and _minimax_token_is_fresh(state):
        return state
    answer: Future[dict[str, Any]] = Future()

    def renew() -> None:
        try:
            answer.set_result(_renew_minimax_login(source_path or _auth_file_path()))
        except BaseException as exc:  # health: allow BLE001 -- handed to the caller
            logger.debug("MiniMax OAuth refresh failed: %s", type(exc).__name__)
            answer.set_exception(exc)

    # A copied context keeps the calling profile's home.
    threading.Thread(target=contextvars.copy_context().run, args=(renew,), name="minimax-refresh", daemon=True).start()
    try:
        return answer.result(_REFRESH_WAIT_SECONDS)
    except TimeoutError as exc:
        raise httpx.ReadTimeout("MiniMax has not answered the sign-in refresh yet; try again in a moment.") from exc


def build_minimax_oauth_token_provider() -> Callable[[], str]:
    """Zero-arg callable yielding a fresh MiniMax access token.

    The Anthropic SDK caches ``api_key`` at construction; MiniMax tokens live ~15 minutes, so a
    static bearer would start 401-ing mid-session. Every provider built for one Hermes home reads that home's
    auth store, so they share one ``cache_identity``, which is read without minting a token.
    """
    def _provide() -> str:
        token = _minimax_fresh_state().get("access_token")
        if not token:
            raise _minimax_err("MiniMax OAuth state has no access_token after refresh.", "no_access_token", relogin=True)
        return token

    from agent.credential_source import MINIMAX_OAUTH, tag_credential_source
    from hermes_constants import get_hermes_home
    return tag_credential_source(_provide, MINIMAX_OAUTH, identity=f"{MINIMAX_OAUTH}:{get_hermes_home()}")


def resolve_minimax_oauth_runtime_credentials(
    *, min_token_ttl_seconds: int = MINIMAX_OAUTH_REFRESH_SKEW_SECONDS,
    as_token_provider: bool = False,
) -> dict[str, Any]:
    """Return {provider, api_key, base_url, source}; string ``api_key`` by default (``hermes status`` contract)."""
    state = _minimax_fresh_state()
    return {
        "provider": "minimax-oauth",
        "api_key": build_minimax_oauth_token_provider() if as_token_provider else state["access_token"],
        "base_url": state["inference_base_url"].rstrip("/"),
        "source": "oauth",
    }


def _login_minimax_oauth(args, pconfig: ProviderConfig) -> None:
    """CLI entry for MiniMax OAuth login."""
    from hermes_cli.auth import format_auth_error
    try:
        _minimax_oauth_login(
            region=getattr(args, "region", None) or "global",
            open_browser=not getattr(args, "no_browser", False),
            timeout_seconds=getattr(args, "timeout", None) or 15.0,
        )
    except AuthError as exc:
        print(format_auth_error(exc))
        raise SystemExit(1)
