"""OAuth provider dashboard routes: catalog/status, disconnect, and in-browser device-code login flows.

Extracted from ``hermes_cli.web_server``; helpers/state that tests monkeypatch on
``web_server`` stay there and are late-bound (cycle-safe).
"""

import asyncio
import contextlib
import logging
import os
import sys
import time
from datetime import datetime, timezone, UTC
from typing import Any, Callable, Dict, Optional

from fastapi import APIRouter, HTTPException, Request

from hermes_cli.auth_constants import _codex_err
from hermes_cli.login_inheritance import login_inherited_from_root
from hermes_cli.web_deps import LateState, late
from hermes_cli.web_server_oauth import (  # session registry re-exported: tests and callers use these names
    _drop_oauth_session, _external_process_cli_command, _gc_oauth_sessions, _new_oauth_session, _oauth_profile_name,
    _oauth_sessions, _oauth_sessions_lock, _profile_cli_command, _scoped_card, _start_poller, _track_oauth_setup, _truncate_token,
    is_hermes_minted_anthropic_oauth, own_credential_pool,
)
from hermes_cli.web_models import OAuthStartBody, OAuthSubmitBody
from hermes_cli.web_routers import oauth_cli_login, oauth_pkce
from hermes_cli.web_routers._common import config_scoped_to_thread, destructive_profile, scoped_to_thread, sign_in_error

_log = logging.getLogger("hermes_cli.web_server")
router = APIRouter()

# Late-bound so a test's monkeypatch on the owning module wins at call time.
_profile_scope = late("_profile_scope", "hermes_cli.web_server_profiles")
_require_token = late("_require_token")
_resolve_profile_dir = late("_resolve_profile_dir", "hermes_cli.web_server_profiles")
_OAUTH_PROVIDER_CATALOG = LateState("_OAUTH_PROVIDER_CATALOG", "hermes_cli.web_server_oauth")
# Pollers are late-bound: they run on a background thread AFTER the route returns, so a
# test's monkeypatch on web_server_oauth must win at spawn time, not router-import time.
# A direct import here made those mocks no-ops — the real poller then hit the network
# from the leaked thread and segfaulted a later test's collection (CI flake, 2026-09-09).
_nous_sign_in_poller = late("_nous_sign_in_poller", "hermes_cli.web_server_oauth")
_minimax_poller = late("_minimax_poller", "hermes_cli.web_server_oauth")
_xai_device_poller = late("_xai_device_poller", "hermes_cli.web_server_oauth")
_profile_device_poller = late("_profile_device_poller", "hermes_cli.web_server_oauth")

_CODEX_ISSUER = "https://auth.openai.com"
_JSON_HEADERS = {"Content-Type": "application/json"}
_CODEX_EXPIRES_IN = 15 * 60  # OpenAI's effective limit
_CANCELLED: Any = object()


def _http_response_error_detail(resp: Any) -> str:
    """Best-effort extraction of a short provider error detail."""
    try:
        payload = resp.json()
    except Exception:
        payload = None
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            parts = [s for s in (str(error.get(k, "")).strip() for k in ("message", "error_description", "code", "type")) if s]
            if parts:
                return ": ".join(parts)
        for value in (error, *(payload.get(k) for k in ("detail", "message", "error_description"))):
            if isinstance(value, str) and value.strip():
                return value.strip()
    return str(getattr(resp, "text", "") or "").strip()[:500]


def _codex_device_code_start_error(resp: Any) -> str:
    """Dashboard-facing OpenAI Codex device-code start failure."""
    status = getattr(resp, "status_code", "unknown")
    detail = _http_response_error_detail(resp)
    lower = detail.lower()
    if "device" in lower and ("authori" in lower or "enable" in lower):
        message = (
            "OpenAI rejected the device-code login request. Your OpenAI "
            "account may need device-code authorization enabled before Hermes "
            "can start this dashboard login. Enable device-code authorization "
            "in OpenAI, then return here and click Login again."
        )
    else:
        message = (
            "OpenAI rejected the device-code login request. Please try Login "
            "again from the dashboard after checking your OpenAI account settings."
        )
    return f"{message} (HTTP {status}: {detail})" if detail else f"{message} (HTTP {status})"


def _device_session_started(
    provider_id: str, profile: Optional[str], poller, fields: dict[str, Any],
    user_code, verification_url, expires_in: int, poll_interval: int,
) -> dict[str, Any]:
    """Register a device-code session carrying ``fields``, start its poller, return the /start body."""
    sid, sess = _new_oauth_session(provider_id, "device_code", profile=profile)
    sess.update(fields)
    _start_poller(poller, sid)
    return {
        "session_id": sid, "flow": "device_code", "user_code": user_code,
        "verification_url": verification_url, "expires_in": expires_in, "poll_interval": poll_interval,
    }


async def _httpx_call(fn: Callable[[Any], Any], timeout: float = 15.0, **client_kwargs) -> Any:
    """Run ``fn(client)`` off-loop with a short-lived JSON-accepting ``httpx.Client``."""
    import httpx

    def _call():
        with httpx.Client(
            timeout=httpx.Timeout(timeout), headers={"Accept": "application/json"}, **client_kwargs
        ) as client:
            return fn(client)

    return await asyncio.to_thread(_call)


# OpenAI Codex device-code worker. Codex's own deviceauth/usercode (returns
# device_auth_id) + deviceauth/token (polled until 200) endpoints yield
# authorization_code + code_verifier exchanged at CODEX_OAUTH_TOKEN_URL. Replicated
# here rather than calling ``_codex_device_code_login``, which prints/blocks/polls in
# one function — the dashboard needs the user_code before polling completes.


def _codex_cancelled(sess: dict[str, Any], session_id: str, stage: str = "") -> bool:
    if not sess.get("cancelled"):
        return False
    _log.info("oauth/device: openai-codex login cancelled%s (session=%s)", stage, session_id)
    return True


def _codex_client(httpx) -> Any:
    """15s ``httpx.Client`` for the device-login flow with the CLI flow's 1 MiB auth-body cap (#55253).

    The helpers take the ``httpx`` module as a parameter (tests inject a scripted one), so the
    dashboard builds its own client here and only shares the response hook, not the client factory.
    """
    from hermes_cli.auth_codex import _cap_codex_response_body

    return httpx.Client(timeout=httpx.Timeout(15.0), event_hooks={"response": [_cap_codex_response_body]})


def _codex_post(httpx, url: str, **kwargs: Any) -> Any:
    """One 15s POST for the device-login flow, mirroring ``auth_codex._codex_login_post``.

    A transient transport blip (a dropped connection mid-flow) is retried twice with a small
    linear backoff before propagating: losing the token exchange to a single SSL EOF wastes a
    device-code approval the user already completed in the browser (#114610).
    """
    from hermes_cli.auth_codex import _is_transient_transport_error

    attempt, attempts = 1, 3
    while True:
        try:
            with _codex_client(httpx) as client:
                return client.post(url, **kwargs)
        except Exception as exc:
            if attempt == attempts or not _is_transient_transport_error(exc):
                raise
            time.sleep(attempt)
            attempt += 1


def _codex_http_error(status: int) -> Callable[[str], Exception]:
    """Exception type for a non-200 Codex reply: 401/403 is OpenAI refusing this account/client;
    408/429/5xx is the service down or shedding load (a network-class failure)."""
    if status in {401, 403}:
        return _codex_err
    return ConnectionError if status in {408, 429} or status >= 500 else RuntimeError


def _codex_request_user_code(httpx) -> dict[str, Any]:
    """Step 1: request device code; returns device_data with ``interval`` clamped (>= 3s)."""
    from hermes_cli.auth import CODEX_OAUTH_CLIENT_ID

    resp = _codex_post(
        httpx, f"{_CODEX_ISSUER}/api/accounts/deviceauth/usercode", json={"client_id": CODEX_OAUTH_CLIENT_ID},
        headers=_JSON_HEADERS,
    )
    if resp.status_code != 200:
        raise _codex_http_error(resp.status_code)(_codex_device_code_start_error(resp))
    device_data = resp.json()
    device_data["interval"] = max(3, int(device_data.get("interval", "5")))
    if not device_data.get("user_code") or not device_data.get("device_auth_id"):
        raise RuntimeError("device-code response missing user_code or device_auth_id")
    return device_data


def _codex_poll_authorization(httpx, sess: dict[str, Any], session_id: str) -> Any:
    """Step 2: poll until authorized. ``None`` = expired; ``_CANCELLED`` = user cancelled."""
    from hermes_cli.auth_codex import _is_transient_transport_error

    deadline = time.monotonic() + sess["expires_in"]
    payload = {"device_auth_id": sess["device_auth_id"], "user_code": sess["user_code"]}
    max_consecutive_blips = 6  # same cap as the CLI poll loop: survives drops, fails fast on a dead network
    consecutive_blips = 0
    with _codex_client(httpx) as client:
        while time.monotonic() < deadline:
            if _codex_cancelled(sess, session_id):
                return _CANCELLED
            time.sleep(sess["interval"])
            if _codex_cancelled(sess, session_id):
                return _CANCELLED
            try:
                poll = client.post(
                    f"{_CODEX_ISSUER}/api/accounts/deviceauth/token", json=payload, headers=_JSON_HEADERS)
            except Exception as exc:
                if not _is_transient_transport_error(exc):
                    raise
                consecutive_blips += 1
                if consecutive_blips >= max_consecutive_blips:
                    raise RuntimeError(
                        f"deviceauth/token poll failed after {consecutive_blips} consecutive"
                        f" transport errors: {exc}") from exc
                _log.info("oauth/device: openai-codex poll transport blip, retrying (session=%s)", session_id)
                continue
            consecutive_blips = 0
            if poll.status_code == 200:
                return poll.json()
            if poll.status_code in {403, 404}:
                continue  # user hasn't authorized yet
            raise RuntimeError(f"deviceauth/token poll returned {poll.status_code}")
    return None


def _codex_exchange_tokens(httpx, code_resp: dict[str, Any]) -> dict[str, str]:
    """Step 3: exchange authorization_code for tokens."""
    from hermes_cli.auth import CODEX_OAUTH_CLIENT_ID, CODEX_OAUTH_TOKEN_URL

    authorization_code = code_resp.get("authorization_code", "")
    code_verifier = code_resp.get("code_verifier", "")
    if not authorization_code or not code_verifier:
        raise RuntimeError("device-auth response missing authorization_code/code_verifier")
    token_resp = _codex_post(
        httpx, CODEX_OAUTH_TOKEN_URL,
        data={
            "grant_type": "authorization_code", "code": authorization_code,
            "redirect_uri": f"{_CODEX_ISSUER}/deviceauth/callback",
            "client_id": CODEX_OAUTH_CLIENT_ID, "code_verifier": code_verifier,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    if token_resp.status_code != 200:
        raise _codex_http_error(token_resp.status_code)(f"token exchange returned {token_resp.status_code}")
    tokens = token_resp.json()
    if not tokens.get("access_token"):
        raise RuntimeError("token exchange did not return access_token")
    return {"access_token": tokens.get("access_token", ""), "refresh_token": tokens.get("refresh_token", "")}


def _init_codex_model_if_unassigned(session_id: str, default_model: str) -> None:
    """Point an unassigned profile at openai-codex after a successful login.

    An existing assignment belongs to the user; Desktop's manual connect confirms
    any replacement. Runs before the session is marked approved so Desktop never
    reads the config ahead of this write, but the tokens are already saved, so a
    config failure here is logged and never turns the login into an error.
    """
    from hermes_cli.config_backend import ConfigBackendUnavailable

    try:
        from hermes_cli.auth import DEFAULT_CODEX_BASE_URL, _update_config_for_provider, get_active_provider
        from hermes_cli.config import _normalize_root_model_keys, is_managed, read_raw_config_readonly

        # The worker already activated Codex if unset. A different active
        # provider is a user choice even when config.yaml has no model yet.
        if is_managed() or get_active_provider() != "openai-codex":
            return

        # Recognize legacy assignments without merging defaults into an empty profile.
        model = _normalize_root_model_keys(read_raw_config_readonly()).get("model")
        assigned = (
            any(model.get(key) for key in ("provider", "default", "base_url"))
            if isinstance(model, dict) else bool(model)
        )
        if not assigned:
            _update_config_for_provider(
                "openai-codex", DEFAULT_CODEX_BASE_URL,
                default_model=default_model,
            )
    except (Exception, ConfigBackendUnavailable) as e:  # health: allow BLE001 -- tokens are saved; a config failure never fails the login
        _log.warning(
            "oauth/device: openai-codex login saved but model config was not initialized (session=%s): %s",
            session_id, e,
        )


def _codex_full_login_worker(session_id: str) -> None:
    """Run the complete OpenAI Codex device-code flow (see comment above)."""
    try:
        import httpx

        device_data = _codex_request_user_code(httpx)
        with _oauth_sessions_lock:
            sess = _oauth_sessions.get(session_id)
            if not sess:
                return
            sess.update(
                user_code=device_data["user_code"], verification_url=f"{_CODEX_ISSUER}/codex/device",
                device_auth_id=device_data["device_auth_id"], interval=device_data["interval"],
                expires_in=_CODEX_EXPIRES_IN, expires_at=time.time() + _CODEX_EXPIRES_IN,
            )
            # Captured now (not re-derived after cancel pops the session) so a
            # cancelled session can never fall back to the caller's current
            # profile scope at save time.
            session_profile = sess.get("profile")

        code_resp = _codex_poll_authorization(httpx, sess, session_id)
        if code_resp is None:
            with _oauth_sessions_lock:
                sess["status"] = "expired"
                sess["error_message"] = "Device code expired before approval"
            return
        if code_resp is _CANCELLED or _codex_cancelled(sess, session_id, " before token exchange"):
            return

        tokens = _codex_exchange_tokens(httpx, code_resp)
        from hermes_cli.auth import _save_codex_tokens, mark_provider_active_if_unset
        from hermes_cli.codex_models import codex_login_default

        # Keep catalog I/O outside both locks. An empty result leaves model
        # selection to Desktop rather than pinning an unverified fallback.
        default_model = codex_login_default(tokens["access_token"])

        # The cancellation check and the save are one atomic critical section
        # under the lock cancel_oauth_session() uses; otherwise DELETE could
        # flip "cancelled" between the check and the save and tokens would be
        # persisted after the user believed the login was aborted. The profile scope
        # (which holds _SKILLS_PROFILE_LOCK) is entered first, as in every other saver:
        # the reverse order deadlocks against a Nous/xAI/MiniMax save finishing at once.
        with _profile_scope(session_profile), _oauth_sessions_lock:
            if _codex_cancelled(sess, session_id, " before token save"):
                return
            _save_codex_tokens(tokens, set_active=False)
            mark_provider_active_if_unset("openai-codex")
            _init_codex_model_if_unassigned(session_id, default_model)
            sess["status"] = "approved"
        _log.info("oauth/device: openai-codex login completed (session=%s)", session_id)
    except Exception as e:
        from hermes_cli.observability.shared_metrics_setup import note_oauth_failure
        _log.warning("codex device-code worker failed (session=%s): %s", session_id, e)
        with _oauth_sessions_lock:
            s = _oauth_sessions.get(session_id)
            note_oauth_failure(s, e)
            if s:
                s["status"] = "error"
                s["error_message"] = str(e)


_OMIT: Any = object()


def _status_card(
    raw: dict, source, source_label, token_preview, expires_at, has_refresh_token, last_refresh=_OMIT
) -> dict[str, Any]:
    card = {
        "logged_in": bool(raw.get("logged_in")), "source": source, "source_label": source_label,
        "token_preview": token_preview, "expires_at": expires_at, "has_refresh_token": has_refresh_token,
    }
    if last_refresh is not _OMIT:
        card["last_refresh"] = last_refresh
    return card


def _epoch_ms_to_iso(value: Any) -> Optional[str]:
    """Epoch ms (Qwen CLI ``expiry_date``) -> the aware ISO string the other cards send."""
    return datetime.fromtimestamp(value / 1000, tz=UTC).isoformat() if value else None


# Hand-written status cards per provider id: (hauth getter name, raw -> card).
# Providers absent here fall through to the slug-driven ``get_auth_status``.
# nous: refresh-free local snapshot so listing providers never performs an OAuth
# refresh. xai: source_label is a human-readable origin (auth-store path /
# credential source), not the internal auth_mode string ("oauth_pkce").
_PROVIDER_STATUS: dict[str, tuple[str, Callable[[dict], dict]]] = {
    "nous": ("get_nous_auth_status_local", lambda r: {**_status_card(
        r, "nous_portal", r.get("portal_base_url") or "Nous Portal",
        _truncate_token(r.get("access_token")), r.get("access_expires_at"), bool(r.get("has_refresh_token")),
    ), "free_tier": bool(r.get("free_tier")), "account_tier": r.get("account_tier")}),
    "openai-codex": ("get_codex_auth_status", lambda r: _status_card(
        r, r.get("source") or "openai_codex", r.get("auth_mode") or "OpenAI Codex",
        _truncate_token(r.get("api_key")), None, False, r.get("last_refresh"),
    )),
    "qwen-oauth": ("get_qwen_auth_status", lambda r: _status_card(
        r, "qwen_cli", r.get("auth_file") or "Qwen CLI",
        _truncate_token(r.get("api_key")), _epoch_ms_to_iso(r.get("expires_at_ms")), bool(r.get("has_refresh_token")),
    )),
    "minimax-oauth": ("get_minimax_oauth_auth_status", lambda r: _status_card(
        r, "minimax_oauth", f"MiniMax ({r.get('region', 'global')})", None, r.get("expires_at"), True,
    )),
    "xai-oauth": ("get_xai_oauth_auth_status", lambda r: _status_card(
        r, r.get("source") or "xai_oauth", r.get("auth_store") or r.get("source") or "xAI Grok OAuth",
        _truncate_token(r.get("api_key")), None, True, r.get("last_refresh"),
    )),
}


def _resolve_provider_status(provider_id: str, status_fn) -> dict[str, Any]:
    """Dispatch to the right status helper for an OAuth provider entry; an auth.json-backed login a
    named profile reads from the default profile is marked ``inherited``."""
    status = _provider_status(provider_id, status_fn)
    if status_fn is None and status.get("logged_in"):
        from providers import get_provider_profile
        # A profile's own ``disconnect_account`` reports inheritance itself (``inherited_from_default``).
        owns_disconnect = callable(getattr(get_provider_profile(provider_id), "disconnect_account", None))
        status["inherited"] = not owns_disconnect and login_inherited_from_root(provider_id)
    return status


def _status_and_command(p: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """A card's status and sign-in command. Both read the login store, so one that can't be read
    fails this card's check (and leaves its command unpinned) instead of the whole list."""
    command = _external_process_cli_command(p["id"], p["cli_command"])
    status: dict[str, Any] = {}
    try:
        status = _resolve_provider_status(p["id"], p.get("status_fn"))
        return status, _profile_cli_command(p["id"], command)
    except OSError as e:
        # A login found outside the store (its own file, an env var) is still connected.
        if not (status.get("logged_in") or status.get("check_failed")):
            _log.warning("login store check for %s failed: %s", p["id"], e)
            status = {"logged_in": False, "check_failed": True, "error": sign_in_error(e)}
        return status, command


def _provider_status(provider_id: str, status_fn) -> dict[str, Any]:
    """Dispatch to the right status helper for an OAuth provider entry."""
    try:
        if status_fn is not None:
            status = status_fn()
            # A plugin may report its failure in the status instead of raising it.
            return {**status, "error": sign_in_error(status["error"])} if status and status.get("error") else status
        from hermes_cli import auth as hauth
        entry = _PROVIDER_STATUS.get(provider_id)
        if entry is not None:
            getter, shape = entry
            return shape(getattr(hauth, getter)())
        # Catalog-derived providers (status_fn=None, no hand-written card) still
        # reflect real login state via the canonical slug-driven dispatcher, so
        # a new OAuth/account provider plugin never renders permanently logged-out.
        raw = hauth.get_auth_status(provider_id)
        if isinstance(raw, dict) and "logged_in" in raw:
            card = _status_card(
                raw,
                raw.get("source") or raw.get("provider") or provider_id,
                raw.get("source_label") or raw.get("auth_store") or raw.get("auth_store_path")
                or raw.get("base_url") or raw.get("name") or "",
                _truncate_token(raw.get("access_token") or raw.get("api_key")),
                raw.get("expires_at") or raw.get("access_expires_at"),
                bool(raw.get("has_refresh_token")),
            )
            # An external CLI's ``logged_in`` is structural (its binary resolves); ``auth_verified`` says whether a
            # login is actually there, so the app can show a signed-out CLI as signed out (#166755).
            if "auth_verified" in raw:
                card["auth_verified"] = bool(raw["auth_verified"])
            return card
    except Exception as e:
        # Not a sign-out: the login could not be read. ``logged_in`` stays False for older apps;
        # ``check_failed`` lets the app say so instead of offering a fresh sign-in over a good login.
        _log.warning("sign-in status check for %s failed: %s", provider_id, e)
        return {"logged_in": False, "check_failed": True, "error": sign_in_error(e)}
    return {"logged_in": False}


async def _start_nous_device_code(profile: Optional[str]) -> dict[str, Any]:
    """Start a Nous sign-in: the shared ``anon_auth.run_sign_in`` flow, the plain device-code login.
    This route creates the generator, pulls its first state (the device page link and code) and
    hands that to the UI, then the poller drains the rest. A free tier the account replaces hands
    its apps over after the save, inside the flow."""
    from hermes_cli import anon_auth
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_cli.web_server_profiles import _config_profile_scope
    pconfig = PROVIDER_REGISTRY["nous"]
    portal_base_url = (
        os.getenv("HERMES_PORTAL_BASE_URL") or os.getenv("NOUS_PORTAL_BASE_URL") or pconfig.portal_base_url
    ).rstrip("/")

    # The session is registered BEFORE the generator exists, so a cancel landing in the start
    # window is already visible to the flow's own cancel check and persist guard.
    sid, sess = _new_oauth_session("nous", "device_code", profile=profile)

    def _cancelled() -> bool:
        with _oauth_sessions_lock:
            return bool(sess.get("cancelled"))

    @contextlib.contextmanager
    def _persist_guard():
        # The desktop's guarantee: the final cancellation check and the save share one lock.
        with _oauth_sessions_lock:
            if sess.get("cancelled"):
                sess["status"] = "cancelled"
                yield False
            else:
                yield True

    gen = anon_auth.run_sign_in(
        timeout_seconds=15.0,
        cancelled=_cancelled,
        # The desktop also connects another account over a signed-in one.
        replace_account=True,
        persist_guard=_persist_guard,
        # Config + auth store only, so the light contextvar scope -- never ``_profile_scope``,
        # whose process-global lock would be held across the whole wait.
        scope=lambda: _config_profile_scope(_oauth_profile_name(profile)),
    )
    try:
        first = await _httpx_call(lambda _client: next(gen))
    except Exception:
        with contextlib.suppress(Exception):
            gen.close()
        _drop_oauth_session(sid)
        raise
    if getattr(first, "kind", "") != "code":     # the store was unreadable or the code request failed
        with contextlib.suppress(Exception):
            gen.close()
        _drop_oauth_session(sid)
        raise HTTPException(400, detail=sign_in_error(first.copy_terminal))
    with _oauth_sessions_lock:
        # ``device_code`` stays present because other routes read it; the generator owns the real one.
        sess.update(dict(
            portal_base_url=portal_base_url, client_id=pconfig.client_id, scope=pconfig.scope,
            device_code="", interval=first.interval,
            expires_at=time.time() + first.expires_in, _sign_in=gen))
    _start_poller(_nous_sign_in_poller, sid)   # last: nothing observes `sess` before it is complete
    return {
        "session_id": sid, "flow": "device_code", "user_code": first.code,
        "verification_url": first.link, "expires_in": first.expires_in,
        "poll_interval": first.interval,
    }


async def _start_codex_device_code(profile: Optional[str]) -> dict[str, Any]:
    # The full Codex helper polls inline, so it runs in a worker thread and
    # proxies user_code + verification_url back via the session dict; block
    # briefly until the worker has populated the user_code, OR errored.
    sid, _ = _new_oauth_session("openai-codex", "device_code", profile=profile)
    _start_poller(_codex_full_login_worker, sid, prefix="oauth-codex")
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with _oauth_sessions_lock:
            s = _oauth_sessions.get(sid)
        if s and (s.get("user_code") or s["status"] != "pending"):
            break
        await asyncio.sleep(0.1)
    with _oauth_sessions_lock:
        s = _oauth_sessions.get(sid, {})
    if s.get("status") == "error":
        from hermes_cli.observability.shared_metrics_setup import _OAUTH_FAILURE_KEY
        err = HTTPException(status_code=500, detail=sign_in_error(s.get("error_message") or "device-auth failed"))
        err.setup_failure_class = s.get(_OAUTH_FAILURE_KEY) or "other"  # the worker's class, not "500"
        raise err
    if not s.get("user_code"):
        raise HTTPException(status_code=504, detail="device-auth timed out before returning a user code")
    return {
        "session_id": sid, "flow": "device_code", "user_code": s["user_code"], "verification_url": s["verification_url"],
        "expires_in": int(s.get("expires_in") or 900), "poll_interval": int(s.get("interval") or 5),
    }


async def _start_minimax_device_code(profile: Optional[str]) -> dict[str, Any]:
    # Device-code flow with a PKCE extension: verifier + challenge from
    # _minimax_pkce_pair bind the token exchange to the original session.
    from hermes_cli.auth import (
        MINIMAX_OAUTH_CLIENT_ID, MINIMAX_OAUTH_GLOBAL_BASE, _minimax_pkce_pair, _minimax_request_user_code,
    )
    verifier, challenge, state = _minimax_pkce_pair()
    portal_base_url = (os.getenv("MINIMAX_PORTAL_BASE_URL") or MINIMAX_OAUTH_GLOBAL_BASE).rstrip("/")
    device_data = await _httpx_call(lambda client: _minimax_request_user_code(
        client=client, portal_base_url=portal_base_url, client_id=MINIMAX_OAUTH_CLIENT_ID,
        code_challenge=challenge, state=state,
    ), follow_redirects=True)
    # MiniMax's `interval` is in milliseconds (defensive default 2000ms in _minimax_poll_token).
    interval_raw = device_data.get("interval")
    interval_ms = int(interval_raw) if interval_raw is not None else None
    # `expired_in` is overloaded — a unix-ms timestamp OR seconds-from-now.
    # Mirror the heuristic in _minimax_poll_token; keep the raw value for the
    # poller and derive expires_at + UI-friendly expires_in seconds.
    expired_in_raw = int(device_data["expired_in"])
    if expired_in_raw > 1_000_000_000_000:  # likely unix-ms
        expires_at_ts = expired_in_raw / 1000.0
        expires_in_seconds = max(0, int(expires_at_ts - time.time()))
    else:
        expires_at_ts = time.time() + expired_in_raw
        expires_in_seconds = expired_in_raw
    return _device_session_started(
        "minimax-oauth", profile, _minimax_poller,
        dict(
            interval_ms=interval_ms, user_code=str(device_data["user_code"]), code_verifier=verifier, state=state,
            portal_base_url=portal_base_url, client_id=MINIMAX_OAUTH_CLIENT_ID, region="global",
            expired_in_raw=expired_in_raw, expires_at=expires_at_ts,
        ),
        str(device_data["user_code"]), str(device_data["verification_uri"]), expires_in_seconds,
        max(2, (interval_ms or 2000) // 1000),
    )


async def _start_xai_device_code(profile: Optional[str]) -> dict[str, Any]:
    from hermes_cli.auth import _xai_oauth_request_device_code
    device_data = await _httpx_call(_xai_oauth_request_device_code, timeout=20.0)
    return _device_session_started(
        "xai-oauth", profile, _xai_device_poller,
        dict(
            device_code=str(device_data["device_code"]), interval=int(device_data["interval"]),
            expires_at=time.time() + int(device_data["expires_in"]),
        ),
        str(device_data["user_code"]),
        str(device_data.get("verification_uri_complete") or device_data["verification_uri"]),
        int(device_data["expires_in"]), int(device_data["interval"]),
    )


_DEVICE_CODE_STARTERS = {
    "nous": _start_nous_device_code, "openai-codex": _start_codex_device_code,
    "minimax-oauth": _start_minimax_device_code, "xai-oauth": _start_xai_device_code,
}


def _device_login_profile(provider_id: str):
    """The registered provider profile that owns an in-app device-code login, or None."""
    from providers import get_provider_profile
    prof = get_provider_profile(provider_id)
    if prof is None or not (prof.start_device_login and prof.poll_device_login and prof.save_device_login):
        return None
    return prof


async def _start_profile_device_login(provider_id: str, profile: Optional[str]) -> dict[str, Any]:
    """Device-code login a provider profile owns: its ``start_device_login`` runs in the request's
    profile scope; ``_profile_device_poller`` polls and saves."""
    def _begin():
        prof = _device_login_profile(provider_id)
        return (prof, dict(prof.start_device_login() or {})) if prof is not None else (None, {})

    prof, login = await scoped_to_thread(profile, _begin)
    if prof is None or not login:
        raise HTTPException(status_code=400, detail=f"Provider {provider_id} does not support device-code flow")
    expires_in, interval = int(login["expires_in"]), max(1, int(login["interval"]))
    return _device_session_started(
        provider_id, profile, _profile_device_poller,
        dict(_provider_profile=prof, _device_state=login.get("state"), interval=interval,
             expires_at=time.time() + expires_in),
        str(login["user_code"]), str(login["verification_url"]), expires_in, interval,
    )


async def _start_device_code_flow(provider_id: str, profile: Optional[str] = None) -> dict[str, Any]:
    """Hit the provider's device-auth endpoint, spawn its poller, return the display fields."""
    starter = _DEVICE_CODE_STARTERS.get(provider_id)
    if starter is None:
        return await _start_profile_device_login(provider_id, profile)
    return await starter(profile)


def _claude_code_disconnect_command(platform: str) -> str:
    """Host-native command that removes Claude Code's borrowed credential file.

    Windows must not emit ``rm -f``. PowerShell aliases ``rm`` to ``Remove-Item``,
    and ``-f`` binds both ``-Force`` and ``-Filter`` (AmbiguousParameter).
    """
    if platform == "win32":
        literal = '"$HOME/.claude/.credentials.json"'
        return (
            f"if (Test-Path -LiteralPath {literal}) {{ "
            f"Remove-Item -LiteralPath {literal} -Force -ErrorAction Stop }}"
        )
    rm_file = "rm -f ~/.claude/.credentials.json"
    if platform == "darwin":
        return f'security delete-generic-password -s "Claude Code-credentials" 2>/dev/null; {rm_file}'
    return rm_file


def _oauth_provider_disconnect_command(
    provider: dict[str, Any], platform: Optional[str] = None
) -> Optional[str]:
    """Shell command that clears an external provider's credentials, or None.

    The disconnect API never silently deletes files another CLI owns; the GUI runs
    this in its embedded terminal so the user sees exactly what executes. Claude Code
    has no scriptable logout, so remove what logout would: the macOS Keychain entry
    and/or ``~/.claude/.credentials.json`` (the two ``read_claude_code_credentials()`` sources).
    ``platform`` is the host the command will run on (default: this process). Pass it
    explicitly in tests; do not fake ``sys.platform``.
    """
    if provider.get("flow") != "external" or provider.get("id") != "claude-code":
        return None
    return _claude_code_disconnect_command(platform or sys.platform)


def _oauth_provider_disconnect_hint(provider: dict[str, Any], status: dict[str, Any]) -> Optional[str]:
    """Return the manual disconnect path when the API cannot clear this provider."""
    # "anthropic" is flow == "external" (no in-dashboard login) but Hermes still
    # OWNS its credential (the PKCE file ~/.hermes/.anthropic_oauth.json and its
    # credential-pool entry, written by `hermes auth add anthropic`), so it is
    # excluded from the "external providers can't be auto-disconnected" rule.
    if provider.get("flow") == "external" and provider.get("id") != "anthropic":
        if _oauth_provider_disconnect_command(provider):
            # Fallback wording for surfaces without the one-click "run in terminal" path.
            return "Managed outside Hermes — run the disconnect command to remove it."
        return "Managed by that provider's CLI; remove it there."
    if status.get("source") == "env_var":
        return "Remove the API key from Settings → Keys instead."
    if status.get("inherited"):
        # Root owns that login: deleting it from here would sign out every profile, and rewriting
        # the rest of root's rows into this profile would shadow root from then on.
        return ("Signed in through the default profile; disconnect it there. "
                f"`hermes -p <profile> auth add {provider.get('id')}` gives this profile a login of its own.")
    return None


def _build_oauth_catalog() -> list[dict[str, Any]]:
    """Accounts-tab provider list: ``_OAUTH_PROVIDER_CATALOG`` cards first (curated
    order, win on metadata), then every other accounts-tab ``provider_catalog()`` entry
    in ``hermes model`` order, so plugin-added OAuth/external providers appear automatically."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in _OAUTH_PROVIDER_CATALOG:
        if entry["id"] not in seen:
            seen.add(entry["id"])
            rows.append(_scoped_card(entry))
    try:
        from hermes_cli.provider_catalog import provider_catalog
        for d in provider_catalog():
            if d.slug in seen:
                continue
            row = _profile_account_row(d)
            if row is not None:
                seen.add(d.slug)
                rows.append(row)
    except Exception:
        pass
    return rows


def _profile_account_row(d) -> Optional[dict[str, Any]]:
    """Accounts-tab card for one catalog provider: the generic external card, overlaid with what its
    profile declares (``account_card``, ``account_status``, an in-app ``start_device_login`` or
    ``start_pkce_login``). A Keys-tab provider gets a card only when its profile asks for one."""
    from providers import get_provider_profile
    prof = get_provider_profile(d.slug)
    card = dict(getattr(prof, "account_card", None) or {})
    device = _device_login_profile(d.slug) is not None
    pkce = oauth_pkce.pkce_login_profile(d.slug) is not None
    if d.tab != "accounts" and not (card or device or pkce):
        return None
    return {
        "id": d.slug, "name": card.get("name") or d.label,
        "flow": "device_code" if device else ("pkce" if pkce else card.get("flow") or "external"),
        "cli_command": card.get("cli_command") or f"hermes auth add {d.slug}",
        "docs_url": card.get("docs_url") or d.signup_url or "",
        "status_fn": getattr(prof, "account_status", None), "card_extras": oauth_pkce.account_card_extras(card),
    }


@router.get("/api/providers/oauth")
async def list_oauth_providers(profile: Optional[str] = None):
    """Every OAuth-capable provider with current status (token_preview is the last
    N chars, never the full token; disconnect_command only for external providers)."""
    def _run():
        providers = []
        for p in _build_oauth_catalog():
            status, cli_command = _status_and_command(p)
            disconnect_hint = _oauth_provider_disconnect_hint(p, status)
            providers.append({
                "id": p["id"], "name": p["name"], "flow": p["flow"],
                "cli_command": cli_command,
                "docs_url": p["docs_url"], "disconnect_hint": disconnect_hint,
                "disconnect_command": _oauth_provider_disconnect_command(p),
                "disconnectable": disconnect_hint is None, "status": status, **p.get("card_extras", {}),
                **(oauth_cli_login.card_extras(p["id"]) if p["flow"] == "external" else {}),
                # Only a card that declares it carries `completion`; absent means `provider` (Desktop default).
                **({"completion": p["completion"]} if p.get("completion") else {}),
            })
        return {"providers": providers}

    return await scoped_to_thread(profile, _run)


def _reject_if_not_disconnectable(provider: dict[str, Any], status: dict[str, Any]) -> None:
    disconnect_hint = _oauth_provider_disconnect_hint(provider, status)
    if disconnect_hint:
        raise HTTPException(400, f"{provider['name']} cannot be disconnected automatically. {disconnect_hint}")


def _clear_anthropic_auth() -> bool:
    """Clear the Hermes-managed PKCE file and the pool's Hermes-minted OAuth rows (never ~/.claude/*).

    The card names one sign-in, so its delete removes that sign-in: API-key rows (``hermes auth add
    anthropic --type api-key``), ``claude_code`` and env-seeded rows stay. Only when nothing is left
    in the Anthropic pool does the whole auth-store entry go, as before. Only THIS profile's store:
    a pool read through the default profile's fallback is root's, never rewritten here."""
    cleared = False
    try:
        from agent.anthropic_credentials import _get_hermes_oauth_file
        oauth_file = _get_hermes_oauth_file()
        if oauth_file.exists():
            oauth_file.unlink()
            cleared = True
    except Exception:
        _log.exception("disconnect anthropic OAuth file failed")
        raise
    try:
        from hermes_cli.auth import clear_provider_auth, write_credential_pool
        rows = own_credential_pool("anthropic")
        minted = {str(row["id"]) for row in rows if is_hermes_minted_anthropic_oauth(row) and row.get("id")}
        kept = [row for row in rows if not (isinstance(row, dict) and str(row.get("id")) in minted)]
        if kept:
            if minted:
                write_credential_pool("anthropic", kept, removed_ids=minted)
                cleared = True
        else:
            cleared = clear_provider_auth("anthropic") or cleared
    except Exception:
        _log.exception("disconnect anthropic auth store failed")
        raise
    return cleared


def _disconnect_http_error(status_code: int, provider_name: str) -> HTTPException:
    if status_code == 409:
        detail = f"No stored credentials were removed for {provider_name}."
    else:
        detail = f"Failed to remove stored credentials for {provider_name}."
    return HTTPException(status_code=status_code, detail=detail)


@router.delete("/api/providers/oauth/{provider_id}")
async def disconnect_oauth_provider(
    provider_id: str,
    request: Request,
    profile: Optional[str] = None,
    mode: Optional[str] = None,
    sub: Optional[str] = None,
):
    """Disconnect an OAuth provider. Token-protected (matches /env/reveal)."""
    _require_token(request)

    def _run():
        from providers import get_provider_profile

        catalog_by_id = {p["id"]: p for p in _build_oauth_catalog()}
        provider = catalog_by_id.get(provider_id)
        if provider is None:
            raise HTTPException(400, f"Unknown provider: {provider_id}. Available: {', '.join(sorted(catalog_by_id))}")
        # Flow-only rejection first so external providers never reach status resolution.
        _reject_if_not_disconnectable(provider, {})
        _reject_if_not_disconnectable(provider, _resolve_provider_status(provider_id, provider.get("status_fn")))

        prof = get_provider_profile(provider_id)
        disconnect_fn = getattr(prof, "disconnect_account", None) if prof is not None else None
        if callable(disconnect_fn):
            return oauth_pkce.disconnect_account(disconnect_fn, provider_id, provider["name"], mode, sub,
                                                 http_error=_disconnect_http_error)

        if provider_id == "anthropic":
            try:
                cleared = _clear_anthropic_auth()
            except HTTPException:
                raise
            except Exception:
                _log.exception("disconnect %s failed", provider_id)
                raise _disconnect_http_error(500, provider["name"])
            if not cleared:
                raise _disconnect_http_error(409, provider["name"])
            _log.info("oauth/disconnect: %s", provider_id)
            return {"ok": True, "provider": provider_id}
        try:
            from hermes_cli.auth import clear_provider_auth, invalidate_nous_auth_status_cache
            cleared = clear_provider_auth(provider_id)
            if provider_id == "nous":
                invalidate_nous_auth_status_cache()
            if not cleared:
                raise _disconnect_http_error(409, provider["name"])
            _log.info("oauth/disconnect: %s (cleared=%s)", provider_id, cleared)
            return {"ok": True, "provider": provider_id}
        except HTTPException:
            raise
        except Exception:
            _log.exception("disconnect %s failed", provider_id)
            raise _disconnect_http_error(500, provider["name"])

    return await scoped_to_thread(profile, _run)


# In-browser device-code sessions: /start spawns a poller thread and returns the
# display fields; the UI polls .../poll/{session_id} until status != "pending" (on
# "approved" the poller has already saved creds). Anthropic has NO dashboard PKCE
# flow — an unattended endpoint minting Claude subscription tokens outside
# Anthropic's own client violates its OAuth usage policy; that card is "external".
# Sessions are in-memory (single-process), expire after 15 min, GC'd on /start.


def _validate_oauth_profile(profile: Optional[str]) -> Optional[str]:
    """Validate the requested profile (404 via ``_resolve_profile_dir``) and return its name."""
    profile_name = _oauth_profile_name(profile)
    if profile_name:
        _resolve_profile_dir(profile_name)
    return profile_name


@router.post("/api/providers/oauth/{provider_id}/start")
async def start_oauth_login(
    provider_id: str, request: Request, profile: Optional[str] = None, body: Optional[OAuthStartBody] = None,
):
    """Initiate an OAuth login flow, or run an external CLI's own sign-in (``oauth_cli_login``). Token-protected."""
    _require_token(request)
    _gc_oauth_sessions()
    _validate_oauth_profile(profile)
    # The whole Accounts catalog, in the request's profile scope: a provider profile's card counts.
    catalog = await scoped_to_thread(profile, _build_oauth_catalog)
    catalog_entry = next((p for p in catalog if p["id"] == provider_id), None)
    if catalog_entry is None:
        raise HTTPException(status_code=400, detail=f"Unknown provider {provider_id}")
    if catalog_entry["flow"] == "external":
        if not await scoped_to_thread(profile, lambda: oauth_cli_login.cli_login_profile(provider_id)):
            raise HTTPException(400, f"{provider_id} uses an external CLI; run `{catalog_entry['cli_command']}` manually")
        return await oauth_cli_login.start(provider_id, profile, body.account if body else None)
    if catalog_entry["flow"] not in ("device_code", "pkce"):
        raise HTTPException(status_code=400, detail="Unsupported flow")
    flow = await _begin_oauth_setup_metric(provider_id, profile)
    try:
        if catalog_entry["flow"] == "pkce":
            started = await oauth_pkce.start(provider_id, profile)
        else:
            started = await _start_device_code_flow(provider_id, profile=profile)
    except Exception as e:
        await _end_oauth_setup_metric(flow, e)
        if isinstance(e, HTTPException):
            raise
        _log.exception("oauth/start %s failed", provider_id)
        raise HTTPException(status_code=500, detail=sign_in_error(e))
    if flow is not None:
        await asyncio.to_thread(_track_oauth_setup, flow, started["session_id"])
    return started


async def _begin_oauth_setup_metric(provider_id: str, profile: Optional[str]):
    """Start the provider-setup metric off the event loop (a cold metrics runtime blocks); None when the
    owning profile does not collect. Never raises: the start route's own validation owns errors."""
    from hermes_cli.observability.shared_metrics_setup import begin_oauth_setup, collection_enabled
    try:
        profile_name = _oauth_profile_name(profile)
        home = _resolve_profile_dir(profile_name) if profile_name else None
        if not collection_enabled(home):
            return None
        return await asyncio.to_thread(begin_oauth_setup, provider_id, home)
    except Exception:
        return None


async def _end_oauth_setup_metric(flow, exc: Exception) -> None:
    if flow is None:
        return
    from hermes_cli.observability.shared_metrics_setup import finish_provider_setup, setup_failure_class
    with contextlib.suppress(Exception):
        # A 401/403 from the start route is the provider refusing this account/client; a 504 is the
        # provider not answering in time.
        status = exc.status_code if isinstance(exc, HTTPException) else None
        failure = {401: "auth", 403: "auth", 504: "network"}.get(status) or setup_failure_class(exc)
        await asyncio.to_thread(finish_provider_setup, flow, "failed", failure)


@router.post("/api/providers/oauth/{provider_id}/submit")
async def submit_oauth_code(
    provider_id: str, body: OAuthSubmitBody, request: Request, profile: Optional[str] = None,
):
    """Submit the auth code or pasted callback URL for PKCE flows. Token-protected. The provider
    lookup runs in the requested profile, the one ``/start`` found it in."""
    _require_token(request)
    requested_profile = _validate_oauth_profile(profile)
    with _oauth_sessions_lock:
        sess = _oauth_sessions.get(body.session_id)
    if sess is not None and sess.get("flow") == oauth_cli_login.FLOW:
        if sess["provider"] != provider_id or sess.get("profile") != requested_profile:
            raise HTTPException(status_code=400, detail="OAuth session mismatch")
        return oauth_cli_login.submit(sess, body.code)
    if await config_scoped_to_thread(requested_profile, lambda: oauth_pkce.pkce_login_profile(provider_id)) is None:
        raise HTTPException(status_code=400, detail=f"submit not supported for {provider_id}")
    with _oauth_sessions_lock:
        sess = _oauth_sessions.get(body.session_id)
        if not sess:
            raise HTTPException(status_code=404, detail="Session not found or expired")
        if sess["provider"] != provider_id:
            raise HTTPException(status_code=400, detail="Provider mismatch for session")
        if sess.get("profile") != requested_profile:
            raise HTTPException(status_code=400, detail="OAuth session profile mismatch")
        if sess.get("flow") != "pkce" or sess.get("_pkce_session") is None:
            raise HTTPException(status_code=400, detail=f"submit not supported for {provider_id}")
    # A settled or claimed session reports its verdict as {ok, status, ...} (approved -> ok True).
    return await oauth_pkce.submit(sess, body.code)


# A long-poll answers as soon as what it watches changes, and otherwise after at most this long, so
# the request stays well inside the desktop's own request timeout.
_LONG_POLL_CAP_SECONDS = 25.0


async def _long_poll(read: Callable[[], Any], changed: Callable[[Any], bool], wait: float, tick: float) -> Any:
    """Re-run the async *read* every *tick* seconds until *changed* holds or *wait* (capped) runs out;
    the last read is the answer. ``wait <= 0`` is one plain read."""
    deadline = time.monotonic() + min(max(wait, 0.0), _LONG_POLL_CAP_SECONDS)
    value = await read()
    while not changed(value) and (left := deadline - time.monotonic()) > 0:
        await asyncio.sleep(min(tick, left))
        value = await read()
    return value


@router.get("/api/providers/oauth/{provider_id}/poll/{session_id}")
async def poll_oauth_session(provider_id: str, session_id: str, profile: Optional[str] = None, wait: float = 0):
    """Poll a session's status (no auth — read-only state). One endpoint serves
    every device-code flow: all report progress via the worker-updated ``status``.
    With *wait* (seconds) it is a long-poll: it answers once the session leaves ``pending``."""
    requested_profile = _validate_oauth_profile(profile)
    with _oauth_sessions_lock:
        sess = _oauth_sessions.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found or expired")
    if sess["provider"] != provider_id:
        raise HTTPException(status_code=400, detail="Provider mismatch for session")
    if sess.get("profile") != requested_profile:
        raise HTTPException(status_code=400, detail="OAuth session profile mismatch")

    cli = sess.get("flow") == oauth_cli_login.FLOW

    def _read() -> tuple[str, dict[str, Any]]:
        with _oauth_sessions_lock:
            status = "cancelled" if sess.get("cancelled") else sess["status"]
            return status, (oauth_cli_login.poll_fields(sess) if cli else {})

    async def _status() -> tuple[str, dict[str, Any]]:
        return _read()

    # The poller thread writes the session dict, so watching it costs no network. A CLI sign-in also answers
    # once its sign-in URLs change, so the app opens the page while the CLI waits.
    seen = _read()[1]
    _, cli_fields = await _long_poll(_status, lambda read: read[0] != "pending" or read[1] != seen, wait, tick=0.25)
    return {
        **cli_fields,
        "session_id": session_id, "status": sess["status"],
        # Every poller stores the raw provider or CLI text; it is masked here, where it leaves for the client.
        "error_message": sign_in_error(message) if (message := sess.get("error_message")) else message,
        "expires_at": sess.get("expires_at"),
        # Nous: why a sign-in ended, who signed in, and the default model the completion settled on
        # (None when the config was on the user's own model).
        "reason": sess.get("reason"), "account_email": sess.get("account_email"), "model": sess.get("model"),
        # What the replaced free tier's handoff did: one user-facing line each (moved, reconnect),
        # and the same result as fields (``guest_handoff.wire_status``; None without a handoff).
        "handoff": sess.get("handoff"), "handoff_status": sess.get("handoff_status"),
        # Failed Nous sign-ins: can a later attempt succeed, and after how long.
        "retryable": sess.get("retryable"), "retry_after": sess.get("retry_after"),
    }


@router.get("/api/providers/oauth/nous/handoff")
async def nous_handoff_status(
    request: Request, profile: Optional[str] = None, since: Optional[str] = None, wait: float = 0,
):
    """The profile's latest free-tier handoff (``guest_handoff.wire_status``). Token-protected. A
    long-poll: given *since* (the ``updated_at`` the caller already shows) and *wait*, it answers once
    the record changes. The keepalive retries a move in the background; this only reads."""
    _require_token(request)
    profile_name = _validate_oauth_profile(profile)

    def _read() -> dict[str, Any]:
        from hermes_cli.guest_handoff import handoff_status, wire_status
        return wire_status(handoff_status())

    return await _long_poll(
        lambda: config_scoped_to_thread(profile_name, _read),
        lambda status: since is None or status.get("updated_at") != since, wait, tick=1.0)


@router.delete("/api/providers/oauth/sessions/{session_id}")
async def cancel_oauth_session(session_id: str, request: Request, profile: Optional[str] = None):
    """Cancel a pending OAuth session. Token-protected.

    Marks the session dict ``cancelled`` before popping it so a background
    worker still holding that dict (e.g. the Codex poller) stops
    polling/exchanging/saving instead of completing the login after the user
    believed it was aborted.
    """
    _require_token(request)
    requested_profile = _validate_oauth_profile(profile)
    with _oauth_sessions_lock:
        sess = _oauth_sessions.get(session_id)
        if sess is not None:
            if sess.get("profile") != requested_profile:
                raise HTTPException(status_code=400, detail="OAuth session profile mismatch")
            sess["cancelled"] = True
            _oauth_sessions.pop(session_id, None)
    if sess is not None:
        oauth_pkce.close(sess)
        oauth_cli_login.close(sess)
    if sess is None:
        return {"ok": False, "message": "session not found"}
    # Recorded now, not when the poller next wakes: a Nous/xAI poll can block for the code's lifetime.
    from hermes_cli.observability.shared_metrics_setup import settle_oauth_setup
    await asyncio.to_thread(settle_oauth_setup, sess)
    return {"ok": True, "session_id": session_id}


@router.get("/api/providers/oauth/{provider_id}/accounts")
async def list_cli_login_accounts(provider_id: str, profile: Optional[str] = None):
    """The profile's pooled accounts of an external CLI provider and their state. Read-only, no secrets."""
    _validate_oauth_profile(profile)

    def _run():
        if oauth_cli_login.cli_login_profile(provider_id) is None:
            raise HTTPException(400, f"{provider_id} has no sign-in Hermes can run")
        return {"provider": provider_id, "accounts": oauth_cli_login.account_rows(provider_id)}

    return await scoped_to_thread(profile, _run)


@router.delete("/api/providers/oauth/{provider_id}/accounts/{entry_id}")
async def remove_cli_login_account(provider_id: str, entry_id: str, request: Request, profile: Optional[str] = None):
    """Remove one pooled account (and the sign-in folder Hermes made for it). Token-protected."""
    _require_token(request)
    profile = destructive_profile(profile, "DELETE /api/providers/oauth/{provider_id}/accounts/{entry_id}")
    _validate_oauth_profile(profile)

    def _run():
        if oauth_cli_login.cli_login_profile(provider_id) is None:
            raise HTTPException(400, f"{provider_id} has no sign-in Hermes can run")
        if not oauth_cli_login.remove_account(provider_id, entry_id):
            raise HTTPException(404, "No such account")
        return {"ok": True, "provider": provider_id}

    return await scoped_to_thread(profile, _run)
