"""Dashboard OAuth/login-status helpers: provider catalog, per-provider device pollers,
Anthropic/Claude-Code status probes, and the poller for provider-profile device logins.
"""

import contextlib
import contextvars
import logging
import functools
import os
import secrets
import threading
import time
from datetime import datetime, timezone, UTC
from typing import Any, Dict, Optional

from agent.deadline import poll_until

# Same logger the code used before extraction (record parity).
_log = logging.getLogger("hermes_cli.web_server")


_LOGGED_OUT: dict[str, Any] = {"logged_in": False, "source": None}


def _truncate_token(value: Optional[str], visible: int = 6) -> str:
    """``…XXXXXX`` (last N chars) for UI display. JWTs show only the tail of the signature
    segment. A callable (Azure Foundry Entra-ID bearer provider) is NEVER invoked — it yields
    the ``<entra-id-bearer>`` placeholder."""
    if not value:
        return ""
    if callable(value) and not isinstance(value, str):
        return "<entra-id-bearer>"
    s = str(value)
    if s.count(".") >= 2:
        s = s.rsplit(".", 1)[-1]
    return s if len(s) <= visible else f"…{s[-visible:]}"


def _token_status(source: str, source_label: str, creds: dict[str, Any]) -> dict[str, Any]:
    return {
        "logged_in": True, "source": source, "source_label": source_label,
        "token_preview": _truncate_token(creds.get("accessToken")),
        "expires_at": creds.get("expiresAt"), "has_refresh_token": bool(creds.get("refreshToken")),
    }


def is_hermes_minted_anthropic_oauth(row: Any) -> bool:
    """A pooled OAuth row Hermes minted (``hermes auth add anthropic``, the PKCE file's seed): the rows
    this card's sign-in is made of, and the only rows its disconnect removes.

    ``claude_code`` rows belong to the claude-code card, ``env:*`` rows to the env-var leg below (which
    keeps their "remove it under Keys" hint), and API-key rows to Keys."""
    from agent.credential_pool import AUTH_TYPE_OAUTH

    if not isinstance(row, dict) or row.get("auth_type") != AUTH_TYPE_OAUTH:
        return False
    source = str(row.get("source") or "")
    return source != "claude_code" and not source.startswith("env:")


def _is_hermes_owned_anthropic_login(row: Any) -> bool:
    """A usable pooled sign-in this card owns: a Hermes-minted OAuth row with an access token, not
    marked dead, and not expired with nothing to refresh it."""
    from agent.credential_pool import STATUS_DEAD

    if not is_hermes_minted_anthropic_oauth(row) or not row.get("access_token") or row.get("last_status") == STATUS_DEAD:
        return False
    expires_at_ms = row.get("expires_at_ms")
    expired = isinstance(expires_at_ms, (int, float)) and expires_at_ms <= time.time() * 1000
    return bool(row.get("refresh_token")) or not expired


def own_credential_pool(provider_id: str) -> list[Any]:
    """The ACTIVE profile's own pool rows for *provider_id*, without ``read_credential_pool``'s
    global-root fallback: the rows a disconnect in this profile may rewrite."""
    from hermes_cli.auth import _load_auth_store

    pool = _load_auth_store().get("credential_pool")
    rows = pool.get(provider_id) if isinstance(pool, dict) else None
    return list(rows) if isinstance(rows, list) else []


def login_inherited_from_root(provider_id: str) -> bool:
    """True in a named profile whose ``auth.json`` holds nothing for *provider_id* while the default
    profile's does: the login it shows is root's, read through the root fallback
    (``read_credential_pool`` / ``_load_provider_state``). Root owns that login's lifecycle, so a
    disconnect here must neither delete it nor write a profile copy of root's rows (a copy shadows
    every later root change)."""
    from hermes_cli.auth import _global_auth_file_path, _load_auth_store, _load_global_auth_store, pool_is_per_profile

    if _global_auth_file_path() is None:
        return False

    def _holds(store: dict[str, Any], *, pool: bool) -> bool:
        providers = store.get("providers")
        if isinstance(providers, dict) and isinstance(providers.get(provider_id), dict):
            return True
        rows = store.get("credential_pool")
        rows = rows.get(provider_id) if pool and isinstance(rows, dict) else None
        return isinstance(rows, list) and bool(rows)

    return not _holds(_load_auth_store(), pool=True) and _holds(
        _load_global_auth_store(), pool=not pool_is_per_profile(provider_id))


def _anthropic_pool_status() -> Optional[dict[str, Any]]:
    """Status of the first Hermes-owned Anthropic sign-in in the credential pool, or None.

    ``hermes auth add anthropic`` writes ONLY the pool (never ``.anthropic_oauth.json``), so
    without this leg the card reads "Not connected" while that login serves every request (#130480).
    Raw read (``read_credential_pool``): no seeding or persist from a status poll."""
    from hermes_cli.auth import read_credential_pool

    rows = [row for row in read_credential_pool("anthropic") if _is_hermes_owned_anthropic_login(row)]
    if not rows:
        return None
    row = min(rows, key=lambda item: item.get("priority") if isinstance(item.get("priority"), int) else 0)
    inherited = login_inherited_from_root("anthropic")
    label = ", ".join(part for part in (
        str(row.get("label") or row.get("id") or "").strip(), "default profile" if inherited else "") if part)
    return {**_token_status(
        "credential_pool", f"Credential pool ({label})" if label else "Credential pool",
        {"accessToken": row.get("access_token"), "refreshToken": row.get("refresh_token"),
         "expiresAt": row.get("expires_at_ms")},
    ), "inherited": inherited}


def _anthropic_oauth_status() -> dict[str, Any]:
    """Status for the "Anthropic Account" card: Hermes-managed PKCE credentials first,
    then the credential pool and registry-ordered env vars.

    Claude Code's ``~/.claude/.credentials.json`` is deliberately NOT read here; it has its own
    ``claude-code`` entry, and counting it here would shadow a real ANTHROPIC_API_KEY.
    """
    try:
        from agent.anthropic_credentials import read_hermes_oauth_credentials, _get_hermes_oauth_file
        hermes_creds = read_hermes_oauth_credentials()
    except Exception:
        hermes_creds = None
    if hermes_creds and hermes_creds.get("accessToken"):
        return _token_status("hermes_pkce", f"Hermes PKCE ({_get_hermes_oauth_file()})", hermes_creds)

    pool_status = _anthropic_pool_status()
    if pool_status is not None:
        return pool_status

    env_var_order: tuple = ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN")
    try:
        from hermes_cli.auth import PROVIDER_REGISTRY
        env_var_order = PROVIDER_REGISTRY["anthropic"].api_key_env_vars
    except (ImportError, KeyError):
        pass
    from hermes_cli.config import get_env_value
    from hermes_cli.env_loader import format_secret_source_suffix
    for var in env_var_order:
        value = get_env_value(var) or os.getenv(var)
        if value:
            return {
                "logged_in": True, "source": "env_var", "source_label": f"{var}{format_secret_source_suffix(var)}",
                "token_preview": _truncate_token(value), "expires_at": None, "has_refresh_token": False,
            }
    return dict(_LOGGED_OUT)


def _claude_code_only_status() -> dict[str, Any]:
    """Claude Code CLI credentials as their own entry, independent of the Anthropic card.

    Connected follows the same local validity gate as Anthropic resolution. A
    persisted access token that has already expired is not a usable login.
    """
    try:
        from agent.anthropic_credentials import (
            is_claude_code_token_valid,
            read_claude_code_credentials,
        )
        creds = read_claude_code_credentials()
        if creds and is_claude_code_token_valid(creds):
            return _token_status("claude_code_cli", "~/.claude/.credentials.json", creds)
    except Exception:
        pass
    return dict(_LOGGED_OUT)


def _external_process_cli_command(provider_id: str, default: str) -> str:
    """Render an external-process provider's sign-in command with the CLI actually configured
    (its profile's ``process_command_env_vars`` override); others get ``default`` untouched.

    The first-token swap only fits defaults that are the provider CLI's own template (curated
    rows like ``copilot login``). Plugin rows default to the *Hermes* command ``hermes auth add
    <slug>``; swapping its first token mints a command neither CLI understands (``agy auth add
    <slug>``), so a ``hermes``-led default survives verbatim when the plugin ships an
    ``auth_handler`` and otherwise becomes the re-login every other surface names for these
    plugins: the CLI login the plugin declares, which changes no Hermes config (#136071)."""
    try:
        from hermes_cli.auth import PROVIDER_REGISTRY, get_external_process_provider_status
        pconfig = PROVIDER_REGISTRY.get(provider_id)
        if not pconfig or pconfig.auth_type != "external_process":
            return default
        if default.split(" ", 1)[0] == "hermes":
            # `hermes auth add <slug>` only works when the plugin owns an auth_handler; without
            # one the CLI exits with "ships no auth_handler" and no executable swap fixes that.
            from hermes_cli.auth_plugin_providers import plugin_auth_handler
            if plugin_auth_handler(provider_id) is not None:
                return default
            from agent.turn_failure_copy import oauth_relogin_command
            return oauth_relogin_command(provider_id)
        status = get_external_process_provider_status(provider_id) or {}
        command = str(status.get("command") or "").strip()
        if command:
            parts = default.split(" ", 1)
            tail = f" {parts[1]}" if len(parts) > 1 else ""
            return f"{command}{tail}"
    except Exception:
        pass
    return default


def _unitalk_clerk_status() -> dict[str, Any]:
    """Status for the Unitalk Cloud card: read the Clerk session token from
    auth.json and validate it against the Clerk JWKS endpoint. The Desktop
    stores the token after a successful Clerk SSO flow via the localhost
    callback server; this status function tells the dashboard whether a
    valid token exists."""
    try:
        from hermes_cli.auth import _load_auth_store
        auth_store = _load_auth_store()
        providers = auth_store.get("providers", {})
        unitalk_entry = providers.get("unitalk", {}) if isinstance(providers, dict) else {}
    except Exception:
        return dict(_LOGGED_OUT)

    token = unitalk_entry.get("access_token", "") if isinstance(unitalk_entry, dict) else ""

    if not token or not isinstance(token, str) or not token.strip():
        return dict(_LOGGED_OUT)

    # Validate the token without blocking on network errors
    try:
        from agent.clerk_auth import validate_clerk_token, CLERK_ISSUER
        user_info = validate_clerk_token(token)
    except Exception:
        # JWKS fetch failed — report the token as present but unvalidated
        return {
            "logged_in": True,
            "source": "clerk_oauth",
            "source_label": "Clerk SSO (unvalidated — JWKS unreachable)",
            "token_preview": _truncate_token(token),
            "expires_at": None,
            "has_refresh_token": False,
        }

    if user_info is None:
        return dict(_LOGGED_OUT)

    return {
        "logged_in": True,
        "source": "clerk_oauth",
        "source_label": f"Clerk SSO ({user_info.email or user_info.user_id})",
        "token_preview": _truncate_token(token),
        "expires_at": None,
        "has_refresh_token": False,
    }


def _scoped_card(entry: dict[str, Any]) -> dict[str, Any]:
    """A curated card rendered in the caller's profile scope: a discontinued login's command is its remedy,
    ``hermes [-p <profile> ]model``, which must change THIS profile's model, not the sticky one."""
    from agent.turn_failure_copy import discontinued_login_remedy, oauth_relogin_command

    card = dict(entry)
    if discontinued_login_remedy(card["id"]):
        card["cli_command"] = oauth_relogin_command(card["id"])
    return card


# Hand-tuned OAuth/account cards: the bits not derivable from the unified provider catalog
# (``flow``, ``status_fn``, ``cli_command``, display order). OVERRIDE BASE for
# ``_build_oauth_catalog()``, which unions them with every accounts-tab provider so new
# providers appear automatically (a provider profile customises its own card through
# ``account_card`` / ``account_status`` / ``start_device_login``). Also carries two non-catalog rows:
# the Anthropic credential-status card and the synthetic ``claude-code`` row.
# ``flow``: ``device_code`` = show code + URL + poll; ``external`` = delegated to a terminal/CLI.
_OAUTH_PROVIDER_CATALOG: tuple[dict[str, Any], ...] = (
    # status_fn None → dispatched via auth.get_<provider>_auth_status.
    # Unitalk Cloud: Clerk SSO in the system browser; the Desktop starts the flow locally
    # (not through /api/providers/oauth/unitalk/start). flow='external' prevents the
    # dashboard from offering a Connect button that would dead-end.
    {"id": "unitalk", "name": "Unitalk Cloud", "flow": "external",
     "cli_command": "hermes auth add unitalk", "docs_url": "https://unitalk.ai",
     "status_fn": _unitalk_clerk_status},
    {"id": "nous", "name": "Nous Portal", "flow": "device_code", "cli_command": "hermes auth add nous",
     "docs_url": "https://portal.nousresearch.com", "status_fn": None},
    {"id": "openai-codex", "name": "ChatGPT or Codex Subscription", "flow": "device_code",
     "cli_command": "hermes auth add openai-codex", "docs_url": "https://platform.openai.com/docs",
     "status_fn": None},
    {"id": "qwen-oauth", "name": "Qwen (legacy Qwen CLI login, discontinued)", "flow": "external",
     # The login is discontinued: the fix is an API-key Qwen provider picked in `hermes model`, which
     # saves that choice itself, so the re-check confirms the saved model (#161244).
     "cli_command": "hermes model", "docs_url": "https://github.com/QwenLM/qwen-code",
     "status_fn": None, "completion": "saved_model"},
    # Structurally device-code (verification URI + user code + token polling) with a PKCE
    # code-binding extension that doesn't change the operator UX.
    {"id": "minimax-oauth", "name": "MiniMax (OAuth)", "flow": "device_code",
     "cli_command": "hermes auth add minimax-oauth", "docs_url": "https://www.minimax.io", "status_fn": None},
    # Device code works in remote shells/containers without a reachable 127.0.0.1 callback.
    {"id": "xai-oauth", "name": "xAI Grok OAuth (SuperGrok / Premium+)", "flow": "device_code",
     "cli_command": "hermes auth add xai-oauth",
     "docs_url": "https://hermes-agent.nousresearch.com/docs/guides/xai-grok-oauth", "status_fn": None},
    # Anthropic / Claude entries sit at the bottom. Deliberately flow == "external": an
    # in-dashboard Connect button would let a scriptable HTTP endpoint mint Claude Pro/Max
    # subscription tokens outside Anthropic's own client, against its OAuth usage policies.
    # Login works via the terminal (`hermes auth add anthropic`) or a plain API key.
    {"id": "anthropic", "name": "Anthropic Account", "flow": "external", "cli_command": "hermes auth add anthropic",
     "docs_url": "https://docs.claude.com/en/api/getting-started", "status_fn": _anthropic_oauth_status},
    {"id": "claude-code", "name": "Anthropic OAuth: Required Extra Usage Credits to Use Subscription",
     "flow": "external", "cli_command": "claude setup-token",
     "docs_url": "https://docs.claude.com/en/docs/claude-code", "status_fn": _claude_code_only_status},
)
_oauth_sessions: dict[str, dict[str, Any]] = {}
_oauth_sessions_lock = threading.Lock()


def _oauth_profile_name(profile: Optional[str]) -> Optional[str]:
    requested = (profile or "").strip()
    if not requested or requested.lower() == "current":
        return None
    return requested


# In-memory (single-process) session registry for the dashboard sign-in flows; GC'd on /start.
_OAUTH_SESSION_TTL_SECONDS = 15 * 60


def _new_oauth_session(provider_id: str, flow: str, profile: Optional[str] = None) -> tuple[str, dict[str, Any]]:
    """Create + register a new OAuth session, return (session_id, session_dict)."""
    sid = secrets.token_urlsafe(16)
    sess = {
        "session_id": sid, "provider": provider_id, "flow": flow, "profile": _oauth_profile_name(profile),
        "created_at": time.time(),
        "status": "pending",  # pending | approved | denied | expired | error
        "error_message": None,
    }
    with _oauth_sessions_lock:
        _oauth_sessions[sid] = sess
    return sid, sess


def _drop_oauth_session(sid: str) -> None:
    """Forget a session that never got started, so the dashboard does not poll a corpse forever."""
    with _oauth_sessions_lock:
        _oauth_sessions.pop(sid, None)


def _gc_oauth_sessions() -> None:
    cutoff = time.time() - _OAUTH_SESSION_TTL_SECONDS
    with _oauth_sessions_lock:
        for sid in [sid for sid, sess in _oauth_sessions.items() if sess["created_at"] < cutoff]:
            _oauth_sessions.pop(sid, None)


def _start_poller(target, sid: str, prefix: str = "oauth-poll") -> None:
    with _oauth_sessions_lock:
        sess = _oauth_sessions.get(sid)

    def run() -> None:
        try:
            target(sid)
        finally:  # the session's status is final once its poller returns
            from hermes_cli.observability.shared_metrics_setup import settle_oauth_setup
            settle_oauth_setup(sess)

    # The poller saves credentials under ``_profile_scope(sess['profile'])``; an implicit
    # selector (None) must resolve in the REQUEST's home (a secondary-profile native ticket's
    # override), so the thread runs in a copy of the starting request's context.
    context = contextvars.copy_context()
    threading.Thread(target=context.run, args=(run,), daemon=True, name=f"{prefix}-{sid[:6]}").start()


def _track_oauth_setup(flow, session_id: str) -> None:
    """Hand the setup flow to its session; settle it now if the poller already ended."""
    from hermes_cli.observability.shared_metrics_setup import (
        attach_oauth_setup, finish_provider_setup, settle_oauth_setup,
    )
    with _oauth_sessions_lock:
        sess = _oauth_sessions.get(session_id)
    if sess is None:  # cancelled before the start response even returned
        finish_provider_setup(flow, "abandoned")
        return
    attach_oauth_setup(sess, flow)
    settle_oauth_setup(sess)


def _oauth_poller(label: str):
    """Wrap a device-code poller body ``fn(session_id, sess)``: vanished session is a no-op,
    success marks ``approved``, any exception records ``error`` + ``error_message`` on the
    session instead of raising (the thread has no caller; the dashboard reads the status)."""
    def deco(fn):
        @functools.wraps(fn)
        def poller(session_id: str) -> None:
            with _oauth_sessions_lock:
                sess = _oauth_sessions.get(session_id)
            if not sess:
                return
            try:
                if fn(session_id, sess) is False:
                    return
                with _oauth_sessions_lock:
                    # A body that already settled the session (a sign-in the user declined in the
                    # browser is ``denied`` with a ``reason``) keeps its verdict.
                    settled = sess["status"] != "pending"
                    if not settled:
                        sess["status"] = "approved"
                if settled:
                    _log.info("oauth/device: %s login ended %s (session=%s)", label, sess["status"], session_id)
                else:
                    _log.info("oauth/device: %s login completed (session=%s)", label, session_id)
            except Exception as e:
                from hermes_cli.observability.shared_metrics_setup import note_oauth_failure
                _log.warning("%s device-code poll failed (session=%s): %s", label, session_id, e)
                note_oauth_failure(sess, e)
                with _oauth_sessions_lock:
                    sess["status"] = "error"
                    sess["error_message"] = str(e)
        return poller
    return deco


def _record_sign_in_state(sess: dict[str, Any], state: Any) -> None:
    """Write one ``anon_auth.SignInState`` onto the dashboard session, under the sessions lock.

    The whole desktop mapping lives here: the state carries its own copy, so nothing below turns a
    reason into a string. ``completed`` deliberately leaves ``status`` on ``"pending"`` so the
    :func:`_oauth_poller` wrapper stamps ``"approved"`` when the poller returns.
    """
    kind = getattr(state, "kind", "")
    if kind in ("code", "waiting"):
        return          # the start route already published the code
    with _oauth_sessions_lock:
        if kind == "completed":
            sess["account_email"] = state.email or None
            # None when the config was left on the user's own model, as the poll route documents.
            sess["model"] = state.model if state.model_changed else None
            # What the free tier's handoff did (moved apps, apps to reconnect); empty without one.
            sess["handoff"] = list(state.handoff)
            # The same result as fields, so the desktop can name the apps and follow a retry.
            sess["handoff_status"] = state.handoff_status
            return
        if kind == "cancelled":
            sess["status"] = "cancelled"
            return
        if kind == "timed_out":
            sess["status"], sess["reason"] = "error", "timeout"
            # The enriched device-auth guidance, which the dashboard has room for.
            sess["error_message"] = state.detail or state.copy
            return
        sess["status"] = "error"
        sess["reason"] = getattr(state, "reason", "") or kind or "error"
        sess["error_message"] = state.copy    # the chat form: no raw exception reaches the UI
        # Whether a later attempt can succeed, and the wait the service named (seconds).
        sess["retryable"] = bool(getattr(state, "retryable", False))
        sess["retry_after"] = int(getattr(state, "retry_after", 0) or 0)


@_oauth_poller("nous")
def _nous_sign_in_poller(session_id: str, sess: dict[str, Any]) -> None:
    """Drain the sign-in the start route began: the one shared flow, rendered onto the session.

    The generator was created and advanced to its ``Code`` state by ``_start_nous_device_code``, so
    it is already holding the device code and its HTTP client. Nothing here is wrapped in
    ``_profile_scope``: that context manager holds a process-global lock across its
    ``yield``, and this loop can last the sign-in code's whole expiry. The
    generator scopes its own short config/auth-store sections instead.
    """
    gen = sess.get("_sign_in")
    if gen is None:
        return
    try:
        for state in gen:
            _record_sign_in_state(sess, state)
    finally:
        with contextlib.suppress(Exception):
            gen.close()     # unwinds the suspended HTTP client if we leave early


@_oauth_poller("minimax")
def _minimax_poller(session_id: str, sess: dict[str, Any]) -> None:
    """MiniMax poller: PKCE-style ``code_verifier`` + ``user_code`` instead of Nous's
    ``device_code``. Builds the same auth_state as the CLI's ``_minimax_oauth_login`` and persists
    via ``_minimax_save_auth_state`` so the system ends up as after ``hermes auth add minimax-oauth``.
    Region is fixed to "global" here; cn-region operators use the CLI's ``--region cn``."""
    from hermes_cli.web_server_profiles import _profile_scope
    from hermes_cli.auth import (
        _minimax_poll_token, _minimax_resolve_token_expiry_unix, _minimax_save_auth_state,
        MINIMAX_OAUTH_GLOBAL_INFERENCE, MINIMAX_OAUTH_SCOPE,
    )
    import httpx
    portal_base_url, client_id = sess["portal_base_url"], sess["client_id"]
    with httpx.Client(
        timeout=httpx.Timeout(15.0), headers={"Accept": "application/json"}, follow_redirects=True
    ) as client:
        token_data = _minimax_poll_token(
            client=client, portal_base_url=portal_base_url, client_id=client_id,
            user_code=sess["user_code"], code_verifier=sess["code_verifier"],
            expired_in=sess["expired_in_raw"], interval_ms=sess.get("interval_ms"),
        )
    now = datetime.now(UTC)
    expires_at_ts = _minimax_resolve_token_expiry_unix(int(token_data["expired_in"]), now=now)
    auth_state = {
        "provider": "minimax-oauth",
        "region": sess.get("region", "global"),
        "portal_base_url": portal_base_url,
        "inference_base_url": MINIMAX_OAUTH_GLOBAL_INFERENCE,
        "client_id": client_id,
        "scope": MINIMAX_OAUTH_SCOPE,
        "token_type": token_data.get("token_type", "Bearer"),
        "access_token": token_data["access_token"],
        "refresh_token": token_data["refresh_token"],
        "resource_url": token_data.get("resource_url"),
        "obtained_at": now.isoformat(),
        "expires_at": datetime.fromtimestamp(expires_at_ts, tz=UTC).isoformat(),
        "expires_in": max(0, int(expires_at_ts - now.timestamp())),
    }
    with _profile_scope(sess.get("profile")):
        # The cancellation check and the save share the session lock, so a cancel cannot land
        # between them (the same contract as the Nous and Codex savers).
        with _oauth_sessions_lock:
            if sess.get("cancelled"):
                sess["status"] = "cancelled"
                return
            _minimax_save_auth_state(auth_state)


@_oauth_poller("xai")
def _xai_device_poller(session_id: str, sess: dict[str, Any]) -> None:
    """Background poller for xAI's OAuth device-code flow."""
    from hermes_cli.web_server_profiles import _profile_scope
    import httpx
    from hermes_cli.auth import (
        _save_xai_oauth_tokens, _xai_oauth_discovery, _xai_oauth_poll_device_token,
        mark_provider_active_if_unset, unsuppress_credential_source,
    )

    discovery = _xai_oauth_discovery(20.0)
    with httpx.Client(timeout=httpx.Timeout(20.0), headers={"Accept": "application/json"}) as client:
        token_data = _xai_oauth_poll_device_token(
            client, token_endpoint=discovery["token_endpoint"], device_code=sess["device_code"],
            expires_in=max(60, int(sess["expires_at"] - time.time())), poll_interval=int(sess["interval"]),
        )
    tokens = {
        "access_token": str(token_data.get("access_token", "") or "").strip(),
        "refresh_token": str(token_data.get("refresh_token", "") or "").strip(),
        "id_token": str(token_data.get("id_token", "") or "").strip(),
        "expires_in": token_data.get("expires_in"),
        "token_type": str(token_data.get("token_type") or "Bearer").strip() or "Bearer",
    }
    with _profile_scope(sess.get("profile")), _oauth_sessions_lock:
        # One critical section with the cancel check, as in the Nous and Codex savers.
        if sess.get("cancelled"):
            sess["status"] = "cancelled"
            return
        # set_active=False: persist without hijacking an existing active chat provider.
        _save_xai_oauth_tokens(
            tokens, discovery=discovery, auth_mode="oauth_device_code", set_active=False,
            last_refresh=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        )
        # Mirror `hermes auth add xai-oauth`: first credential may become active; never overwrite.
        mark_provider_active_if_unset("xai-oauth")
        # The singleton write is the source of truth (the pool load seeds it as the canonical
        # ``device_code`` entry). Do NOT add a parallel ``manual:dashboard_*`` pool entry — it
        # duplicates the single-use refresh token and triggers ``refresh_token_reused`` churn.
        # An interactive login is an explicit re-enable, so clear any prior suppression.
        unsuppress_credential_source("xai-oauth", "device_code")


def _sleep_unless_cancelled(sess: dict[str, Any], seconds: float) -> bool:
    """Sleep *seconds* in short ticks; True as soon as the session is cancelled."""
    def _cancelled() -> bool:
        with _oauth_sessions_lock:
            return bool(sess.get("cancelled"))

    return poll_until(_cancelled, seconds, 0.25)


_DEVICE_LOGIN_ENDINGS = {"denied": "Authorization was denied.", "expired": "Device code expired before approval"}


@_oauth_poller("provider-profile")
def _profile_device_poller(session_id: str, sess: dict[str, Any]) -> None:
    """Drive a device-code login a provider profile owns (``ProviderProfile.start_device_login``):
    one ``poll_device_login`` per interval (each bound to the session's profile) until approved, then
    ``save_device_login`` under the session's profile scope, in one critical section with the cancel check like the built-in savers."""
    from hermes_cli.web_server_profiles import _config_profile_scope, _profile_scope
    profile, state, interval = sess["_provider_profile"], sess["_device_state"], int(sess["interval"])
    result: dict[str, Any] = {}
    while time.time() < sess["expires_at"]:
        if _sleep_unless_cancelled(sess, interval):
            break
        with _config_profile_scope(sess.get("profile")):  # await-safe: no skills lock across the wait
            result = dict(profile.poll_device_login(state) or {})
        state = result.get("state", state)
        if result.get("status") != "pending":
            break
        interval = int(result.get("interval") or interval)
    with _profile_scope(sess.get("profile")), _oauth_sessions_lock:
        if sess.get("cancelled"):
            sess["status"] = "cancelled"
            return
        status = result.get("status")
        if status in (None, "pending"):     # the code's lifetime ran out
            status = "expired"
        if status != "approved":
            sess["status"] = status if status in _DEVICE_LOGIN_ENDINGS else "error"
            sess["error_message"] = result.get("message") or _DEVICE_LOGIN_ENDINGS.get(status) or "Sign-in failed"
            return
        profile.save_device_login(result.get("credential"))


@_oauth_poller("provider-pkce")
def _profile_pkce_poller(session_id: str, sess: dict[str, Any]) -> bool:
    """Wait for a loopback PKCE callback owned by a provider profile's ``start_pkce_login``; the
    body (``web_routers.oauth_pkce``) settles the session itself and so always returns False."""
    from hermes_cli.web_routers.oauth_pkce import wait_for_callback

    return wait_for_callback(session_id, sess)
