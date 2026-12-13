"""Plugin-provider refresh support for the credential pool (#116408).

A model-provider plugin makes its pooled OAuth rows refreshable by shipping
``ProviderProfile.refresh_credential(entry) -> Mapping | None``. The pool owns
the locking, persistence and failure classification around that hook; the
plugin owns only the token POST. This sibling module keeps that logic out of
``agent/credential_pool.py`` (near the size cap).

Contract (documented in apps/docs/content/en/developer-guide/model-provider-plugin.md):

* the hook returns a mapping of rotated values — dataclass field names
  (``access_token``, ``refresh_token``, ``expires_at_ms`` …) replace the row's
  fields, every other key (``expires_in``, ``token_type``, ``scope`` — the
  natural token-endpoint shape) lands in ``entry.extra``; ``None``/empty = could not
  rotate and the pool benches the row like a failed refresh POST;
* raising ``AuthError(..., relogin_required=True)`` (or a grant-dead OAuth code)
  is terminal: the row goes DEAD with a WARNING naming ``hermes auth add``;
  any other exception is transient and only benches the row.
"""

from __future__ import annotations

import contextlib
import logging
import time
from dataclasses import fields, replace
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Optional, Tuple

from hermes_cli.auth import _OAUTH_GRANT_DEAD_CODES
from hermes_cli.auth_constants import AuthError
from hermes_cli.auth_oauth_pool import REFRESH_FENCE, UnspentRefreshToken, owns_oauth_store, refresh_fence_state

if TYPE_CHECKING:  # pragma: no cover
    from agent.credential_pool import CredentialPool, PooledCredential
    from hermes_cli.runtime_provider import PoolKey

logger = logging.getLogger(__name__)
_UNREADABLE_EXPIRY_WARNED: set[tuple[str, str]] = set()

_EXPIRY_SKEW_MS = 120_000

def profile_pool_rows(provider: str, rows: Any, *, inherited: bool = False) -> list[Any]:
    if not isinstance(rows, list) or not rows:
        return []
    if strict_refresh_enabled(provider) and (inherited or not owns_oauth_store()):
        return [row for row in rows if not isinstance(row, dict) or row.get("auth_type") != "oauth"]
    return list(rows)


def profile_pool_dict(pool: dict[str, Any], merged: dict[str, Any]) -> dict[str, Any]:
    """Filter a merged pool dict (local rows win) the way :func:`profile_pool_rows` filters one slice."""
    return {key: profile_pool_rows(key, rows, inherited=not (isinstance(pool.get(key), list) and pool.get(key)))
            for key, rows in merged.items()}


def fallback_pool_api_key(provider_id: str, usable_secret: Callable[[str, Any, str], Any]) -> tuple[str, str]:
    """Prefer the selected row, but a malformed credential must not hide another usable row."""
    from agent.credential_pool import load_pool

    source = f"credential_pool:{provider_id}"
    try:
        pool = load_pool(provider_id)
        if pool and pool.has_credentials():
            entry = pool.peek()
            candidates = [entry] if entry is not None else []
            with contextlib.suppress(Exception):
                for extra in pool.entries():
                    if extra is not None and all(extra is not candidate for candidate in candidates):
                        candidates.append(extra)
            for entry in candidates:
                key = getattr(entry, "access_token", "") or getattr(entry, "runtime_api_key", "")
                if value := usable_secret(provider_id, key, source):
                    return value, source
    except Exception:  # Credential discovery is best-effort; unreadable pools are not configured.
        pass
    return "", ""


def oauth_pool_api_key(provider_id: str, usable_secret: Callable[[str, Any, str], Any]) -> tuple[str, str]:
    """First usable API-key row of a mixed-auth pool, or ("", "") — OAuth rows never become API keys."""
    from hermes_cli.auth import read_credential_pool

    source = f"credential_pool:{provider_id}"
    for row in read_credential_pool(provider_id):
        if isinstance(row, dict) and row.get("auth_type") == "api_key":
            if val := usable_secret(provider_id, row.get("access_token"), source):
                return val, source
    return "", ""


def dispatch_oauth_logout(target: str, args: Any) -> bool:
    """Hand logout to the plugin handler of a mixed-auth (``oauth_base_url``) profile; False when none applies."""
    from hermes_cli.auth_plugin_providers import dispatch_plugin_auth
    from providers import get_provider_profile

    profile = get_provider_profile(target)
    if not profile or not profile.oauth_base_url:
        return False
    if dispatch_plugin_auth("logout", args, profile.name):
        return True
    raise SystemExit(f"{profile.name} did not handle logout; no credentials were changed.")


def managed_oauth_status(provider: str, status: dict[str, Any]) -> dict[str, Any]:
    if status.get("logged_in"):
        return status
    from agent.credential_pool import PooledCredential
    from hermes_cli.auth import read_credential_pool
    from providers import get_provider_profile

    profile = get_provider_profile(provider)
    if not profile or not profile.oauth_base_url:
        return status
    rows = [PooledCredential.from_dict(provider, row) for row in read_credential_pool(provider)
            if isinstance(row, dict) and row.get("auth_type") == "oauth"]
    if not rows:
        return status
    now = time.time()
    live = any(strict_refresh_availability(row, True, now, False)[0] for row in rows)
    return {**status, "configured": True, "logged_in": live, "auth_type": "oauth", "accounts": len(rows),
            "base_url": profile.oauth_base_url, "needs_refresh": not live and any(
                strict_refresh_availability(row, True, now, True)[1] for row in rows)}


def strict_lease_rows(pool: CredentialPool) -> dict[str, PooledCredential] | None:
    from agent.credential_pool import PooledCredential
    from hermes_cli.auth import read_credential_pool

    if not strict_refresh_enabled(pool.provider) or not any(row.auth_type == "oauth" for row in pool._entries):
        return None
    return {row["id"]: PooledCredential.from_dict(pool.provider, row)
            for row in read_credential_pool(pool.provider)
            if isinstance(row, dict) and row.get("auth_type") == "oauth" and row.get("id")}


def strict_lease_row(
    pool: CredentialPool, entry: PooledCredential, rows: dict[str, PooledCredential] | None, *, adopt: bool,
) -> PooledCredential | None:
    if entry.auth_type != "oauth" or rows is None:
        return entry
    stored = rows.get(entry.id)
    if adopt and stored is not None and (
        stored.extra.get(REFRESH_FENCE) != entry.extra.get(REFRESH_FENCE)
        or stored.access_token != entry.access_token or stored.refresh_token != entry.refresh_token
    ):
        pool._replace_entry(entry, stored)
    return stored


def strict_refresh_enabled(provider: str) -> bool:
    from providers import get_provider_profile

    profile = get_provider_profile(provider)
    return bool(profile and profile.strict_refresh_fence)


def strict_refresh_availability(entry: PooledCredential, strict: bool, now: float, refresh: bool) -> tuple[bool, bool]:
    """Whether an OAuth row can participate in selection, and whether it can submit refresh."""
    if entry.auth_type != "oauth" or not (strict or REFRESH_FENCE in entry.extra):
        return True, refresh
    if not strict:
        return False, False
    state, _, deadline = refresh_fence_state(entry)
    if state in ("posting", "in_flight", "reconnect_required") or entry.last_status == "dead":
        return False, False
    rotate = bool(refresh and entry.refresh_token and now >= deadline)
    return rotate or bool(entry.access_token and (entry.expires_at_ms or 0) > now * 1000), rotate


def strict_lease_candidate(
    pool: CredentialPool, candidate: PooledCredential, rows: dict[str, PooledCredential] | None, now: float, refresh: bool,
) -> tuple[PooledCredential, bool] | None:
    entry = strict_lease_row(pool, candidate, rows, adopt=refresh)
    if entry is None or (entry.auth_type == "api_key" and not entry.runtime_api_key):
        return None
    lease, rotate = strict_refresh_availability(entry, rows is not None, now, refresh)
    return (entry, rotate) if lease else None


def oauth_entry_leasable(entry: PooledCredential, strict: bool) -> bool:
    """Whether an OAuth row may be leased: a hydrated bearer, available under the strict fence."""
    if entry.auth_type != "oauth":
        return True
    if not (entry.access_token or "").strip():
        return False
    return strict_refresh_availability(entry, strict, time.time(), False)[0]


def strict_recheck_available(
    pool: CredentialPool, available: list[PooledCredential], rows: dict[str, PooledCredential] | None,
) -> list[PooledCredential]:
    """Adopt the rows the store holds now and drop any a peer's rotation made unusable."""
    if rows is None:
        return available
    stored = strict_lease_rows(pool)
    return [row for entry in available
            if (row := strict_lease_row(pool, entry, stored, adopt=True)) is not None
            and strict_refresh_availability(row, True, time.time(), False)[0]]


def refresh_for_lease(pool: CredentialPool, entry: PooledCredential, now: float, strict: bool) -> PooledCredential | None:
    rotated = pool._refresh_entry(entry, force=False)
    if rotated is not None or not strict or entry.auth_type != "oauth":
        return rotated
    current = pool._find(lambda row: row.id == entry.id)
    if current is not None and (current.expires_at_ms or 0) > int(now * 1000):
        state, _, deadline = refresh_fence_state(current)
        if state == "cooldown_until" and now < deadline:
            return current
    return None


def refresh_single_use_row(
    pool: CredentialPool, entry: PooledCredential, *, force: bool, failed_key: Optional[str], allow_post: bool,
) -> Optional[PooledCredential]:
    """Adopt a peer's rotation or post under the caller's single-use store lock."""
    if pool.provider == "openai-codex":
        synced = pool._sync_entry_from_pool_store(pool._sync_entry_from_auth_store(entry))
        if synced is not entry and not force and not pool._entry_needs_refresh(synced):
            return synced
        return pool._refresh_entry_impl(synced, force=force) if allow_post else None
    synced = pool._sync_entry_from_pool_store(entry)
    # Claude Code grants live in one file (or Keychain) all profiles read. Re-read under its inner lock.
    claude_code = pool.provider == "anthropic" and synced.source == "claude_code"
    with pool._claude_code_credentials_lock() if claude_code else contextlib.nullcontext():
        if claude_code:
            synced = pool._sync_anthropic_entry_from_credentials_file(synced)
        if failed_key and synced is entry:
            adopt = pool._replaces_failed_key(entry, failed_key)
        else:  # Only a new grant counts for Claude Code; a pool-owned row also counts a new bearer.
            adopt = synced.refresh_token != entry.refresh_token or (
                not claude_code and synced.access_token != entry.access_token)
        if adopt:
            return synced
        return pool._refresh_entry_impl(synced, force=force) if allow_post else None


def refresh_fenced_row(
    pool: CredentialPool, entry: PooledCredential, post: Callable[[PooledCredential], Any], *,
    allow_post: bool, failed_key: Optional[str],
) -> Optional[PooledCredential]:
    """Rotate a single-use pair under the pool's already-held owner lock."""
    from agent.credential_pool import _MARK_OK, AUTH_TYPE_OAUTH, STATUS_DEAD, PooledCredential
    from hermes_cli import auth

    if not owns_oauth_store():
        return None
    store = auth._load_auth_store()
    pools = store.get("credential_pool", {})
    rows = pools.get(pool.provider, []) if isinstance(pools, dict) else []
    if not isinstance(rows, list):
        return None
    index = next((i for i, row in enumerate(rows) if isinstance(row, dict) and row.get("id") == entry.id), None)
    if index is None:
        return None
    original = rows[index]
    stored = PooledCredential.from_dict(pool.provider, original)
    pool._replace_entry(entry, stored)
    if stored.auth_type != AUTH_TYPE_OAUTH:
        return None
    state, generation, deadline = refresh_fence_state(stored)

    def commit(updated: PooledCredential) -> PooledCredential:
        rows[index] = updated.to_dict()
        auth._save_auth_store(store)
        pool._replace_entry(entry, updated)
        return updated

    def reconnect(revoke_token: str | None = None) -> None:
        terminal = replace(
            stored, access_token="", refresh_token=None, expires_at=None, expires_at_ms=None,
            agent_key=None, agent_key_expires_at=None,
            last_status=STATUS_DEAD, last_status_at=time.time(),
            extra={**stored.extra, "revoke_refresh_token": revoke_token or stored.refresh_token,
                   REFRESH_FENCE: {"state": "reconnect_required", "generation": generation}},
        )
        with contextlib.suppress(OSError):
            commit(terminal)
        pool._replace_entry(entry, terminal)
        logger.warning(
            "%s OAuth credential %s requires reconnect. Run 'hermes auth add %s --type oauth'.",
            pool.provider, entry.id, pool.provider,
        )

    if state in ("posting", "in_flight"):
        reconnect()
        return None
    if state == "reconnect_required" or stored.last_status == STATUS_DEAD or not stored.refresh_token:
        return None
    if state == "cooldown_until" and time.time() < deadline:
        return None
    replacement = (
        stored.refresh_token != entry.refresh_token
        or (failed_key is not None and stored.runtime_api_key != failed_key)
    )
    if replacement and (
        stored.last_status in (None, "ok") and stored.access_token
        and (stored.expires_at_ms or 0) > time.time() * 1000
    ):
        return stored
    if not allow_post:
        return None

    posting = {"state": "posting", "generation": generation}
    try:
        commit(replace(stored, extra={**stored.extra, REFRESH_FENCE: posting}))
    except OSError:
        # The fence write failed. No request has been sent.
        rows[index] = original
        with contextlib.suppress(OSError):
            auth._save_auth_store(store)
        logger.warning("%s: could not durably fence OAuth refresh; no token was submitted.", pool.provider)
        return None

    rotated = None
    try:
        rotated = apply_plugin_refresh_result(stored, post(stored))
        if (
            not isinstance(rotated.access_token, str) or not rotated.access_token.strip()
            or not isinstance(rotated.refresh_token, str) or not rotated.refresh_token.strip()
            or rotated.refresh_token == stored.refresh_token
            or type(rotated.expires_at_ms) is not int or rotated.expires_at_ms <= int(time.time() * 1000)
        ):
            raise ValueError("Invalid OAuth rotation")
        return commit(replace(rotated, **_MARK_OK, extra={
            **rotated.extra, REFRESH_FENCE: {"state": "ready", "generation": generation + 1},
        }))
    except UnspentRefreshToken as exc:
        cooldown = {"state": "cooldown_until", "generation": generation, "deadline": time.time() + exc.retry_after}
        try:
            commit(replace(stored, extra={**stored.extra, REFRESH_FENCE: cooldown}))
        except OSError:
            reconnect()
    except Exception:  # health: allow BLE001 -- plugin errors are untrusted; never log or replay the submitted grant
        reconnect(rotated.refresh_token if rotated is not None else None)
    return None


def external_process_pool_key(provider: str) -> Optional[str]:
    """The pooled login an ``external_process`` provider's client is handed as ``api_key``, or None (read-only).

    A subprocess provider (an agent CLI) keeps its login outside Hermes, so a pool row's secret is
    whatever the plugin's ``auth_handler`` stored to name one login (a token, or a reference to a CLI
    config dir). This reads the row the pool's strategy would serve next (``choose``: exhausted and dead
    rows are skipped, ``least_used`` reads the saved counts) without counting or rotating it, for spawns
    core does not make (setup probes, ``/usage``). None when the pool has no usable row.
    """
    picked = external_process_login(provider, mode="choose", refuse=False)
    return picked.api_key.strip() if picked is not None else None


def external_process_login(provider: str, *, mode: Literal["select", "choose", "peek"], refuse: bool = True) -> Optional[PoolKey]:
    """The pooled login a client of an ``external_process`` provider is built with, refusing a pool whose every row is out.

    ``mode="select"`` is the runtime's pick: it goes through the pool's selection, so ``credential_pool_strategies``
    applies (``fill_first``, the default, stays on one login until it is benched, which keeps one account's prompt
    cache; ``round_robin`` moves on each resolution) and the returned pool is on the picked row. ``peek`` reads the
    row without moving the pool (the auxiliary client, probes). None only for an empty pool (one login per profile,
    the CLI's own). Rows that are all benched for a usage limit, or all signed out, are not "no pool": the
    placeholder would start the CLI on its default login, which is another account or none, and the user would be
    told to sign in. Raises ``AuthError`` naming the soonest reset (code ``model_rate_limited``) or the re-sign-in
    instead; ``refuse=False`` returns None there.
    """
    from agent.auxiliary_unavailable import pool_cooldown_message
    from agent.credential_pool import load_pool
    from hermes_cli.auth_constants import MODEL_RATE_LIMITED_CODE
    from hermes_cli.runtime_provider import choose_pool_key

    pool = load_pool(provider)
    picked = choose_pool_key(pool, provider, mode=mode)
    if picked is not None or not refuse or not pool.entries():
        return picked
    cooldown = pool_cooldown_message(provider)
    if cooldown:
        raise AuthError(cooldown, provider=provider, code=MODEL_RATE_LIMITED_CODE)
    raise AuthError(f"Every login in this profile's '{provider}' credential pool is signed out or out of rotation. "
                    f"Sign one in again (see `hermes auth list {provider}`), then `hermes auth reset {provider}`.",
                    provider=provider, code="pool_signed_out", relogin_required=True)


def external_process_client_credentials(provider: str, main_runtime: Optional[Mapping[str, Any]] = None
                                        ) -> Optional[dict[str, Any]]:
    """``resolve_external_process_provider_credentials`` for an auxiliary client, or None when the provider is unavailable.

    Every pooled login benched or signed out raises there, so the CLI never runs on its default login; for a side
    task that is "no client", and the auxiliary router goes on to the task's ``fallback_chain`` (or, on the auto
    route, the main fallback providers) instead of failing the task. ``main_runtime`` is the main agent's: while its
    login is still in rotation the side task runs on it, since a fresh read of the pool names another row under
    ``round_robin`` (the saved order already moved past the pick) or ``random``.
    """
    from hermes_cli.auth import resolve_external_process_provider_credentials

    try:
        creds = resolve_external_process_provider_credentials(provider)
    except AuthError as exc:
        logger.info("Auxiliary client: %s unavailable: %s", provider, exc)
        return None
    if creds["source"] == "pool" and (entry := main_login_entry(provider, main_runtime)) is not None:
        return {**creds, "api_key": entry.runtime_api_key}
    return creds


def main_login_entry(provider: str, main_runtime: Optional[Mapping[str, Any]], pool: Optional[CredentialPool] = None
                     ) -> Optional[PooledCredential]:
    """The pooled agent-CLI row *main_runtime* runs on, while a request may still use it; None for any other provider.

    A side task follows it (see ``external_process_client_credentials``), so a cached auxiliary client is keyed on it
    too: two chats on two logins in one process must not share the client built for the first.
    """
    from agent.credential_pool import load_pool
    from hermes_cli.auth_plugin_providers import pool_is_per_profile

    login = (main_runtime or {}).get("api_key") if (main_runtime or {}).get("provider") == provider else None
    if not isinstance(login, str) or not login.strip() or not pool_is_per_profile(provider):
        return None
    return runtime_row(pool or load_pool(provider), login)


def main_pool_row(provider: str, main_runtime: Optional[Mapping[str, Any]], pool: Optional[CredentialPool]
                  ) -> Optional[PooledCredential]:
    """The row of *pool* a side task sends: the main runtime's pooled login (main_login_entry), else the row whose
    key the main runtime sends. A fresh read of the pool names another row under ``round_robin`` (main's pick moved
    the saved order) or ``random``, so the side task would bill another key than its conversation."""
    if pool is None:
        return None
    return main_login_entry(provider, main_runtime, pool) or runtime_row(pool, (main_runtime or {}).get("api_key"))


def runtime_row(pool: CredentialPool, api_key: Any) -> Optional[PooledCredential]:
    """The row of *pool* still in rotation that sends *api_key* (the main runtime's key), else None."""
    if not isinstance(api_key, str) or not api_key.strip():
        return None
    with pool._lock:
        available, _pending = pool._available_entries()
    return next((entry for entry in available if entry.runtime_api_key == api_key), None)


def _expiry_skew_ms(provider: str) -> int:
    try:
        from providers import get_provider_profile

        profile = get_provider_profile(provider)
        margin = getattr(profile, "proactive_refresh_margin_seconds", None)
        if margin is not None and int(margin) > 0:
            return int(margin) * 1000
    except (AttributeError, ImportError, TypeError, ValueError):
        logger.debug("Using default expiry skew for provider %s", provider, exc_info=True)
    return _EXPIRY_SKEW_MS


def plugin_row_is_expiring(entry: PooledCredential, *, unreadable: bool = False) -> bool:
    """An expiry-stamped OAuth row (a plugin's, or Anthropic's) is due within the skew of ``expires_at_ms``.

    An unreadable stamp returns ``unreadable``: selection passes False so a refresh that does not rewrite the
    stamp is not repeated every time; a caller deciding whether a failed refresh left a usable bearer passes True.

    The token endpoint's ``expires_in`` is the only clock: many providers issue opaque bearers (Google's
    ``ya29.*``) with no JWT ``exp`` to decode, so without this a long session sends the dead bearer.
    """
    try:
        return entry.expires_at_ms is not None and int(entry.expires_at_ms) <= int(time.time() * 1000) + _expiry_skew_ms(
            entry.provider
        )
    except (TypeError, ValueError, OverflowError):
        if (entry.provider, entry.id) not in _UNREADABLE_EXPIRY_WARNED:
            if len(_UNREADABLE_EXPIRY_WARNED) >= 256:  # bound the set; a row may warn again after a reset
                _UNREADABLE_EXPIRY_WARNED.clear()
            _UNREADABLE_EXPIRY_WARNED.add((entry.provider, entry.id))
            logger.warning(
                "%s credential %s (%s) has an unreadable expires_at_ms, so Hermes cannot renew it ahead of expiry. "
                "Sign in to that credential again to repair it.", entry.provider, entry.label or entry.id[:8],
                entry.source,
            )
        return unreadable


def apply_plugin_refresh_result(entry: PooledCredential, result: Any) -> PooledCredential:
    """Merge a ``refresh_credential`` return value into *entry*.

    Field names go through ``dataclasses.replace``; everything else is merged into ``extra``
    (mirroring ``PooledCredential.from_dict``). Before this split a token-endpoint-shaped mapping
    with ``expires_in`` raised ``TypeError`` inside ``replace`` and the pool benched a row whose
    single-use refresh token the server had already rotated — the login was lost.
    """
    if not result:
        return entry
    mapping: Mapping[str, Any] = dict(result)
    field_names = {f.name for f in fields(type(entry))} - {"provider", "extra"}
    field_updates = {k: v for k, v in mapping.items() if k in field_names}
    extra_updates = {k: v for k, v in mapping.items() if k not in field_names and k != "provider"}
    if extra_updates:
        field_updates["extra"] = {**entry.extra, **extra_updates}
    return replace(entry, **field_updates) if field_updates else entry


def is_terminal_plugin_refresh_error(exc: BaseException) -> bool:
    """True when retrying the same plugin refresh token cannot succeed.

    Plugins have no per-provider code table, so the predicate is the structural one every built-in
    flow shares: a structured ``AuthError`` that asks for a re-login, or one carrying a grant-dead
    OAuth code. Transport errors, 429/5xx-shaped ``RuntimeError`` and plain ``AuthError`` without
    that signal stay transient (EXHAUSTED for one cooldown).
    """
    if not isinstance(exc, AuthError):
        return False
    return bool(exc.relogin_required) or (exc.code or "") in _OAUTH_GRANT_DEAD_CODES


def recover_failed_plugin_refresh(
    pool: CredentialPool, entry: PooledCredential, exc: Exception,
) -> tuple[bool, Optional[PooledCredential]]:
    """Recovery for a plugin hook that raised: adopt a peer's rotation, or quarantine a dead grant.

    Returns ``(handled, result)``; ``handled=False`` means the caller should bench the row as a
    transient failure. A peer process may have rotated the single-use token between our in-lock
    sync and the hook's POST — adopt that pair before classifying the failure.
    """
    from agent.credential_pool import _MARK_OK

    synced = pool._sync_entry_from_pool_store(entry)
    if synced.refresh_token != entry.refresh_token and (synced.access_token or "").strip():
        logger.debug("%s refresh failed but the pool store has newer tokens — adopting", pool.provider)
        return True, pool._adopt(synced, **_MARK_OK)
    if is_terminal_plugin_refresh_error(exc):
        # WARNING, not debug: this is the moment a login is lost. Benching for a TTL would replay
        # the dead token every cooldown at DEBUG with no trace for the user.
        logger.warning(
            "%s refresh token for %s is terminally invalid (%s); the credential leaves rotation. "
            "Re-run 'hermes auth add %s' to sign in again.",
            pool.provider, entry.label or entry.id[:8], exc, pool.provider,
        )
        pool._mark_dead_refresh_grant(entry, exc)
        return True, None
    return False, None
