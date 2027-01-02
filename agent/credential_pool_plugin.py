"""Plugin-provider refresh support for the credential pool (#116408).

A model-provider plugin makes its pooled OAuth rows refreshable by shipping
``ProviderProfile.refresh_credential(entry) -> Mapping | None``. The pool owns
the locking, persistence and failure classification around that hook; the
plugin owns only the token POST. This sibling module keeps that logic out of
``agent/credential_pool.py`` (near the size cap).

Contract (documented in apps/docs/content/en/developer-guide/model-provider-plugin.md):

* the hook returns a mapping of rotated values — refreshable dataclass field names
  (``access_token``, ``refresh_token``, ``expires_at_ms`` …) replace the row's
  fields, pool-owned field names are refused with a warning, every non-field key
  (``expires_in``, ``token_type``, ``scope`` — the natural token-endpoint shape)
  lands in ``entry.extra``; ``None``/empty or a result with no credential field = could not
  rotate and the pool benches the row like a failed refresh POST;
* raising ``AuthError(..., relogin_required=True)`` (or a grant-dead OAuth code)
  is terminal: the row goes DEAD with a WARNING naming ``hermes auth add``;
  any other exception is transient and only benches the row.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import threading
import time
from dataclasses import fields, replace
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Optional, Tuple

from hermes_cli.auth import _OAUTH_GRANT_DEAD_CODES
from hermes_cli.auth_constants import AuthError

if TYPE_CHECKING:  # pragma: no cover
    from agent.credential_pool import CredentialPool, PooledCredential
    from hermes_cli.runtime_provider import PoolKey

logger = logging.getLogger(__name__)
_UNREADABLE_EXPIRY_WARNED: set[tuple[str, str]] = set()

_EXPIRY_SKEW_MS = 120_000


# Set while a ``refresh_credential`` hook runs, in its context and in every copy of it: a hosted hook's service calls
# run on other threads, in a copy of the caller's context.
_REFRESH_HOOK: contextvars.ContextVar[Optional[threading.Event]] = contextvars.ContextVar("refresh_hook", default=None)


def call_refresh_hook(hook: Callable[[Any], Any], entry: PooledCredential) -> Any:
    """``hook(entry)``. The caller holds the auth-store lock and saves the result (see :func:`in_refresh_hook`)."""
    running = threading.Event()
    running.set()
    token = _REFRESH_HOOK.set(running)
    try:
        return hook(entry)
    finally:
        running.clear()  # work the hook left behind keeps the context
        _REFRESH_HOOK.reset(token)


def in_refresh_hook() -> bool:
    """Whether this runs for a ``refresh_credential`` hook that has not returned, on its thread or another one. There
    the auth-store lock cannot be had, and the refresh saves its own result over a change to the login."""
    running = _REFRESH_HOOK.get()
    return running is not None and running.is_set()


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
    the CLI's own). Rows that are all benched for a usage limit, signed out, or another package's are not "no pool": the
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
    if picked is None and refuse and pool.entries():  # never on a read-only lookup: the check starts the CLI
        if _on_event_loop():
            _revive_in_background(provider)  # this call still refuses; the next one is served
        elif not revive_signed_back_in(pool, provider):
            # A concurrent resolution may have revived a row while this one waited on its check: decide on the saved pool.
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


_RECHECK_INTERVAL_S = 300.0
# Keyed (Hermes home, provider, row id): one gateway serves several profiles, and cloned profiles keep row ids.
_LAST_RECHECK: dict[tuple[str, str, str], float] = {}
_RECHECK_LOCKS: dict[tuple[str, str, str], threading.Lock] = {}
_RECHECK_LOCKS_GUARD = threading.Lock()


def _recheck_lock(key: tuple[str, str, str]) -> threading.Lock:
    with _RECHECK_LOCKS_GUARD:
        return _RECHECK_LOCKS.setdefault(key, threading.Lock())


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _revive_in_background(provider: str) -> None:
    """The gateway's async handlers resolve logins on its event loop, and waiting there for a CLI (or for another
    thread's check) would freeze the chats of every profile."""
    from agent.credential_pool import load_pool

    def check() -> None:
        try:
            revive_signed_back_in(load_pool(provider), provider)
        except Exception:
            logger.warning("%s: background check of signed-out logins failed", provider, exc_info=True)

    # A copied context keeps the calling profile's home and secrets.
    threading.Thread(target=contextvars.copy_context().run, args=(check,), name=f"recheck-{provider}", daemon=True).start()


def revive_signed_back_in(pool: CredentialPool, provider: str) -> bool:
    """Put back in rotation every signed-out (DEAD) row the provider says is signed in again; True when one rejoined.
    A login signed out on request is left alone.

    A DEAD row of an ``external_process`` provider only names a login the agent CLI keeps (a config directory), so
    the user can fix it outside Hermes (``claude auth login``). Without this, the row stayed out until a manual
    ``hermes auth status``/``reset``, and a scheduled job failed "signed out" on a login that was already fixed.
    Asks the profile's optional ``recheck_signed_out(entry)``; each row is asked at most once per
    ``_RECHECK_INTERVAL_S`` per profile and process, since the check spawns the CLI. A raising hook means "still out".
    The check of one row is single-flight: a concurrent caller waits for it instead of skipping it, and the row is
    reset (persisted) before the lock is released, so that caller's reload of the pool sees the result.
    """
    from agent.credential_pool import STATUS_DEAD
    from agent.credential_pool.entries import _signed_out_on_request
    from hermes_constants import hermes_home_key
    from providers import get_provider_profile

    profile = get_provider_profile(provider)
    recheck = getattr(profile, "recheck_signed_out", None) if profile is not None else None
    if not callable(recheck):
        return False
    revived = False
    home = hermes_home_key()
    for entry in pool.candidates():
        if entry.last_status != STATUS_DEAD or _signed_out_on_request(entry):
            continue
        key = (home, provider, entry.id)
        with _recheck_lock(key):
            if time.monotonic() - _LAST_RECHECK.get(key, float("-inf")) < _RECHECK_INTERVAL_S:
                continue
            try:
                signed_in = bool(recheck(entry))
            except Exception as exc:  # a broken check must not turn "signed out" into a crash
                logger.info("%s: re-check of signed-out login %s failed: %s", provider, entry.label, exc,
                            exc_info=True)
                signed_in = False
            finally:
                _LAST_RECHECK[key] = time.monotonic()
            if not signed_in:
                continue
            with pool._lock, pool._store_synced():  # another process may have changed or removed the row meanwhile
                if pool._find(lambda row: row.id == entry.id) != entry or pool.reset_status(entry.id) is None:
                    continue
                logger.warning("%s: login %r is signed in again; it is back in rotation", provider, entry.label)
                revived = True
    return revived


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


def remember_pool_entry(client: Any, provider: str, api_key: Any) -> Any:
    """Keep on *client* which pool row it was built with, when it does not carry that row's login itself.

    An agent-CLI plugin shows a placeholder as ``client.api_key``, so a refused auxiliary call could not be traced to
    the login it ran on. Only ``(provider, row id)`` is kept, never the login. A client that carries its key stays
    identified by that key: the row may hold a newer one by the time an old request fails.
    """
    if client is None or getattr(client, "api_key", None) == api_key:
        return client
    from agent.credential_pool import load_pool

    try:
        row = next((entry for entry in load_pool(provider).entries() if entry.runtime_api_key == api_key), None)
        if row is not None:
            client._hermes_pool_entry = (provider, row.id)
    except Exception as exc:  # health: allow BLE001 -- an unreadable pool or a sealed client: the call still runs
        logger.debug("Auxiliary client: could not note the %s pool entry: %s", provider, exc)
    return client


def client_pool_entry(client: Any) -> tuple[str, str]:
    """``(provider, row id)`` that :func:`remember_pool_entry` kept on *client*, else ``("", "")``."""
    kept = getattr(client, "_hermes_pool_entry", None)
    return kept if isinstance(kept, tuple) else ("", "")


def carry_pool_entry(client: Any, async_client: Any) -> Any:
    """*async_client*, built from *client* for awaiting callers, keeping the same pool row."""
    if client_pool_entry(client)[1]:
        async_client._hermes_pool_entry = client_pool_entry(client)
    return async_client


def client_login(client: Any) -> Any:
    """The key *client* sends: its own ``api_key``, or the login of the pool row it was built with."""
    provider, entry_id = client_pool_entry(client)
    if not entry_id:
        return getattr(client, "api_key", None)
    from agent.credential_pool import load_pool

    try:
        return next((entry.runtime_api_key for entry in load_pool(provider).entries() if entry.id == entry_id), None)
    except Exception as exc:  # health: allow BLE001 -- runs while a refusal is handled, which must stay the error raised
        logger.debug("Auxiliary client: could not read the %s pool: %s", provider, exc)
        return None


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


# Field names a rotation may legitimately replace: the token pair, its expiry, and the
# runtime-credential pair. Everything else on the row is pool-owned — identity/classification
# fields (``id`` rekeys the persist merge, ``source`` flips the row to borrowed and the next
# persist strips its tokens, ``priority``/``auth_type`` relabel it), endpoint fields
# (``base_url``/``inference_base_url`` would redirect the next request carrying the fresh token),
# and status bookkeeping. A colliding key is dropped rather than routed to ``extra``: ``to_dict``
# flattens ``extra`` back to top level, so a colliding value would die silently at persist anyway.
_REFRESHABLE_FIELDS = frozenset({
    "access_token", "refresh_token",
    "expires_at", "expires_at_ms", "last_refresh",
    "agent_key", "agent_key_expires_at",
})

# Rotation only counts if the response carried credential material; an expiry- or metadata-only
# result must bench like an empty one instead of reporting a stale bearer as refreshed.
_CREDENTIAL_FIELDS = frozenset({"access_token", "refresh_token", "agent_key"})


def _refreshable_value_ok(key: str, value: Any) -> bool:
    """A refused value keeps the stored one — never let a malformed rotation erase live material."""
    if key in _CREDENTIAL_FIELDS:
        return isinstance(value, str) and bool(value.strip())
    if key == "expires_at_ms":
        return value is None or isinstance(value, int)
    return value is None or isinstance(value, str)  # expires_at, last_refresh, agent_key_expires_at


def apply_plugin_refresh_result(entry: PooledCredential, result: Any) -> PooledCredential:
    """Merge a ``refresh_credential`` return value into *entry*.

    Keys in ``_REFRESHABLE_FIELDS`` go through ``dataclasses.replace``; other field names and
    malformed refreshable values are refused with a warning; everything else is merged into
    ``extra`` (mirroring ``PooledCredential.from_dict``). A result carrying no credential field is
    not a rotation: the entry is returned unchanged so the caller benches the row like an empty
    result instead of stamping a stale bearer refreshed.
    """
    if not result:
        return entry
    mapping: Mapping[str, Any] = dict(result)
    all_fields = {f.name for f in fields(type(entry))}
    field_updates: dict = {}
    extra_updates: dict = {}
    refused = []
    for key, value in mapping.items():
        if key in _REFRESHABLE_FIELDS:
            # Numeric strings/floats are common off a JSON token endpoint; only the
            # genuinely non-numeric are refused (an unparseable value crashes the
            # int() readers downstream rather than landing as a bad timestamp).
            if key == "expires_at_ms" and value is not None and not isinstance(value, int):
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    refused.append(key)
                    continue
            if _refreshable_value_ok(key, value):
                field_updates[key] = value
            else:
                refused.append(key)
        elif key == "extra" and isinstance(value, Mapping):
            extra_updates.update(value)
        elif key in all_fields:
            refused.append(key)
        else:
            extra_updates[key] = value
    if refused:
        logger.warning("plugin refresh_credential for %s (%s) returned unusable field(s) %s; "
                       "keeping stored values (see model-provider-plugin.md)",
                       entry.provider, entry.label or entry.id, ", ".join(sorted(set(refused))))
    if not (set(field_updates) & _CREDENTIAL_FIELDS):
        return entry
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


def stored_sign_out(pool: CredentialPool, entry: PooledCredential) -> Optional[PooledCredential]:
    """*entry*'s stored row when it was signed out on request, perhaps while its refresh ran; else None."""
    from agent.credential_pool import PooledCredential
    from agent.credential_pool.entries import _signed_out_on_request
    from agent.credential_pool_selection import persisted_row
    from hermes_cli.auth import read_credential_pool

    try:
        row = persisted_row(read_credential_pool(pool.provider), entry.id)
    except OSError as exc:  # the caller still has a rotated pair to save
        logger.debug("%s: could not re-read login %s after its refresh: %s", pool.provider, entry.id, exc)
        return None
    stored = PooledCredential.from_dict(pool.provider, row) if row else None
    return stored if stored is not None and _signed_out_on_request(stored) else None


def recover_failed_plugin_refresh(
    pool: CredentialPool, entry: PooledCredential, exc: Exception,
) -> tuple[bool, Optional[PooledCredential]]:
    """Recovery for a plugin hook that raised: adopt a peer's rotation, or quarantine a dead grant.

    Returns ``(handled, result)``; ``handled=False`` means the caller should bench the row as a
    transient failure. A peer process may have rotated the single-use token between our in-lock
    sync and the hook's POST — adopt that pair before classifying the failure.
    """
    from agent.credential_pool import _MARK_OK
    from agent.credential_pool.entries import _signed_out_on_request

    synced = pool._sync_entry_from_pool_store(entry)
    if _signed_out_on_request(synced):
        return True, None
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
