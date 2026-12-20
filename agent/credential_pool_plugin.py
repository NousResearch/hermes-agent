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

import logging
import time
from dataclasses import fields, replace
from typing import TYPE_CHECKING, Any, Literal, Mapping, Optional, Tuple

from hermes_cli.auth import _OAUTH_GRANT_DEAD_CODES
from hermes_cli.auth_constants import AuthError

if TYPE_CHECKING:  # pragma: no cover
    from agent.credential_pool import CredentialPool, PooledCredential
    from hermes_cli.runtime_provider import PoolKey

logger = logging.getLogger(__name__)
_UNREADABLE_EXPIRY_WARNED: set[tuple[str, str]] = set()

_EXPIRY_SKEW_MS = 120_000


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


def main_pool_row(provider: str, main_runtime: Optional[Mapping[str, Any]], pool: Optional[CredentialPool],
                  model: Optional[str] = None) -> Optional[PooledCredential]:
    """The row of *pool* a side task sends: the main runtime's pooled login (main_login_entry), else the row whose
    key the main runtime sends, while it may serve *model* (see ``runtime_row``). A fresh read of the pool names
    another row under ``round_robin`` (main's pick moved the saved order) or ``random``, so the side task would bill
    another key than its conversation."""
    if pool is None:
        return None
    return main_login_entry(provider, main_runtime, pool) or runtime_row(
        pool, (main_runtime or {}).get("api_key"), model)


def aux_pool_key(provider: str, main_runtime: Any, owner: str, model: Optional[str], base_url: Optional[str],
                 api_key: Any) -> tuple[Any, Optional[str]]:
    """The key an auxiliary client takes from ``owner``'s pool and where it sends it: the main turn's row,
    else the pool's own pick. A hooked provider's row goes only through the producer, where its route goes
    (``pool_send``); ``PoolRouteRefused`` when nothing may be sent: no client is built (#154360)."""
    from agent import auxiliary_client as aux
    from agent.credential_pool.runtime import PoolRouteRefused, hooked, pool_send
    from agent.custom_entry_pool import pool_for_aux_provider
    from hermes_cli.runtime_provider import choose_pool_key
    pool = pool_for_aux_provider(provider, owner, lambda key: aux._load_pool_with_credentials(key, " (peek)"), base_url)
    try:
        row = main_pool_row(provider, main_runtime, pool)
        if row is not None and not hooked(provider):  # the main turn's row, as the cache key
            return aux._pool_runtime_api_key(row) or api_key, base_url
        model = aux._normalize_resolved_model(model, provider) if model else None
        if hooked(provider):
            sent = pool_send(provider, pool, url=base_url, model=model, mode="choose" if row else "peek",
                             prefer=getattr(row, "id", None))
            return (sent.key, sent.base_url) if sent is not None else (api_key, base_url)
        if (picked := choose_pool_key(pool, provider, model=model, mode="peek")) is not None:
            return picked.api_key.strip() or api_key, base_url
    except PoolRouteRefused:
        raise
    except Exception:  # health: allow BLE001 -- an unreadable pool leaves the resolver's own key, as before
        logger.debug("Auxiliary client: could not read the %s pool", provider)
    return api_key, base_url


def pool_row_key(provider: str, model: Optional[str] = None, url: Optional[str] = None, *,
                 default: str = "") -> tuple[bool, str, str]:
    """``(pool_present, key, base_url)`` a send of ``provider``'s selected pool row uses (``url``: the caller's
    endpoint). A hooked provider's row comes only through the producer, where its route goes (``pool_send``; no
    key when nothing may be sent); any other is read as stored (``runtime_api_key`` / ``runtime_base_url``)."""
    from agent import auxiliary_client as aux
    from agent.credential_pool.runtime import PoolRouteRefused, hooked, pool_send
    if not hooked(provider):
        present, entry = aux._select_pool_entry(provider, model)
        return present, aux._pool_runtime_api_key(entry), url or aux._pool_runtime_base_url(entry, default) or default
    if (pool := aux._load_pool_with_credentials(provider)) is None:
        return False, "", url or default
    try:
        sent = pool_send(provider, pool, url=url, model=aux._normalize_resolved_model(model, provider) if model else None)
    except PoolRouteRefused:
        sent = None
    return True, sent.key if sent is not None else "", (sent.base_url if sent is not None else url) or default


def runtime_row(pool: CredentialPool, api_key: Any, model: Optional[str] = None) -> Optional[PooledCredential]:
    """The row of *pool* still in rotation that sends *api_key* (the main runtime's key), else None. With *model*, a
    cooldown for another model leaves the row in rotation; without one, any active rate window takes it out."""
    if not isinstance(api_key, str) or not api_key.strip():
        return None
    with pool._lock:
        available, _pending = pool._available_entries(model=model)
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
