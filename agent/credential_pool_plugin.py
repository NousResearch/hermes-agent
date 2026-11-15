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
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
from urllib.parse import urlsplit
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


# --- Ephemeral runtime credentials (``prepare_pool_entry`` / ``refresh_pool_runtime_credentials``) ---


@dataclass(frozen=True, eq=False)
class RuntimeOverride:
    """A derived key/endpoint bound to the durable grant it was minted from; never persisted."""

    access_token: str = field(repr=False)
    source_value: str = field(repr=False)
    api_key: str = field(repr=False)
    base_url: Optional[str] = None


def durable_runtime_key(entry: PooledCredential) -> str:
    """The row's own runtime key, ignoring any derived override."""
    if entry.provider == "nous":
        # Nous stores the runtime inference credential in agent_key for
        # compatibility. It must be a NAS invoke JWT.
        import hermes_cli.auth as auth_mod
        for token, expires_at, obtained_at in (
            (entry.agent_key, entry.agent_key_expires_at, entry.agent_key_obtained_at),
            (entry.access_token, entry.expires_at, entry.obtained_at),
        ):
            if (
                isinstance(token, str)
                and token.strip()
                and auth_mod._nous_invoke_jwt_is_usable(
                    token, scope=getattr(entry, "scope", None), expires_at=expires_at, obtained_at=obtained_at,
                )
            ):
                return token.strip()
        return ""
    return str(entry.access_token or "")


def active_runtime_override(entry: Any) -> Optional[RuntimeOverride]:
    """The row's override while its durable grant and source key are unchanged, else None."""
    override = getattr(entry, "__dict__", {}).get("_runtime_override")
    if not isinstance(override, RuntimeOverride):
        return None
    if override.access_token != entry.access_token or override.source_value != durable_runtime_key(entry):
        return None
    return override


def _install(entry: Any, override: Optional[RuntimeOverride]) -> None:
    object.__setattr__(entry, "_runtime_override", override)


def replace_runtime_entry(entry: Any, **updates: Any) -> Any:
    """Copy row metadata without exposing its durable grant during selection/rotation.

    Dataclass replacement omits transient attributes. Carry a valid override to the new
    row before it is published, but let durable credential changes invalidate it.
    """
    updated = replace(entry, **updates)
    override = active_runtime_override(entry)
    if override is not None and entry.base_url == updated.base_url:
        _install(updated, override)
        if active_runtime_override(updated) is None:
            _install(updated, None)
    return updated


def exact_https_origin(url: Any) -> Optional[str]:
    """``https://host`` for a complete host-only HTTPS URL; None for any path, query, port, userinfo."""
    if not isinstance(url, str) or not url or url != url.strip() or "\\" in url:
        return None
    if any(ord(char) < 32 or ord(char) == 127 for char in url):
        return None
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    host = parts.hostname or ""
    if (parts.scheme != "https" or not host or port not in (None, 443) or parts.username is not None
            or parts.password is not None or parts.path or parts.query or parts.fragment or url.endswith(("?", "#"))
            or host.endswith(".") or host != parts.netloc.lower().removesuffix(":443")):
        return None
    return f"https://{host}"


def _allowed_origins(profile: Any) -> set[str]:
    raw = getattr(profile, "credential_pool_base_urls", ())
    if not isinstance(raw, (tuple, list)):
        return set()
    origins = {exact_https_origin(url) for url in raw}
    return set() if None in origins else {origin for origin in origins if origin is not None}


def _overrides(profile: Any, name: str) -> bool:
    from providers.base import ProviderProfile
    hook = getattr(type(profile), name, None)
    return hook is not None and hook is not getattr(ProviderProfile, name, None)


def _tentative_override(entry: Any, result: Any, *, profile: Any, source_base_url: Any,
                        typed_only: bool = False) -> Optional[RuntimeOverride]:
    """Validate a hook result completely before anything is installed on the row."""
    from hermes_cli.auth import has_usable_secret
    from providers.base import PoolRuntimeCredential

    if isinstance(result, PoolRuntimeCredential):
        api_key, base_url = result.api_key, result.base_url
    elif isinstance(result, str) and not typed_only:
        api_key, base_url = result, None  # legacy: key only, the row keeps its endpoint
    else:
        return None
    if not has_usable_secret(api_key):
        return None
    if base_url is not None:
        allowed = _allowed_origins(profile)
        origin = exact_https_origin(base_url)
        if origin is None or origin not in allowed or exact_https_origin(source_base_url) not in allowed:
            return None
        base_url = origin
    return RuntimeOverride(entry.access_token, durable_runtime_key(entry), api_key, base_url)


def _serves_source(entry: Any, override: Optional[RuntimeOverride], profile: Any, source_base_url: Any) -> bool:
    """Adopting the row from ``source_base_url`` must not move the session to a foreign endpoint."""
    if source_base_url is None:
        return True
    if override is not None and override.base_url is not None:
        return exact_https_origin(source_base_url) in _allowed_origins(profile)
    from agent.credential_pool import credential_pool_entry_serves_endpoint
    return credential_pool_entry_serves_endpoint(entry, source_base_url)


def _profile(provider: str) -> Any:
    from providers import get_provider_profile
    return get_provider_profile(provider)


def prepare_runtime_entry(pool: CredentialPool, entry: Any, *, source_base_url: Any = None) -> Any:
    """The live row ready for dispatch from ``source_base_url``, or None when it must not be adopted."""
    from hermes_cli.auth import has_usable_secret

    if entry is None:
        return None
    profile = _profile(pool.provider)
    with pool._lock:
        live = pool._find(lambda e: e.id == getattr(entry, "id", None)) or entry
        override = active_runtime_override(live)
        if override is not None:
            return live if _serves_source(live, override, profile, source_base_url) else None
        if hasattr(live, "__dict__"):
            _install(live, None)  # a populated but invalidated override never bypasses preparation
        state = _runtime_state(live)
        snapshot = deepcopy(live)
        pooled = any(e is live for e in pool._entries)
    if pool.provider == "nous" or profile is None or not _overrides(profile, "prepare_pool_entry"):
        usable = has_usable_secret(getattr(live, "runtime_api_key", ""))
        return live if usable and _serves_source(live, None, profile, source_base_url) else None
    source_value = durable_runtime_key(snapshot)
    try:
        result = profile.prepare_pool_entry(snapshot, source_value)
    except Exception as exc:  # health: allow BLE001 -- plugin hook boundary; exception text may carry secrets
        logger.debug("%s could not prepare pool row %s (%s)", pool.provider, live.id, type(exc).__name__)
        return None
    legacy = isinstance(result, str)
    candidate = snapshot if legacy else live
    origin = live.runtime_base_url if source_base_url is None else source_base_url
    tentative = _tentative_override(candidate, result, profile=profile, source_base_url=origin)
    # Legacy hooks may mutate their endpoint without the typed-pair opt-in. Admit
    # against the original route, then commit only their historical key/URL fields.
    admission = None if legacy else tentative
    if tentative is None or not _serves_source(live, admission, profile, source_base_url):
        logger.info("%s pool row %s prepared runtime credential refused", pool.provider, live.id)
        return None
    with pool._lock:
        # The hook ran unlocked: a concurrent renewal, grant rotation or removal wins over this result.
        if pooled and not any(e is live for e in pool._entries):
            return None
        if _runtime_state(live) != state:
            current = active_runtime_override(live)
            unchanged_grant = _runtime_state(live)[:3] == state[:3]
            return live if unchanged_grant and current is not None and _serves_source(
                live, current, profile, source_base_url) else None
        if legacy:
            live.access_token, live.base_url = snapshot.access_token, snapshot.base_url
        # Typed results declare derived credentials even when a faulty hook returns its input.
        # Preserve that provenance so explicit-key dispatch cannot mistake them for legacy identity strings.
        if tentative.api_key != source_value or tentative.base_url is not None or not isinstance(result, str):
            _install(live, tentative)
    return live


def _runtime_state(entry: Any) -> tuple:
    """Durable provenance and override identity form the unlocked hook transaction."""
    return (entry.access_token, durable_runtime_key(entry), entry.base_url,
            getattr(entry, "__dict__", {}).get("_runtime_override"))


def _scoped_row(pool: CredentialPool, credential_id: Optional[str], api_key_hint: Optional[str]) -> Any:
    if not credential_id or not api_key_hint:
        return None
    with pool._lock:
        row = pool._find(lambda e: e.id == credential_id)
        if row is None or row.runtime_api_key != api_key_hint:
            return None
        return row


def refresh_runtime_matching(pool: CredentialPool, *, credential_id: Optional[str], api_key_hint: Optional[str],
                             reason: str) -> Any:
    """Re-mint the dispatched row's runtime credential; None declines without benching the row."""
    from agent.credential_auth_recovery import pool_runtime_refresh_profile

    with pool._lock:
        row = _scoped_row(pool, credential_id, api_key_hint)
        if row is None:
            return None
        state = _runtime_state(row)
        snapshot = deepcopy(row)
        source_base_url = row.runtime_base_url
    profile = pool_runtime_refresh_profile(pool)
    if profile is None:
        return None
    try:
        result = profile.refresh_pool_runtime_credentials(snapshot, reason=reason)
    except Exception as exc:  # health: allow BLE001 -- plugin hook boundary; exception text may carry secrets
        logger.debug("%s runtime renewal for row %s failed (%s)", pool.provider, row.id, type(exc).__name__)
        return None
    tentative = _tentative_override(row, result, profile=profile, source_base_url=source_base_url, typed_only=True)
    with pool._lock:
        live = pool._find(lambda e: e.id == row.id)
        if tentative is None or live is not row or _runtime_state(row) != state:
            return None
        _install(row, tentative)
        pool._current_id = row.id
    return row


class PoolRuntimeCredentialMixin:
    """CredentialPool surface for ephemeral, route-checked runtime credentials."""

    def prepare_runtime_entry(self: CredentialPool, entry: Any, *, source_base_url: Any = None) -> Any:
        prepared = prepare_runtime_entry(self, entry, source_base_url=source_base_url)
        if prepared is not None and active_runtime_override(prepared) is not None:
            from agent.auxiliary_pool_recovery import remember
            remember(self)
        return prepared

    def try_refresh_runtime_matching(self: CredentialPool, *, credential_id: Optional[str] = None,
                                     api_key_hint: Optional[str] = None, reason: str = "unauthorized") -> Any:
        refreshed = refresh_runtime_matching(self, credential_id=credential_id, api_key_hint=api_key_hint, reason=reason)
        if refreshed is not None:
            from agent.auxiliary_pool_recovery import remember
            remember(self)
        return refreshed

    def supports_runtime_credential_refresh(self) -> bool:
        from agent.credential_auth_recovery import pool_runtime_refresh_profile
        return pool_runtime_refresh_profile(self) is not None
