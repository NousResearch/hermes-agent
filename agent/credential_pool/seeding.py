"""Load stored rows and reconcile singleton, environment and custom provider sources."""

from __future__ import annotations

import logging
import uuid
from dataclasses import fields, replace
from datetime import datetime
from typing import Any, Callable, Optional

import hermes_cli.auth as auth_mod
from hermes_cli.auth_zai_kimi import cached_zai_base_url, zai_saved_address
from agent.credential_persistence import (
    fingerprint_secret_value,
    is_borrowed_credential_source,
    sanitize_borrowed_credential_payload,
)
from agent.credential_pool.entries import (
    _CLEAR_STATUS,
    _EXTRA_KEYS,
    _NOUS_EXTRA_STATE_KEYS,
    AUTH_TYPE_API_KEY,
    AUTH_TYPE_OAUTH,
    CUSTOM_POOL_PREFIX,
    PooledCredential,
    _is_manual_source,
    _next_priority,
    _normalize_pool_auth_type,
    label_from_token,
)
from agent.credential_pool.pool import (
    _TOKENS_SINGLETON_PROVIDERS,
    CredentialPool,
    _profile_owns_pool_provider,
)
from agent.credential_pool.providers import (
    _get_custom_provider_config,
    _load_config_safe,
    _norm_url,
    custom_provider_pool_key_candidates,
)
from agent.credential_pool_plugin import in_refresh_hook
from agent.credential_pool_selection import seen_in_store
from agent.credential_sources import adopt_claude_code_login_enabled
from hermes_cli.auth import (
    PROVIDER_REGISTRY,
    _load_auth_store,
    _load_provider_state_with_source,
    read_credential_pool,
    resolve_provider_base_url,
)
from hermes_cli.auth_oauth_grants import (
    owned_profile_reads_root_state,
    uses_single_use_refresh_grants,
)
from hermes_cli.config import get_env_value_prefer_dotenv
from hermes_cli.login_inheritance import lent_row_ids
from hermes_constants import OPENROUTER_BASE_URL

logger = logging.getLogger("agent.credential_pool")


def _is_source_suppressed_fn() -> Callable[[str, str], bool]:
    """``hermes_cli.auth.is_source_suppressed`` (late-bound), or an always-False stub."""
    try:
        from hermes_cli.auth import is_source_suppressed
        return is_source_suppressed
    except ImportError:
        return lambda _p, _s: False


# --- Seeding --------------------------------------------------------------


def _upsert_entry(entries: list[PooledCredential], provider: str, source: str, payload: dict[str, Any]) -> bool:
    matching_indices = [idx for idx, entry in enumerate(entries) if entry.source == source]
    existing_idx = matching_indices[0] if matching_indices else None
    duplicate_indices = set(matching_indices[1:])
    if duplicate_indices:
        entries[:] = [entry for idx, entry in enumerate(entries) if idx not in duplicate_indices]

    if existing_idx is None:
        payload.setdefault("id", uuid.uuid4().hex[:6])
        payload.setdefault("priority", _next_priority(entries))
        payload.setdefault("label", payload.get("label") or source)
        entries.append(PooledCredential.from_dict(provider, payload))
        return True

    existing = entries[existing_idx]
    incoming_owner_fp = payload.get("claude_owner_fp")
    existing_owner_fp = existing.extra.get("claude_owner_fp")
    if (
        source == "claude_code"
        and incoming_owner_fp
        and existing_owner_fp
        and incoming_owner_fp != existing_owner_fp
    ):
        # Owner changed while pool was unloaded: mint a new id so stale bound ids never follow the new account.
        replacement = {
            **payload,
            "id": uuid.uuid4().hex[:6],
            "priority": existing.priority,
            "label": payload.get("label") or source,
        }
        entries[existing_idx] = PooledCredential.from_dict(provider, replacement)
        return True
    field_updates: dict[str, Any] = {}
    extra_updates: dict[str, Any] = {}
    _field_names = {f.name for f in fields(existing)}
    incoming_token = payload.get("access_token")
    token_changed = incoming_token is not None and incoming_token != existing.access_token
    if token_changed and not existing.access_token:
        # Borrowed sources (claude_code, env-backed rows) are written to
        # auth.json without their secret, so a reloaded entry carries only a
        # ``secret_fingerprint``. Comparing against the empty string reported
        # a rotation on EVERY load and cleared the DEAD/exhausted state the
        # previous process had just persisted. Compare fingerprints instead.
        known_fingerprint = existing.extra.get("secret_fingerprint")
        if isinstance(known_fingerprint, str) and known_fingerprint:
            token_changed = fingerprint_secret_value(incoming_token) != known_fingerprint
    for key, value in payload.items():
        if key in {"id", "priority"} or value is None or (key == "label" and existing.label):
            continue
        if key in _field_names:
            if getattr(existing, key) != value:
                field_updates[key] = value
        elif key in _EXTRA_KEYS and existing.extra.get(key) != value:
            extra_updates[key] = value
    # A rotated token makes the old exhaustion/error state stale, model benches too (a re-login may be a new plan, #127917).
    if token_changed and (existing.last_status is not None or existing.model_cooldowns):
        field_updates.update(_CLEAR_STATUS, model_cooldowns=None, model_cooldown_kinds=None,
                             model_cooldown_provider_dated=None)
    if field_updates or extra_updates:
        if extra_updates:
            field_updates["extra"] = {**existing.extra, **extra_updates}
        updated = replace(existing, **field_updates)
        entries[existing_idx] = updated
        # Runtime-only borrowed secret updates refresh the in-memory entry
        # without forcing auth.json churn when the disk-safe payload is
        # unchanged (e.g. env keys with the same fingerprint).
        return bool(duplicate_indices) or existing.to_dict() != updated.to_dict()
    return bool(duplicate_indices)


_ANTHROPIC_SOURCE_RANK = {
    "env:ANTHROPIC_TOKEN": 0,
    "env:CLAUDE_CODE_OAUTH_TOKEN": 1,
    "hermes_pkce": 2,
    "claude_code": 3,
    "env:ANTHROPIC_API_KEY": 4,
}


def _normalize_pool_priorities(provider: str, entries: list[PooledCredential]) -> bool:
    if provider != "anthropic":
        return False
    manual_entries = sorted(
        (entry for entry in entries if _is_manual_source(entry.source)),
        key=lambda entry: entry.priority,
    )
    seeded_entries = sorted(
        (entry for entry in entries if not _is_manual_source(entry.source)),
        key=lambda entry: (
            _ANTHROPIC_SOURCE_RANK.get(entry.source, len(_ANTHROPIC_SOURCE_RANK)),
            entry.priority,
            entry.label,
        ),
    )
    id_to_idx = {entry.id: idx for idx, entry in enumerate(entries)}
    changed = False
    for new_priority, entry in enumerate([*manual_entries, *seeded_entries]):
        if entry.priority != new_priority:
            entries[id_to_idx[entry.id]] = replace(entry, priority=new_priority)
            changed = True
    return changed


def _retain_sources_not_in(entries: list[PooledCredential], drop: set[str]) -> bool:
    """Remove entries whose source is in *drop*; True if anything was removed."""
    retained = [entry for entry in entries if entry.source not in drop]
    if len(retained) == len(entries):
        return False
    entries[:] = retained
    return True


class _Seeder:
    """Accumulates ``_upsert_entry`` results for one ``load_pool`` seeding pass."""

    def __init__(self, provider: str, entries: list[PooledCredential]):
        self.provider = provider
        self.entries = entries
        self.changed = False
        self.active_sources: set[str] = set()
        self.is_suppressed = _is_source_suppressed_fn()

    def upsert(self, source: str, payload: dict[str, Any]) -> bool:
        """Upsert unless suppressed (``hermes auth remove`` must stay stable across loads)."""
        if self.is_suppressed(self.provider, source):
            return False
        self.active_sources.add(source)
        ingested = _upsert_entry(self.entries, self.provider, source, {"source": source, **payload})
        self.changed |= ingested
        return ingested

    @property
    def result(self) -> tuple[bool, set[str]]:
        return self.changed, self.active_sources


def _seed_anthropic_singletons(seed: _Seeder) -> None:
    # Only auto-discover external credentials (Claude Code, Hermes PKCE) when
    # the user explicitly configured anthropic; otherwise auxiliary fallback
    # chains would read ~/.claude/.credentials.json without consent (PR #4210).
    try:
        from hermes_cli.auth import is_provider_explicitly_configured
        if not is_provider_explicitly_configured("anthropic"):
            return
    except ImportError:
        pass

    # API-key vs OAuth is a user-visible choice at `hermes setup`. The API-key
    # signal is ANTHROPIC_API_KEY set AND no OAuth env vars (the save_* helpers
    # zero the other side). Then we MUST NOT seed autodiscovered OAuth tokens:
    # rotation on a 401/429 would silently flip the session onto OAuth, which
    # forces the Claude Code identity injection, `mcp_` tool-name rewrite and
    # claude-cli User-Agent the user explicitly opted out of. Prefer
    # ~/.hermes/.env over os.environ, as `_seed_from_env` does.
    anthropic_oauth_env = get_env_prefer_dotenv("ANTHROPIC_TOKEN") or get_env_prefer_dotenv("CLAUDE_CODE_OAUTH_TOKEN")
    if get_env_prefer_dotenv("ANTHROPIC_API_KEY") and not anthropic_oauth_env:
        # Prune stale autodiscovered OAuth entries from a previous OAuth
        # session so a transient 401 cannot revive them.
        seed.changed |= _retain_sources_not_in(seed.entries, {"hermes_pkce", "claude_code"})
        return

    from agent.anthropic_credentials import (
        claude_owner_fingerprint,
        read_claude_code_credentials,
        read_hermes_oauth_credentials,
    )

    sources = [("hermes_pkce", read_hermes_oauth_credentials())]
    if adopt_claude_code_login_enabled():
        sources.append(("claude_code", read_claude_code_credentials()))
    else:
        # Singleton-seeded rows are otherwise never pruned; the opt-out must also drop the row an
        # earlier (adopting) process persisted, or it keeps rotating a login Hermes no longer reads.
        seed.changed |= _retain_sources_not_in(seed.entries, {"claude_code"})
    for source_name, creds in sources:
        if creds and creds.get("accessToken"):
            owner = creds.get("_owner") if source_name == "claude_code" else None
            seed.upsert(source_name, {
                "auth_type": AUTH_TYPE_OAUTH,
                "access_token": creds.get("accessToken", ""),
                "refresh_token": creds.get("refreshToken"),
                "expires_at_ms": creds.get("expiresAt"),
                "claude_owner": owner,
                **({"claude_owner_fp": fp} if (fp := claude_owner_fingerprint(owner)) else {}),
                "label": label_from_token(creds.get("accessToken", ""), source_name),
            })


def _seed_nous_singleton(seed: _Seeder, auth_store: dict[str, Any]) -> None:
    state, source_path = _load_provider_state_with_source(auth_store, "nous")
    if owned_profile_reads_root_state(auth_store, "nous", source_path):
        # e.g. an agent_key-only row surviving a fork strip/heal
        return
    from hermes_cli.anon_auth import (
        guest_without_free_tier,  # kept for connectors only: no inference rows
    )
    has_runtime_material = not guest_without_free_tier(state) and bool(isinstance(state, dict) and (
        str(state.get("access_token") or "").strip() or str(state.get("agent_key") or "").strip()))
    if state and not has_runtime_material:
        seed.changed |= _retain_sources_not_in(seed.entries, {"device_code", "manual:device_code"})
    if not (state and has_runtime_material):
        return
    # Prefer a user-supplied label embedded in the singleton state (``hermes
    # auth add nous --label <name>``) over the token-derived fingerprint.
    custom_label = str(state.get("label") or "").strip()
    seed.upsert("device_code", {
        "auth_type": AUTH_TYPE_OAUTH,
        "access_token": state.get("access_token", ""),
        "refresh_token": state.get("refresh_token"),
        "expires_at": state.get("expires_at"),
        "token_type": state.get("token_type"),
        "scope": state.get("scope"),
        "client_id": state.get("client_id"),
        "portal_base_url": state.get("portal_base_url"),
        "inference_base_url": state.get("inference_base_url"),
        "agent_key": state.get("agent_key"),
        "agent_key_expires_at": state.get("agent_key_expires_at"),
        # Refresh timestamps let freshness-sensitive consumers (self-heal
        # hooks, pruning by age) tell just-refreshed credentials from stale
        # ones (#15099).
        **{key: state.get(key) for key in _NOUS_EXTRA_STATE_KEYS},
        "tls": state.get("tls") if isinstance(state.get("tls"), dict) else None,
        "label": custom_label or label_from_token(state.get("access_token", ""), "device_code"),
    })


def _seed_profile_singleton(seed: _Seeder) -> None:
    """Rows a provider profile seeds itself (``seed_pool_credentials``): ambient/env tokens it
    validates or exchanges. The profile gates its own work on suppression and explicit config."""
    from providers import get_provider_profile
    profile = get_provider_profile(seed.provider)
    if profile is None or not _profile_seeds_pool(seed.provider):
        return
    from hermes_cli.auth import (
        is_provider_explicitly_configured,
        suppressed_credential_sources,
    )
    rows = profile.seed_pool_credentials(  # values, not callbacks: a hosted profile gets plain JSON
        suppressed_sources=suppressed_credential_sources(seed.provider),
        explicitly_configured=is_provider_explicitly_configured(seed.provider))
    pconfig = PROVIDER_REGISTRY.get(seed.provider)
    for row in rows or ():
        seed.upsert(row["source"], {
            "auth_type": AUTH_TYPE_API_KEY,
            "access_token": row["access_token"],
            "base_url": row.get("base_url") or (pconfig.inference_base_url if pconfig else ""),
            "label": row.get("label") or row["source"],
        })


def _profile_seeds_pool(provider: str) -> bool:
    """Whether the provider's profile owns pool seeding (the generic env loop must not overwrite it)."""
    from providers import get_provider_profile
    from providers.base import ProviderProfile
    profile = get_provider_profile(provider)
    return profile is not None and type(profile).seed_pool_credentials is not ProviderProfile.seed_pool_credentials


def _seed_qwen_singleton(seed: _Seeder) -> None:
    # Qwen OAuth tokens live in ~/.qwen/oauth_creds.json (written by older Qwen
    # CLI versions). refresh_if_expiring=False avoids network calls during pool loading.
    try:
        from hermes_cli.auth import resolve_qwen_runtime_credentials
        creds = resolve_qwen_runtime_credentials(refresh_if_expiring=False)
        token = creds.get("api_key", "")
        if token:
            source_name = creds.get("source", "qwen-cli")
            seed.upsert(source_name, {
                "auth_type": AUTH_TYPE_OAUTH,
                "access_token": token,
                "expires_at_ms": creds.get("expires_at_ms"),
                "base_url": creds.get("base_url", ""),
                "label": creds.get("auth_file", source_name),
            })
    except Exception as exc:
        logger.debug("Qwen OAuth token seed failed: %s", exc)


def _seed_minimax_singleton(seed: _Seeder) -> None:
    # Read the raw auth.json state rather than resolve_minimax_oauth_runtime_credentials,
    # which always refreshes on expiry (surprise network calls during discovery).
    try:
        from hermes_cli.auth import get_provider_auth_state
        state = get_provider_auth_state("minimax-oauth")
        if not (state and state.get("access_token")):
            return
        expires_at_ms = None
        try:
            raw = state.get("expires_at", "")
            if raw:
                expires_at_ms = int(datetime.fromisoformat(raw).timestamp() * 1000)
        except Exception:
            expires_at_ms = None
        seed.upsert("oauth", {
            "auth_type": AUTH_TYPE_OAUTH,
            "access_token": state["access_token"],
            "refresh_token": state.get("refresh_token"),
            "expires_at_ms": expires_at_ms,
            "base_url": str(state.get("inference_base_url", "") or "").rstrip("/"),
            "label": state.get("label", "") or label_from_token(state.get("access_token", ""), "oauth"),
        })
    except Exception as exc:
        logger.debug("MiniMax OAuth token seed failed: %s", exc)


def _seed_tokens_singleton(seed: _Seeder, auth_store: dict[str, Any]) -> None:
    """Codex / xAI: surface the auth.json ``providers.<id>.tokens`` singleton as ``device_code``.

    Hermes owns its own Codex auth state and does NOT auto-import
    ~/.codex/auth.json: refresh tokens are single-use, so sharing them with
    Codex CLI / VS Code causes refresh_token_reused races. Adoption is an
    explicit one-time prompt via `hermes auth openai-codex`.
    """
    state, source_path = _load_provider_state_with_source(auth_store, seed.provider)
    if owned_profile_reads_root_state(auth_store, seed.provider, source_path):
        return
    tokens = state.get("tokens") if isinstance(state, dict) else None
    if not (isinstance(tokens, dict) and tokens.get("access_token")):
        return
    if seed.provider == "openai-codex":
        base_url = auth_mod.DEFAULT_CODEX_BASE_URL
        custom_label = str(state.get("label") or "").strip()
    else:
        base_url = auth_mod.DEFAULT_XAI_OAUTH_BASE_URL
        custom_label = ""
    seed.upsert("device_code", {
        "auth_type": AUTH_TYPE_OAUTH,
        "access_token": tokens.get("access_token", ""),
        "refresh_token": tokens.get("refresh_token"),
        "base_url": base_url,
        "last_refresh": state.get("last_refresh"),
        "label": custom_label or label_from_token(tokens.get("access_token", ""), "device_code"),
    })


def _seed_from_singletons(provider: str, entries: list[PooledCredential]) -> tuple[bool, set[str]]:
    seed = _Seeder(provider, entries)
    auth_store = _load_auth_store()
    if provider == "anthropic":
        _seed_anthropic_singletons(seed)
    elif provider == "nous":
        _seed_nous_singleton(seed, auth_store)
    elif provider == "qwen-oauth":
        _seed_qwen_singleton(seed)
    elif provider == "minimax-oauth":
        _seed_minimax_singleton(seed)
    elif provider in _TOKENS_SINGLETON_PROVIDERS:
        # `hermes auth remove openai-codex` suppresses device_code; without
        # this gate the removal is undone on the next load_pool().
        if provider == "openai-codex" and seed.is_suppressed(provider, "device_code"):
            return seed.result
        _seed_tokens_singleton(seed, auth_store)
    else:
        _seed_profile_singleton(seed)
    return seed.result


def get_env_prefer_dotenv(key: str) -> str:
    """``hermes_cli.config.get_env_value_prefer_dotenv`` as a stripped ``str``."""
    return (get_env_value_prefer_dotenv(key) or "").strip()


# Providers already warned about env-key -> pool ingestion, once per process
# (#81952 expected-behavior #3).
_ENV_INGESTION_WARNED: set[str] = set()


def _warn_env_ingestion_once(provider: str, env_var: str) -> None:
    """WARN once per process per provider when an env credential is ingested into a paid pool.

    Auto-ingesting OPENROUTER_API_KEY is what ARMS silent OpenRouter spend —
    every downstream auto-detect keys off the pool having credentials.
    Ingestion stays allowed (an exported key is arguable intent) but must
    never be silent.
    """
    if provider in _ENV_INGESTION_WARNED:
        return
    _ENV_INGESTION_WARNED.add(provider)
    logger.warning(
        "Ingested %s from environment into the %s credential pool — this "
        "enables %s spend. Remove the key or run "
        "hermes auth remove %s <n> to suppress.",
        env_var,
        provider,
        "OpenRouter" if provider == "openrouter" else provider,
        provider,
    )


def _env_payload(*, env_var: str, token: str, base_url: str) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "source": f"env:{env_var}",
        "auth_type": AUTH_TYPE_API_KEY,
        "access_token": token,
        "base_url": base_url,
        "label": env_var,
    }
    try:
        from hermes_cli.env_loader import get_secret_source
        source_label = get_secret_source(env_var)
    except Exception:
        source_label = None
    secret_source = str(source_label).strip() if source_label else None
    if secret_source:
        payload["secret_source"] = secret_source
    return payload


_ENV_SEED_PROFILE_BASE_URL = frozenset({"kimi-coding", "zai"})


def _env_key_var_candidates(env_vars: list[str], entries: list[PooledCredential]) -> list[str]:
    """*env_vars*, their numbered siblings, and the ``env:VAR`` names already persisted.

    ``VAR_2``, ``VAR_3``, ... are tried for every declared VAR until the first
    one that does not resolve, so a `.env` or secret-manager project can back a
    whole rotation pool with no config: setting ``NVIDIA_API_KEY_2`` is the
    whole opt-in (#76593).

    Env-backed rows are written to auth.json without their secret and
    re-hydrated on every load; a row whose VAR the registry does not
    declare would otherwise stay empty forever and be silently dropped
    from rotation by ``_available_entries``.
    """
    names = list(env_vars)
    for base in env_vars:
        n = 2
        while get_env_prefer_dotenv(f"{base}_{n}"):
            names.append(f"{base}_{n}")
            n += 1
    for entry in entries:
        if entry.source.startswith("env:"):
            env_name = entry.source.split(":", 1)[1].strip()
            if env_name and env_name not in names:
                names.append(env_name)
    return names


def _seed_from_env(provider: str, entries: list[PooledCredential], *, offline: bool = False) -> tuple[bool, set[str]]:
    seed = _Seeder(provider, entries)
    # A profile that seeds its own rows may exchange the raw env token for a runtime one; the
    # generic loop would re-read the same env var and overwrite it with the RAW token.
    if _profile_seeds_pool(provider):
        return seed.result

    if provider == "openrouter":
        for env_var in _env_key_var_candidates(["OPENROUTER_API_KEY"], entries):
            token = get_env_prefer_dotenv(env_var)
            if token and seed.upsert(
                f"env:{env_var}",
                _env_payload(env_var=env_var, token=token, base_url=OPENROUTER_BASE_URL),
            ):
                _warn_env_ingestion_once(provider, env_var)
        return seed.result

    pconfig = PROVIDER_REGISTRY.get(provider)
    if not pconfig or pconfig.auth_type != AUTH_TYPE_API_KEY:
        return seed.result

    env_url = ""
    if pconfig.base_url_env_var:
        env_url = get_env_prefer_dotenv(pconfig.base_url_env_var).rstrip("/")

    env_vars = list(pconfig.api_key_env_vars)
    if provider == "anthropic":
        env_vars = ["ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY"]
    env_vars = _env_key_var_candidates(env_vars, entries)

    for env_var in env_vars:
        token = get_env_prefer_dotenv(env_var)
        if not token:
            continue
        base_url = env_url or pconfig.inference_base_url
        if offline and provider == "zai" and not env_url:  # its derivation probes the network
            base_url = cached_zai_base_url(token, pconfig.inference_base_url)
        elif provider in _ENV_SEED_PROFILE_BASE_URL:
            base_url = resolve_provider_base_url(provider, token, pconfig.inference_base_url, env_url, bundled_only=True)
        payload = _env_payload(env_var=env_var, token=token, base_url=base_url)
        if provider == "zai" and not env_url:
            payload["base_url"], payload["saved_base_url"] = zai_saved_address(
                token, base_url, _saved_base_url(entries, payload["source"], token))
        seed.upsert(payload["source"], payload)
    return seed.result


def _saved_base_url(entries: list[PooledCredential], source: str, token: str) -> str:
    """The address saved on *source*'s row, "" when there is none or it was saved for another key."""
    fingerprint = fingerprint_secret_value(token)
    for entry in entries:
        if entry.source == source:
            known = fingerprint_secret_value(entry.access_token) or entry.extra.get("secret_fingerprint")
            return (entry.base_url or "") if known in (None, fingerprint) else ""
    return ""


def _prune_stale_seeded_entries(
    entries: list[PooledCredential],
    active_sources: set[str],
    *,
    prune_env_sources: bool = True,
) -> bool:
    def _is_prunable(entry: PooledCredential) -> bool:
        # ``env:*`` entries are persisted references re-hydrated on every load.
        # A process that merely lacks the env var must NOT delete the on-disk
        # entry for every other process (#9331); prune only when explicitly
        # requested (an `hermes auth` command that confirmed the source is gone).
        if entry.source.startswith("env:"):
            return prune_env_sources
        # The MiniMax row mirrors ``providers.minimax-oauth`` (this store's or the root's): once
        # that login is gone, a profile's saved copy must not stay selectable.
        if (entry.provider, entry.source) == ("minimax-oauth", "oauth"):
            return True
        # File-backed singletons and Hermes PKCE disappear when their backing file is gone.
        return is_borrowed_credential_source(entry.source, entry.provider) or entry.source == "hermes_pkce"

    retained = [
        entry
        for entry in entries
        if _is_manual_source(entry.source) or entry.source in active_sources or not _is_prunable(entry)
    ]
    if len(retained) == len(entries):
        return False
    entries[:] = retained
    return True


def _seed_custom_pool(pool_key: str, entries: list[PooledCredential]) -> tuple[bool, set[str]]:
    """Seed a custom endpoint pool from config; a placeholder api_key beside key_env/key_cmd is never seeded."""
    seed = _Seeder(pool_key, entries)

    cp_config = _get_custom_provider_config(pool_key)
    if cp_config:
        api_key = str(cp_config.get("api_key") or "").strip()
        name = str(cp_config.get("name") or "").strip()
        if api_key and (auth_mod.has_usable_secret(api_key) or not any(cp_config.get(k) for k in ("key_env", "api_key_env", "key_cmd"))):
            seed.upsert(f"config:{name}", {
                "auth_type": AUTH_TYPE_API_KEY,
                "access_token": api_key,
                "base_url": _norm_url(cp_config.get("base_url")),
                "label": name or f"config:{name}",
            })

    # Seed from model.api_key when model.provider=='custom' and model.base_url matches
    try:
        config = _load_config_safe()
        model_cfg = config.get("model") if config else None
        if isinstance(model_cfg, dict):
            model_provider = str(model_cfg.get("provider") or "").strip().lower()
            model_base_url = _norm_url(model_cfg.get("base_url"))
            model_api_key = next(
                (v.strip() for k in ("api_key", "api") for v in (model_cfg.get(k),) if isinstance(v, str) and v.strip()),
                "",
            )
            if model_provider == "custom" and model_base_url and model_api_key:
                # The pool may be keyed under the durable ``providers.<key>``
                # slug or legacy ``custom:<name>``; accept any candidate, or
                # seeding is skipped when the pool holds the other identity.
                # Check if this model's base_url matches our custom provider. See #100413.
                matched_keys = {
                    str(key).strip().lower() for key in custom_provider_pool_key_candidates(model_base_url)
                }
                if pool_key in matched_keys:
                    seed.upsert("model_config", {
                        "auth_type": AUTH_TYPE_API_KEY,
                        "access_token": model_api_key,
                        "base_url": model_base_url,
                        "label": "model_config",
                    })
    except Exception:
        pass

    return seed.result


def hydrate_pool_rows(
    provider: str,
    entries: list[PooledCredential],
    disk_ids: set[str],
    *,
    offline: bool = False,
    inherited_rows_repaired_in_memory: bool = False,
) -> tuple[bool, Optional[bool]]:
    """Prepare runtime rows in memory. Only load_pool heals grants or persists the changes. *offline* answers Z.AI's
    endpoint from its cache instead of probing; a profile that seeds its own rows must be left out by the caller."""
    if provider.startswith(CUSTOM_POOL_PREFIX):
        changed, sources = _seed_custom_pool(provider, entries)
        return changed | _prune_stale_seeded_entries(entries, sources), None

    changed, sources = _seed_from_singletons(provider, entries)
    env_changed, env_sources = _seed_from_env(provider, entries, offline=offline)
    changed |= env_changed
    owns_provider = _profile_owns_pool_provider(provider) if uses_single_use_refresh_grants(provider) and disk_ids else None
    # Root rows belong to the root's singleton files, invisible here. Only the
    # owner may prune those rows. Env references survive missing env vars (#9331).
    candidates = entries if owns_provider is not False else [e for e in entries if e.id not in disk_ids]
    changed |= _prune_stale_seeded_entries(candidates, sources | env_sources, prune_env_sources=False)
    if owns_provider is False:
        entries[:] = [e for e in entries if e.id in disk_ids] + candidates
    priorities_changed = _normalize_pool_priorities(provider, entries)
    # Malformed inherited priorities must not trigger a root-store rewrite.
    changed |= priorities_changed and not (inherited_rows_repaired_in_memory and owns_provider is False)
    return changed, owns_provider


def load_pool(provider: str) -> CredentialPool:
    provider = (provider or "").strip().lower()
    reads_only = in_refresh_hook()  # a hosted hook's read would wait here for the lock its own refresh holds
    if uses_single_use_refresh_grants(provider) and not reads_only:
        # One-time heal for installs that forked this grant across profiles
        # before the clone-strip / root write-through existed (#100339).
        auth_mod.heal_forked_single_use_oauth_grants(provider)
    raw_entries = read_credential_pool(provider)
    disk_ids = {e.get("id") for e in raw_entries if isinstance(e, dict) and e.get("id")}
    changed = any(
        isinstance(payload, dict) and sanitize_borrowed_credential_payload(payload, provider) != payload
        for payload in raw_entries
    )
    entries = [PooledCredential.from_dict(provider, payload) for payload in raw_entries]
    reordered = _normalize_pool_priorities(provider, list(entries))  # the stored order itself needs fixing
    raw_needs_normalization = any(
        isinstance(payload, dict)
        and (_normalize_pool_auth_type(
            provider, payload.get("access_token"), payload.get("auth_type", AUTH_TYPE_API_KEY),
        ) != payload.get("auth_type", AUTH_TYPE_API_KEY)
            or not isinstance(payload.get("priority", 0), int))
        for payload in raw_entries
    )
    if raw_needs_normalization:
        # Legacy auth_type labels / string-or-None priorities are healed in memory above.
        # A profile may be reading this provider from the global-root fallback.
        # Keep that fallback read-only: only the owning store may rewrite these
        # rows; loading the default/root profile heals global rows.
        active_pool = _load_auth_store().get("credential_pool")
        active_entries = active_pool.get(provider) if isinstance(active_pool, dict) else None
        changed |= bool(active_entries)

    read_tokens = {entry.id: entry.access_token for entry in entries}
    seeded, owns_provider = hydrate_pool_rows(
        provider, entries, disk_ids,
        inherited_rows_repaired_in_memory=any(
            isinstance(payload, dict) and not isinstance(payload.get("priority", 0), int)
            for payload in raw_entries
        ),
    )
    changed |= seeded

    pool = CredentialPool(provider, entries)
    pool._persisted_token_pairs = auth_mod._token_pairs_by_id(raw_entries)
    pool._store_seen = seen_in_store(raw_entries) if _profile_owns_pool_provider(provider) else None  # rows it owns
    pool._lent_ids = lent_row_ids(provider, entries, read_tokens) if pool._store_seen is None else frozenset()
    if changed and not reads_only:  # the next load saves it
        pool._persist_loaded(sorted(disk_ids - {entry.id for entry in entries}), reordered=reordered)
    # Remember the root's borrowed rows so a later ``add_entry`` in this
    # profile leaves them out of the profile's own store (#100339).
    # No disk rows -> nothing borrowed; the ``set()`` default already applies.
    if uses_single_use_refresh_grants(provider) and disk_ids:
        # Reuse the pre-persist ownership answer unless _persist() just rewrote
        # the store (it can give the profile its own rows); nothing else between
        # the two checks touches auth.json.
        if changed:
            owns_provider = _profile_owns_pool_provider(provider)
        if not owns_provider:
            pool._borrowed_root_ids = set(disk_ids)
    return pool
