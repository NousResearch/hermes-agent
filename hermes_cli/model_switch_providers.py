"""Picker provider listing: credential discovery, curated/live model lists, row builders for
list_authenticated_providers / list_picker_providers, and the parallel cache prefetch.

Split out of ``hermes_cli/model_switch.py``; every moved name is re-imported there so
``hermes_cli.model_switch.<name>`` keeps resolving (and monkeypatching) as before."""

from __future__ import annotations

import logging
import http.client
import os
import time
import threading as _threading
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional
from agent.command_token_source import build_command_token_provider, materialize_probe_api_key
from hermes_cli.catalog_reach import watch_catalog_requests
from hermes_cli.providers import custom_provider_aliases, custom_provider_slug, get_label
from utils import base_url_host_matches, same_base_url_origin

# Log-record parity with the origin module.
logger = logging.getLogger("hermes_cli.model_switch")

# Rows never capped by max_models: aggregators whose full catalogs (70+ models) must stay visible, and
# rows that are already a curated list (Nous = curated + Portal picks, OpenRouter = curated ∩ live),
# where the cap only cut the bottom "Free tier" block and the Portal's appended recommendations.
_UNCAPPED_PICKER_PROVIDERS: frozenset[str] = frozenset({"opencode-zen", "opencode-go", "nous", "openrouter"})


def _save_discovered_models_to_config(
    api_url: str, model_ids: list[str], *, api_mode: Optional[str] = None,
    headers: Optional[dict[str, str]] = None, credential_identity: str | None = None) -> None:
    """Persist a successful ``/v1/models`` probe into the matching ``custom_providers`` entry.

    Matches by base_url (slash-normalised), api_mode and headers. A failed config write is
    swallowed — the picker still shows the live models for this session."""
    if not api_url or not model_ids:
        return
    try:
        from hermes_cli.config import load_config, save_config
        cfg = load_config()
        providers = cfg.get("custom_providers") or []
        if not isinstance(providers, list):
            return

        norm_url = api_url.strip().rstrip("/").lower()
        changed = False
        for entry in providers:
            if not isinstance(entry, dict):
                continue
            entry_url = (entry.get("base_url", "") or entry.get("url", "")).strip()
            if entry_url.rstrip("/").lower() != norm_url or _entry_api_mode(entry) != api_mode:
                continue
            if headers is not None and _extra_headers_from_config(entry) != headers:
                continue
            if credential_identity is not None and _entry_credentials(entry, "key_env", "api_key_env")[2] != credential_identity:
                continue
            if not _discovered_catalog_stale(entry, model_ids):
                continue
            entry["models"] = {model_id: {} for model_id in model_ids}
            entry["models_discovered"] = True
            changed = True

        if changed:
            cfg["custom_providers"] = providers
            save_config(cfg)
    except Exception:
        pass


def _discovered_catalog_stale(entry: dict, model_ids: list[str]) -> bool:
    """Whether a live probe may overwrite ``entry["models"]``.

    A ``models`` mapping or list of dicts is user-curated per-model metadata — never replaced.
    A mapping Hermes itself discovered (entry flag or legacy in-mapping sentinel) is ours to
    refresh, but only when stale; a legacy-shape entry is always rewritten so the save migrates
    it to the clean entry-level flag."""
    existing = entry.get("models")
    legacy_discovered = isinstance(existing, dict) and existing.get("__discovered_model_catalog__") is True
    entry_discovered = entry.get("models_discovered") is True or legacy_discovered
    if isinstance(existing, dict):
        return entry_discovered and (legacy_discovered or list(existing) != model_ids)
    if isinstance(existing, list):
        return not any(isinstance(m, dict) for m in existing) and existing != model_ids
    return True


class _NativePickerModelList(list[str]):
    """A successful native catalog, including an authoritative empty one."""


class _UnreachableModelList(list[str]):
    """Fallback models of a server that could not be reached."""


# A server that is switched off costs an endpoint nobody is using, or an Ollama tag list, this much.
_DEAD_ENDPOINT_WAIT_S = 5.0


def _fetch_picker_live_models(
    api_key: Any, api_url: str, native_catalog_provider: str, preserve_native_models: bool,
    headers: dict[str, str] | None = None, timeout: float = 5.0,
    api_mode: str | None = None, *, cache: bool = True) -> list[str] | None:
    """Fetch picker models with native Ollama and cached generic discovery."""
    from hermes_cli.models import _get_ollama_native_headers, cached_fetch_api_models, fetch_api_models
    from hermes_cli.models_local import (
        _OLLAMA_LOCAL_MODELS_CACHE_TTL,
        _normalize_openai_base_url,
        fetch_ollama_local_models,
        should_use_ollama_native_catalog,
    )

    if callable(api_key):
        # Let the catalog cache decide whether any token or network I/O is needed.
        return cached_fetch_api_models(
            api_key, api_url, timeout=timeout, headers=headers, api_mode=api_mode,
            fetch_models=lambda: _fetch_picker_live_models(
                materialize_probe_api_key(api_key), api_url, native_catalog_provider,
                preserve_native_models, headers, timeout, api_mode, cache=False))

    candidate_headers = _get_ollama_native_headers(api_url, api_key=api_key)

    def _drop(pred) -> None:
        for key in tuple(candidate_headers):
            if pred(key.lower()):
                del candidate_headers[key]

    caller_has_authorization = any(key.lower() == "authorization" for key in (headers or {}))
    if headers:
        lowered = {existing.lower() for existing in headers}
        _drop(lambda k: k in lowered)
        candidate_headers.update(headers)
    if api_key and not caller_has_authorization:
        _drop(lambda k: k == "authorization")
        candidate_headers["Authorization"] = f"Bearer {api_key}"
    use_native = should_use_ollama_native_catalog(
        native_catalog_provider, api_url, headers=candidate_headers or None)
    resolved_headers = candidate_headers or None if use_native else headers

    if use_native:
        if preserve_native_models:
            return None

        native_budget, started = min(timeout, _DEAD_ENDPOINT_WAIT_S), time.monotonic()

        def _probe_native_catalog() -> _NativePickerModelList | None:
            models = fetch_ollama_local_models(api_url, timeout=native_budget, headers=resolved_headers)
            return None if models is None else _NativePickerModelList(models)

        # Admit the native catalog to the SHARED disk cache: a no-probe picker open (every endpoint
        # that is not the current one) reads ``provider_models_cache.json`` only, so a native probe
        # that answered here but was never stored came back empty on the next open — the provider's
        # whole group vanished from the picker until the user hit Refresh Models. Key the entry on
        # the caller's ``headers`` (what that cache_only read hashes), not ``resolved_headers``: the
        # native probe's synthesized Authorization would otherwise land under a fingerprint the
        # read side never computes, and a keyed endpoint kept flickering. Clamp the fresh window
        # to the native TTL (300s, as cached_provider_model_ids does for the built-in slug): a
        # locally pulled model must not stay invisible for the generic 1h TTL.
        native_models = (
            cached_fetch_api_models(
                api_key, api_url, timeout=native_budget, headers=headers, api_mode=api_mode,
                fetch_models=_probe_native_catalog, ttl_seconds=_OLLAMA_LOCAL_MODELS_CACHE_TTL)
            if cache else _probe_native_catalog())
        if native_models is not None:
            return native_models
        # A failed native probe is not authoritative: retry the cached generic catalog.
        api_url = _normalize_openai_base_url(api_url)
        timeout = max(timeout - (time.monotonic() - started), native_budget)  # one wait, not two
    generic_models = (cached_fetch_api_models if cache else fetch_api_models)(
        api_key, api_url, timeout=timeout, headers=resolved_headers, api_mode=api_mode)
    return generic_models if generic_models or use_native else None


# Process-level guard: the prewarm thread is spawned at most once per process, otherwise a
# long-lived process (or repeated triggers) would leak one OS thread per call.
_picker_prewarm_done = _threading.Event()


@dataclass(frozen=True)
class OAuthExpiry:
    email: str | None
    reason: str | None
    # The dead grants' bearers: a route resolved with another credential (Foundry ``model.api_key``) works.
    dead_keys: frozenset[str] = field(default=frozenset(), repr=False, compare=False)

    def message(self) -> str:
        if self.email:
            detail = f"Session for {self.email} expired. Reconnect to resume."
            if len(detail) <= 160:  # Keep the account and instruction intact across the RPC boundary.
                return detail
        return "Your session expired. Reconnect to resume."

    def blocks(self, api_key: str | None) -> bool:
        return not api_key or api_key in self.dead_keys


def _oauth_expiry(entries) -> OAuthExpiry | None:
    """Every row must be a terminal OAuth failure. Never surface arbitrary error text or labels.

    ``exhausted`` is a pause, even with a grant-dead reason: the refresh cap benches the row with
    the provider's ``token_invalidated`` without killing the grant, and a TTL ends it."""
    import re
    from agent.credential_pool.entries import STATUS_DEAD, STATUS_EXHAUSTED, _TERMINAL_AUTH_REASONS
    expiry, dead_keys = None, set()
    for entry in entries:
        code = str(entry.last_error_reason or "").strip().lower()
        oauth = entry.auth_type.startswith("oauth") or bool(entry.refresh_token)
        terminal = entry.last_status == STATUS_DEAD or (
            entry.last_status != STATUS_EXHAUSTED and code in _TERMINAL_AUTH_REASONS)
        if not (oauth and terminal):
            return None
        dead_keys.update(key for key in (entry.access_token, entry.runtime_api_key) if key)
        # Keep the account and reason from the same grant, favoring an identifiable account.
        label = str(entry.label or "").strip()
        email = label if re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", label) else None
        if expiry is None or (email and not expiry.email):
            expiry = OAuthExpiry(email, code if code in _TERMINAL_AUTH_REASONS else None)
    return expiry and OAuthExpiry(expiry.email, expiry.reason, frozenset(dead_keys))


def _cleared_login(state) -> OAuthExpiry | None:
    """The ``relogin_required`` marker an OAuth cleanup saves after deleting the dead tokens and
    their device-code rows (Codex/xAI nest the tokens, Nous keeps them flat). A later login wins."""
    from agent.credential_pool.entries import _TERMINAL_AUTH_REASONS
    marker = state.get("last_auth_error") if isinstance(state, dict) else None
    if not (isinstance(marker, dict) and marker.get("relogin_required")):
        return None
    tokens = state.get("tokens") if isinstance(state.get("tokens"), dict) else {}
    if any(src.get(key) for src in (state, tokens) for key in ("access_token", "refresh_token")):
        return None
    code = str(marker.get("code") or "").strip().lower()
    return OAuthExpiry(None, code if code in _TERMINAL_AUTH_REASONS else None)


def expired_oauth_pools(provider: str | None = None) -> dict[str, OAuthExpiry]:
    """One profile-scoped snapshot, including pools masked by a stale auth-store singleton and
    logins whose cleanup left only a ``relogin_required`` marker.

    Reconcile only terminal candidates with fresh singleton/env credentials, without persisting
    anything. A new sign-in or a separate API key must not be hidden by a stale disk row.
    """
    from agent.credential_pool.entries import PooledCredential
    from agent.credential_pool.seeding import hydrate_pool_rows
    from agent.credential_pool_selection import rows_for_publisher
    from hermes_cli.auth import _load_auth_store, _load_global_auth_store, _load_provider_state, read_credential_pool
    expired = {}
    try:
        pools = {provider: read_credential_pool(provider)} if provider else read_credential_pool()
        store = _load_auth_store()
        slugs = [provider] if provider else list(dict.fromkeys([*pools, *(store.get("providers") or {}),
                                                                 *(_load_global_auth_store().get("providers") or {})]))
    except Exception:
        logger.debug("Cannot read credential pools for sign-in status", exc_info=True)
        return expired
    for slug in slugs:
        raw = pools.get(slug)
        try:
            entries = [PooledCredential.from_dict(slug, row) for row in raw] if isinstance(raw, list) else []
            entries = rows_for_publisher(slug, entries)
            cleared = None if entries else _cleared_login(_load_provider_state(store, slug))
            if cleared or _oauth_expiry(entries):
                hydrate_pool_rows(slug, entries, {entry.id for entry in entries})
                if expiry := (_oauth_expiry(entries) if entries else cleared):
                    expired[slug] = expiry
        except Exception:
            logger.debug("Cannot read sign-in status for %s", slug, exc_info=True)
    return expired


def _credential_pool_is_usable(provider: str, *, raw_pool_present: bool = False, for_picker: bool = False) -> bool:
    """Whether *provider* has a credential that can be selected now.

    Legacy opaque ``auth.json`` pool values that do not deserialize into ``PooledCredential``
    stay visible (``raw_pool_present``); a real pool's availability is authoritative — an
    all-exhausted/dead pool is not authenticated. ``for_picker`` (human-facing pickers) also
    accepts a pool whose entries are all in cooldown: a rate-limited provider is not a signed-out
    one, and limits are per-model for many providers, so another model may still work."""
    try:
        from agent.credential_pool import STATUS_DEAD, load_pool
        pool = load_pool(provider)
        if pool.entries():
            entries = pool.candidates()
            return bool(entries) and not _oauth_expiry(entries) and (
                (for_picker and any(getattr(e, "last_status", None) != STATUS_DEAD for e in entries))
                or pool.has_available()
            )
    except Exception:
        pass
    return raw_pool_present


def prewarm_picker_cache_async() -> Optional[_threading.Thread]:
    """Warm ``provider_models_cache.json`` in a daemon thread by running the picker path once.

    The first ``/model`` open (or the first after the 1h TTL) otherwise blocks ~1-2s on serial
    live ``/v1/models`` fetches. Fire-and-forget, at most once per process, fully
    exception-isolated. Returns the thread (for tests) or None if already warmed."""
    from hermes_cli.model_switch import list_authenticated_providers
    if _picker_prewarm_done.is_set():
        return None
    _picker_prewarm_done.set()

    def _warm() -> None:
        try:
            from hermes_cli.inventory import load_picker_context
            ctx = load_picker_context()
            # The result is discarded; the warm disk cache is the point.
            list_authenticated_providers(
                current_provider=ctx.current_provider, current_base_url=ctx.current_base_url,
                current_model=ctx.current_model, user_providers=ctx.user_providers,
                custom_providers=ctx.custom_providers,
                excluded_providers=ctx.excluded_providers or [])
        except Exception:
            logger.debug("picker cache prewarm failed", exc_info=True)

    t = _threading.Thread(target=_warm, daemon=True, name="picker-cache-prewarm")
    t.start()
    return t


def _prefetch_provider_models_parallel(provider_slugs: list[str]) -> None:
    """Fetch the provider catalogs the serial picker loop would block on, in parallel.

    Only providers the serial call cannot serve from disk are fetched — missing,
    fingerprint-mismatched, or hard-expired entries. TTL-expired non-empty rows are served
    inside the stale-serve window while revalidating off-thread, so prefetching them trades a
    non-blocking serial read for a parallel fetch the picker waits on. An empty local-ollama
    catalog is always re-asked (a cheap local probe), so it is prefetched too. Persistence is
    ``cached_provider_model_ids``'s own locked write; workers add none of their own."""
    from hermes_cli.models import (
        _credential_fingerprint, _disk_serve_tier, _load_provider_models_cache,
        _normalized_cache_slug, cached_provider_model_ids)

    now = time.time()

    # Gate on the row the serial call actually reads — _normalized_cache_slug keeps a bare
    # "ollama" as its own key instead of letting normalize_provider fold it into "custom".
    # cached_provider_model_ids re-reads the cache itself, so a concurrent change between
    # check and fetch is harmless.
    stale_slugs: list[str] = []
    cache = _load_provider_models_cache()
    for slug in provider_slugs:
        key = _normalized_cache_slug(slug)
        if key and _disk_serve_tier(cache.get(key), _credential_fingerprint(key), now,
                                    is_ollama=key == "ollama") is None:
            stale_slugs.append(key)

    if not stale_slugs:
        return

    import concurrent.futures
    def _fetch_one(slug: str) -> None:
        try:
            cached_provider_model_ids(slug, force_refresh=True)
        except Exception:
            pass  # best-effort; picker falls back to curated list

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(8, len(stale_slugs)), thread_name_prefix="model-cache-prefetch",
    ) as executor:
        list(executor.map(_fetch_one, stale_slugs))


def _any_env(env_vars, read_env=os.environ.get) -> bool:
    return any(read_env(ev) for ev in env_vars)


def _skip(seen: set, excluded: set, *keys: str) -> bool:
    """True when any of *keys* (lowercased) is already emitted or excluded."""
    lowered = [k.lower() for k in keys]
    return any(k in seen for k in lowered) or any(k in excluded for k in lowered)


def _iter_builtin_candidates(models_dev_data: dict, excluded: set, seen: set):
    """Yield ``(hermes_id, mdev_id, pconfig, env_vars)`` for section-1 rows.

    Skips vendor names that alias through an aggregator (bare "openai" -> "openrouter" would
    silently switch a user onto an endpoint they may have no key for), aliases of another canonical
    profile ("kimi" -> "kimi-coding"), non-api_key auth types (section 2 handles them) and
    unroutable providers. PROVIDER_REGISTRY env var names win over models.dev's."""
    from agent.models_dev import models_dev_provider_map
    from hermes_cli.auth import PROVIDER_REGISTRY, is_runtime_provider_routable
    from hermes_cli.models import _AGGREGATOR_PROVIDERS
    from hermes_cli.providers import ALIASES
    for hermes_id, mdev_id in models_dev_provider_map().items():
        alias_target = ALIASES.get(hermes_id)
        if alias_target and alias_target != hermes_id and alias_target in _AGGREGATOR_PROVIDERS:
            continue
        try:
            from providers import get_provider_profile
            prof = get_provider_profile(hermes_id)
            if prof is not None and prof.name != hermes_id:
                continue
        except Exception:
            pass
        if hermes_id.lower() in seen:
            continue
        if hermes_id.lower() in excluded or mdev_id.lower() in excluded:
            continue
        pdata = models_dev_data.get(mdev_id)
        if not isinstance(pdata, dict):
            continue
        pconfig = PROVIDER_REGISTRY.get(hermes_id)
        if (pconfig and pconfig.auth_type != "api_key") or not is_runtime_provider_routable(hermes_id):
            continue
        env_vars = list(pconfig.api_key_env_vars) if pconfig and pconfig.api_key_env_vars else pdata.get("env", [])
        if isinstance(env_vars, list):
            yield hermes_id, mdev_id, pconfig, env_vars


def _auth_store_has_provider(*keys: str) -> bool:
    """True when ``auth.json`` has a ``providers`` entry under any of *keys*."""
    try:
        from hermes_cli.auth import _load_auth_store
        store = _load_auth_store()
        providers_store = store.get("providers", {})
        return bool(store and any(k in providers_store for k in keys))
    except Exception as exc:
        logger.debug("Auth store check failed for %s: %s", keys[0] if keys else "", exc)
        return False


def _raw_pool_usable(hermes_id: str, *, for_picker: bool = False) -> bool:
    """Section-1 pool check: only consult the pool when auth.json lists a raw entry."""
    try:
        from hermes_cli.auth import _load_auth_store
        store = _load_auth_store()
        if store and store.get("credential_pool", {}).get(hermes_id):
            return _credential_pool_is_usable(hermes_id, raw_pool_present=True, for_picker=for_picker)
    except Exception:
        pass
    return False


def _pool_usable(slug: str, *, for_picker: bool = False) -> bool:
    try:
        return _credential_pool_is_usable(slug, for_picker=for_picker)
    except Exception as exc:
        logger.debug("Credential pool check failed for %s: %s", slug, exc)
        return False


def _overlay_has_env_creds(pid: str, hermes_slug: str, overlay, read_env) -> bool:
    """Section-2 env/SDK credential check shared by the picker and the prefetch scan.

    Vertex authenticates via OAuth2 (service-account JSON / ADC), not an API key, so it gets its
    own probe; otherwise the provider is hidden from the picker even when fully configured."""
    from hermes_cli.auth import PROVIDER_REGISTRY
    has_creds = False
    if overlay.auth_type == "vertex":
        try:
            from agent.vertex_adapter import has_vertex_credentials
            has_creds = has_vertex_credentials()
        except Exception as exc:
            logger.debug("Vertex credential check failed: %s", exc)
    elif overlay.extra_env_vars:
        has_creds = _any_env(overlay.extra_env_vars, read_env)
    if not has_creds and overlay.auth_type == "api_key":
        for key in (pid, hermes_slug):
            pcfg = PROVIDER_REGISTRY.get(key)
            if pcfg and pcfg.api_key_env_vars and _any_env(pcfg.api_key_env_vars, read_env):
                return True
    if not has_creds and hermes_slug == "openrouter" and read_env("OPENAI_API_KEY"):
        from hermes_cli.runtime_provider_backends import openrouter_usage_key
        return bool(openrouter_usage_key())
    if not has_creds and hermes_slug == "azure-foundry":
        has_creds = _azure_entra_configured(read_env)
    return has_creds


def _azure_entra_configured(read_env=os.environ.get) -> bool:
    """Azure Foundry under ``model.auth_mode: entra_id`` mints a per-request bearer, so no
    ``AZURE_FOUNDRY_API_KEY`` ever exists; the row is configured once the runtime resolver's own
    inputs are (provider + auth_mode + an endpoint). No token is minted here (#27989)."""
    from hermes_cli.models import _get_model_config_dict
    model_cfg = _get_model_config_dict()
    if (str(model_cfg.get("provider") or "").strip().lower() != "azure-foundry"
            or str(model_cfg.get("auth_mode") or "").strip().lower() != "entra_id"):
        return False
    return bool(str(model_cfg.get("base_url") or "").strip() or read_env("AZURE_FOUNDRY_BASE_URL"))


def _has_fast_aws_sdk_signal() -> bool:
    """True when explicit AWS auth config is present in the environment.

    Deliberately avoids botocore's full credential chain: picker discovery runs for non-Bedrock
    providers too, and botocore may probe EC2 IMDS (169.254.169.254) before giving up."""
    def _set(name: str) -> bool:
        return bool(os.environ.get(name, "").strip())
    return (
        _set("AWS_BEARER_TOKEN_BEDROCK")
        or (_set("AWS_ACCESS_KEY_ID") and _set("AWS_SECRET_ACCESS_KEY"))
        or any(_set(name) for name in (
            "AWS_PROFILE", "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
            "AWS_CONTAINER_CREDENTIALS_FULL_URI", "AWS_WEB_IDENTITY_TOKEN_FILE")))


def _has_aws_sdk_creds_for_listing(slug: str, current_provider: str) -> bool:
    """AWS SDK credential check; the full boto3 chain is only consulted for the *current* provider."""
    if _has_fast_aws_sdk_signal():
        return True
    if str(slug or "").strip().lower() != str(current_provider or "").strip().lower():
        return False
    try:
        from agent.bedrock_adapter import has_aws_credentials
        return bool(has_aws_credentials())
    except Exception:
        return False


def _is_aws_sdk(pconfig) -> bool:
    return bool(pconfig) and getattr(pconfig, "auth_type", "") == "aws_sdk"


def _uses_curated_openrouter(slug: str) -> bool:
    from hermes_cli.models import _configured_relay_base_url
    return slug == "openrouter" and not _configured_relay_base_url(slug)


def _live_or_curated_ids(slug: str, curated: dict, *fallback_keys: str, merge_models_dev: bool = True,
                         non_blocking: bool = False, incomplete: set[str] | None = None) -> list:
    """Read the provider catalog, falling back to the curated list when live is empty.
    ``non_blocking`` (GUI read path) reads the disk cache only — a provider that is slow or down
    contributes its curated list instead of stalling the whole picker (#114215)."""
    from hermes_cli.chat_catalog import without_generation_models
    from hermes_cli.models import (
        _MODELS_DEV_PREFERRED, _merge_with_models_dev,
        cached_provider_model_ids, fetch_openrouter_models,
    )

    # Only OpenRouter's curated cache tracks the manifest. A relay owns its own catalog instead.
    if _uses_curated_openrouter(slug):
        model_ids = [mid for mid, _ in fetch_openrouter_models(cache_only=non_blocking)]
    else:
        model_ids = cached_provider_model_ids(slug, non_blocking=non_blocking)
    if not model_ids:
        if incomplete is not None:
            incomplete.add(slug)
        model_ids = _first_curated(curated, fallback_keys or (slug,))
        if merge_models_dev and slug in _MODELS_DEV_PREFERRED:
            model_ids = _merge_with_models_dev(slug, model_ids)
    return without_generation_models(model_ids)


def _first_curated(curated: dict, keys) -> list:
    """First non-empty curated list under *keys*; the last key's (possibly empty) value otherwise."""
    model_ids: list = []
    for key in keys:
        model_ids = curated.get(key, [])
        if model_ids:
            break
    return model_ids


def _aws_live_or_curated_ids(slug: str, curated: dict, *fallback_keys: str,
                             non_blocking: bool = False, incomplete: set[str] | None = None) -> list:
    """Bedrock: live discovery reflects the active region (eu.*, ap.*) rather than the static
    us.* list; any failure falls back to the curated list."""
    try:
        return _live_or_curated_ids(slug, curated, *fallback_keys, merge_models_dev=False,
                                    non_blocking=non_blocking, incomplete=incomplete) or []
    except Exception:
        if incomplete is not None:
            incomplete.add(slug)
        return _first_curated(curated, fallback_keys or (slug,)) or []


def _nous_picker_model_ids(curated: dict, force_fresh_nous_tier: bool, renew_logins: bool = True) -> list:
    """Nous serves a huge live catalog; the picker shows ONLY the curated agentic list, augmented
    with the Portal's free/paid recommendations and paid-tier sale models, then narrowed by org
    policy. Mirrors ``_model_flow_nous`` so GUI pickers match the CLI. A failed
    recommendation fetch still yields a policy-filtered curated list."""
    model_ids = curated.get("nous", [])
    try:
        from hermes_cli.models_pricing import get_pricing_for_provider
        from hermes_cli.models import (
            check_nous_free_tier,
            union_with_nous_on_sale_models,
            union_with_portal_free_recommendations,
            union_with_portal_paid_recommendations,
        )
        from hermes_cli.auth import get_provider_auth_state
        # Cache-only: a cold cache must not hold the picker open. The Portal unions only append ids;
        # the on-sale union reads the rows the background prewarm filled under the same key the
        # fetcher registers (base + credential fingerprint), so a logged-in account's cached_only
        # read finds them.
        pricing = get_pricing_for_provider("nous", cached_only=True) or {}
        try:
            state = get_provider_auth_state("nous") or {}
        except Exception:
            state = {}
        portal = state.get("portal_base_url", "") or ""
        tier_kwargs: dict = {"force_fresh": force_fresh_nous_tier}
        if not renew_logins and state.get("access_token"):
            from hermes_cli.auth_nous import _state_invoke_jwt_status
            # Asking the Portal with a token it no longer takes renews the login: the last known tier answers.
            tier_kwargs["cached_only"] = _state_invoke_jwt_status(state, state["access_token"]) is not None
        if check_nous_free_tier(**tier_kwargs):
            model_ids, _ = union_with_portal_free_recommendations(model_ids, pricing, portal)
        else:
            model_ids, _ = union_with_portal_paid_recommendations(model_ids, pricing, portal)
            model_ids = union_with_nous_on_sale_models(model_ids, pricing)
    except Exception:
        pass
    try:
        from hermes_cli.models_pricing import nous_policy_allowed_ids, restrict_to_nous_policy
        model_ids = restrict_to_nous_policy(model_ids, nous_policy_allowed_ids(), rescue_empty=True)
    except Exception:
        logger.debug("Nous model policy filter failed", exc_info=True)
    try:
        # Window plans: the plan's featured picks lead the list. Plan shape only (it rarely changes), so
        # the last snapshot at any age answers — a long-running gateway's 60s cache has usually lapsed
        # by the time someone opens /model.
        from hermes_cli.model_picker_usage import featured_first, nous_picker_usage
        usage = nous_picker_usage(any_age=True)
        if usage is not None:
            model_ids = featured_first(model_ids, usage.featured_model_ids)
    except Exception:
        pass
    return model_ids


def _free_tier_nous_row(row: dict) -> dict | None:
    """The one free-tier rule for a Nous picker row, shared by every row builder.

    ``row`` carries at least ``name`` and ``models``. A guest identity carrying inference turns
    it into "Nous · free tier" with the single model ``nous/welcome`` (the welcome host serves
    nothing else). A guest that ``nous.guest: false`` has switched off yields ``None``: no Nous
    row at all, since there is nothing selectable. A real account (or no Nous state) passes the
    row through untouched. Builders that compute the full catalog lazily should pass
    ``models=[]`` and only compute when the returned row still has no models."""
    from hermes_cli import anon_auth
    if not anon_auth.has_guest():
        return row
    if not anon_auth.guest_allowed():
        return None
    if not anon_auth.free_inference_active():
        return row  # a guest without the welcome trial here: the row is whatever real Nous login exists
    out = dict(row)
    out["name"] = anon_auth.FREE_TIER_LABEL
    out["models"] = [anon_auth.GUEST_MODEL]
    out["total_models"] = 1
    # The explicit flag every consumer keys on (pricing, badges): never the display name. It also
    # tells the picker this is the free tier's identity, distinct from ``free_tier`` (an account on
    # the free plan) which pricing sets from the Portal's entitlement read.
    out["free_tier_row"] = True
    return out


def _cap_models(model_ids: list, max_models: int | None, slug: str = "") -> list:
    """Apply ``max_models``; rows in ``_UNCAPPED_PICKER_PROVIDERS`` show everything (``0`` still
    means slug-only: no models)."""
    if max_models is None or (max_models and slug in _UNCAPPED_PICKER_PROVIDERS):
        return model_ids
    return model_ids[:max_models]


def _absorb_entry_models(grp: dict, entry: dict, active_model: Any) -> None:
    """Fold one config entry's models into its group: the active selection first, then the declared
    ``models:`` ids. The active selection alone never suppresses discovery, and a dict-shaped
    ``models:`` is metadata rather than an allowlist (see ``_models_config_is_allowlist``), so only
    list/string shapes pin the row."""
    from hermes_cli.model_switch import _declared_model_ids, _entry_models_discovered, _models_config_is_allowlist
    _extend_unique(grp["models"], [active_model])
    models_field = entry.get("models")
    if _models_config_is_allowlist(models_field, _entry_models_discovered(entry)):
        grp["has_explicit_models"] = True
    _extend_unique(grp["models"], _declared_model_ids(models_field))
    _split_chain_entries(grp["models"])


def _split_chain_entries(models: list) -> None:
    """Split comma-separated fallback chains (``default_model: a,b,c`` — e.g. the volcengine
    agent plans) into individually selectable ids. The raw chain stays first so the server-side
    fallback behaviour itself remains the default pick; the split ids follow it. Fixes #50557."""
    for model in list(models):
        if isinstance(model, str) and "," in model:
            _extend_unique(models, [part.strip() for part in model.split(",")])


def _extend_unique(target: list, items) -> None:
    """Append each truthy item of *items* not already in *target* (order preserved)."""
    for item in items:
        if item and item not in target:
            target.append(item)


def _norm_url(url: Any) -> str:
    # Effective base URLs of every built-in row we emit (normalized lower+rstrip). Section 4 uses this to
    # hide ``custom_providers`` entries that point at the same endpoint as a built-in (e.g. a user-defined
    # "my-dashscope" on https://coding-intl.dashscope.aliyuncs.com/v1 collides with the built-in
    # alibaba-coding-plan row when DASHSCOPE_API_KEY is present). Fixes #16970.
    return str(url or "").strip().rstrip("/").lower()


def _entry_base_url(entry: dict, keys: tuple = ("base_url", "url", "api")) -> str:
    return next((entry.get(key, "") for key in keys if entry.get(key, "")), "")


def _entry_api_mode(entry: dict) -> str | None:
    return str(entry.get("api_mode") or entry.get("transport") or "").strip().lower() or None


def _entry_credentials(entry: dict, *key_env_keys: str) -> tuple[Any, str, str]:
    """Unminted credential, env fallback, and stable grouping identity."""
    key_env = str(next((entry.get(k) for k in key_env_keys if entry.get(k)), "")).strip()
    source = build_command_token_provider(entry.get("key_cmd", ""), entry.get("name") or "custom")
    if source is not None:
        return source, key_env, source.cache_identity
    inline_api_key = str(entry.get("api_key", "") or "").strip()
    return inline_api_key, key_env, inline_api_key or (f"env:{key_env}" if key_env else "")


def _discover_flag(entry: dict):
    """``discover_models`` (default True); ``"false"/"no"/"0"`` strings mean False."""
    discover = entry.get("discover_models", True)
    if isinstance(discover, str):
        discover = discover.lower() not in {"false", "no", "0"}
    return discover


def _display_prefix(name: str) -> str:
    """Text before the per-model separator Hermes's own writer uses ("—" / " - ")."""
    return next((name.split(sep)[0].strip() for sep in ("—", " - ") if sep in name), name)


def _group_display_name(display_name: str) -> str:
    """Section-3 row label: strip the per-model suffix and trailing version tokens ("Palantir
    Claude 4.7 Opus" -> "Palantir Claude") — cut at the first token containing a digit, only when
    >= 2 words remain (avoids over-trimming)."""
    grp_display = _display_prefix(display_name)
    toks = grp_display.split()
    cut_at = next((i for i, t in enumerate(toks) if any(c.isdigit() for c in t.strip(".,()"))), None)
    if cut_at is not None and cut_at >= 2:
        grp_display = " ".join(toks[:cut_at]).strip()
    return grp_display or display_name


def _load_slow_catalog_in_background(
    api_key: Any, api_url: str, native_catalog_provider: str, has_explicit_models: bool,
    headers: dict | None, api_mode: str | None) -> None:
    """A chat ``/model`` waits 1.5s for the current endpoint, and Refresh Models 5s for each other one.
    When that is too short, fetch the list on the full budget off-thread; it lands in the disk cache, so the next open shows it."""
    from hermes_cli import models as _m
    from hermes_cli.models_validate import CUSTOM_ENDPOINT_PROBE_TIMEOUT

    def _fetch() -> None:
        # The fast attempt just marked this host as not answering, which would skip the real one.
        _m._probe_neg_cache.pop(_m._probe_neg_key(api_url), None)
        _fetch_picker_live_models(
            api_key, api_url, native_catalog_provider, has_explicit_models, headers=headers,
            timeout=CUSTOM_ENDPOINT_PROBE_TIMEOUT, api_mode=api_mode)

    # Per credential, as the cache is: two accounts on one URL each load their own list.
    account = _m._custom_endpoint_fingerprint(api_key, api_mode, headers)
    _m._spawn_swr_refresh(f"slow-catalog:{api_url}#{account}", _fetch)


def _custom_probe_budget(*, fast_custom_probe: bool, is_current: bool) -> float:
    """One custom-endpoint probe's budget: fast surfaces 1.5s; a refresh gives the current row the
    full ``CUSTOM_ENDPOINT_PROBE_TIMEOUT`` (#134735), other rows ``_DEAD_ENDPOINT_WAIT_S``. The
    lap and the refresh prefetch share it: a shorter prefetched attempt would time out a working
    current endpoint and mark the host down for the lap's own probe."""
    from hermes_cli.models_validate import CUSTOM_ENDPOINT_PROBE_TIMEOUT
    if fast_custom_probe:
        return 1.5
    return CUSTOM_ENDPOINT_PROBE_TIMEOUT if is_current else _DEAD_ENDPOINT_WAIT_S


def _discover_endpoint_models(
    api_key: Any, api_url: str, native_catalog_provider: str, has_explicit_models: bool, *,
    headers: dict | None, api_mode: str | None, probe_live: bool, discovery_allowed: bool,
    fast_custom_probe: bool, is_current: bool = True) -> tuple[list | None, bool]:
    """Return ``(models, native_catalog_empty)`` for a custom endpoint row.

    ``probe_live`` runs the native-aware picker fetch; otherwise, when discovery is allowed, a
    warm same-fingerprint cache entry still serves the full catalog with no round-trip.
    ``has_explicit_models`` gates the *probe* (a network-cost guard for keyless endpoints that
    declare a catalog), never the cache read — applying it to the read re-pins the endpoint to
    its declared subset. Returns ``(None, False)`` when nothing usable was found.

    ``fast_custom_probe`` picks the discovery budget (1.5s fast / full = CUSTOM_ENDPOINT_PROBE_TIMEOUT)
    independently of the caller's exhausted-pool visibility flag: a picker that keeps cooldown
    providers visible still deserves the full budget when it is the one surface that live-probes
    the current custom endpoint. The full budget must cover slow-but-working catalogs (entitlement
    gateways answering in ~8s TTFB) or the cache row is never written and the provider stays
    invisible on every later cache-only read (#134735)."""
    from hermes_cli.models_validate import CUSTOM_ENDPOINT_PROBE_TIMEOUT
    timeout = _custom_probe_budget(fast_custom_probe=fast_custom_probe, is_current=is_current)
    if probe_live:
        try:
            live_models = _fetch_picker_live_models(
                api_key, api_url, native_catalog_provider, has_explicit_models,
                headers=headers, timeout=timeout, api_mode=api_mode)
            is_native = isinstance(live_models, _NativePickerModelList)
            if is_native and has_explicit_models:
                return None, False
            if live_models is not None and (live_models or not has_explicit_models or is_native):
                return live_models, (is_native and not live_models)
        except Exception:
            pass
        if timeout < CUSTOM_ENDPOINT_PROBE_TIMEOUT:
            _load_slow_catalog_in_background(
                api_key, api_url, native_catalog_provider, has_explicit_models, headers, api_mode)
    elif discovery_allowed:
        try:
            from hermes_cli.models import cached_fetch_api_models
            cached_models = cached_fetch_api_models(
                api_key, api_url, cache_only=True, timeout=timeout, headers=headers, api_mode=api_mode,
            )
            if has_explicit_models and isinstance(cached_models, _NativePickerModelList):
                return None, False
            if cached_models or isinstance(cached_models, _NativePickerModelList):
                return cached_models, isinstance(cached_models, _NativePickerModelList) and not cached_models
        except (ImportError, OSError, RuntimeError, TimeoutError, TypeError, ValueError, http.client.HTTPException):
            pass
    return None, False


def _collect_authed_provider_slugs(
    models_dev_data: dict, curated: dict[str, list[str]], excluded: list[str]) -> list[str]:
    """Quick-scan which providers have credentials, without fetching model lists.

    Mirrors the credential checks of sections 1, 2 and 2b of :func:`list_authenticated_providers`
    but never calls ``cached_provider_model_ids``; feeds :func:`_prefetch_provider_models_parallel`.
    Env vars are read through the per-profile secret scope. AWS SDK providers are skipped
    (heavier detection)."""
    from hermes_cli.model_switch import _scoped_key_env
    from agent.models_dev import models_dev_provider_map
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_cli.providers import hermes_overlays
    from hermes_cli.models import CANONICAL_PROVIDERS
    excluded_set = {str(p).strip().lower() for p in excluded if p}
    slugs: list[str] = []
    seen: set[str] = set()

    def _emit(slug: str, *keys: str) -> None:
        slugs.append(slug)
        seen.update(k.lower() for k in keys)

    for hermes_id, _mdev_id, _pconfig, env_vars in _iter_builtin_candidates(models_dev_data, excluded_set, seen):
        if _any_env(env_vars, _scoped_key_env) or _raw_pool_usable(hermes_id):
            _emit(hermes_id, hermes_id)

    mdev_to_hermes = {v: k for k, v in models_dev_provider_map().items()}
    for pid, overlay in hermes_overlays().items():
        hermes_slug = mdev_to_hermes.get(pid, pid)
        if _skip(seen, excluded_set, pid, hermes_slug) or overlay.auth_type == "aws_sdk":
            continue
        if (
            _overlay_has_env_creds(pid, hermes_slug, overlay, _scoped_key_env)
            or _auth_store_has_provider(pid, hermes_slug) or _pool_usable(hermes_slug)):
            _emit(hermes_slug, pid, hermes_slug)

    for cp in CANONICAL_PROVIDERS:
        if _skip(seen, excluded_set, cp.slug):
            continue
        cp_config = PROVIDER_REGISTRY.get(cp.slug)
        has_creds = bool(
            cp_config and cp_config.api_key_env_vars and _any_env(cp_config.api_key_env_vars, _scoped_key_env))
        if has_creds or _auth_store_has_provider(cp.slug) or _pool_usable(cp.slug):
            _emit(cp.slug, cp.slug)

    # The curated readers never use the generic cache. Prefetch would force a live
    # download and make even a picker with a saved list wait for it.
    return [s for s in slugs if s != "nous" and not _uses_curated_openrouter(s)]


@dataclass
class _PickerBuild:
    """State threaded through the ``list_authenticated_providers`` sections: 1 built-ins mapped to
    models.dev, 2 Hermes-only overlays, 2b canonical providers missed by 1/2, 3 ``providers:``
    entries + 3b the bare active custom endpoint, 4 ``custom_providers:`` entries. Row-builder
    imports of ``hermes_cli.auth/models`` stay lazy so tests can patch those modules."""
    current_provider: str
    current_base_url: str
    current_model: str
    max_models: int | None
    for_picker: bool
    force_fresh_nous_tier: bool
    probe_custom_providers: bool
    probe_current_custom_provider: bool
    refresh: bool
    excluded: set
    curated: dict
    # Discovery budget override for custom endpoints (1.5s fast / CUSTOM_ENDPOINT_PROBE_TIMEOUT
    # full). None keeps the
    # historical coupling to for_picker; callers that only want exhausted-pool visibility set
    # for_picker=True, fast_custom_probe=False so their probe budget is unchanged (#103843).
    fast_custom_probe: bool | None = None
    # GUI read path: catalogs are read from cache only; stale/missing ones warm in the background.
    non_blocking_catalogs: bool = False
    renew_logins: bool = True
    incomplete_catalogs: set[str] | None = None
    expired: dict[str, OAuthExpiry] = field(default_factory=dict)
    results: list = field(default_factory=list)
    seen_slugs: set = field(default_factory=set)  # lowercase-normalized to catch case variants
    # Effective base URLs of every built-in row: section 4 hides ``custom_providers`` duplicates.
    builtin_endpoints: set = field(default_factory=set)
    # (display_name, base_url) pairs from section 3 so section 4 skips overlapping rows.
    section3_pairs: set = field(default_factory=set)

    @property
    def current_provider_norm(self) -> str:
        return self.current_provider.lower()

    @property
    def current_base_url_norm(self) -> str:
        return self.current_base_url.rstrip("/").lower()

    @property
    def resolved_fast_custom_probe(self) -> bool:
        """None defers to for_picker so pre-existing callers keep their timeout."""
        return self.for_picker if self.fast_custom_probe is None else self.fast_custom_probe

    def can_probe_custom(self, *, row_is_current: bool) -> bool:
        return bool(self.probe_custom_providers or (self.probe_current_custom_provider and row_is_current))

    def offer_reauth(self, slug: str, *aliases: str) -> bool:
        """Reserve the slug without probing it or offering models to older picker clients."""
        expiry = self.expired.get(slug)
        if not expiry:
            return False
        self.seen_slugs.update(key.lower() for key in (slug, *aliases))
        if self.for_picker:
            name = get_label(slug)
            self.results.append({
                "slug": slug, "name": name, "is_current": self.current_provider in (slug, *aliases),
                "is_user_defined": False, "models": [], "total_models": 0, "source": "hermes",
                "authenticated": False, "reauth_required": True, "warning": expiry.message(),
                **({"reauth_email": expiry.email} if expiry.email else {})})
        return True

    def record_builtin_endpoint(self, slug: str) -> None:
        """Prefer the live env override (e.g. DASHSCOPE_BASE_URL) over the static inference_base_url
        so dedup matches what a user typing that URL into custom_providers would actually hit."""
        from hermes_cli.auth import PROVIDER_REGISTRY
        pcfg = PROVIDER_REGISTRY.get(slug)
        if not pcfg:
            return
        from hermes_cli.model_switch import _scoped_key_env
        url = _scoped_key_env(getattr(pcfg, "base_url_env_var", "") or "")
        normed = _norm_url(url or getattr(pcfg, "inference_base_url", "") or "")
        if normed:
            self.builtin_endpoints.add(normed)

    def add_builtin_row(
        self, slug: str, name: str, is_current: bool, model_ids: list, source: str, *, uncapped_ok: bool = True,
    ) -> None:
        row = {
            "slug": slug, "name": name, "is_current": is_current, "is_user_defined": False,
            "models": _cap_models(model_ids, self.max_models, slug if uncapped_ok else ""),
            "total_models": len(model_ids), "source": source}
        if isinstance(self.curated.get(slug), _UnreachableModelList):
            row["unreachable"] = True
        if slug == "nous":
            # Free-tier identity: one row "Nous · free tier" / nous/welcome, or no row when
            # nous.guest is off. Still marks the slug seen so a later lap cannot re-emit it.
            row = _free_tier_nous_row(row)
        if row is not None:
            self.results.append(row)
        self.seen_slugs.add(slug.lower())
        self.record_builtin_endpoint(slug)

    def add_endpoint_row(
        self, slug: str, name: str, api_url: str, models: list, is_current: bool, native_catalog_empty: bool,
        *, asked: dict[str, bool], source: str = "user-config", shown: list | None = None) -> None:
        """Append a user-defined endpoint row (sections 3, 3b, 4)."""
        self.results.append({
            "slug": slug, "name": name, "is_current": is_current, "is_user_defined": True,
            "models": models if shown is None else shown, "total_models": len(models), "source": source,
            "api_url": api_url, "native_catalog_empty": native_catalog_empty,
            **({"unreachable": True} if asked.get("reached") is False else {})})
        self.seen_slugs.add(slug.lower())

    def record_section3_pair(self, name: str, url_norm: str) -> bool:
        """Remember a (display_name, base_url) pair for section-4 dedup; False when either is blank."""
        pair = (str(name).strip().lower(), url_norm)
        if not (pair[0] and pair[1]):
            return False
        self.section3_pairs.add(pair)
        return True

    def endpoint_is_current(self, slug: str, aliases: set, url_norm: str, *, url_match_ok: bool = True) -> bool:
        """Row is current by slug/alias, or (bare ``custom`` provider) by matching base_url."""
        return (
            str(slug).strip().lower() == self.current_provider_norm
            or self.current_provider_norm in aliases
            or (
                self.current_provider_norm == "custom" and bool(self.current_base_url_norm)
                and url_norm == self.current_base_url_norm and url_match_ok))

    def discover_endpoint(
        self, api_key: Any, api_url: str, native_provider: str, has_explicit_models: bool, *,
        headers: dict | None, api_mode: str | None, discovery_allowed: bool, is_current: bool,
    ) -> tuple[list | None, bool, bool]:
        """Probe policy shared by sections 3 and 4 (returns ``(models, native_empty, probed)``):
        with an api_key live /models is the source of truth (replaces the partial ``models:``
        subset); without one, an allowlist-shaped ``models:`` narrows a public endpoint and skips
        the probe. A dict-shaped ``models:`` is metadata, so still probe; pin with
        ``discover_models: false``."""
        probe_live = (
            discovery_allowed and (bool(api_key) or not has_explicit_models)
            and self.can_probe_custom(row_is_current=is_current))
        discovered, native_catalog_empty = _discover_endpoint_models(
            api_key, api_url, native_provider, has_explicit_models,
            headers=headers, api_mode=api_mode, probe_live=probe_live,
            discovery_allowed=discovery_allowed, fast_custom_probe=self.resolved_fast_custom_probe,
            is_current=is_current)
        return discovered, native_catalog_empty, probe_live


def _lap_lmstudio_row(b: _PickerBuild, user_providers: dict) -> None:
    """Section 0: the active / ``providers:``-configured LM Studio row from the live catalog.

    LM Studio has no models.dev mapping and its overlay row (section 2) needs a credential, so a
    hand-written ``model.provider: lmstudio`` left the slug unclaimed until section 3, where a bare
    ``providers.lmstudio: {request_timeout_seconds: ...}`` block (no ``base_url``/``models``) cannot
    discover anything and rendered a one-model ``user-config`` row — discarding the catalog
    ``_build_curated_lists`` had already live-probed into ``b.curated["lmstudio"]``. A block that
    points the slug at an endpoint of its own stays with section 3's custom-endpoint handling."""
    if "lmstudio" in b.excluded or "lmstudio" in b.seen_slugs:
        return
    configured = user_providers.get("lmstudio")
    if isinstance(configured, dict) and _entry_base_url(configured, ("base_url", "api", "url")):
        return
    is_current = b.current_provider_norm == "lmstudio"
    if not (is_current or isinstance(configured, dict)):
        return
    from hermes_cli.model_switch import _declared_model_ids
    configured_models = _declared_model_ids(configured.get("models")) if isinstance(configured, dict) else []
    model_ids = list(dict.fromkeys([*configured_models, *b.curated.get("lmstudio", [])]))
    b.add_builtin_row("lmstudio", get_label("lmstudio"), is_current, model_ids, "hermes")


def _lap_builtin_rows(b: _PickerBuild, data: dict, user_providers: dict) -> None:
    """Section 1: models.dev-mapped providers with api_key auth."""
    from hermes_cli.model_switch import _declared_model_ids, _scoped_key_env
    from agent.models_dev import get_provider_info
    for hermes_id, mdev_id, pconfig, env_vars in _iter_builtin_candidates(data, b.excluded, b.seen_slugs):
        if b.offer_reauth(hermes_id, mdev_id):
            continue
        # Per-profile scope, never raw os.environ: a secondary profile's picker otherwise listed the
        # LAUNCH profile's env-keyed providers and hid its own .env-keyed ones.
        if not (_any_env(env_vars, _scoped_key_env) or _raw_pool_usable(hermes_id, for_picker=b.for_picker)):
            continue
        model_ids = _live_or_curated_ids(hermes_id, b.curated, non_blocking=b.non_blocking_catalogs,
                                         incomplete=b.incomplete_catalogs)
        # A providers.<built-in>.models block extends the discovered catalog; section 3 cannot
        # emit it later because this row owns the slug.
        configured = user_providers.get(hermes_id) if isinstance(user_providers, dict) else None
        configured_models = _declared_model_ids(configured.get("models")) if isinstance(configured, dict) else []
        model_ids = list(dict.fromkeys([*configured_models, *model_ids]))
        pinfo = get_provider_info(mdev_id)
        display_name = pconfig.name if pconfig and pconfig.name else (pinfo.name if pinfo else mdev_id)
        b.add_builtin_row(
            hermes_id, display_name, b.current_provider in (hermes_id, mdev_id), model_ids, "built-in")


def _overlay_has_creds(b: _PickerBuild, pid: str, hermes_slug: str, overlay) -> bool:
    """Section-2 credential ladder: env/SDK, external-process executable, auth store, pool,
    anthropic's external credential files."""
    if overlay.auth_type == "aws_sdk":
        has_creds = _has_aws_sdk_creds_for_listing(hermes_slug, b.current_provider)
    else:
        from hermes_cli.model_switch import _scoped_key_env
        has_creds = _overlay_has_env_creds(pid, hermes_slug, overlay, _scoped_key_env)
    # External-process providers (ACP CLIs) hold no key/token/pool entry by design — the
    # spawned subprocess brings its own auth. "Configured" means the executable resolves.
    # "Configured" means the executable resolves, which is exactly what get_auth_status() reports for them;
    # without this branch the has_creds filter below unconditionally hides the provider from every picker
    # (#63662).
    if not has_creds and overlay.auth_type == "external_process":
        try:
            from hermes_cli.auth import get_auth_status
            _ext_status = get_auth_status(hermes_slug) or {}
            has_creds = bool(_ext_status.get("logged_in") or _ext_status.get("configured"))
        except Exception as exc:
            logger.debug("External-process check failed for %s: %s", pid, exc)
    # Auth store / credential pool cover OAuth providers AND api_key providers that also support
    # OAuth (anthropic via Claude Code credential files).
    has_creds = has_creds or _auth_store_has_provider(pid, hermes_slug)
    if not has_creds:
        # Full auto-seeding pool check catches external stores (Codex CLI ~/.codex/auth.json)
        # not yet in auth.json.
        try:
            if _credential_pool_is_usable(hermes_slug, for_picker=b.for_picker):
                has_creds = True
        except Exception as exc:
            logger.debug("Credential pool check failed for %s: %s", hermes_slug, exc)
    if not has_creds and hermes_slug == "anthropic":
        # The pool gates anthropic behind is_provider_explicitly_configured() (aux tasks must not
        # consume Claude Code tokens); the picker is discovery-oriented, so read the files directly.
        try:
            from agent.anthropic_credentials import read_claude_code_credentials, read_hermes_oauth_credentials
            hermes_creds = read_hermes_oauth_credentials()
            cc_creds = read_claude_code_credentials()
            if (hermes_creds and hermes_creds.get("accessToken")) or (cc_creds and cc_creds.get("accessToken")):
                has_creds = True
        except Exception as exc:
            logger.debug("Anthropic external creds check failed: %s", exc)
    return has_creds


def _lap_overlay_rows(b: _PickerBuild, data: dict, user_providers: dict) -> None:
    """Section 2: Hermes-only providers (nous, openai-codex, opencode-go, plugin overlays, ...)."""
    from agent.models_dev import models_dev_provider_map
    from hermes_cli.model_switch import _declared_model_ids
    from hermes_cli.providers import hermes_overlays

    # Overlay keys may be models.dev IDs while config.yaml uses Hermes IDs.
    mdev_to_hermes = {v: k for k, v in models_dev_provider_map().items()}
    for pid, overlay in hermes_overlays().items():
        hermes_slug = mdev_to_hermes.get(pid, pid)
        if _skip(b.seen_slugs, b.excluded, pid, hermes_slug):
            continue
        if b.offer_reauth(hermes_slug, pid) or not _overlay_has_creds(b, pid, hermes_slug, overlay):
            continue
        if hermes_slug == "openai-codex":
            # Live OAuth-backed discovery so Pro-only Codex slugs not in the static catalog
            # appear; falls back to curated when unreachable (or not yet cached on the read path).
            model_ids = _live_or_curated_ids(hermes_slug, b.curated, merge_models_dev=False,
                                             non_blocking=b.non_blocking_catalogs, incomplete=b.incomplete_catalogs)
        elif overlay.auth_type == "aws_sdk":
            model_ids = _aws_live_or_curated_ids(hermes_slug, b.curated, hermes_slug, pid,
                                                 non_blocking=b.non_blocking_catalogs, incomplete=b.incomplete_catalogs)
        elif hermes_slug == "nous":
            # A guest identity never needs the Portal catalog: add_builtin_row pins nous/welcome
            # (or drops the row when nous.guest is off), so only a real account fetches.
            tier_row = _free_tier_nous_row({"name": get_label(hermes_slug), "models": []})
            real_account = tier_row is not None and not tier_row["models"]
            model_ids = _nous_picker_model_ids(b.curated, b.force_fresh_nous_tier, b.renew_logins) if real_account else []
        else:
            model_ids = _live_or_curated_ids(hermes_slug, b.curated, hermes_slug, pid,
                                             non_blocking=b.non_blocking_catalogs, incomplete=b.incomplete_catalogs)
        # A providers.<overlay>.models block extends the row exactly as it does for built-in rows
        # (section 1); section 3 never emits it because this row owns the slug (#27989).
        configured = user_providers.get(hermes_slug) or user_providers.get(pid) if isinstance(user_providers, dict) else None
        if isinstance(configured, dict):
            model_ids = list(dict.fromkeys([*_declared_model_ids(configured.get("models")), *model_ids]))
        b.add_builtin_row(
            hermes_slug, get_label(hermes_slug), b.current_provider in (hermes_slug, pid), model_ids, "hermes")
        b.seen_slugs.add(pid.lower())


def _lap_canonical_rows(b: _PickerBuild) -> None:
    """Section 2b: CANONICAL_PROVIDERS missed by sections 1/2."""
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_cli.models import CANONICAL_PROVIDERS
    for cp in CANONICAL_PROVIDERS:
        if _skip(b.seen_slugs, b.excluded, cp.slug) or b.offer_reauth(cp.slug):
            continue
        cp_config = PROVIDER_REGISTRY.get(cp.slug)
        has_creds = False
        if cp_config and cp_config.api_key_env_vars:
            from hermes_cli.model_switch import _scoped_key_env
            lit = {ev for ev in cp_config.api_key_env_vars if _scoped_key_env(ev)}
            has_creds = bool(lit)
            # A regional "-cn" twin lit only by key vars shared with its non-CN sibling is a
            # phantom row: hide it unless it is the current provider, and only when it has a
            # dedicated var of its own the user could set.
            sib = PROVIDER_REGISTRY.get(cp.slug[:-3]) if cp.slug.endswith("-cn") else None
            sib_vars = set(sib.api_key_env_vars) if sib else set()
            if lit and lit <= sib_vars < set(cp_config.api_key_env_vars) and cp.slug != b.current_provider:
                continue
        has_creds = has_creds or _auth_store_has_provider(cp.slug) or _pool_usable(cp.slug, for_picker=b.for_picker) or (
            _is_aws_sdk(cp_config) and _has_aws_sdk_creds_for_listing(cp.slug, b.current_provider))
        if not has_creds and cp_config is not None and cp_config.auth_type == "external_process":
            # Subprocess-backed providers own their auth; the binary resolving is the credential
            # evidence for listing (same gate as the section-2 overlay rows and hermes auth status).
            try:
                from hermes_cli.auth import get_external_process_provider_status
                has_creds = bool(get_external_process_provider_status(cp.slug).get("configured"))
            except Exception as exc:
                logger.debug("External-process check failed for %s: %s", cp.slug, exc)
        if not has_creds:
            continue
        if _is_aws_sdk(cp_config):
            model_ids = _aws_live_or_curated_ids(cp.slug, b.curated, non_blocking=b.non_blocking_catalogs,
                                                  incomplete=b.incomplete_catalogs)
        else:
            model_ids = _live_or_curated_ids(cp.slug, b.curated, merge_models_dev=False,
                                             non_blocking=b.non_blocking_catalogs, incomplete=b.incomplete_catalogs)
        b.add_builtin_row(
            cp.slug, cp.label, cp.slug == b.current_provider, model_ids, "canonical",
            uncapped_ok=cp.slug == "openrouter")


def _group_user_provider_entries(b: _PickerBuild, user_providers: dict) -> dict[tuple, dict]:
    """Group ``providers:`` entries the way section 3 renders them (one row per endpoint+credential
    identity+wire protocol). Split out of :func:`_lap_user_provider_rows` so the refresh path can
    warm every group's disk-cache row in parallel BEFORE the serial lap turns each probe into a
    warm ``cached_fetch_api_models`` read. Group dict is exactly what the lap consumes."""
    from hermes_cli.model_switch import _extra_headers_from_config, _scoped_key_env
    from hermes_cli.config import coerce_provider_id, is_provider_enabled
    ep_groups: dict[tuple, dict] = {}
    for ep_name, ep_cfg in user_providers.items():
        if not isinstance(ep_cfg, dict) or not is_provider_enabled(ep_cfg) or ep_name.lower() in b.seen_slugs:
            continue
        display_name = coerce_provider_id(ep_cfg.get("name")) or ep_name
        api_url = _entry_base_url(ep_cfg, ("base_url", "api", "url"))
        inline_api_key, key_env, cred_identity = _entry_credentials(ep_cfg, "key_env", "api_key_env")
        headers = _extra_headers_from_config(ep_cfg)
        group_key = (_norm_url(api_url), cred_identity, _entry_api_mode(ep_cfg), tuple(sorted(headers.items())))

        if group_key not in ep_groups:
            # slug = first ep_name encountered; probe key from the first member (inline api_key,
            # else key_env through the per-profile secret scope).
            ep_groups[group_key] = {
                "slug": ep_name, "name": _group_display_name(display_name), "api_url": api_url,
                "models": [], "has_explicit_models": False,
                "api_key": inline_api_key or _scoped_key_env(key_env),
                "headers": headers, "api_mode": ep_cfg.get("api_mode"),
                "discovery_allowed": bool(api_url) and _discover_flag(ep_cfg), "raw_names": [], "aliases": set(),
                "native_provider": ep_name if str(ep_name).strip().lower() in {"ollama", "custom:ollama"} else "custom"}
        grp = ep_groups[group_key]
        # ``default_model`` is the legacy key; ``model`` matches custom_providers.
        _absorb_entry_models(grp, ep_cfg, ep_cfg.get("default_model", "") or ep_cfg.get("model", ""))
        grp["raw_names"].append(display_name)
        grp["aliases"].update(custom_provider_aliases(display_name, str(ep_name)))
    return ep_groups


def _s4_row_shadowed(b: _PickerBuild, grp: dict) -> bool:
    """Section 4 renders nothing for *grp*: slug claimed by an earlier section, the same
    (name, endpoint) pair as a section-3 row, or an endpoint a built-in row represents. Shared
    with the refresh prefetch's filter so a hidden row never generates a probe."""
    url_norm = _norm_url(grp["api_url"])
    pair_key = (str(grp["name"]).strip().lower(), url_norm)
    return (str(grp["slug"]).lower() in b.seen_slugs
            or (bool(pair_key[0]) and bool(pair_key[1]) and pair_key in b.section3_pairs)
            or (bool(url_norm) and url_norm in b.builtin_endpoints))


def _prefetch_user_provider_endpoints_parallel(
        b: _PickerBuild, ep_groups: list, is_current: Callable[[dict], bool]) -> None:
    """Refresh path only: fetch every user-provider endpoint group's catalog in parallel.

    A refresh wipes the disk cache first, so the serial section-3/4 laps would otherwise make
    one blocking HTTPS round-trip per group (31 configured endpoints -> ~2 minutes, #123793).
    Each worker runs the SAME discovery the lap runs (native-aware ``_fetch_picker_live_models``,
    cache off, the lap's probe gate and budget) and persists through the locked
    ``update_custom_endpoint_cache_entry`` under the caller-keyed cache key the lap's
    ``cached_fetch_api_models`` reads, so the lap's probe becomes a warm read. Only rows the lap
    would itself probe are submitted (the caller filters hidden section-4 rows) and groups sharing
    one cache identity (one URL+credential, several display prefixes) are fetched once. Keyless
    endpoints that declare an allowlist and ``discover_models: false`` rows never probe, here
    or serially."""
    import contextvars
    from agent.command_token_source import materialize_probe_api_key
    from hermes_cli.models import _custom_endpoint_fingerprint, _load_provider_models_cache
    from hermes_cli.models_cache_lock import update_custom_endpoint_cache_entry

    def _probe_keys(grp: dict) -> dict:
        # Normalize the section-3 (headers/discovery_allowed) and section-4 (extra_headers/
        # discover_models) group shapes into one probe spec.
        headers = grp.get("headers") if grp.get("headers") is not None else grp.get("extra_headers")
        allowed = grp.get("discovery_allowed")
        if allowed is None:
            allowed = bool(grp.get("api_url")) and grp.get("discover_models", True)
        return {"key": grp.get("api_key"), "url": grp.get("api_url"), "mode": grp.get("api_mode"),
                "headers": headers or None, "allowed": bool(allowed),
                "explicit": bool(grp.get("has_explicit_models")),
                "native_provider": grp.get("native_provider", "custom")}

    stale: dict[tuple[str, str], tuple] = {}
    for grp in ep_groups:
        spec = _probe_keys(grp)
        current = is_current(grp)
        # b.discover_endpoint's probe_live gate: a row the lap would not probe gets no request.
        if not (spec["allowed"] and (bool(spec["key"]) or not spec["explicit"])
                and b.can_probe_custom(row_is_current=current)):
            continue
        url = str(spec["url"] or "").strip().rstrip("/").lower()
        fp = _custom_endpoint_fingerprint(spec["key"], spec["mode"], spec["headers"])
        entry = _load_provider_models_cache().get(f"custom:{url}#{fp}") if url else None
        # cached_fetch_api_models' key+validity: not served warm there = the lap would block on it.
        warm = (isinstance(entry, dict) and entry.get("fp") == fp and isinstance(entry.get("models"), list)
                and bool(entry["models"]) and isinstance(entry.get("at"), (int, float))
                and not isinstance(entry.get("at"), bool))
        if url and not warm:  # one cache identity (URL+credential), one fetch
            stale.setdefault((url, fp), (spec, current))
    if len(stale) <= 1:
        return  # the serial lap handles one endpoint fine

    import concurrent.futures

    def _fetch_one(item: tuple) -> None:
        spec, current = item
        try:
            key = spec["key"]
            # Fetch with the minted token (as the serial lap's probe would), persist under the
            # CALLER's credential so the cache key/fingerprint match what the lap reads.
            models = _fetch_picker_live_models(
                materialize_probe_api_key(key) if callable(key) else key, spec["url"],
                spec["native_provider"], spec["explicit"], headers=spec["headers"],
                timeout=_custom_probe_budget(
                    fast_custom_probe=b.resolved_fast_custom_probe, is_current=current),
                api_mode=spec["mode"], cache=False)
            if models is None or (not isinstance(models, _NativePickerModelList) and not models):
                return
            update_custom_endpoint_cache_entry(
                spec["url"], list(models), api_key=key, api_mode=spec["mode"],
                headers=spec["headers"], native_catalog=isinstance(models, _NativePickerModelList))
        except Exception:  # best-effort: the serial lap re-probes and falls back as before
            logger.debug("endpoint prefetch failed for %s", spec["url"], exc_info=True)

    # The routed profile's home/secret scope are contextvars and a pool thread starts with an
    # EMPTY context: unbound workers would resolve get_hermes_home() to the launch profile and
    # write ITS cache. Each task runs in its own copy of the submitting thread's context (a
    # Context admits one thread at a time), as agent.subagents.batch and
    # hermes_cli.models._spawn_swr_refresh do.
    with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(8, len(stale)), thread_name_prefix="picker-endpoint-prefetch") as executor:
        for item in stale.values():
            executor.submit(contextvars.copy_context().run, _fetch_one, item)


def _lap_user_provider_rows(b: _PickerBuild, user_providers: dict, ep_groups: dict | None = None) -> None:
    """Section 3: ``providers:`` dict entries, grouped by (api_url, credential, api_mode,
    extra_headers) so keyed providers on one endpoint with the same wire protocol collapse into
    one row (two Palantir Claude entries -> one "Palantir Claude" row); a different
    key_env/api_mode/headers keeps distinct rows since the wire protocol or tenant differs.

    ``ep_groups`` comes pre-grouped from :func:`list_authenticated_providers` (which may have
    prefetched the groups' catalogs in parallel); pass nothing to group here."""
    if ep_groups is None:
        ep_groups = _group_user_provider_entries(b, user_providers)
    for grp in ep_groups.values():
        ep_name, display_name, api_url = grp["slug"], grp["name"], grp["api_url"]
        models_list = list(grp["models"])
        # Official OpenAI rows often have base_url but no models: dict — avoid a misleading zero count.
        if not models_list and base_url_host_matches(str(api_url).strip().lower(), "api.openai.com"):
            models_list = list(b.curated.get("openai") or [])

        ep_url_norm = _norm_url(api_url)
        ep_aliases = {str(alias).lower() for alias in grp["aliases"]}
        is_current = b.endpoint_is_current(ep_name, ep_aliases, ep_url_norm)
        asked = watch_catalog_requests()
        discovered, native_catalog_empty, _ = b.discover_endpoint(
            grp["api_key"], api_url,
            ep_name if str(ep_name).strip().lower() in {"ollama", "custom:ollama"} else "custom",
            grp["has_explicit_models"], headers=grp["headers"] or None, api_mode=grp["api_mode"],
            discovery_allowed=grp["discovery_allowed"], is_current=is_current)
        if discovered is not None:
            models_list = discovered
        elif b.incomplete_catalogs is not None and grp["discovery_allowed"]:
            b.incomplete_catalogs.add(ep_name)

        b.add_endpoint_row(ep_name, display_name, api_url, models_list, is_current, native_catalog_empty, asked=asked)
        b.seen_slugs.update(ep_aliases)
        # Record every raw member name so section 4 can match per-model custom_providers rows
        # even though the group label was collapsed.
        for raw_name in grp["raw_names"] or [display_name]:
            if b.record_section3_pair(raw_name, ep_url_norm):
                b.seen_slugs.add(custom_provider_slug(raw_name).lower())
        b.record_section3_pair(display_name, ep_url_norm)


def _lap_bare_custom_row(b: _PickerBuild, custom_providers: list | None) -> None:
    """Section 3b: ``model.provider: custom`` + ``model.base_url`` with no named
    providers:/custom_providers row — surface it so /model does not look like it ignored
    config.yaml.

    The endpoint comes from the caller's current-provider slice when the session is on it,
    and otherwise from the static config.yaml ``model:`` block: the row used to appear only
    while it happened to be the active provider, so switching away made it vanish and the
    unconfigured-canonical fallback substituted a misleading 0-model placeholder (#59702).
    ``is_current`` is then true only when the caller's slice points back at this URL."""
    if "custom" in b.seen_slugs:
        return
    base_url = default_model = ""
    if b.current_provider_norm == "custom" and b.current_base_url:
        base_url = b.current_base_url
        default_model = b.current_model
    else:
        try:
            from hermes_cli.config import load_config
            cfg_model = load_config().get("model")
        except Exception:  # health: allow BLE001 -- config.yaml may be user-edited or mid-migration; a read failure must degrade to "no row", never crash the picker
            cfg_model = None
        # config.model can be a bare string in older configs (see load_picker_context);
        # only a mapping carries a provider/base_url to recover here.
        if not isinstance(cfg_model, dict):
            return
        base_url = str(cfg_model.get("base_url") or "").strip()
        if str(cfg_model.get("provider") or "").strip().lower() != "custom" or not base_url:
            return
        default_model = str(cfg_model.get("default", cfg_model.get("name", "")) or "").strip()
    if any(
        isinstance(cp, dict) and _norm_url(_entry_base_url(cp)) == _norm_url(base_url)
        for cp in (custom_providers or [])):
        return
    api_url = base_url.strip().rstrip("/")
    is_current = b.current_provider_norm == "custom" and b.current_base_url_norm == _norm_url(api_url)
    models = [default_model] if default_model else []
    native_catalog_empty = False
    discovered = None
    asked = watch_catalog_requests()
    try:
        from hermes_cli.auth_declared_providers import custom_catalog_probe_api_key
        from hermes_cli.config import load_config
        cfg_model = load_config().get("model")
        probe_key = custom_catalog_probe_api_key(cfg_model if isinstance(cfg_model, dict) else {}, api_url, minted=False)
        discovered, native_catalog_empty = _discover_endpoint_models(
            probe_key, api_url, "custom", False, headers=None, api_mode=None,
            probe_live=bool(b.refresh or (b.probe_current_custom_provider and is_current)),
            discovery_allowed=True,
            fast_custom_probe=b.resolved_fast_custom_probe, is_current=is_current)
        if discovered is not None:
            models = discovered
    except Exception:
        pass
    if discovered is None and b.incomplete_catalogs is not None:
        b.incomplete_catalogs.add("custom")
    b.add_endpoint_row(
        "custom", "Custom endpoint", api_url, models, is_current, native_catalog_empty,
        asked=asked, source="model-config", shown=_cap_models(models, b.max_models))


def _group_custom_provider_entries(b: _PickerBuild, custom_providers: list) -> list:
    """Group ``custom_providers:`` entries the way section 4 renders them (one row per
    endpoint+credential+api_mode+headers+display prefix). Split out of
    :func:`_lap_custom_provider_rows` so the refresh path can prefetch every group's catalog in
    parallel before the serial lap. Returns the group dicts in entry order."""
    from hermes_cli.model_switch import _extra_headers_from_config, _scoped_key_env
    from hermes_cli.config import coerce_provider_id
    groups: dict[tuple, dict] = {}
    for entry in custom_providers:
        if not isinstance(entry, dict):
            continue
        raw_name = coerce_provider_id(entry.get("name"))
        api_url = str(_entry_base_url(entry) or "").strip().rstrip("/")
        if not raw_name or not api_url:
            continue
        inline_api_key, key_env, cred_identity = _entry_credentials(entry, "key_env")
        api_key = inline_api_key or _scoped_key_env(key_env)
        api_mode = _entry_api_mode(entry)
        discover = _discover_flag(entry)
        entry_extra_headers = _extra_headers_from_config(entry)
        prefix = _display_prefix(raw_name)
        provider_key = str(entry.get("provider_key") or "").strip()
        group_key = (api_url, cred_identity, api_mode, tuple(sorted(entry_extra_headers.items())), prefix.lower())
        display_name = prefix or raw_name
        slug = custom_provider_slug(display_name, provider_key)
        grp = groups.setdefault(group_key, {
            "slug": slug, "name": display_name,
            "api_url": api_url, "api_key": "", "credential_identity": cred_identity, "models": [], "has_explicit_models": False,
            "discover_models": True, "api_mode": api_mode, "extra_headers": entry_extra_headers,
            "aliases": set(),
            "native_provider": "ollama" if "ollama" in {str(slug).strip().lower(), str(display_name).strip().lower()} else "custom"})
        grp["api_key"] = grp["api_key"] or api_key  # first member with a key wins
        grp["discover_models"] = grp["discover_models"] and discover  # one opt-out pins the whole row
        grp["aliases"].update(custom_provider_aliases(raw_name, provider_key))
        # ``model:`` is only the active selection; every configured model lives under ``models:``.
        _absorb_entry_models(grp, entry, (entry.get("model") or "").strip())

    return list(groups.values())


def _lap_custom_provider_rows(b: _PickerBuild, custom_providers: list, groups: list | None = None) -> None:
    """Section 4: ``custom_providers:`` entries (one model each) grouped into one row per
    (endpoint, credential identity, api_mode, extra_headers, display prefix). Four "Ollama — X"
    entries on one host become one "Ollama" row; distinct prefixes sharing a proxy URL keep
    their own rows.

    ``groups`` comes pre-grouped from :func:`list_authenticated_providers` (which may have
    prefetched the groups' catalogs in parallel); pass nothing to group here."""
    if groups is None:
        groups = _group_custom_provider_entries(b, custom_providers)

    section4_slugs: set = set()
    current_url_group_count = sum(
        1 for grp in groups
        if b.current_base_url_norm and _norm_url(grp["api_url"]) == b.current_base_url_norm)
    for grp in groups:
        api_url, api_key, slug = grp["api_url"], grp.get("api_key", ""), grp["slug"]
        # Slug claimed by a built-in/overlay/providers: row -> skip (don't shadow).
        if slug.lower() in b.seen_slugs and slug.lower() not in section4_slugs:
            continue
        # Two custom endpoints with the same cleaned name: suffix a counter so both stay visible.
        if slug.lower() in section4_slugs:
            base_slug, n = slug, 2
            while f"{base_slug}-{n}".lower() in b.seen_slugs:
                n += 1
            slug = f"{base_slug}-{n}"
            grp["slug"] = slug
        grp_url_norm = _norm_url(api_url)
        # Same (name, endpoint) pair as a section-3 row, or an endpoint a built-in row already
        # represents (e.g. "my-dashscope" vs the alibaba-coding-plan row): hide the shadow.
        if _s4_row_shadowed(b, grp):
            continue
        is_current = b.endpoint_is_current(
            slug, {str(alias).lower() for alias in grp["aliases"]}, grp_url_norm,
            url_match_ok=current_url_group_count == 1)
        asked = watch_catalog_requests()
        discovered, native_catalog_empty, probe_live = b.discover_endpoint(
            api_key, api_url, grp["native_provider"],
            bool(grp.get("has_explicit_models")), headers=grp.get("extra_headers") or None,
            api_mode=grp.get("api_mode"), discovery_allowed=bool(api_url) and grp.get("discover_models", True),
            is_current=is_current)
        if discovered is not None:
            grp["models"] = discovered
            if probe_live:  # a successful live probe persists the catalog for no-probe surfaces
                try:
                    _save_discovered_models_to_config(
                        api_url, discovered, api_mode=grp.get("api_mode"), headers=grp.get("extra_headers") or None,
                        credential_identity=grp["credential_identity"])
                except Exception:
                    pass
        elif b.incomplete_catalogs is not None and api_url and grp.get("discover_models", True):
            b.incomplete_catalogs.add(slug)
        b.add_endpoint_row(slug, grp["name"], grp["api_url"], grp["models"], is_current, native_catalog_empty, asked=asked)
        section4_slugs.add(slug.lower())


def _build_curated_lists(current_provider: str, current_base_url: str, current_model: str,
                        non_blocking: bool = False) -> dict[str, list[str]]:
    """Curated model lists keyed by hermes provider id, plus the dynamic ones (nous manifest,
    Ollama Cloud, LM Studio live probe). ``non_blocking`` (GUI read path) takes cached Ollama Cloud
    ids and warms them in the background rather than waiting on an 8s probe (#114215)."""
    from hermes_cli.models import OPENROUTER_MODELS, _PROVIDER_MODELS, get_curated_nous_model_ids
    curated: dict[str, list[str]] = dict(_PROVIDER_MODELS)
    curated["openrouter"] = [mid for mid, _ in OPENROUTER_MODELS]
    # Plugin profiles without a built-in row: this home's static_models, else fallback_models, are the
    # curated floor, so the non-blocking GUI read (cold catalog cache) never lists an empty provider row.
    from providers import list_providers
    for _pp in list_providers():
        if not curated.get(_pp.name) and (rows := list(_pp.static_models or _pp.fallback_models)):
            curated[_pp.name] = rows
    # Remote manifest so new Portal models surface without a release; in-repo snapshot fallback.
    curated["nous"] = get_curated_nous_model_ids()
    if "ollama-cloud" not in curated:
        from hermes_cli.models import fetch_ollama_cloud_models
        # Read path: cache only; the row's own SWR refresh (cached_provider_model_ids) warms it.
        curated["ollama-cloud"] = fetch_ollama_cloud_models(cache_only=non_blocking)
    # LM Studio has no static catalog: probe its native endpoint live. Base URL precedence:
    # LM_BASE_URL > active config base_url (when current) > default. On auth rejection /
    # unreachable, fall back to the current model so the picker still shows something offline.
    # Left live even on the non-blocking path: it is a loopback endpoint with a 1.5s timeout, so it
    # cannot be the degraded remote provider this path must never wait on.
    is_current_lmstudio = current_provider.strip().lower() == "lmstudio"
    from hermes_cli.model_switch import _scoped_key_env
    lm_key, lm_env_base = _scoped_key_env("LM_API_KEY"), _scoped_key_env("LM_BASE_URL")
    if "lmstudio" not in curated and (lm_key or lm_env_base or is_current_lmstudio):
        from hermes_cli.models_local import fetch_lmstudio_models
        from hermes_cli.auth import AuthError
        lm_base = (
            lm_env_base
            or (current_base_url if is_current_lmstudio and current_base_url else None)
            or "http://127.0.0.1:1234/v1")
        asked = watch_catalog_requests()
        try:
            live = fetch_lmstudio_models(api_key=lm_key, base_url=lm_base, timeout=1.5)
        except AuthError:
            live = []
        if not live and is_current_lmstudio and current_model:
            live = [current_model]
        curated["lmstudio"] = _UnreachableModelList(live) if asked.get("reached") is False else live
    return curated


def list_authenticated_providers(
    current_provider: str = "", current_base_url: str = "", user_providers: dict | None = None,
    custom_providers: list | None = None, *, force_fresh_nous_tier: bool = False,
    max_models: int | None = None, current_model: str = "", refresh: bool = False,
    probe_custom_providers: bool = True, probe_current_custom_provider: bool = False,
    for_picker: bool = False, excluded_providers: list | None = None,
    non_blocking_catalogs: bool = False, fast_custom_probe: bool | None = None,
    incomplete_catalogs: set[str] | None = None, renew_logins: bool = True) -> list[dict]:
    """Detect which providers have credentials and list their curated (not full models.dev) models.

    An optional ``incomplete_catalogs`` collects slugs whose uncached membership is unknown
    without changing the picker payload.

    Returns dicts with ``slug`` (the --provider value), ``name``, ``is_current``,
    ``is_user_defined``, ``models`` (up to max_models), ``total_models``, ``source``
    ("built-in", "hermes", "canonical", "user-config", "model-config").
    With ``for_picker``, expired OAuth providers have ``reauth_required`` and no selectable
    models (otherwise omitted). ``reauth_email`` is present only for an email-labeled account.
    ``force_fresh_nous_tier`` bypasses the short Nous tier cache (account-sensitive flows only);
    ``refresh`` busts the model-id disk cache up front (explicit user action only);
    ``probe_custom_providers`` enables live ``/models`` discovery for saved custom endpoints (CLI
    true, GUI false); ``probe_current_custom_provider`` probes only the selected custom endpoint.
    ``non_blocking_catalogs`` is the GUI read path (``model.options``): provider catalogs come from
    the disk cache only and stale/missing ones warm in the background, so a degraded provider
    never stalls the picker (#114215). ``fast_custom_probe`` overrides the custom-endpoint
    discovery budget ``for_picker`` otherwise implies (1.5s vs 15s) — ``None`` keeps the
    historical coupling, ``False`` retains the full budget for callers that only want
    exhausted-pool visibility (#103843). ``renew_logins=False`` never renews an expired Nous login to
    learn its tier (a chat's bare ``/model``)."""

    from agent.models_dev import fetch_models_dev
    from hermes_cli.config import coerce_provider_id, stringify_provider_map

    non_blocking_catalogs = bool(non_blocking_catalogs)

    # Explicit refresh: drop every cached list so the calls below re-fetch live. A stale cache
    # can fall back to the curated static list when its live fetch fails, silently dropping
    # live-only models the user had seen.
    if refresh:
        non_blocking_catalogs = False  # an explicit refresh is allowed to block on live probes
        try:
            from hermes_cli.model_catalog import refresh_catalogs
            refresh_catalogs()
        except Exception:
            pass

    # YAML parses unquoted numeric names (`provider: 2070`) as int.
    # seen_slugs: set = set()  # lowercase-normalized to catch case variants (#9545)
    current_provider = coerce_provider_id(current_provider)
    current_base_url = str(current_base_url or "").strip()
    current_model = str(current_model or "").strip()
    user_providers = stringify_provider_map(user_providers)
    data = fetch_models_dev()

    # A single excluded entry like ``kimi-coding`` hides the provider under every key it surfaces
    # as (hermes_id / mdev_id / canonical slug).
    b = _PickerBuild(
        current_provider=current_provider, current_base_url=current_base_url, current_model=current_model,
        max_models=max_models, for_picker=for_picker, force_fresh_nous_tier=force_fresh_nous_tier,
        expired=expired_oauth_pools(),
        probe_custom_providers=probe_custom_providers, probe_current_custom_provider=probe_current_custom_provider,
        refresh=refresh, excluded={str(p).strip().lower() for p in (excluded_providers or []) if p},
        non_blocking_catalogs=non_blocking_catalogs, renew_logins=renew_logins, fast_custom_probe=fast_custom_probe,
        incomplete_catalogs=incomplete_catalogs,
        curated=_build_curated_lists(current_provider, current_base_url, current_model,
                                     non_blocking=non_blocking_catalogs))

    # Warm the disk cache in parallel before the serial section loops (otherwise 15-30s of live
    # round-trips on a cold cache). Skipped when refresh=True (serial path force-refreshes) and
    # for <=3 providers (serial is fast enough; avoids thread-pool overhead). The GUI read path
    # collects nothing either: every cache-only row read spawns its own deduped background refresh,
    # so no thread pool is joined and no probe can hold up the response.
    prefetch_slugs = ([] if (refresh or non_blocking_catalogs)
                      else _collect_authed_provider_slugs(data, b.curated, [*b.excluded, *b.expired]))
    if len(prefetch_slugs) > 3:
        try:
            _prefetch_provider_models_parallel(prefetch_slugs)
        except Exception:
            pass  # best-effort; serial path still works

    _lap_lmstudio_row(b, user_providers if isinstance(user_providers, dict) else {})
    _lap_builtin_rows(b, data, user_providers)
    _lap_overlay_rows(b, data, user_providers)
    _lap_canonical_rows(b)
    # Explicit refresh with many configured endpoints: the serial laps would otherwise make one
    # blocking HTTPS round-trip per endpoint group (#123793). Group both sections up front and
    # warm every probeable group's disk-cache row in one parallel pool; the laps then read warm.
    s3_groups = (_group_user_provider_entries(b, user_providers)
                 if user_providers and isinstance(user_providers, dict) else {})
    if refresh:
        try:
            _prefetch_user_provider_endpoints_parallel(
                b, list(s3_groups.values()),
                is_current=lambda grp: b.endpoint_is_current(
                    grp["slug"], {str(alias).lower() for alias in grp["aliases"]},
                    _norm_url(grp["api_url"])))
        except Exception:  # best-effort: the serial laps below still work
            logger.debug("user-provider endpoint prefetch failed", exc_info=True)
    if s3_groups:
        _lap_user_provider_rows(b, user_providers, ep_groups=s3_groups)
    _lap_bare_custom_row(b, custom_providers)
    s4_groups = (_group_custom_provider_entries(b, custom_providers)
                 if custom_providers and isinstance(custom_providers, list) else [])
    if s4_groups:
        if refresh:  # after section 3: its claimed slugs/pairs decide which rows are hidden
            try:
                s4_url_match_ok = sum(
                    1 for grp in s4_groups
                    if b.current_base_url_norm and _norm_url(grp["api_url"]) == b.current_base_url_norm) == 1
                _prefetch_user_provider_endpoints_parallel(
                    b, [grp for grp in s4_groups if not _s4_row_shadowed(b, grp)],
                    is_current=lambda grp: b.endpoint_is_current(
                        grp["slug"], {str(alias).lower() for alias in grp["aliases"]},
                        _norm_url(grp["api_url"]), url_match_ok=s4_url_match_ok))
            except Exception:  # best-effort: the serial lap below still works
                logger.debug("custom-provider endpoint prefetch failed", exc_info=True)
        _lap_custom_provider_rows(b, custom_providers, groups=s4_groups)

    return _finalize_picker_rows(b.results, user_providers, current_model, current_base_url)


def _finalize_picker_rows(results: list, user_providers, current_model: str, current_base_url: str = "") -> list:
    """Post-passes: drop ``providers.<name>.enabled: false`` rows, inject the current model, sort."""
    # The enabled post-filter covers built-in rows (sections 1-2) that bypass the per-section
    # gate; matched by slug and ``provider_id``.
    try:
        from hermes_cli.config import is_provider_enabled
        if isinstance(user_providers, dict):
            disabled = {
                str(name).strip().lower() for name, cfg in user_providers.items()
                if isinstance(cfg, dict) and not is_provider_enabled(cfg)}
            if disabled:
                results = [
                    r for r in results
                    if str(r.get("provider_id", "")).strip().lower() not in disabled
                    and str(r.get("slug", "")).strip().lower() not in disabled]
    except Exception:
        pass

    # A custom/uncurated model set via `/model <provider>/<name>` would be invisible in every
    # picker (main and MoA slot pickers read these rows); inject it at the front of the current
    # provider's row.
    if current_model:
        for row in results:
            if not row.get("is_current") or row.get("native_catalog_empty") or row.get("reauth_required"):
                continue
            models = row.get("models") or []
            if current_model not in models:
                from hermes_cli.model_retirement import model_retirement
                from hermes_cli.models import _model_requires_account_discovery

                # A retired saved model is not re-offered; a live catalog that lists it still does.
                # Judge the selected route: the session URL, the row's endpoint, or its named entry.
                named = user_providers.get(str(row.get("slug") or "")) if isinstance(user_providers, dict) else None
                route = current_base_url or str(row.get("api_url") or "") or (
                    _entry_base_url(named) if isinstance(named, dict) else "")
                if (_model_requires_account_discovery(row.get("slug"), current_model, route)
                        or model_retirement(str(row.get("slug") or ""), current_model)):
                    break
                row["models"] = [current_model, *models]
                row["total_models"] = row.get("total_models", len(models)) + 1
            break

    # Current provider first, then by model count descending
    results.sort(key=lambda r: (not r["is_current"], -r["total_models"]))
    return results


def _prepend_moa_picker_provider(providers: list[dict], current_provider: str = "") -> list[dict]:
    """Add the virtual MoA provider row used by interactive model pickers.

    ``list_authenticated_providers()`` only returns real/auth-backed providers; the CLI inventory
    adds MoA separately, so gateway pickers need the same virtual row here. Reuses the
    inventory's single row builder so the row shape stays defined in one place."""
    try:
        from hermes_cli.inventory import _moa_provider_row
        moa_row = _moa_provider_row(current_provider)
        if moa_row is None:
            return providers
        return [moa_row] + [p for p in providers if str(p.get("slug", "")).lower() != "moa"]
    except Exception:
        return providers


def _with_local_runtime_row(providers: list[dict], current_provider: str, current_base_url: str,
                            current_model: str, *, max_models: int | None = None,
                            excluded_providers: list | None = None) -> list[dict]:
    """The managed llama.cpp runtime's Local row, built by the same inventory helper the
    desktop/CLI payload uses (#152473); the row reads the current selection, honours
    ``excluded_providers`` and caps its models like every other row (``total_models`` stays full)."""
    from hermes_cli.inventory import ConfigContext, inject_local_runtime_row
    ctx = ConfigContext(current_provider=current_provider or "", current_model=current_model or "",
                        current_base_url=current_base_url or "", user_providers={}, custom_providers=[],
                        excluded_providers=list(excluded_providers or []))
    rows, local_row = inject_local_runtime_row(providers, ctx)
    if local_row is not None:
        local_row["models"] = _cap_models(list(local_row["models"]), max_models, str(local_row.get("slug") or ""))
    rows.sort(key=lambda r: not r.get("is_current"))  # stable: a current Local row leads, like the rest
    return rows


def list_picker_providers(
    current_provider: str = "", current_base_url: str = "", user_providers: dict | None = None,
    custom_providers: list | None = None, max_models: int | None = None, current_model: str = "",
    include_moa: bool = False, excluded_providers: list | None = None,
    non_blocking_catalogs: bool = False, probe_custom_providers: bool = True,
    probe_current_custom_provider: bool = False, renew_logins: bool = True) -> list[dict]:
    """Interactive-picker variant of :func:`list_authenticated_providers`.

    Drop empty rows except custom endpoints, where the user may supply models through config.
    ``non_blocking_catalogs`` makes every catalog read cache-only: provider catalogs warm in the
    background, OpenRouter's stale disk copy is served as-is; the ``probe_*`` flags are forwarded."""
    from hermes_cli.model_switch import list_authenticated_providers
    providers = list_authenticated_providers(
        current_provider=current_provider, current_base_url=current_base_url,
        user_providers=user_providers, custom_providers=custom_providers, max_models=max_models,
        current_model=current_model, for_picker=True, excluded_providers=excluded_providers,
        non_blocking_catalogs=non_blocking_catalogs, probe_custom_providers=probe_custom_providers,
        probe_current_custom_provider=probe_current_custom_provider, renew_logins=renew_logins)
    providers = _with_local_runtime_row(providers, current_provider, current_base_url, current_model,
                                        max_models=max_models, excluded_providers=excluded_providers)
    if include_moa:
        providers = _prepend_moa_picker_provider(providers, current_provider=current_provider)

    filtered: list[dict] = []
    for p in providers:
        is_custom_endpoint = bool(p.get("is_user_defined")) and bool(p.get("api_url"))
        if p.get("models") or is_custom_endpoint:
            filtered.append(p)
    from hermes_cli.models_validate import drop_unofferable_model_ids

    drop_unofferable_model_ids(filtered)
    _attach_window_model_notes(filtered)
    return filtered


def _attach_window_model_notes(providers: list[dict]) -> None:
    """Nous on a usage-window plan, for the messaging pickers (same words as the CLI/TUI/desktop pickers):
    ``model_labels`` {id: "3×" | "0.4×" | "<0.1×" | "Free"} (the gateway's multiplier as sent; plan shape, any-age
    snapshot; rows without one carry no chip), and
    from a fresh snapshot only (a stale percent would mislabel it) ``plan_line`` (the limit line: "Weekly
    limit reached · resets in 21h · paid models now use your credits (pay as you go)").
    Every field is omitted when empty and for any account not on a window plan. Never raises."""
    try:
        nous = next((p for p in providers if str(p.get("slug", "")).lower() == "nous"), None)
        if nous is None:
            return
        from hermes_cli.model_picker_usage import nous_picker_usage, usage_chip_label
        fresh = nous_picker_usage()
        usage = fresh or nous_picker_usage(any_age=True)
        if usage is None:
            return
        from agent.plan_limits import cached_pricing
        pricing = cached_pricing()  # this profile's catalog only (cache-only, no credential refresh)
        models = [str(m) for m in nous.get("models", [])]
        # Subscription-billed rows carry no chip (usage_chip_label).
        labels = {m: label for m in models if (label := usage_chip_label(m, pricing))}
        if labels:
            nous["model_labels"] = labels
        if fresh is None:
            return
        line = usage.limit_line()
        if line:
            nous["plan_line"] = line
    except Exception:
        logger.debug("window model notes failed", exc_info=True)


def _saved_entry_on_other_origin(name: str, base_url: str) -> bool:
    """True when the saved ``providers.<name>`` points at another origin than *base_url*."""
    from hermes_cli.config import load_config
    from hermes_cli.config_providers import ENDPOINT_ADDRESS_FIELDS

    saved = (load_config().get("providers") or {}).get(name)
    if not isinstance(saved, dict):
        return False
    old_urls = (str(saved.get(field) or "").strip() for field in ENDPOINT_ADDRESS_FIELDS)
    return any(url and not same_base_url_origin(url, base_url) for url in old_urls)


def _extra_headers_from_config(entry: Any) -> dict[str, str]:
    if not isinstance(entry, dict):
        return {}
    from hermes_cli.config import normalize_extra_headers
    return normalize_extra_headers(entry.get("extra_headers"))


def user_alias_table(cfg: Any, reserved: Any = ()) -> dict[str, tuple[str, Any]]:
    """``{lowercased name: (section, raw entry)}`` for the user's direct aliases, in the ONE precedence
    every reader uses (``model_switch._load_direct_aliases`` for the live pick, ``alias_credential_on_disk``
    for persistence): a ``model_aliases`` entry with a ``model`` overrides a *reserved* (built-in) name and
    a case-variant spelling listed before it; a ``model.aliases`` entry fills only a name nothing claimed
    yet, its first spelling winning. ``section`` is ``"model_aliases"`` or ``"model.aliases"``."""
    table: dict[str, tuple[str, Any]] = {}
    if not isinstance(cfg, dict):
        return table
    top = cfg.get("model_aliases")
    for name, entry in (top.items() if isinstance(top, dict) else ()):
        if isinstance(entry, dict) and entry.get("model", ""):
            table[str(name).strip().lower()] = ("model_aliases", entry)
    model_cfg = cfg.get("model")
    nested = model_cfg.get("aliases") if isinstance(model_cfg, dict) else None
    for name, value in (nested.items() if isinstance(nested, dict) else ()):
        key = str(name).strip().lower()
        if key and key not in table and key not in reserved and (
                (isinstance(value, dict) and str(value.get("model") or "").strip())
                or (isinstance(value, str) and value.strip())):
            table[key] = ("model.aliases", value)
    return table


def _default_alias(config: Any) -> Optional[tuple]:
    """``(config path, alias, own route)`` of the alias *config*'s own default model names, else None. *own route*:
    it brings an endpoint or another provider, so nothing bound to the configured one goes with it."""
    from hermes_cli.model_switch import _load_direct_aliases
    model = config.get("model") if isinstance(config, dict) else None
    block: dict[str, Any] = model if isinstance(model, dict) else {"default": model}
    name = str(block.get("default") or block.get("model") or "").strip().lower()
    if (found := user_alias_table(config).get(name)) is None:
        return None
    section = tuple(found[0].split("."))
    entries: dict[str, Any] = config["model_aliases"] if section == ("model_aliases",) else block["aliases"]
    alias = _load_direct_aliases(config)[name]
    return ((*section, next(key for key, entry in entries.items() if entry is found[1])), alias,
            bool(alias.base_url) or alias.provider.lower() != str(block.get("provider") or "").strip().lower())


def default_alias_request(config: Any) -> Optional[dict[str, Any]]:
    """``resolve_runtime_provider`` kwargs of the alias *config*'s default model names: its own model, endpoint and
    key, as CLI startup sends them. None when the default is no alias: it resolves as it always did."""
    if (found := _default_alias(config)) is None:
        return None
    _path, alias, own_route = found
    from hermes_cli.model_switch import direct_alias_runtime_request
    provider, key = direct_alias_runtime_request(alias)
    return {"requested": provider if own_route else None, "target_model": alias.model,
            "explicit_base_url": alias.base_url or None, "explicit_api_key": key}


def is_default_alias_model(config: Any, model: Any) -> bool:
    """Whether *model*, stored with no route of its own, is what *config*'s default alias runs: usage accounting
    writes the alias's model on a chat that never picked one."""
    return bool(model) and (default_alias_request(config) or {}).get("target_model") == model


def expand_default_alias(config: dict) -> dict:
    """*config* with a default model that names an alias replaced by that alias's route, in the ``model:`` shape a
    ``/model <alias>`` pick commits (its key as a ``key_env`` / ``api_key_from`` pointer); else *config* itself."""
    if (found := _default_alias(config)) is None:
        return config
    from hermes_cli.route_identity import ENDPOINT_CREDENTIAL_KEYS, ENDPOINT_KEY_POINTER_KEYS
    path, alias, own_route = found
    model = config["model"] if isinstance(config["model"], dict) else {}
    block = {k: v for k, v in model.items() if k != "model"}
    entry = config["model_aliases"][path[-1]] if len(path) == 2 else model["aliases"][path[-1]]
    literal = isinstance(entry, dict) and "api_key" in entry
    if own_route or literal or alias.key_env:
        for key in (*ENDPOINT_CREDENTIAL_KEYS, *ENDPOINT_KEY_POINTER_KEYS):
            block.pop(key, None)
        if alias.key_env:
            block["key_env"] = alias.key_env
        if literal:
            block["api_key_from"] = [*path, "api_key"]
    if own_route:
        block.pop("base_url", None)
        block.pop("api_mode", None)
        block["provider"] = "custom" if alias.base_url else alias.provider  # as direct_alias_runtime_request
        if alias.base_url:
            block["base_url"] = alias.base_url
    return {**config, "model": {**block, "default": alias.model}}


def named_alias_needs_custom_route(target: str, base_url: str, credential: dict[str, str]) -> bool:
    """Keep a matching named route: bare ``custom`` may itself name an unrelated entry."""
    from hermes_cli.config import read_user_config_raw
    from hermes_cli.profile_model_seed import _routing_view
    from hermes_cli.route_identity import normalize_route_base_url
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider

    # Expand routing fields only: compare the runtime's normalized endpoint and stripped
    # references, not today's credential values, which can rotate independently.
    view = _routing_view(read_user_config_raw())
    entry = _get_named_custom_provider(target, config=view, resolve_credentials=False)
    if not entry:
        return False
    url = normalize_route_base_url(entry["base_url"])
    # A key_cmd outranks key_env at launch, so the alias's reference never matches it.
    fields = {k: entry[k] for k in ("api_key", "key_env", "key_cmd") if entry.get(k)}
    return url != normalize_route_base_url(base_url) or fields != credential


def alias_route_provider(target: str, user_providers: Any) -> str:
    """The provider a URL-bearing alias pick that brings its OWN key persists under.

    A named ``providers:`` / ``custom_providers:`` route authenticates with that entry's credential
    (``runtime_provider_custom.main_endpoint_key_for``: ``model.key_env`` never applies there), so an
    alias landing on ``custom:<entry>`` — or naming one — at a shared URL would run on the alias key and
    relaunch on the entry's account. Such an alias is the bare ``custom`` route at its own URL; a label
    that is no configured entry (``custom``, ``ollama``, ``vllm``, …) stays as it is. ``user_providers``
    None reads the active profile's raw ``providers:``."""
    from hermes_cli.config import read_user_config_raw
    from hermes_cli.config_providers import find_provider_entry
    clean = str(target or "").strip()
    if clean.lower().startswith("custom:"):
        return "custom"
    if clean.lower() in {"custom", "local"}:
        return clean
    providers = read_user_config_raw().get("providers") if user_providers is None else user_providers
    return "custom" if find_provider_entry(providers, clean)[1] is not None else clean


def alias_credential_on_disk(raw_cfg: Any, result: Any) -> dict[str, str]:
    """``{"api_key": ...}`` or ``{"key_env": ...}`` from the picked user alias's on-disk entry.

    A URL-bearing alias session authenticates with the alias's own credential; persisting the route
    without it makes the next launch resolve that endpoint with no key. Only when the persisted
    ``base_url`` IS the alias's endpoint: an alias without one keeps the session's original host,
    and its secret must never be persisted against that foreign endpoint. Read from the raw file,
    never from the loaded alias, whose ``api_key: "${VAR}"`` is already expanded — persisting that
    would write the secret itself. Same lookup and precedence as ``model_switch._load_direct_aliases`` /
    ``direct_alias_api_key``. ``raw_cfg`` None reads the active profile's raw file."""
    from hermes_cli.config import _expand_env_vars, read_user_config_raw
    from hermes_cli.model_switch import _BUILTIN_DIRECT_ALIASES, _clean
    from hermes_cli.route_identity import normalize_route_base_url
    raw_cfg = read_user_config_raw() if raw_cfg is None else raw_cfg
    name = _clean(getattr(result, "resolved_via_alias", "")).lower()
    # user_alias_table: the live loader's precedence, so a case-variant spelling cannot swap the key.
    _section, entry = user_alias_table(raw_cfg, _BUILTIN_DIRECT_ALIASES).get(name, ("", None)) if name else ("", None)
    if not isinstance(entry, dict):
        return {}
    # The switch matched the loaded (env-expanded) alias; compare that endpoint, copy the raw key field.
    alias_url = normalize_route_base_url(_expand_env_vars(_clean(entry.get("base_url"))))
    if not alias_url or alias_url != normalize_route_base_url(result.base_url):
        return {}
    field = next((f for f in ("api_key", "key_env") if _clean(entry.get(f))), None)
    return {field: _clean(entry[field])} if field else {}
