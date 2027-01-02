"""Provider/model inventory — shared substrate for the dashboard ``/api/model/options``, the TUI
``model.options``/``model.save_key`` RPC handlers, and the interactive picker."""

from __future__ import annotations

import copy
import json
import logging
import os
import time
from contextlib import nullcontext
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from threading import Lock, Thread, current_thread
from typing import Any, Optional
from datetime import UTC

from agent.allowance.route import SessionUsageRoute
from hermes_cli.model_data_policy_guard import data_training_warning

_pricing_prewarm_lock = Lock()
_pricing_prewarm_threads: dict[tuple[str, tuple[tuple[str, str], ...]], Thread] = {}
_MODEL_OPTIONS_CACHE: dict[tuple[Any, ...], tuple[float, dict]] = {}
_MODEL_OPTIONS_CACHE_LOCK = Lock()
_MODEL_OPTIONS_CACHE_TTL_S = 120.0


@dataclass(frozen=True)
class ConfigContext:
    """Disk-config snapshot (``load_picker_context()``); the TUI overlays live agent state via
    ``with_overrides()``."""

    current_provider: str
    current_model: str
    current_base_url: str
    user_providers: dict = field(repr=False)
    custom_providers: list = field(repr=False)
    excluded_providers: Optional[list] = None
    session_route: Optional[SessionUsageRoute] = field(default=None, repr=False)
    serving_fallback: tuple[str, str] | None = None

    def allow_nous_plan(self) -> bool:
        route = self.session_route
        return (route is None or route.proven()
                or not _row_follows_session_route("nous", route, self.current_provider, 1))

    def with_overrides(
        self, *, current_provider: Optional[str] = None, current_model: Optional[str] = None,
        current_base_url: Optional[str] = None,
    ) -> ConfigContext:
        """Copy with TRUTHY overrides applied: the TUI reads agent attributes that may be empty strings
        before an agent is spawned — empties must not clobber the disk-config values."""
        overrides = (("current_provider", current_provider), ("current_model", current_model),
                     ("current_base_url", current_base_url))
        kw = {k: v for k, v in overrides if v}
        return replace(self, **kw) if kw else self


def load_picker_context(*, config: dict | None = None) -> ConfigContext:
    """Build the picker context from the supplied profile snapshot, or load it from disk."""
    from hermes_cli.config import (
        coerce_provider_id, get_compatible_custom_providers, load_config, stringify_provider_map,
    )
    cfg = load_config() if config is None else config
    model_cfg = cfg.get("model", {})
    if isinstance(model_cfg, dict):
        # YAML parses unquoted scalars as int (`provider: 2070`); keep strings so picker/options
        # paths never call `.strip()` on an int.
        current_model = str(model_cfg.get("default", model_cfg.get("name", "")) or "")
        current_provider = coerce_provider_id(model_cfg.get("provider", ""))
        current_base_url = str(model_cfg.get("base_url", "") or "")
    else:  # config.model can be a bare string in older configs
        current_model, current_provider, current_base_url = (str(model_cfg) if model_cfg else ""), "", ""
    excluded = cfg.get("model_catalog", {}).get("excluded_providers") or []
    return ConfigContext(
        current_provider=current_provider, current_model=current_model, current_base_url=current_base_url,
        user_providers=stringify_provider_map(cfg.get("providers")),
        custom_providers=get_compatible_custom_providers(cfg),
        excluded_providers=excluded if isinstance(excluded, list) else [],
    )


def _picker_provider(provider, base_url, model, requested, config_provider):
    if str(provider or "").strip().lower() != "custom":
        return provider
    from hermes_cli.runtime_provider import canonical_custom_identity
    return canonical_custom_identity(
        base_url=base_url or None, config_provider=config_provider, model=model or None, requested=requested) or provider


def session_picker_context(agent, *, policy=None, fallback_model=None, session_requested=False) -> ConfigContext:
    """Build a picker under the caller's profile scope. Only a retained agent proves a live login.

    A frozen policy can name a cold session's selected model, but it is not a credential. Never
    pair a partial live route with the profile's configured endpoint or grant for a usage read.
    """
    ctx = load_picker_context()
    live_provider = getattr(agent, "provider", None)
    live_url = getattr(agent, "base_url", None)
    provider = live_provider or getattr(policy, "provider", None)
    base_url = live_url or getattr(policy, "base_url", None)
    model = getattr(agent, "model", None) or getattr(policy, "model", None) or fallback_model
    configured = ctx.current_provider
    provider = _picker_provider(provider, base_url, model, getattr(agent, "requested_provider", None), configured)
    ctx = ctx.with_overrides(current_provider=provider, current_model=model, current_base_url=base_url)
    if agent is None and not session_requested:
        return ctx
    client_kwargs = getattr(agent, "_client_kwargs", None) or {}
    route = SessionUsageRoute.capture(
        provider if live_provider else "", live_url, getattr(agent, "api_key", None),
        default_query=client_kwargs.get("default_query") if isinstance(client_kwargs, dict) else True)
    # A turn-scoped provider fallback served the last request, but the picker should
    # still check the user's selection. Keep usage bound to the live route above.
    if live_provider and getattr(agent, "_provider_fallback_active", False) is True:
        primary = getattr(agent, "_primary_runtime", None)
        if isinstance(primary, dict) and primary.get("model") and primary.get("provider"):
            url = primary.get("base_url") or ""
            picked = _picker_provider(primary["provider"], url, primary["model"],
                                      primary.get("requested_provider"), configured)
            return replace(ctx, current_model=primary["model"], current_provider=picked, current_base_url=url,
                           session_route=route, serving_fallback=(ctx.current_model, ctx.current_provider))
    return replace(ctx, session_route=route)


def _slug(row: dict) -> str:
    return str(row.get("slug") or "").strip().lower()


def _without_slug(rows: list[dict], slug: str) -> list[dict]:
    return [r for r in rows if _slug(r) != slug]


# ─── Public: payload builder ────────────────────────────────────────────


def build_models_payload(
    ctx: ConfigContext, *, explicit_only: bool = False, include_unconfigured: bool = False,
    picker_hints: bool = False, canonical_order: bool = False, pricing: bool = False,
    pricing_cache_only: bool = False,
    capabilities: bool = False, featured: bool = False, force_fresh_nous_tier: bool = False,
    refresh: bool = False, probe_custom_providers: bool = True, probe_current_custom_provider: bool = False,
    for_picker: bool = False, max_models: int | None = None, non_blocking_catalogs: bool = False,
    fast_custom_probe: bool | None = None, strip_aggregator_overlaps: bool = True,
    incomplete_catalogs: set[str] | None = None,
) -> dict:
    """Build the ``{providers, model, provider}`` shape every consumer needs. ``explicit_only`` keeps
    only providers the user explicitly configured — hides ambient/auto-seeded credentials from
    desktop chat pickers. ``pricing_cache_only``: with ``pricing``, use only values already resident
    in process caches (normal picker opens, while a background worker warms cold endpoints).
    ``non_blocking_catalogs``: provider catalogs come from the disk cache only — a degraded provider
    cannot stall the response (GUI picker opens). ``fast_custom_probe`` overrides the
    custom-endpoint discovery budget ``for_picker`` otherwise implies (1.5s vs 15s) — ``None`` keeps
    the coupling, ``False`` retains the full budget (#103843)."""
    from hermes_cli.model_switch import list_authenticated_providers

    rows = list_authenticated_providers(
        current_provider=ctx.current_provider, current_base_url=ctx.current_base_url,
        current_model=ctx.current_model, user_providers=ctx.user_providers,
        custom_providers=ctx.custom_providers, force_fresh_nous_tier=force_fresh_nous_tier,
        max_models=max_models, refresh=refresh, probe_custom_providers=probe_custom_providers,
        probe_current_custom_provider=probe_current_custom_provider, for_picker=for_picker,
        excluded_providers=ctx.excluded_providers or [],
        non_blocking_catalogs=non_blocking_catalogs, fast_custom_probe=fast_custom_probe,
        **({"incomplete_catalogs": incomplete_catalogs} if incomplete_catalogs is not None else {}),  # ty: ignore[invalid-argument-type]
    )

    rows, local_row = inject_local_runtime_row(rows, ctx)

    moa_row = _moa_provider_row(ctx.current_provider)
    if moa_row is not None:
        rows = [moa_row] + _without_slug(rows, "moa")

    if explicit_only:
        rows = _filter_explicit_provider_rows(rows, ctx)
        # If the current provider lost its credential, list_authenticated_providers() omits it; keep
        # that one row so the UI shows the saved selection + a re-auth affordance instead of appearing
        # to jump providers. Exception: a "custom" current on the managed local server is already
        # represented by the Local row — the skeleton would resurrect the duplicate removed above.
        _local_owns_current = bool(local_row and local_row.get("is_current")
                                   and (ctx.current_provider or "").lower() == "custom")
        if not _local_owns_current:
            rows = list(rows) + _append_unconfigured_rows(rows, ctx, current_only=True)

    # A local proxy serving a model also in an aggregator's catalog would show under both, and picking
    # the aggregator row silently breaks the call — aggregators only list models no specific provider has.
    if strip_aggregator_overlaps:  # Only for display; route selection needs to see every match.
        _strip_aggregator_overlaps(rows)

    if include_unconfigured:
        rows = list(rows) + _without_slug(_append_unconfigured_rows(rows, ctx), "moa")
    if picker_hints:
        _apply_picker_hints(rows)
    if canonical_order:
        rows = _reorder_canonical(rows)
    if pricing:
        _apply_pricing(rows, force_fresh_nous_tier=force_fresh_nous_tier, cached_only=pricing_cache_only,
                       allow_nous_plan=ctx.allow_nous_plan())
    # Both metadata decorators consult ``model_overrides``.  Snapshot the
    # read-only config once for this payload rather than letting each model
    # lookup reopen config.yaml through models_dev._cfg_get().
    metadata_config = None
    if capabilities or featured:
        try:
            from hermes_cli.config import load_config_readonly

            metadata_config = load_config_readonly()
        except Exception:
            metadata_config = None
    if capabilities:
        _apply_capabilities(rows, metadata_config=metadata_config)
    if featured:
        _apply_featured(rows, metadata_config=metadata_config)
    _apply_row_aliases(rows)
    from hermes_cli.models_validate import drop_unofferable_model_ids

    drop_unofferable_model_ids(rows)
    if picker_hints:
        _apply_selection_warnings(rows)

    return {"providers": rows, "model": ctx.current_model, "provider": ctx.current_provider}


def _apply_selection_warnings(rows: list[dict]) -> None:
    """Add ``selection_warnings`` (offered model -> confirm text) to rows with a model that trains on user data.
    A pick for a new chat has no session whose switch could ask (session.create applies it unasked), so the
    picker gets the text with the final list. Only the data-policy rule: it needs no pricing lookup."""
    for row in rows:
        warnings = {model: warning.message for model in row.get("models") or []
                    if (warning := data_training_warning(model, provider=row["slug"]))}
        if warnings:
            row["selection_warnings"] = warnings


def _strip_aggregator_overlaps(rows: list[dict]) -> None:
    """Drop models from TRUE routing aggregators (OpenRouter, custom:* proxies) that a user-defined
    provider also serves. The is_user_defined guard matters: is_routing_aggregator() is True for every
    custom:* slug, so without it the dedup would empty a user's own custom row. Flat-namespace
    resellers (opencode-go/zen) serve every model first-party and keep shared names."""
    try:
        from hermes_cli.providers import is_routing_aggregator
    except Exception:
        return

    builtin_aggregators = {
        _slug(row) for row in rows
        if not row.get("is_user_defined") and is_routing_aggregator(_slug(row))
    }

    def _duplicates_builtin_aggregator(row: dict) -> bool:
        # A user row that IS the same upstream as a built-in aggregator (registered OpenRouter via
        # Settings → Providers, or a ``custom:openrouter`` slug) is that aggregator's twin, not a
        # rival: its catalog is a superset of the built-in row's, so counting it empties the
        # built-in row (openrouter → total=0 beside a live custom:openrouter row).
        row_slug = _slug(row)
        slug_suffix = (
            row_slug.split(":", 1)[1] if row_slug.startswith("custom:") else ""
        )
        if slug_suffix and slug_suffix in builtin_aggregators:
            return True
        from agent.model_metadata import _infer_provider_from_url

        inferred = _infer_provider_from_url(str(row.get("api_url") or ""))
        return inferred is not None and inferred in builtin_aggregators

    user_models: set[str] = set()
    for row in rows:
        if row.get("is_user_defined"):
            if builtin_aggregators and _duplicates_builtin_aggregator(row):
                continue  # the twin IS that aggregator; it must not retro-strip it
            user_models.update(m.lower() for m in (row.get("models") or []))
    if not user_models:
        return
    for row in rows:
        if row.get("is_user_defined") or not is_routing_aggregator(row.get("slug", "")):
            continue
        # Only strip overlaps from TRUE routing aggregators (OpenRouter, custom:* proxies). Flat-namespace
        # resellers (opencode-go / opencode-zen) serve every listed model as a first-party model, so their
        # rows must keep models that a user's proxy happens to share a name with — otherwise a subscription
        # provider's own catalog (minimax-m3, glm-5, deepseek-v4-flash, ...) is silently gutted in the
        # picker. (#47077)
        original = row.get("models") or []
        filtered = [m for m in original if m.lower() not in user_models]
        if len(filtered) < len(original):
            row["models"] = filtered
            row["total_models"] = len(filtered)


def _model_options_cache_signature() -> tuple[Any, ...]:
    """Cheap on-disk signature of the model-picker inputs; a change starts a fresh entry."""
    from hermes_constants import get_hermes_home
    home = str(get_hermes_home())
    parts: list[Any] = [home]
    for rel in ("config.yaml", ".env", "auth.json", "plugins/.install-metadata.json"):
        try:
            st = os.stat(os.path.join(home, rel))
            parts.append((rel, st.st_mtime_ns, st.st_size))
        except OSError:
            parts.append((rel, None, None))
    try:
        plugin_dir = os.path.join(home, "plugins")
        entries = []
        for item in sorted(os.scandir(plugin_dir), key=lambda e: e.name):
            try:
                st = item.stat()
                entries.append((item.name, st.st_mtime_ns))
            except OSError:
                entries.append((item.name, None))
        parts.append(tuple(entries))
    except OSError:
        parts.append(())
    return tuple(parts)


def _model_options_cache_key(ctx: ConfigContext, *, explicit_only: bool, include_unconfigured: bool) -> tuple[Any, ...]:
    route = ctx.session_route
    route_sig = None
    if route is not None:
        route_sig = (getattr(route, "provider", None), getattr(route, "base_url", None))
    try:
        user_providers = json.dumps(ctx.user_providers or {}, sort_keys=True, default=str)
        custom_providers = json.dumps(ctx.custom_providers or [], sort_keys=True, default=str)
    except (TypeError, ValueError):
        user_providers = repr(ctx.user_providers)
        custom_providers = repr(ctx.custom_providers)
    return (
        _model_options_cache_signature(), ctx.current_provider, ctx.current_model, ctx.current_base_url,
        user_providers, custom_providers, tuple(ctx.excluded_providers or ()), route_sig,
        ctx.serving_fallback, explicit_only, include_unconfigured,
    )


def build_model_options_payload(
    ctx: ConfigContext, *, explicit_only: bool = False, include_unconfigured: bool = False,
    refresh: bool = False, picker_usage: bool = False,
) -> dict:
    """Shared API-server/dashboard/TUI payload. Normal open probes only the current custom provider so
    offline saved endpoints don't block the picker; explicit refresh probes all and busts the cache.

    A normal open (``refresh=False``) is a READ path: provider catalogs come from the disk cache
    only and stale/missing ones warm in the background, so a degraded provider (hanging endpoint,
    failed auth probe) delays neither the other providers' rows nor the response (#114215).

    ``for_picker=True`` keeps providers whose credential pool is entirely rate-limited visible:
    these are human-facing pickers, and hiding a temporarily exhausted pool makes providers vanish
    mid-session even though another model under the same provider may still work (same contract
    as ``/model`` and the aux pickers, #66584 / #66624). Visibility only: ``fast_custom_probe=False``
    keeps the live probe of the current custom endpoint on its full discovery budget
    (CUSTOM_ENDPOINT_PROBE_TIMEOUT).

    ``picker_usage=True`` is the open picker's separate usage read for ``fetch_mode: on_demand``
    providers only; it builds no catalog."""
    if picker_usage:
        from hermes_cli.model_picker_usage import on_demand_usage_payload
        route = ctx.session_route
        return on_demand_usage_payload(
            skip=lambda slug: route is not None and _row_follows_session_route(slug, route, ctx.current_provider, 1))
    refresh = bool(refresh)
    cache_key = _model_options_cache_key(ctx, explicit_only=bool(explicit_only),
                                          include_unconfigured=bool(include_unconfigured))
    now = time.monotonic()
    if not refresh:
        with _MODEL_OPTIONS_CACHE_LOCK:
            entry = _MODEL_OPTIONS_CACHE.get(cache_key)
        if entry is not None and entry[0] > now:
            return copy.deepcopy(entry[1])
    from hermes_cli.auth_zai_kimi import deferred_zai_probe
    # Resolving a provider's credentials can probe its endpoint; a normal open never waits on that.
    with nullcontext() if refresh else deferred_zai_probe():
        payload = build_models_payload(
            ctx, explicit_only=bool(explicit_only), include_unconfigured=bool(include_unconfigured),
            picker_hints=True, canonical_order=True, pricing=True, pricing_cache_only=not refresh,
            capabilities=True, featured=True, for_picker=True, fast_custom_probe=False,
            refresh=refresh, probe_custom_providers=refresh, probe_current_custom_provider=not refresh,
            non_blocking_catalogs=not refresh,
        )
        _apply_limits(payload["providers"])
        _apply_usage(payload["providers"], context=ctx)
    if ctx.serving_fallback:
        model, provider = ctx.serving_fallback
        payload["serving_fallback"] = {"model": model, "provider": provider}
    if not refresh:
        warm_rows = payload["providers"]
        if not ctx.allow_nous_plan():
            warm_rows = [row for row in warm_rows if row.get("slug") != "nous"]
        _prewarm_pricing_async(warm_rows, current_provider=ctx.current_provider,
                               current_base_url=ctx.current_base_url)
    with _MODEL_OPTIONS_CACHE_LOCK:
        if len(_MODEL_OPTIONS_CACHE) > 64:
            cutoff = time.monotonic()
            for stale in [k for k, v in _MODEL_OPTIONS_CACHE.items() if v[0] <= cutoff]:
                _MODEL_OPTIONS_CACHE.pop(stale, None)
        _MODEL_OPTIONS_CACHE[cache_key] = (now + _MODEL_OPTIONS_CACHE_TTL_S, copy.deepcopy(payload))
    return payload


def warm_model_options_cache() -> None:
    """Populate the shared picker cache after gateway startup so the first open is instant."""
    try:
        ctx = load_picker_context()
    except Exception:
        logging.getLogger(__name__).debug("model options prewarm context failed", exc_info=True)
        return
    for kwargs in ({}, {"explicit_only": True}):
        try:
            build_model_options_payload(ctx, **kwargs)
        except Exception:
            logging.getLogger(__name__).debug("model options prewarm failed", exc_info=True)


def _apply_limits(rows: list[dict]) -> None:
    """Attach ``limit`` to rows whose credential pool is rate-limited, so a picker can say why and until
    when instead of the row just looking broken. Only providers with a persisted pool are read (no
    seeding), and a pool that fails to load says nothing rather than failing the whole catalog."""
    import logging
    from datetime import datetime, timezone

    from agent.credential_pool import load_pool
    from hermes_cli.auth import read_credential_pool

    def iso(epoch: float) -> str:
        return datetime.fromtimestamp(epoch, UTC).isoformat()

    pooled = {slug for slug, entries in read_credential_pool().items() if entries}
    for row in rows:
        slug = str(row.get("slug") or "")
        # Window plans say their limits in plan_usage (gauges + limit line); a credential cooldown chip
        # beside them would show a second, unrelated reset time.
        if slug not in pooled or row.get("is_user_defined") or row.get("plan_usage"):
            continue
        try:
            state = load_pool(slug).limit_state(row.get("models") or [])
        except Exception:  # an unreadable pool must not fail the whole catalog
            logging.getLogger(__name__).debug("Pool limit read failed for %s", slug, exc_info=True)
            continue
        if state is None:
            continue
        if state["scope"] == "account":
            row["limit"] = {"scope": "account", "resets_at": iso(state["resets_at"])}
        else:
            row["limit"] = {"scope": "models", "models": {m: iso(at) for m, at in state["models"].items()}}


def _session_usage(row: dict, route: SessionUsageRoute, requests: list[dict]) -> None:
    """Never fall back to a profile login when the session's route is missing or unsupported."""
    from agent.account_usage_cache import _token_identity, cached_account_usage, last_known_account_usage, snapshot_is_stale
    from hermes_cli.model_picker_usage import wire_last_known, wire_usage_windows

    if not route.proven():
        row.pop("usage", None)
        row.pop("plan_usage", None)
        return
    if route.provider == "nous":
        return  # _apply_pricing already attached the verified Portal plan.
    row.pop("usage", None)
    row.pop("plan_usage", None)
    slug = route.provider
    slot = {"identity_id": _token_identity(slug, route.credential), "base_url": route.base_url}
    requests.append({"provider": slug, "api_key": route.credential, **slot})
    snapshot = cached_account_usage(slug, session=True, **slot)
    known = wire_last_known(last_known_account_usage(slug, snapshot, **slot))
    if known:
        row["usage"] = {"windows": [], "last_known": known}
    elif snapshot and not snapshot_is_stale(snapshot):
        row["usage"] = {"windows": wire_usage_windows(snapshot)}
    else:
        row["usage_pending"] = True


def _row_follows_session_route(slug: str, route: SessionUsageRoute, current_provider: str, pool_size: int) -> bool:
    """Whether the chat's own route decides this row's usage, instead of the signed-in logins.

    A pool reads each account under its own credential, so only a route that could be proven and
    failed (a mirror, a revoked key) hides it. A cold chat has no live route: its own provider's
    single login stays unclaimed, every other row is unaffected. Plugin routes are never provable."""
    if not route.provider:
        return pool_size < 2 and slug == str(current_provider or "").strip().lower()
    return route.provider == slug and route.provable() and (pool_size < 2 or not route.proven())


def _apply_usage(rows: list[dict], *, context: Optional[ConfigContext] = None) -> None:
    """Attach ``usage`` (subscription windows: % spent + reset) to signed-in rows that can report it,
    from the cache only, and ask for a background refresh, so the picker never waits on a usage API
    and a chip can warn before the wall instead of at it.

    Single-account providers keep the legacy gauge (``usage.windows``). A provider with a
    MULTI-ENTRY credential pool reports ``usage.accounts`` instead — one row per account, each with
    its own windows/state/resets_at — because one account's quota says nothing about its siblings;
    a provider-wide percentage there would be a fabricated average. A snapshot older than the
    staleness bound renders ``unknown``/``unavailable``, never a confident stale gauge. Nothing here
    mutates the pool or disables routing: telemetry never benches a credential.

    A provider whose ``account_usage_policy()`` says ``fetch_mode: on_demand`` is never fetched or
    refreshed here: its single-account row gets ``usage.on_demand`` plus its display config, and the
    open picker reads it separately (``picker_usage``)."""
    from agent.account_usage import declared_account_usage_policy
    from agent.account_usage_cache import (
        account_usage_refresh_failed, cached_account_usage, has_account_usage,
        last_known_account_usage, refresh_account_usage_async, refresh_account_usage_entries_async,
        snapshot_is_stale,
    )
    from hermes_cli.auth import read_credential_pool
    from hermes_cli.model_picker_usage import (
        persistent_background_usage, usage_display_config, wire_last_known, wire_usage_windows as _wire_windows,
    )

    def _account_resets_at(snapshot, live_cooldown_until: float | None) -> str | None:
        """A quota-exhausted account recovers at the LATEST of its exhausted account-scoped
        windows (all of them must reopen before the account is whole again); a live
        credential-wide cooldown wins when later. Model-scoped windows never reset an account.
        Unknown stays None — the frontend renders its own advisory (e.g. the earliest sibling)."""
        resets: list[str] = []
        if live_cooldown_until:
            resets.append(_iso_from_epoch(live_cooldown_until))
        for window in (snapshot.windows if snapshot else ()):
            if window.scope != "account" or window.used_percent is None or window.reset_at is None:
                continue
            if float(window.used_percent) >= _EXHAUSTED_WINDOW_PERCENT:
                resets.append(window.reset_at.isoformat())
        return max(resets) if resets else None

    wanted: list[str] = []
    entry_requests: list[dict] = []
    pooled_sizes = {slug: len(entries) for slug, entries in read_credential_pool().items() if entries}
    for row in rows:
        slug = str(row.get("slug") or "")
        if not slug or row.get("is_user_defined"):
            continue
        route = context.session_route if context else None
        if context and route and _row_follows_session_route(
                slug, route, context.current_provider, pooled_sizes.get(slug, 0)):
            _session_usage(row, route, entry_requests)
            continue
        if row.get("authenticated") is False:
            continue
        if slug == "anthropic" and context and context.current_provider == slug:
            from agent.anthropic_credentials import is_native_anthropic_host
            if not is_native_anthropic_host(context.current_base_url):
                continue
        supports_usage = has_account_usage(slug)
        policy = declared_account_usage_policy(slug) if supports_usage else None
        if policy and policy["fetch_mode"] == "on_demand":
            if pooled_sizes.get(slug, 0) < 2:
                row["usage"] = {"on_demand": True, **usage_display_config(policy)}
                continue
            supports_usage = False  # automatic catalog reads never poll an on-demand provider
        # A single-entry pool (or no pool) is the single-account case: the legacy gauge stays
        # (chip contract unchanged). Only a genuinely multi-entry pool gets per-account rows —
        # there, a provider-wide percentage would be a fabricated average across logins.
        if pooled_sizes.get(slug, 0) < 2:
            if not supports_usage:
                continue
            if slug in ("openrouter", "openai-codex"):
                from agent.allowance.route import native_ambient_route
                if not native_ambient_route(slug):
                    continue
            wanted.append(slug)
            snapshot = cached_account_usage(slug)
            if policy and policy["display_mode"] == "persistent":
                # A declared persistent display keeps its config, shares and unavailable state
                # on the background path too.
                usage = persistent_background_usage(
                    policy, snapshot, fresh=snapshot is not None and not snapshot_is_stale(snapshot),
                    refresh_failed=account_usage_refresh_failed(slug))
                if usage is not None:
                    row["usage"] = usage
                else:
                    row["usage_pending"] = True
                continue
            # After a failed or throttled refresh the last good reading travels apart from the
            # live windows, dated and with its retry time, never as a live gauge.
            last_known = wire_last_known(last_known_account_usage(slug, snapshot))
            if last_known:
                row["usage"] = {"windows": [], "last_known": last_known}
                continue
            windows = _wire_windows(snapshot)
            if snapshot is None or snapshot_is_stale(snapshot):
                row["usage_pending"] = True
            elif windows:
                row["usage"] = {"windows": windows}
            continue
        # Only the per-entry workers know which account they read. A second provider-wide
        # fetch would duplicate the selected account and bypass its own cooldown.
        accounts = _pool_usage_accounts(slug, _wire_windows, _account_resets_at, entry_requests)
        if accounts is not None:
            row["usage"] = {"accounts": accounts}
    refresh_account_usage_async(wanted)
    refresh_account_usage_entries_async(entry_requests)


# A window this spent counts as exhausted when computing an account's recovery time.
_EXHAUSTED_WINDOW_PERCENT = 100.0


def _iso_from_epoch(epoch: float) -> str:
    from datetime import datetime, timezone

    return datetime.fromtimestamp(float(epoch), UTC).isoformat()


def _usage_fetch_mode(slug: str) -> str:
    from agent.account_usage import account_usage_policy
    return account_usage_policy(slug)["fetch_mode"]


def _pool_usage_accounts(slug: str, wire_windows, account_resets_at,
                         entry_requests: list[dict]) -> Optional[list[dict]]:
    """Per-account usage rows for one pooled provider, or None when the pool cannot be read.

    Anthropic previews detached runtime rows. Other pools expose load_pool properties (no select/rotate/refresh).
    Dedupe is scoped to provider+host+trusted decoded account id where supported (several
    credentials of one Codex account are ONE account), else per-credential token identity — never
    a provider-wide singleton. Providers without a usage fetcher still get one metadata row per
    account with state unknown/limited/unavailable, so the chip can count honestly without bogus
    fetches. DEAD auth rows stay visible as ``unavailable`` (never a quota row). No secrets, raw
    payloads or base URLs ride the wire."""
    import logging
    import time

    from agent.account_usage_cache import _identity_id_for, cached_account_usage, has_account_usage, snapshot_is_stale
    from agent.credential_pool import STATUS_DEAD, _exhausted_until, load_pool

    try:
        if slug == "anthropic":
            from agent.allowance.anthropic import anthropic_usage_rows, anthropic_usage_token
            entries = anthropic_usage_rows()
            active_token = anthropic_usage_token(entries)
        else:
            entries = load_pool(slug).candidates()
            active_token = None
    except Exception:  # an unreadable pool must not fail the whole catalog
        logging.getLogger(__name__).debug("Pool usage read failed for %s", slug, exc_info=True)
        return None
    if not entries:
        return None
    live = [e for e in entries if e.last_status != STATUS_DEAD]
    sole = len(live) <= 1
    supports_usage = has_account_usage(slug) and _usage_fetch_mode(slug) != "on_demand"
    now = time.time()
    accounts: list[dict] = []
    seen: dict[tuple[str, str, str], dict] = {}
    for entry in entries:
        identity_id = _identity_id_for(slug, entry)
        host = _pool_entry_host(slug, entry)
        dedupe_key = (slug, host, identity_id)
        is_dead = entry.last_status == STATUS_DEAD
        # Never turn a metadata-only sibling into an unrelated OAuth poll or a live reading.
        can_poll = supports_usage and not is_dead and (
            slug != "anthropic" or (bool(active_token) and entry.runtime_api_key == active_token))
        base_url = _pool_entry_route_base_url(slug, entry) if can_poll else None
        if can_poll and slug in ("openrouter", "openai-codex"):
            from agent.allowance.route import destination_bound
            can_poll = destination_bound(slug, base_url, entry.runtime_api_key)
        snapshot = cached_account_usage(slug, identity_id=identity_id, base_url=base_url) if can_poll else None
        stale = snapshot_is_stale(snapshot)
        windows = wire_windows(snapshot) if not stale else []
        # 'limited' only when a live credential-wide cooldown benches this account or its
        # account-scoped quota windows are exhausted — telemetry alone never benches anything.
        cooldown_until = None if is_dead else _exhausted_until(entry, sole_credential=sole)
        live_cooldown = cooldown_until if cooldown_until and cooldown_until > now else None
        quota_exhausted = bool(windows) and any(
            w.get("scope") == "account" and w.get("used_percent") is not None
            and float(w["used_percent"]) >= _EXHAUSTED_WINDOW_PERCENT for w in windows)
        if is_dead:
            state = "unavailable"
        elif live_cooldown is not None or quota_exhausted:
            state = "limited"
        elif snapshot is None or stale or not windows:
            # No numeric live windows (failed/empty fetch, stale snapshot, non-supporting
            # provider): unknown — including a "ready-looking" account with nothing to show.
            state = "unknown"
        else:
            state = "ready"
        account_row = {
            "id": identity_id, "label": str(entry.label or ""), "windows": windows,
            "state": state, "resets_at": account_resets_at(snapshot, live_cooldown),
        }
        if dedupe_key in seen:
            # Same account under a second credential: keep the row that says more (state rank
            # limited > ready > unknown > unavailable), but never duplicate the account.
            existing = seen[dedupe_key]
            rank = {"limited": 3, "ready": 2, "unknown": 1, "unavailable": 0}
            if rank.get(account_row["state"], 0) > rank.get(existing["state"], 0):
                accounts[accounts.index(existing)] = account_row
                seen[dedupe_key] = account_row
            continue
        seen[dedupe_key] = account_row
        accounts.append(account_row)
        if can_poll:
            entry_requests.append({
                "provider": slug, "identity_id": identity_id,
                "base_url": base_url, "api_key": entry.runtime_api_key,
            })
    return accounts or None


def _pool_entry_host(slug: str, entry) -> str:
    """Normalized route host of one entry, for account dedupe scoping. Never serialized."""
    from agent.credential_pool import _norm_url

    if slug == "openai-codex":
        from hermes_cli.auth_codex import _codex_pool_route_base_url

        return _norm_url(_codex_pool_route_base_url(entry.runtime_base_url))
    return _norm_url(getattr(entry, "runtime_base_url", None))


def _pool_entry_route_base_url(slug: str, entry) -> Optional[str]:
    """The base URL a usage fetch for *entry* must target (its own route, never a sibling's)."""
    if slug == "openai-codex":
        from hermes_cli.auth_codex import _codex_pool_route_base_url

        return _codex_pool_route_base_url(entry.runtime_base_url)
    if slug == "openrouter":
        from hermes_constants import OPENROUTER_BASE_URL
        return entry.runtime_base_url or OPENROUTER_BASE_URL
    return getattr(entry, "runtime_base_url", None) or None


# ─── Public: auxiliary-task pickers ─────────────────────────────────────


def build_aux_picker_rows(
    *, current_provider: str = "", current_model: str = "", current_base_url: str | None = "",
    max_models: int | None = None,
) -> list[dict]:
    """Provider rows for any auxiliary-task picker (vision, compression, …). Honours
    ``excluded_providers``; exhausted-pool providers stay visible (``for_picker``); only the active
    custom endpoint is probed. ``moa`` is excluded: auxiliary_client unwraps it to its aggregator
    anyway, so offering it would be a choice silently rewritten.

    Aux pickers kept re-deriving their own kwargs and each one silently dropped a different slice of the
    user's configuration. Two independent contributor PRs landed against the same two call sites for exactly
    this: 52642 (user ``providers:`` / ``custom_providers:`` entries never appeared) and #66624 (providers
    with an exhausted credential pool were hidden). Both were per-site kwarg patches, so the next aux picker
    would have reintroduced the same gap. Routing through one function makes the correct behaviour the
    default that a new caller cannot forget:

    An empty ``current_base_url`` keeps ``model.base_url``. None says ``current_provider`` is not the main
    route and its URL is unknown, so the main provider's endpoint is not called with that provider's key.
    """
    ctx = load_picker_context().with_overrides(
        current_provider=current_provider, current_model=current_model, current_base_url=current_base_url,
    )
    if current_base_url is None:
        ctx = replace(ctx, current_base_url="")
    rows = build_models_payload(
        ctx, for_picker=True, probe_custom_providers=False, probe_current_custom_provider=True,
        max_models=max_models,
    )["providers"]
    return _without_slug(rows, "moa")


def format_aux_picker_entries(
    rows: list[dict], *, current_provider: str = "", current_base_url: str = "",
) -> list[tuple[str, str, list[str]]]:
    """Render aux-picker rows as ``(slug, label, models)``. A raw ``base_url`` custom endpoint is
    "current" only through that URL, never a slug — so with ``current_base_url`` set no row is marked."""
    entries: list[tuple[str, str, list[str]]] = []
    current_slug = str(current_provider or "").strip().lower()
    has_base_url = bool(str(current_base_url or "").strip())
    for row in rows:
        slug = str(row.get("slug") or "")
        name = row.get("name") or slug
        total = row.get("total_models") or len(row.get("models") or [])
        model_hint = f" — {total} models" if total else ""
        marker = "  ← current" if slug.lower() == current_slug and current_slug and not has_base_url else ""
        entries.append((slug, f"{name}{model_hint}{marker}", list(row.get("models") or [])))
    return entries


def _reasoning_catalog_reader(slug: str):
    """Per-model reasoning-capability reader for aggregators that publish one. Cache-only — the picker
    must never block on HTTP; a cold cache warms in the background and reports no restriction until then."""
    try:
        from hermes_cli.models_reasoning_caps import (
            nous_model_reasoning_capabilities,
            openrouter_model_reasoning_capabilities,
            warm_nous_reasoning_caps_async,
            warm_openrouter_reasoning_caps_async,
        )
    except Exception:
        return None

    readers = {
        "nous": (warm_nous_reasoning_caps_async, nous_model_reasoning_capabilities),
        "openrouter": (warm_openrouter_reasoning_caps_async, openrouter_model_reasoning_capabilities),
    }
    if slug not in readers:
        return None
    warm, read = readers[slug]
    warm()
    return read


# Provider-level facts are resolved once per row, never per model: a catalog runs to thousands of models,
# and normalizing the provider config for each one took the model list past the client's timeout.
def _effort_entries_reader(config: dict | None):
    """``read(slug, base_url)`` -> the config entries that declare effort levels on that route; the
    provider config is normalized once for all rows. An unreadable config declares nothing. None: each
    model looks its route up itself, as a process still holding the module from before an update must."""
    try:
        from agent.reasoning_effort import effort_declaring_entries
    except ImportError:
        return lambda slug, base_url: None
    from hermes_cli.config import get_compatible_custom_providers

    log = logging.getLogger(__name__)
    try:
        compatible = get_compatible_custom_providers(config)
    except Exception:
        log.debug("provider config lookup failed", exc_info=True)
        compatible = []

    def read(slug: str, base_url: str | None) -> list[dict] | None:
        try:
            return effort_declaring_entries(slug, base_url, config, compatible)
        except Exception:
            log.debug("declared efforts lookup failed for %s", slug, exc_info=True)
            return []
    return read


def _picker_provider_facts(slug: str, config: dict | None):
    """:func:`agent.models_dev.provider_facts`, or None (each model then looks its provider up itself)."""
    try:
        from agent.models_dev import provider_facts
        return provider_facts(slug, config=config)
    except Exception:
        logging.getLogger(__name__).debug("provider facts lookup failed for %s", slug, exc_info=True)
        return None


def _apply_capabilities(rows: list[dict], *, metadata_config: dict | None = None) -> None:
    """Attach ``{model: {fast, reasoning, ...}}`` per row. ``reasoning`` defaults True when the catalog is
    silent (the dial is a no-op on models that ignore it; hiding it from a capable model is worse). A
    serving aggregator's detail overrides models.dev (adds ``can_disable_reasoning``). ``supported_efforts``
    is deliberately NOT forwarded — it under-reports levels that work. ``reasoning_efforts`` is the
    model's explicit declaration (config ``reasoning_efforts`` or the managed catalog), present only then.
    ``configured_effort`` is the user's ``agent.reasoning_overrides`` level for the model, present only then."""
    from agent.codex_service_tiers import (
        daybreak_offered, extended_context_window, persistent_offered, ultrafast_offered,
    )
    from agent.reasoning_effort import explicit_route_efforts
    from hermes_cli.models import model_supports_ultrafast, normalize_provider, resolve_fast_mode_overrides
    from hermes_constants import resolve_per_model_reasoning_effort

    effort_entries_for = _effort_entries_reader(metadata_config)

    def _explicit_efforts(slug: str, model: str, base_url: str | None, entries: list[dict] | None) -> tuple[str, ...]:
        known = {} if entries is None else {"entries": entries}
        try:
            return explicit_route_efforts(slug, model, base_url, metadata_config, **known)
        except Exception:  # the picker must never break on a catalog read
            logging.getLogger(__name__).debug("explicit efforts lookup failed for %s", model, exc_info=True)
            return ()

    try:
        from agent.models_dev import get_model_capabilities
    except Exception:
        get_model_capabilities = None  # type: ignore[assignment]

    # Daybreak rides the Responses request; the opt-in codex app-server runtime never sends it.
    _model_cfg = (metadata_config or {}).get("model")
    _app_server = isinstance(_model_cfg, dict) and str(
        _model_cfg.get("openai_runtime") or "").strip().lower() == "codex_app_server"

    _agent_cfg = (metadata_config or {}).get("agent")
    _effort_overrides = _agent_cfg.get("reasoning_overrides") if isinstance(_agent_cfg, dict) else None

    for row in rows:
        slug = row.get("slug") or ""
        if slug == "moa":
            # MoA presets take reasoning effort from their own slots (agent/moa_loop.py), never the
            # session dial, and have no speed tier: no effort or speed controls on their rows.
            row["capabilities"] = {m: {"fast": False, "reasoning": False} for m in row.get("models") or []}
            continue
        caps: dict[str, dict[str, Any]] = {}
        read_reasoning_catalog = _reasoning_catalog_reader(slug.lower())
        effort_entries = effort_entries_for(slug, row.get("api_url"))
        facts = _picker_provider_facts(slug, metadata_config)
        known_facts = {} if facts is None else {"facts": facts}
        codex_row = normalize_provider(slug) == "openai-codex"  # the only route with the two switches below
        for model in row.get("models") or []:
            reasoning = True
            if get_model_capabilities is not None and slug:
                try:
                    meta = get_model_capabilities(slug, model, config=metadata_config, **known_facts)
                    if meta is not None and meta.supports_reasoning is not None:
                        reasoning = meta.supports_reasoning
                except Exception:
                    reasoning = True

            fast = resolve_fast_mode_overrides(
                model, provider=slug, base_url=row.get("api_url")) is not None
            entry: dict[str, Any] = {"fast": fast, "reasoning": reasoning}
            if fast and model_supports_ultrafast(model) and ultrafast_offered(
                    model, provider=slug, base_url=row.get("api_url")):
                entry["ultrafast"] = True
            if codex_row and not _app_server and daybreak_offered(model, provider=slug, base_url=row.get("api_url")):
                entry["daybreak"] = True
            if codex_row and (window := extended_context_window(model, provider=slug, base_url=row.get("api_url"))):
                entry["context_window"] = window  # the Desktop 900K toggle labels this account's real budget
            if reasoning and persistent_offered(model, provider=slug, base_url=row.get("api_url")):
                entry["persistent_reasoning"] = True
            if reasoning and (levels := _explicit_efforts(slug, model, row.get("api_url"), effort_entries)):
                # The model's own declared levels (#164122): the same answer the entry clamp uses.
                entry["reasoning_efforts"] = list(levels)

            if reasoning and read_reasoning_catalog is not None:
                try:
                    detail = read_reasoning_catalog(model)
                except Exception:
                    detail = None
                if detail and not detail.get("supports_reasoning"):
                    # Aggregator catalog beats models.dev for a route it serves: no reasoning param
                    # means no reasoning controls, so no disable to describe either.
                    entry["reasoning"] = False
                elif detail:
                    entry["can_disable_reasoning"] = not detail.get("mandatory")

            # After the serving catalog's verdict: a route without reasoning controls has no level to show.
            if entry["reasoning"] and (override := resolve_per_model_reasoning_effort(model, _effort_overrides)):
                # What a chat that picks no level runs at (hermes_constants.resolve_reasoning_config).
                entry["configured_effort"] = override["effort"] if override.get("enabled") else "none"

            caps[model] = entry

        row["capabilities"] = caps


# Newest N models per lab an aggregator row features by default (older tail behind search/show-all);
# 5 keeps a lab's headliners without letting a prolific vendor flood the view.
_FEATURED_PER_LAB = 5


def _apply_featured(rows: list[dict], *, metadata_config: dict | None = None) -> None:
    """Attach a ``featured_models`` shortlist to each routing-aggregator row: newest
    ``_FEATURED_PER_LAB`` per vendor by models.dev ``release_date`` (ranked within the row, never vs.
    today, so it is stable); ties keep curated order. Non-aggregators — including every user-defined
    row, whose ``models:`` list is an explicit allow-list — get an empty list and keep top-N
    behaviour (#120217)."""
    try:
        from agent.models_dev import get_model_info
    except Exception:
        get_model_info = None  # type: ignore[assignment]

    # "Is this row an aggregator?" is answered canonically by is_routing_aggregator() — the same
    # predicate _strip_aggregator_overlaps() uses. Deriving it from model-id spelling (does any id
    # contain "/" and span >= 2 prefixes?) misread every Org/Model-shaped user provider as a
    # multi-lab aggregator and hid the models its owner configured by hand (#120217).
    try:
        from hermes_cli.providers import is_routing_aggregator
    except Exception:
        is_routing_aggregator = None  # type: ignore[assignment]

    for row in rows:
        slug = str(row.get("slug") or "").strip().lower()
        models = row.get("models") or []

        if row.get("is_user_defined") or not (is_routing_aggregator and is_routing_aggregator(slug)):
            row["featured_models"] = []
            continue

        by_lab: dict[str, list[tuple[int, str, str]]] = {}  # only multi-lab aggregators get a shortlist
        for pos, model in enumerate(models):
            lab = model.split("/", 1)[0] if "/" in model else ""
            if not lab:  # no vendor prefix → single-namespace provider, not an aggregator
                by_lab = {}
                break
            date = ""
            if get_model_info is not None:
                info = (get_model_info(slug, model, config=metadata_config)
                        or get_model_info("openrouter", model, config=metadata_config))
                date = getattr(info, "release_date", "") if info else ""
            by_lab.setdefault(lab, []).append((pos, date, model))

        if len(by_lab) < 2:
            row["featured_models"] = []
            continue

        featured: list[str] = []
        for entries in by_lab.values():
            # Newest release_date first; earlier list position breaks ties (sole key when undated).
            ranked = sorted(entries, key=lambda e: (e[1], -e[0]), reverse=True)
            featured.extend(model for _pos, _date, model in ranked[:_FEATURED_PER_LAB])
        order = {m: i for i, m in enumerate(models)}  # keep the row's model order for stable rendering
        row["featured_models"] = sorted(featured, key=lambda m: order[m])


def _apply_row_aliases(rows: list[dict]) -> None:
    """Attach the accepted identity set to each row so GUI pickers match a saved provider by membership.

    User-defined rows: ``model.options`` reports the canonical ``custom:<key>`` while rows carry the bare
    key as ``slug``, so exact-match never finds the row (#87035); expose every current and legacy spelling
    from :func:`hermes_cli.providers.custom_provider_aliases`. Built-in and plugin rows: the profile's
    declared ``aliases`` that still resolve to it, so a config saying ``github-copilot`` finds the
    ``copilot`` row instead of a "set up provider" prompt.
    """
    from hermes_cli.providers import custom_provider_aliases
    from providers import get_provider_profile

    for row in rows:
        slug = str(row.get("slug", ""))
        if row.get("is_user_defined"):
            row["aliases"] = sorted(custom_provider_aliases(str(row.get("name", "")), slug))
        elif (profile := get_provider_profile(slug)) is not None and profile.name == slug:
            # Registration is last-writer-wins on an alias: advertise only the ones this row owns.
            owned = sorted(a for a in profile.aliases if getattr(get_provider_profile(a), "name", "") == slug)
            if owned:
                row["aliases"] = owned


# ─── Internal: row post-processing ──────────────────────────────────────


def _provider_auth_hint(slug: str) -> tuple[str, str]:
    """``(auth_type, key_env)`` for a canonical provider (``("api_key", "")`` when unregistered)."""
    from hermes_cli.auth import PROVIDER_REGISTRY

    cfg = PROVIDER_REGISTRY.get(slug)
    auth_type = cfg.auth_type if cfg else "api_key"
    key_env = cfg.api_key_env_vars[0] if (cfg and cfg.api_key_env_vars) else ""
    return auth_type, key_env


def _row(slug: str, name: str, is_current: bool, **extra: Any) -> dict:
    return {"slug": slug, "name": name, "is_current": is_current, "is_user_defined": False, **extra}


def _canonical_row(entry, cur: str, **extra: Any) -> dict:
    from hermes_cli.models import _PROVIDER_LABELS

    return _row(entry.slug, _PROVIDER_LABELS.get(entry.slug, entry.label), entry.slug.lower() == cur, **extra)


def _append_unconfigured_rows(
    rows: list[dict], ctx: ConfigContext, *, current_only: bool = False,
) -> list[dict]:
    """Empty setup skeletons for canonical providers missing from ``rows`` — except the *current* one:
    if config.yaml still points at it but credentials are gone, keep a row carrying the saved model so
    GUI pickers don't silently snap to another provider."""
    from hermes_cli.models import _PROVIDER_ALIASES, _model_requires_account_discovery
    from hermes_cli.models_catalog_static import listed_canonical_providers

    seen = {r["slug"].lower() for r in rows}
    cur = (ctx.current_provider or "").lower()
    cur_model = str(ctx.current_model or "").strip()
    # Honor ``model_catalog.excluded_providers`` like ``list_authenticated_providers`` does — unconditionally,
    # even for the current provider — or ``include_unconfigured`` pickers (TUI ``/model``) resurrect every
    # excluded provider as a skeleton row (#68816). A slug is hidden when it or any alias is excluded, so an
    # alias exclusion (``google`` → ``gemini``) can't leak the canonical row back.
    excluded = {str(p).strip().lower() for p in (ctx.excluded_providers or []) if p}
    names_for: dict[str, set[str]] = {}
    for alias, canon in _PROVIDER_ALIASES.items():
        names_for.setdefault(canon.lower(), {canon.lower()}).add(alias.lower())
    extras: list[dict] = []
    for entry in listed_canonical_providers():
        slug = entry.slug.lower()
        if slug in seen:
            continue
        if names_for.get(slug, {slug}) & excluded:
            continue
        if current_only and entry.slug.lower() != cur:
            continue
        if entry.slug.lower() == cur:
            from hermes_cli.model_switch_providers import _entry_base_url

            named = (ctx.user_providers or {}).get(entry.slug)
            route = ctx.current_base_url or (_entry_base_url(named) if isinstance(named, dict) else "")
            saved_model = "" if _model_requires_account_discovery(entry.slug, cur_model, route) else cur_model
            auth_type, key_env = _provider_auth_hint(entry.slug)
            tail = (
                "Astra requires successful account-scoped model discovery."
                if cur_model and not saved_model else "Showing the saved model only."
            )
            warning = (
                f"Configured provider missing usable credentials; paste {key_env} to reactivate. {tail}"
                if auth_type == "api_key" and key_env
                else f"Configured provider is not authenticated; run `hermes model` to reactivate. {tail}"
            )
            extras.append(_canonical_row(
                entry, cur, models=[saved_model] if saved_model else [], total_models=1 if saved_model else 0,
                source="configured-current", authenticated=False, auth_type=auth_type, key_env=key_env,
                warning=warning,
            ))
            continue
        extras.append(_canonical_row(entry, cur, models=[], total_models=0, source="canonical"))
    return extras


def _anthropic_oauth_credentials_present() -> bool:
    """True when the user explicitly authenticated Anthropic via OAuth (Hermes device flow or Claude Code
    login) — those leave no trace in active_provider / model.provider / API-key env vars."""
    try:
        from agent.anthropic_credentials import read_claude_code_credentials, read_hermes_oauth_credentials

        readers = (read_hermes_oauth_credentials, read_claude_code_credentials)
        if any((read() or {}).get("accessToken") for read in readers):
            return True
    except Exception:
        return False
    # Pool-only OAuth entries (auth.json credential_pool.anthropic) are equally deliberate — discovery
    # accepts them via pool.has_credentials(), so the filter must too or those rows are built then
    # silently dropped. Read-only (no load_pool) so a picker open never mutates auth.json.
    try:
        from agent.credential_pool import AUTH_TYPE_OAUTH
        from hermes_cli.auth import read_credential_pool

        for entry in read_credential_pool("anthropic"):
            if (isinstance(entry, dict) and entry.get("auth_type") == AUTH_TYPE_OAUTH
                    and str(entry.get("access_token") or "").strip()):
                return True
    except Exception:
        pass
    return False


def _filter_explicit_provider_rows(rows: list[dict], ctx: ConfigContext) -> list[dict]:
    """Keep only rows backed by explicit user configuration — ``list_authenticated_providers`` also
    discovers ambient credentials (e.g. another CLI's login token) Desktop chat pickers must not show."""
    from hermes_cli.auth import is_provider_explicitly_configured

    current_slug = str(ctx.current_provider or "").strip().lower()

    def _is_explicit(row: dict, slug: str) -> bool:
        # Managed local models are explicit configuration by existence (gigabytes downloaded into the
        # machine-scoped dir); there is deliberately no config credential, so without the source clause
        # the row would only survive on the profile where Use was last clicked.
        if (row.get("is_user_defined") or (current_slug and slug == current_slug)
                or row.get("source") == "local-runtime"):
            return True
        if slug == "moa":
            # Virtual routing mode, not a configured provider: hide unless current (above) or the user
            # wrote an enabled preset into RAW config (the DEFAULT_CONFIG preset must not show MoA).
            return _raw_config_has_enabled_moa_preset()
        return (
            # Anthropic OAuth (device flow / Claude Code) and external-process CLIs (ACP agents) are
            # deliberate sign-ins that leave no trace in config/env; keep the rows discovery accepted.
            (slug == "anthropic" and _anthropic_oauth_credentials_present())
            or _external_process_signed_in(slug)
            or is_provider_explicitly_configured(slug)
        )

    return [row for row in rows
            if (slug := str(row.get("slug", "")).strip().lower()) and _is_explicit(row, slug)]


def _external_process_signed_in(slug: str) -> bool:
    """True when an external-process provider has verified CLI credentials."""
    try:
        from hermes_cli.auth import PROVIDER_REGISTRY, get_external_process_provider_status
        pconfig = PROVIDER_REGISTRY.get(slug)
        return bool(pconfig and pconfig.auth_type == "external_process"
                    and get_external_process_provider_status(slug).get("auth_verified"))
    except Exception:
        return False


def _external_process_next_step(slug: str) -> str:
    """The picker warning for an external-process row that cannot run yet: the CLI's own sign-in command
    when it is installed, its install step when it is not; never a subprocess (pickers run on event loops)."""
    from agent.turn_failure_copy import declared_login_command
    from hermes_cli.auth import get_external_process_provider_status
    from hermes_cli.auth_plugin_providers import plugin_profile
    from hermes_constants import profile_cli_selector

    profile = plugin_profile(slug)
    if not get_external_process_provider_status(slug).get("configured"):
        hint_fn = getattr(profile, "missing_command_hint", None)
        return (hint_fn() if callable(hint_fn) else None) or f"install `{getattr(profile, 'process_command', '') or slug}`, then run `hermes model`"
    login = declared_login_command(profile)
    return f"sign in with `{login}`" if login else f"run `hermes {profile_cli_selector()}model` to sign in"


def _raw_config_has_enabled_moa_preset() -> bool:
    """True when the user's RAW config enables MoA: ``load_config()`` merges the DEFAULT_CONFIG preset for
    everyone, which is not a user choice; visible once one enabled preset (or legacy flat config) is saved."""
    try:
        from hermes_cli.config import read_raw_config

        raw = read_raw_config()
    except Exception:
        return False

    moa = raw.get("moa") if isinstance(raw, dict) else None
    if not isinstance(moa, dict):
        return False

    presets = moa.get("presets")
    if isinstance(presets, dict):
        return any(
            not isinstance(preset, dict) or preset.get("enabled", True)
            for name, preset in presets.items() if str(name or "").strip()
        )

    legacy_keys = {"reference_models", "aggregator", "reference_temperature", "aggregator_temperature",
                   "max_tokens", "reference_max_tokens", "fanout"}
    return any(key in moa for key in legacy_keys) and bool(moa.get("enabled", True))


def _apply_picker_hints(rows: list[dict]) -> None:
    """Add ``authenticated``/``auth_type``/``key_env``/``warning`` per row."""
    for row in rows:
        auth_type, key_env = _provider_auth_hint(row["slug"])
        if auth_type == "external_process":
            row["authenticated"] = _external_process_signed_in(row["slug"])
            row["auth_type"] = auth_type
            if not row["authenticated"]:
                row["warning"] = _external_process_next_step(row["slug"])
            continue
        if "authenticated" in row:
            continue
        # Skeleton rows (_append_unconfigured_rows) have empty `models` AND source="canonical".
        is_skeleton = row.get("source") == "canonical" and not row.get("models")
        row["authenticated"] = not is_skeleton
        if not is_skeleton or row.get("is_user_defined"):
            continue
        row["auth_type"] = auth_type
        row["key_env"] = key_env
        row["warning"] = (f"paste {key_env} to activate" if auth_type == "api_key" and key_env
                          else f"run `hermes model` to configure ({auth_type})")


def _reorder_canonical(rows: list[dict]) -> list[dict]:
    """Canonical slugs in ``CANONICAL_PROVIDERS`` order, truly-custom rows last. Keys on slug membership,
    NOT ``is_user_defined`` — ``providers:`` config rows carry that flag even for canonical slugs."""
    from hermes_cli.models import CANONICAL_PROVIDERS

    order = {e.slug: i for i, e in enumerate(CANONICAL_PROVIDERS)}
    canon = sorted((r for r in rows if r["slug"] in order), key=lambda r: order[r["slug"]])
    extras = [r for r in rows if r["slug"] not in order]
    return canon + extras


def _attach_nous_plan_usage(row: dict, *, warm: bool):
    """Stamp ``plan_usage`` from the portal snapshot (window plans only) and return the PickerUsage (or
    None). The plan shape survives cache expiry for pricing and featured models, but the numbers
    and billing state do not. A Portal login cannot speak for an entire credential pool."""
    try:
        from dataclasses import replace

        from hermes_cli.auth import read_credential_pool
        from hermes_cli.model_picker_usage import nous_picker_usage

        if len(read_credential_pool("nous")) > 1:
            return None
        usage = nous_picker_usage(warm=warm)
        if usage is None and not warm:
            shape = nous_picker_usage(any_age=True)
            if shape is not None:
                usage = replace(shape, gauges=(), paused_reason=None, credits_pay=None)
    except Exception:
        logging.getLogger(__name__).debug("Nous plan usage unavailable", exc_info=True)
        return None
    if usage is not None:
        row["plan_usage"] = usage.to_payload()
        # Main's subscription-usage chip (`usage.windows`): the same gauge for a window
        # plan, so it warns near a limit in the existing slot. Once an allowance is full the picker's limit
        # line says it (with what happens next), so the chip would only repeat it; paused plans say so in
        # the plan line.
        if not usage.paused_reason and not row.get("usage") and not any(g.left_fraction <= 0.0 for g in usage.gauges):
            windows = [_plan_usage_window(g) for g in usage.gauges if g.resets_at_ms]
            if windows:
                row["usage"] = {"windows": windows}
    return usage


def _plan_usage_window(g) -> dict:
    """One window-plan allowance in main's ``ProviderUsageWindow`` shape. The label is Hermes's row title
    (``Today``), like the other providers' English window labels."""
    from datetime import datetime
    from agent.usage_gauges import WindowGauge, gauge_title
    return {
        "label": gauge_title(WindowGauge(g.label, g.scope, g.title or g.label, 0)),
        "used_percent": round(g.used_fraction * 100.0, 2),
        "resets_at": datetime.fromtimestamp(g.resets_at_ms / 1000, UTC).isoformat(),
        "scope": "account" if g.scope == "all" else "model",
    }


# health: allow CC -- usage-window plans: one branch attaches plan usage to the Nous row (built in _attach_nous_plan_usage); over target on main
def _apply_pricing(rows: list[dict], *, force_fresh_nous_tier: bool = False, cached_only: bool = False,
                   allow_nous_plan: bool = True) -> None:
    """Set ``row["pricing"] = {model_id: {input, output, cache | None, free}}``; for Nous also
    ``free_tier`` (account is free-tier) and ``unavailable_models`` (paid models a free user can't pick).
    A usage-window row keeps ``pricing`` alongside ``plan_usage``: the picker decides which to paint.
    ``cached_only`` never hits the network: unknown Nous entitlement fails closed (``free_tier_pending``,
    all models locked) and missing pricing is marked ``pricing_pending``."""
    from hermes_cli.models_pricing import (
        _format_price_per_mtok,
        compute_sale_discount,
        get_pricing_for_provider,
    )
    from hermes_cli.models import (
        check_nous_free_tier,
        get_cached_nous_free_tier,
        partition_nous_models_by_tier,
    )

    nous_free_tier: Optional[bool] = None  # resolved once (cached in models.py for the TTL window)

    for row in rows:
        slug = str(row.get("slug", "")).lower()
        models = row.get("models") or []
        if not models:
            continue
        if row.get("free_tier_row"):
            # The free tier's one model has no Portal pricing and no entitlement to read: pricing
            # it would lock the only row a free-tier install can select.
            continue
        try:
            pricing_kwargs: dict[str, Any] = {"cached_only": True} if cached_only else {}
            if slug.startswith("custom:"):
                pricing_kwargs["base_url"] = str(row.get("api_url") or "")
            raw_pricing = get_pricing_for_provider(slug, **pricing_kwargs) or {}
        except Exception:
            raw_pricing = {}
        cached_nous_tier: Optional[bool] = None
        plan_usage = _attach_nous_plan_usage(row, warm=not cached_only) if slug == "nous" and allow_nous_plan else None
        if slug == "nous" and cached_only:
            cached_nous_tier = get_cached_nous_free_tier()
            if cached_nous_tier is None:
                # Entitlement unknown: stay nonblocking but fail closed until the prewarm has populated
                # both caches, else a free account could briefly select paid models on first open.
                row["free_tier_pending"] = True
                row["unavailable_models"] = list(models)
                if not row.get("warning"):  # say why every model renders locked
                    row["warning"] = ("Checking Nous plan entitlement… models unlock on the "
                                      "next picker open or refresh.")
                continue
        if not raw_pricing:
            if slug == "nous":
                row["free_tier"] = bool(cached_nous_tier)
                row["pricing_pending"] = True
                row["unavailable_models"] = list(models) if cached_nous_tier else []
            continue

        formatted: dict[str, dict] = {}
        for mid in models:
            p = raw_pricing.get(mid)
            if not p:
                continue
            inp_raw, out_raw = p.get("prompt", ""), p.get("completion", "")
            cache_raw = p.get("input_cache_read", "")
            inp = _format_price_per_mtok(inp_raw) if inp_raw != "" else ""
            out = _format_price_per_mtok(out_raw) if out_raw != "" else ""
            entry: dict = {
                "input": inp, "output": out,
                "cache": _format_price_per_mtok(cache_raw) if cache_raw else None,
                "free": inp == "free" and out in ("free", ""),  # both input and output cost nothing
            }
            # Sale chrome is Nous Portal-only (other catalogs' nested pricing.original is ignored); free
            # models get flat -100% chrome, was_* only when the gateway served an original.
            if slug == "nous":
                sale = compute_sale_discount(inp_raw, out_raw, p.get("original"))
                if sale is not None:
                    discount_percent, was_prompt_raw, was_out_raw = sale
                    entry["discount_percent"] = discount_percent
                    for key, was_raw in (("was_input", was_prompt_raw), ("was_output", was_out_raw)):
                        if was_raw != "":
                            entry[key] = _format_price_per_mtok(was_raw)
            formatted[mid] = entry

        if formatted:
            row["pricing"] = formatted

        if slug == "nous":
            try:
                if nous_free_tier is None:
                    nous_free_tier = (cached_nous_tier if cached_only
                                      else check_nous_free_tier(force_fresh=force_fresh_nous_tier))
                row["free_tier"] = bool(nous_free_tier)
                row["unavailable_models"] = (
                    partition_nous_models_by_tier(list(models), raw_pricing, free_tier=True)[1]
                    if nous_free_tier else [])
            except Exception:  # tier detection failed — fail open (no gating)
                row["free_tier"] = False
                row["unavailable_models"] = []
            if plan_usage is not None:
                from hermes_cli.model_picker_usage import usage_basis, usage_free_models, usage_multiplier
                # Window plans: the gateway's cost multiplier per priced model (as sent, already rounded) and
                # the base model they are against, with its name; the client never derives either from prices.
                row["usage_multipliers"] = {m: v for m in models if (v := usage_multiplier(raw_pricing.get(m))) is not None}
                basis = usage_basis() if row["usage_multipliers"] else None
                row["usage_basis"] = basis["model_id"] if basis else None
                row["usage_basis_name"] = basis["name"] if basis else None
                # Rows that draw nothing from the window (never dimmed; "Free" unless subscription-billed).
                row["usage_free_models"] = usage_free_models(list(models), raw_pricing)
                row["plan_usage"] = plan_usage.with_pricing({m: raw_pricing.get(m) for m in models}).to_payload()
                # Window plans keep their formatted pricing too: the CLI picker keys on
                # ``plan_usage`` and still shows the gateway multiplier, while a client that opts
                # into per-million-token prices renders both.


def inject_local_runtime_row(rows: list[dict], ctx: ConfigContext) -> tuple[list[dict], dict | None]:
    """Add the managed local runtime's ``llamacpp`` row to authenticated-provider ``rows`` — every
    picker (desktop/CLI payload and the chat-platform ``/model`` picker) goes through here.
    ``list_authenticated_providers`` can't know about staged GGUFs (no credential — reachability is
    the credential). Returns ``(rows, local_row)``; ``local_row`` is ``None`` when nothing is staged."""
    if _local_runtime_excluded(ctx):
        return rows, None  # ``model_catalog.excluded_providers`` hides it like any provider row
    local_row = _local_runtime_row(ctx)
    if local_row is None:
        return rows, None
    rows = _without_slug(rows, "llamacpp") + [local_row]
    # A live session on the managed server reports provider "custom" (raw base_url label), which
    # would materialize a duplicate "Custom endpoint" row with the same staged models stealing the
    # checkmark. The Local row owns the managed server's identity — drop such custom rows, but only
    # one pointing AT the managed server: a saved endpoint elsewhere that shares model names is a
    # different provider the user must still be able to switch back to.
    managed_url = _managed_runtime_url() if local_row.get("is_current") else ""
    if managed_url:
        staged = set(local_row["models"])

        def _is_managed_custom(row: dict) -> bool:
            models = {str(m) for m in (row.get("models") or [])}
            return (_slug(row) == "custom" and bool(models) and models <= staged
                    and str(row.get("api_url") or "").strip().rstrip("/") == managed_url)

        rows = [r for r in rows if not _is_managed_custom(r)]
    return rows, local_row


def _local_runtime_excluded(ctx: ConfigContext) -> bool:
    from hermes_cli.providers import LLAMACPP_ALIASES

    excluded = {str(p).strip().lower() for p in (ctx.excluded_providers or []) if p}
    return bool(excluded & set(LLAMACPP_ALIASES))


def _managed_runtime_url() -> str:
    """The running managed server's base URL (normalized), ``""`` when none is recorded."""
    try:
        from hermes_cli.local_runtime.endpoint import _state_endpoint

        managed = _state_endpoint()
    except Exception:  # health: allow BLE001 -- a torn/legacy runtime state file must degrade to "no managed server" (as _local_runtime_row does), never break the picker
        return ""
    return str((managed or {}).get("base_url") or "").strip().rstrip("/")


def _local_runtime_row(ctx: ConfigContext) -> dict | None:
    """The ``llamacpp`` row from staged GGUFs (``None`` when none) — downloaded models must be selectable
    before the server runs (selection starts it via the runtime_provider seam). The row's id comes from
    the provider registry's own definition, never a local literal: a row the resolver can't resolve is
    the bug this row's offline-first contract depends on not having."""
    try:
        from hermes_cli.local_runtime.bootstrap import staged_model_ids
        from hermes_cli.providers import LLAMACPP_ALIASES, LLAMACPP_PROVIDER_ID

        staged = staged_model_ids()
        if not staged:
            return None
        current = (ctx.current_provider or "").strip().lower() in LLAMACPP_ALIASES
        if not current:
            # A LIVE session on the managed server reports provider "custom" with the managed base_url;
            # match on the endpoint so the session being chatted in still shows a selection.
            try:
                from hermes_cli.local_runtime.endpoint import _state_endpoint

                managed = _state_endpoint()
                current = bool(managed and (ctx.current_base_url or "").strip().rstrip("/")
                               == managed["base_url"].rstrip("/"))
            except Exception:
                current = False
        # Bare "Local" user-facing (engine name is an implementation detail); authenticated = reachability.
        return _row(LLAMACPP_PROVIDER_ID, "Local", current, models=staged, total_models=len(staged),
                    source="local-runtime", authenticated=True, auth_type="local", warning=None)
    except Exception:
        return None


def _prewarm_pricing_async(
    rows: list[dict], *, current_provider: str = "", current_base_url: str = "",
) -> Optional[Thread]:
    """Warm picker pricing caches without delaying the current payload (one worker per
    profile + endpoint scope; a live worker is reused)."""
    from hermes_constants import hermes_home_key
    from hermes_cli.models_pricing import pricing_cache_scope

    slugs = {
        (
            str(row.get("slug") or "").lower(),
            str(row.get("api_url") or "") if str(row.get("slug") or "").lower().startswith("custom:") else "",
        )
        for row in rows if row.get("slug")
    }
    endpoint_scope = tuple(sorted(
        (slug, pricing_cache_scope(
            slug, base_url=base_url, current_provider=current_provider, current_base_url=current_base_url,
        ))
        for slug, base_url in slugs))
    prewarm_key = (hermes_home_key(), endpoint_scope)

    with _pricing_prewarm_lock:
        current = _pricing_prewarm_threads.get(prewarm_key)
        if current is not None and current.is_alive():
            return current
        # The worker mutates only private copies; the pricing helpers populate shared process caches.
        worker_rows = [{**row, "models": list(row.get("models") or [])} for row in rows]

        def _worker() -> None:
            try:
                _apply_pricing(worker_rows)
            finally:
                with _pricing_prewarm_lock:
                    if _pricing_prewarm_threads.get(prewarm_key) is current_thread():
                        _pricing_prewarm_threads.pop(prewarm_key, None)

        thread = Thread(target=copy_context().run, args=(_worker,),
                        name="hermes-picker-pricing-prewarm", daemon=True)
        _pricing_prewarm_threads[prewarm_key] = thread
        thread.start()
        return thread


def _moa_provider_row(current_provider: str = "") -> dict | None:
    """The virtual ``moa`` row shared by the CLI inventory and gateway picker; ``None`` without presets.

    Strictly opt-in (#63353): the row only appears when the user's raw config.yaml explicitly
    enables at least one MoA preset. The synthesized ``default`` preset from
    ``normalize_moa_config({})`` — which every user gets via DEFAULT_CONFIG defaults — must not
    be treated as a user choice."""
    if not _raw_config_has_enabled_moa_preset():
        return None

    try:
        from hermes_cli.config import load_config
        from hermes_cli.moa_config import normalize_moa_config

        cfg = normalize_moa_config(load_config().get("moa") or {})
        models = list(cfg.get("presets", {}).keys())
        if not models:
            return None
        return _row(
            "moa", "Mixture of Agents", (current_provider or "").lower() == "moa", models=models,
            total_models=len(models), source="virtual", authenticated=True, auth_type="virtual",
            warning="Aggregator is the acting model billed for the run; references only advise once per user turn by default.")
    except Exception:
        return None
