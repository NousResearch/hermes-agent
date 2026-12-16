"""Custom-provider resolution: ``providers:`` / ``custom_providers:`` lookup, identity recovery,
custom credential pools, and the named-custom runtime builder. Extracted from
:mod:`hermes_cli.runtime_provider`; origin-internal collaborators
(``load_config``, ``_get_model_config``, ``load_pool``, ``has_usable_secret``, …) are looked up on
the origin module AT CALL TIME via :func:`_rp` so ``monkeypatch.setattr(runtime_provider, name, …)``
keeps working for moved bodies."""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, Optional, Tuple

from hermes_cli.providers import custom_provider_aliases, custom_provider_slug, normalize_provider
from agent.custom_entry_pool import (bare_custom_key_owner, bare_custom_withheld, custom_entry_for_endpoint,
                                     entry_declares_credential, entry_scoped_pool)
from agent.secret_scope import get_secret_str
from utils import base_url_hostname

logger = logging.getLogger("hermes_cli.runtime_provider")

_LLAMACPP_ALIASES = ("llamacpp", "llama.cpp", "llama-cpp")


def _rp():
    """Origin module, late-bound so test patches on ``hermes_cli.runtime_provider.*`` apply."""
    import hermes_cli.runtime_provider as origin
    return origin


def _normalize_custom_provider_name(value: str) -> str:
    return value.strip().lower().replace(" ", "-")


def _normalize_base_url_for_match(value) -> str:
    return str(value or "").strip().rstrip("/").lower()


def _route_key(value) -> str:
    """An endpoint compared for identity: scheme and host fold case, the path does not."""
    from hermes_cli.route_identity import normalize_route_base_url
    return normalize_route_base_url(_clean(value))


def _clean(value: Any) -> str:
    return str(value or "").strip()


def _key_env_secret(entry: dict[str, Any], label: str) -> str:
    """The credential named by ``key_env`` / ``api_key_env`` on a config block, or "".

    A declared variable that resolves to nothing is logged: every custom rung substitutes
    ``no-key-required`` for an empty key (keyless local servers), so a misnamed or unexported
    variable otherwise surfaces only as the provider's 401/403 (#67453). A block with no key_env at
    all stays silent — that IS the keyless-server configuration. A ``providers:`` entry with a
    declared credential never falls back to an implicit env key, so the placeholder is what it gets.
    """
    key_env = _clean(entry.get("key_env") or entry.get("api_key_env"))
    if not key_env:
        return ""
    value = get_secret_str(key_env, "").strip()
    if not value:
        logger.warning("%s: key_env %s is set but the variable is empty/unset — unless another credential "
                       "is configured for it, the request carries the placeholder no-key-required and the "
                       "endpoint will reject it", label, key_env)
    return value


def _is_model_base_url(model_cfg: dict[str, Any], base_url: str) -> bool:
    cfg_base_url = _clean(model_cfg.get("base_url")).rstrip("/")
    return bool(cfg_base_url) and cfg_base_url == _clean(base_url).rstrip("/")


def _model_cfg_key_env_for(model_cfg: dict[str, Any], base_url: str) -> str:
    """``model.key_env`` for a bare ``provider: custom`` runtime, only when ``base_url`` IS the
    configured ``model.base_url`` — the key was declared for that endpoint, never for a direct alias
    or CUSTOM_BASE_URL pointing elsewhere."""
    return _key_env_secret(model_cfg, "model") if _is_model_base_url(model_cfg, base_url) else ""


def main_endpoint_key_for(model_cfg: Any, base_url: str) -> str:
    """The credential the runtime authenticates the configured main endpoint with, for a metadata
    probe of *base_url* (context length, the local server fingerprint, aux pricing, the catalog); ""
    unless *base_url* is ``model.base_url``, so it never reaches another host.

    For the custom routes this is the runtime's order, through the runtime's own helpers rather
    than a copy of them: a ``providers:`` / ``custom_providers:`` entry ``model.provider`` names at
    this URL takes the named route (the pool owning it, then the entry's own credential;
    ``model.key_env`` never applies); a bare ``custom`` route takes the pool owning the URL, then
    the first usable ``model.api_key`` / ``model.key_env``, then an owning entry's or the
    host-gated env keys. One exception is openrouter.ai without an owning pool: on the bare
    ``custom`` and implicit routes, inference uses OpenRouter credential precedence rather than
    the model block's. Elsewhere ``auto`` / unset gets the first usable model-block or host-gated
    env key; other providers get the model block's usable key, not their built-in env/OAuth lookup.

    Not ``resolve_runtime_provider`` itself: a probe must not count or rotate a pool row, mint a
    ``key_cmd`` token or install a plugin. So a pool yields the row its strategy would select
    (``choose``) without recording it, and a credential source (``key_cmd``) yields "": it owns its
    endpoint, so no saved key goes beside it. Loading a pool still makes the runtime's own
    ``auth.json`` housekeeping writes: seeding config-backed rows, binding an unbound manual row's
    ``base_url``, pruning a dead manual row older than 24h, and re-persisting a row that carries a
    ``status_cleared_at`` reset marker (on every load, so not idempotent).
    """
    return main_endpoint_probe_selection(model_cfg, base_url) or ""


def main_endpoint_probe_selection(model_cfg: Any, base_url: str) -> Optional[str]:
    """:func:`main_endpoint_key_for`, keeping "the runtime chose to send no bearer" apart from "no
    credential found": a pool owning the route that selected a keyless row (a loopback row with a
    legacy short key, sent as ``no-key-required``) is ``""``, while nothing selected is None. A caller
    with further fallbacks (the catalog probe) stops at ``""``; the runtime never reaches them.
    """
    if not isinstance(model_cfg, dict) or not _is_model_base_url(model_cfg, base_url):
        return None
    if _clean(model_cfg.get("provider")).lower() == "azure-foundry" and _clean(model_cfg.get("auth_mode")).lower() == "entra_id":
        return ""
    from hermes_cli.config_backend import ConfigBackendUnavailable
    try:
        return _main_endpoint_probe_key(_rp(), model_cfg, base_url)
    except ConfigBackendUnavailable:  # a SystemExit on purpose; an optional probe goes keyless instead
        logger.debug("Config backend unavailable; probing %s without a key", base_url)
        return None


def _local_probe_custom_ids(user_providers: dict[str, Any], custom_providers: list[Any]) -> set[str]:
    ids = {custom_provider_slug(str(e.get("name") or k), str(k))
           for k, e in user_providers.items() if isinstance(e, dict)}
    ids.update(custom_provider_slug(str(e.get("name") or ""))
               for e in custom_providers if isinstance(e, dict) and _clean(e.get("name")))
    return ids


def _matches_local_openrouter_slug(raw_model: str) -> bool:
    """True when *raw_model* matches an OpenRouter slug in local memory/disk cache or the
    in-repo curated snapshot (``cache_only=True``, never opens a socket)."""
    from hermes_cli.models import fetch_openrouter_models
    name_lower = raw_model.strip().lower()
    if not name_lower:
        return False
    return any(
        name_lower == mid.lower() or ("/" in mid and name_lower == mid.split("/", 1)[1].lower())
        for mid, _ in fetch_openrouter_models(cache_only=True)
    )


def _expand_local_probe_model(
    raw_model: str, model_cfg: dict[str, Any], cfg: dict[str, Any], current_provider: str = "",
) -> tuple[str, str, str]:
    """Pure local (zero network) equivalent of ``resolve_startup_model_route`` for OpenCode
    probe wire-mode selection: direct aliases, ``provider:model`` qualifiers, and configured
    ``<provider_key>/<model>`` prefixes (matching ``model_switch.py:379-443`` with cache-only
    OpenRouter slug protection)."""
    from hermes_cli.model_switch import _load_direct_aliases
    direct = _load_direct_aliases({**cfg, "model": model_cfg}).get(raw_model.lower())
    if direct is not None:
        route_base = _clean(direct.base_url).rstrip("/")
        route_prov = ("custom" if route_base else _clean(direct.provider or "custom")).lower()
        return _clean(direct.model), route_prov, route_base
    raw_providers = cfg.get("providers")
    user_providers: dict[str, Any] = raw_providers if isinstance(raw_providers, dict) else {}
    raw_custom = cfg.get("custom_providers")
    custom_providers: list[Any] = raw_custom if isinstance(raw_custom, list) else []
    if ":" in raw_model:
        from hermes_cli.models import parse_model_input
        q_prov, q_model = parse_model_input(
            raw_model, "", custom_ids=_local_probe_custom_ids(user_providers, custom_providers),
        )
        if q_prov:
            return _clean(q_model), _clean(q_prov).lower(), ""
    if "/" not in raw_model:
        return "", "", ""
    prefix, tail = (part.strip() for part in raw_model.split("/", 1))
    if not prefix or not tail:
        return "", "", ""
    from hermes_cli.models import normalize_provider as _models_normalize_provider
    from hermes_cli.providers import (
        is_aggregator, is_routing_aggregator, normalize_provider as _providers_normalize_provider,
    )
    if current_provider and is_routing_aggregator(_providers_normalize_provider(current_provider), allow_network=False):
        if _matches_local_openrouter_slug(raw_model):
            return "", "", ""
    configured = {str(name).strip().lower() for name in user_providers if str(name).strip()}
    configured.update(
        f"custom:{_clean(e.get('name')).lower()}"
        for e in custom_providers if isinstance(e, dict) and _clean(e.get("name"))
    )
    canonical = _models_normalize_provider(prefix).lower()
    matched = prefix.lower() if prefix.lower() in configured else (canonical if canonical in configured else "")
    return (tail, matched, "") if matched and not is_aggregator(canonical, allow_network=False) else ("", "", "")


def _probe_wire_model(
    rp, model_cfg: dict[str, Any], provider: str, base_url: str, entry: dict[str, Any],
) -> str:
    """Effective model id for deriving an OpenCode custom entry's probe wire mode (local-only,
    never triggers remote catalog fetches) while preserving endpoint/URL binding."""
    raw_default = model_cfg.get("default") or model_cfg.get("model")
    nested_provider = _clean(raw_default.get("provider")).lower() if isinstance(raw_default, dict) else ""
    raw_model = (
        _clean(raw_default.get("model") or raw_default.get("default"))
        if isinstance(raw_default, dict)
        else _clean(raw_default)
    )
    if not raw_model:
        return ""
    cfg = rp.load_config()
    route_model, route_prov, route_base = _expand_local_probe_model(
        raw_model, model_cfg, cfg if isinstance(cfg, dict) else {}, nested_provider or provider,
    )
    if not route_model:
        return raw_model
    entry_base = _clean(entry.get("base_url")).rstrip("/")
    if route_base and route_base not in {entry_base, _clean(base_url).rstrip("/")}:
        return raw_model
    if route_prov == "custom":
        return route_model if route_base else raw_model
    if route_prov and route_prov != provider:
        route_entry = rp._get_named_custom_provider(route_prov)
        if not route_entry or (
            _clean(route_entry.get("provider_key")),
            _clean(route_entry.get("name")),
            _clean(route_entry.get("base_url")).rstrip("/"),
        ) != (_clean(entry.get("provider_key")), _clean(entry.get("name")), entry_base):
            return raw_model
    return route_model


def _main_endpoint_probe_key(rp, model_cfg: dict[str, Any], base_url: str) -> Optional[str]:
    provider = _clean(model_cfg.get("provider")).lower()
    implicit = provider in ("", "auto")
    entry = None if implicit else rp._get_named_custom_provider(provider)
    entry_base = _clean(entry.get("base_url")).rstrip("/") if entry else ""
    if entry and entry_base:
        needs_wire_model = (
            not entry.get("api_mode")
            and _custom_entry_opencode_family(entry, entry_base, provider) is not None
        )
        model_name = _probe_wire_model(rp, model_cfg, provider, base_url, entry) if needs_wire_model else ""
        probe_mode, wire_url = _resolve_custom_entry_http_wire(
            entry, entry_base, model=model_name, requested_provider=provider,
        )
        if _clean(base_url).rstrip("/") in {entry_base, wire_url.rstrip("/")}:
            return _named_entry_probe_key(rp, entry, wire_url, probe_mode=probe_mode)
    custom = not implicit and (provider == "custom" or rp._resolves_to_custom(provider))
    return _model_block_probe_key(rp, model_cfg, base_url, custom=custom, env_keys=custom or implicit)


def _named_entry_probe_key(
    rp, entry: dict[str, Any], base_url: str, *, probe_mode: Optional[str] = None,
) -> Optional[str]:
    """:func:`_resolve_named_custom_runtime`'s credential for *entry*, as a probe sends it; a pool's
    pick as :func:`_pool_probe_key` returns it, else the entry's own string key or None."""
    pooled = _pool_probe_key(
        rp, base_url, entry.get("provider_key") or entry.get("name"),
        owner_entry=entry, api_mode=probe_mode,
    )
    if pooled is not None:
        return pooled
    key = _named_entry_key(rp, entry, base_url, str(entry.get("name") or "custom"))
    return key if isinstance(key, str) and key else None


def _model_block_probe_key(rp, model_cfg: dict[str, Any], base_url: str, *, custom: bool,
                           env_keys: bool) -> Optional[str]:
    """``_resolve_openrouter_runtime``'s credential for the bare route at ``model.base_url``; a pool's
    pick as :func:`_pool_probe_key` returns it, else the first usable string key or None."""
    probe_mode = rp._parse_api_mode(model_cfg.get("api_mode")) or rp._detect_api_mode_for_url(base_url) or "chat_completions"
    if custom and (pooled := _pool_probe_key(rp, base_url, None, api_mode=probe_mode)) is not None:
        return pooled
    declared, entry_key = _owning_entry_credential(rp, base_url) if custom else (False, "")
    implicit = rp._host_gated_env_key_candidates(base_url, ollama=True) if env_keys and not declared else []
    candidates = (_clean(model_cfg.get("api_key") or model_cfg.get("api")), _key_env_secret(model_cfg, "model"), *implicit)
    key = next((c for c in candidates if rp.has_usable_secret(c)), "") or entry_key
    return key if isinstance(key, str) and key else None


def _pool_probe_key(
    rp, base_url: str, provider_name: Any, *,
    owner_entry: Optional[dict[str, Any]] = None, api_mode: Optional[str] = None,
) -> Optional[str]:
    """The key of the row the custom pool owning *base_url* would select, None when no pool serves it; a loopback
    endpoint's unusable legacy key is "" (the runtime sends its ``no-key-required`` placeholder)."""
    picked = _custom_pool_pick(rp, base_url, provider_name, probe=True, owner_entry=owner_entry, api_mode=api_mode)
    if picked is None:
        return None
    key = picked[2]
    return "" if not rp.has_usable_secret(key) and rp._loopback_hostname(base_url_hostname(base_url)) else key


def _warn_model_key_withheld(model_cfg: dict[str, Any], base_url: str, api_key: str,
                             use_config_base_url: bool, is_openrouter_context: bool) -> None:
    """Name the two settings that disagree when a key declared for ``model.base_url`` stays back.

    CUSTOM_BASE_URL outranks ``model.base_url``; ``model.api_key`` and ``model.key_env`` then stay
    with their own URL (#154435). A request left with no key at all otherwise shows up only as the
    endpoint's 401. Setting names only: the key, and the URLs (they can carry user info), stay out.
    """
    cfg_base_url = _clean(model_cfg.get("base_url")).rstrip("/")
    if api_key or is_openrouter_context or not use_config_base_url or cfg_base_url == _clean(base_url).rstrip("/"):
        return
    declared = [name for name in ("api_key", "api", "key_env", "api_key_env")
                if isinstance(model_cfg.get(name), str) and model_cfg[name].strip()]
    if declared:
        logger.warning("model.%s is declared for model.base_url, but CUSTOM_BASE_URL sends this request to another "
                       "endpoint: the key is not sent there and the request carries none, so expect a 401/403. "
                       "Unset CUSTOM_BASE_URL or give that endpoint its own credential", declared[0])


def _entry_url(entry: dict[str, Any]) -> str:
    """Canonical endpoint URL matching ``config_providers._normalize_custom_provider_entry``:
    ``base_url`` (or camelCase ``baseUrl`` when ``base_url`` is absent) > ``url`` > ``api``,
    skipping invalid values without scheme/host or placeholder tokens."""
    from hermes_cli.config_providers import _pick_provider_base_url
    candidate = (
        {**entry, "base_url": entry["baseUrl"]}
        if "baseUrl" in entry and "base_url" not in entry
        else entry
    )
    return _pick_provider_base_url(candidate, str(entry.get("provider_key") or entry.get("name") or ""))


# ── field lifting shared by ``providers:`` and legacy ``custom_providers:`` entries ────────


def _filter_capabilities(value: Any) -> dict[str, bool]:
    """Return the string-keyed boolean capabilities accepted at runtime."""
    if not isinstance(value, dict):
        return {}
    return {k: v for k, v in value.items() if isinstance(k, str) and isinstance(v, bool)}


def _lift_model_capabilities(entry: dict[str, Any], model: Optional[str], result: dict[str, Any]) -> None:
    """Copy explicit boolean per-model capabilities into the runtime."""
    capabilities = _filter_capabilities(entry.get("capabilities"))
    models = entry.get("models")
    model_config = models.get(model) if isinstance(models, dict) and model else None
    if isinstance(model_config, dict):
        capabilities.update(_filter_capabilities(model_config))
    if capabilities:
        result["capabilities"] = capabilities



def _lift_extra_headers(entry: dict[str, Any], result: dict[str, Any]) -> None:
    """Copy a validated ``extra_headers`` dict. SECURITY: values carry credentials — never log."""
    extra_headers = _rp().normalize_extra_headers(entry.get("extra_headers"))
    if extra_headers:
        result["extra_headers"] = extra_headers


def _lift_common_custom_fields(entry: dict[str, Any], result: dict[str, Any], *, provider_key: str, key_env: str,
                               api_mode: Optional[str]) -> None:
    """Copy the optional fields shared by ``providers:`` and legacy ``custom_providers:`` entries."""
    if key_env:
        result["key_env"] = key_env
    if provider_key:
        result["provider_key"] = provider_key
    extra_body = entry.get("extra_body")
    if isinstance(extra_body, dict):
        result["extra_body"] = dict(extra_body)
    _lift_extra_headers(entry, result)
    if api_mode:
        result["api_mode"] = api_mode

    _lift_model_capabilities(entry, None, result)


# ── config lookup ──────────────────────────────────────────────────────────────────────────


def _shadowed_by_builtin(requested_norm: str) -> bool:
    """Raw names map to custom providers only when they are not canonical built-ins. Explicit
    ``custom:<name>`` keys always target the saved entry, and bare ``custom`` is exempt: a user may
    literally name a ``providers:`` entry "custom" (returning None before the config scan made such
    cron jobs fail with ``auth_unavailable``). Defer to the built-in only when the raw name IS the
    canonical provider (``nous``); an entry matching merely an alias (``kimi`` → ``kimi-coding``)
    is the user's target."""
    if requested_norm == "custom" or requested_norm.startswith("custom:"):
        return False
    rp = _rp()
    try:
        canonical = rp.auth_mod.resolve_provider(requested_norm)
    except rp.AuthError:
        return False
    return (canonical or "").strip().lower() == requested_norm


def builtin_named_entries(requested_norm: str, providers: dict[str, Any]) -> dict[str, Any]:
    """The ``providers:`` entries whose KEY spells ``requested_norm`` in any case: the only entries a
    bare built-in name may mean (a display ``name:`` never claims a built-in)."""
    return {k: v for k, v in providers.items() if isinstance(k, str) and _normalize_custom_provider_name(k) == requested_norm}


def builtin_name_user_entry(name: str, providers: Any) -> Optional[str]:
    """Config key of the enabled ``providers:`` entry a bare built-in ``name`` routes to, else None.
    The one predicate the switch, the dashboard save and doctor read, so validation and the next
    turn agree: the entry wins when it declares its own base_url (#151775)."""
    from hermes_cli.config import is_provider_enabled
    wanted = _normalize_custom_provider_name(str(name or ""))
    if not wanted or wanted == "auto" or not isinstance(providers, dict) or not _shadowed_by_builtin(wanted):
        return None
    return next((k for k, v in builtin_named_entries(wanted, providers).items()
                 if isinstance(v, dict) and is_provider_enabled(v) and _entry_url(v)), None)


def persisted_provider_id(provider: str, providers: Any) -> str:
    """The ``model.provider`` a switch saves: a bare built-in name that resolved to the user's
    ``providers:`` entry persists as that entry's ``custom:<key>`` identity, the name the runtime
    and every picker read back as the same endpoint. Anything else is kept as given."""
    owner = builtin_name_user_entry(provider, providers)
    return provider if owner is None else custom_provider_slug(owner, owner)


def _materialize_new_style_provider(
    ep_name: str, entry: dict[str, Any], *, resolve_credentials: bool = True,
) -> Optional[dict[str, Any]]:
    from hermes_cli.config_providers import _normalize_custom_provider_entry
    normalized = _normalize_custom_provider_entry(entry, provider_key=ep_name)
    if normalized is None:
        return None
    rp = _rp()
    # Resolve credentials only after identity and endpoint validation. Merely scanning an
    # unrelated entry must not read its profile-scoped secret.
    key_env = _clean(normalized.get("key_env"))
    api_key = get_secret_str(key_env, "").strip() if key_env and resolve_credentials else ""
    result: dict[str, Any] = {
        "name": normalized["name"], "base_url": normalized["base_url"],
        "api_key": api_key or _clean(normalized.get("api_key")),
        "model": _clean(normalized.get("model")),
    }
    # Command that PRINTS a short-lived credential; wrapped in a per-request token provider.
    key_cmd = _clean(normalized.get("key_cmd"))
    if key_cmd:
        result["key_cmd"] = key_cmd
    lift_source = (
        {**normalized, "extra_headers": entry["extra_headers"]}
        if "extra_headers" in entry else normalized
    )
    _lift_common_custom_fields(
        lift_source, result, provider_key=_clean(ep_name), key_env=key_env,
        api_mode=rp._parse_api_mode(normalized.get("api_mode")),
    )
    return result


def _match_new_style_provider(
    requested_norm: str, providers: dict[str, Any], *, resolve_credentials: bool = True,
) -> Optional[tuple[dict[str, Any], Any]]:
    """Scan ``providers:`` (new-style, keyed) for ``requested_norm``; ``(entry, config key)``.
    Exact ``provider_key`` matches win over display-name aliases across all entries."""
    from hermes_cli.config import is_provider_enabled
    enabled = [
        (ep_name, entry) for ep_name, entry in providers.items()
        # ``providers.<name>.enabled: false`` entries stay in config but are invisible here.
        if isinstance(entry, dict) and is_provider_enabled(entry)
    ]
    for key_only in (True, False):
        for ep_name, entry in enabled:
            aliases = (
                custom_provider_aliases("", str(ep_name)) if key_only
                else custom_provider_aliases(str(entry.get("name", "") or ep_name), str(ep_name))
            )
            if requested_norm not in aliases:
                continue
            result = _materialize_new_style_provider(str(ep_name), entry, resolve_credentials=resolve_credentials)
            if result is not None:
                return result, ep_name
    return None


def _materialize_legacy_custom_provider(entry: dict[str, Any]) -> Optional[dict[str, Any]]:
    name, base_url = entry.get("name"), entry.get("base_url")
    if not isinstance(name, str) or not isinstance(base_url, str):
        return None
    provider_key = _clean(entry.get("provider_key", ""))
    result = {"name": name.strip(), "base_url": base_url.strip(), "api_key": _clean(entry.get("api_key", ""))}
    key_cmd = _clean(entry.get("key_cmd", ""))
    if key_cmd:
        result["key_cmd"] = key_cmd
    model_name = _clean(entry.get("model", ""))
    if model_name:
        result["model"] = model_name
    _lift_common_custom_fields(
        entry, result, provider_key=provider_key, key_env=_clean(entry.get("key_env", "")),
        api_mode=_rp()._parse_api_mode(entry.get("api_mode")),
    )
    return result


def _match_legacy_custom_provider(requested_norm: str, custom_providers) -> Optional[tuple[dict[str, Any], dict]]:
    """Scan the legacy ``custom_providers:`` list for ``requested_norm``; ``(result, matched entry)``.
    Exact ``provider_key`` matches win over display-name aliases across all entries."""
    valid = [
        (entry, entry.get("name"), _clean(entry.get("provider_key", "")))
        for entry in custom_providers
        if isinstance(entry, dict)
        and isinstance(entry.get("name"), str)
        and isinstance(entry.get("base_url"), str)
    ]
    for key_only in (True, False):
        for entry, name, provider_key in valid:
            aliases = (
                custom_provider_aliases("", provider_key) if key_only
                else custom_provider_aliases(name, provider_key)
            )
            if requested_norm not in aliases:
                continue
            result = _materialize_legacy_custom_provider(entry)
            if result is not None:
                return result, entry
    return None


def is_builtin_xai_route(provider: str) -> bool:
    """``xai`` / ``xai-oauth`` under any accepted spelling (``grok``, ``x-ai``), unless a
    ``providers:`` entry owns the route, as it does for the client: the client resolver tries the
    spelling as written, then the canonical name, so a ``providers.xai`` relay owns ``grok`` too."""
    canonical = normalize_provider(provider or "")
    return canonical in {"xai", "xai-oauth"} and not any(
        has_named_custom_provider(name) for name in dict.fromkeys((provider, canonical)))


def _get_named_custom_provider(
    requested_provider: str, *, config: Optional[dict[str, Any]] = None,
    resolve_credentials: bool = True,
) -> Optional[dict[str, Any]]:
    """Resolve a named endpoint. Creation-time config copying supplies its own config snapshot
    and skips credential reads; ordinary runtime callers keep their existing scoped resolution."""
    found = _select_named_custom_provider(requested_provider, config=config, resolve_credentials=resolve_credentials)
    return found[0] if found else None


def named_custom_provider_config_path(requested_provider: str, config: dict[str, Any]) -> Optional[tuple]:
    """The config path (``("providers", key)`` / ``("custom_providers", index)``) of the ONE entry
    the runtime routes *requested_provider* through, else None. Reads no credential."""
    found = _select_named_custom_provider(requested_provider, config=config, resolve_credentials=False)
    return found[1] if found else None


def custom_provider_config_path_for_url(base_url: Any, config: dict[str, Any]) -> Optional[tuple]:
    """The config path of the entry a bare ``custom`` route at *base_url* takes its key from: the
    first compatible ``custom_providers`` / ``providers`` entry with that URL (trailing slash
    ignored), the same owner the credential pool seeds from. Reads no credential."""
    url = str(base_url or "").strip().rstrip("/")
    if not url or isinstance(config.get("custom_providers"), dict):
        return None
    for entry in _rp().get_compatible_custom_providers(config) or ():
        if isinstance(entry, dict) and str(entry.get("base_url") or "").strip().rstrip("/") == url:
            return _compatible_entry_path(config, entry)
    return None


def _select_named_custom_provider(
    requested_provider: str, *, config: Optional[dict[str, Any]], resolve_credentials: bool,
) -> Optional[tuple[dict[str, Any], Optional[tuple]]]:
    """``(resolved entry, its config path)`` for the first usable match: ``providers:`` first,
    then the legacy list view."""
    requested_norm = _normalize_custom_provider_name(requested_provider or "")
    if not requested_norm or requested_norm == "auto":
        return None
    shadowed = _shadowed_by_builtin(requested_norm)
    rp = _rp()
    if config is None:
        config = rp.load_config()
    providers = config.get("providers")
    if shadowed and isinstance(providers, dict):
        # A bare built-in name (any case) means the user's ``providers:`` entry under that KEY when
        # the entry declares its own endpoint; a tuning-only block (no base_url) keeps the built-in.
        providers = builtin_named_entries(requested_norm, providers)
    found = (
        _match_new_style_provider(requested_norm, providers, resolve_credentials=resolve_credentials)
        if isinstance(providers, dict) else None
    )
    if found:
        return found[0], ("providers", found[1])
    if shadowed:
        return None
    if isinstance(config.get("custom_providers"), dict):
        logger.warning("custom_providers in config.yaml is a dict, not a list. "
                       "Each entry must be prefixed with '-' in YAML. "
                       "Run 'hermes doctor' for details.")
        return None
    custom_providers = rp.get_compatible_custom_providers(config)
    found = _match_legacy_custom_provider(requested_norm, custom_providers) if custom_providers else None
    return (found[0], _compatible_entry_path(config, found[1])) if found else None


def _compatible_entry_path(config: dict[str, Any], entry: dict[str, Any]) -> Optional[tuple]:
    """Where a ``get_compatible_custom_providers`` entry lives in *config*. The view keeps the first
    of identical legacy entries, so the first raw entry normalizing to it is its source."""
    from hermes_cli.config_providers import _normalize_custom_provider_entry
    providers = config.get("providers")
    key = entry.get("provider_key")
    if key and isinstance(providers, dict):
        return next((("providers", k) for k in providers if str(k).strip() == key), None)
    legacy = config.get("custom_providers")
    return next((("custom_providers", i) for i, raw in enumerate(legacy if isinstance(legacy, list) else ())
                 if _normalize_custom_provider_entry(raw) == entry), None)


def has_named_custom_provider(requested_provider: str) -> bool:
    """True when config defines a ``providers:`` / ``custom_providers:`` entry matching the request
    (public wrapper so e.g. the cronjob tool need not reach into a private helper)."""
    try:
        return _rp()._get_named_custom_provider(requested_provider) is not None
    except Exception:
        return False


def _codex_provider_id_from_entry(requested_provider: str, entry: Optional[dict[str, Any]]) -> Optional[str]:
    if not entry or _normalize_custom_provider_name(requested_provider or "") in {"", "custom"}:
        return None
    return custom_provider_slug(str(entry.get("name") or ""), str(entry.get("provider_key") or "")).split(":", 1)[1] or None


def codex_model_provider_id(requested_provider: str, *, config: Optional[dict[str, Any]] = None) -> Optional[str]:
    """Codex ``[model_providers.<id>]`` key for a configured named custom provider — its ``custom:``
    identity without the prefix (the ``providers:`` config key; legacy ``custom_providers:`` entries
    use their normalized display name). None for bare ``custom``, aliases that resolve to custom
    (ollama, vllm, …) and unknown names: codex has no stable id to look up for those (#75186)."""
    if _normalize_custom_provider_name(requested_provider or "") in {"", "custom"}:
        return None
    try:
        entry = (_rp()._get_named_custom_provider(requested_provider) if config is None
                 else _get_named_custom_provider(requested_provider, config=config))
    except Exception:
        return None
    return _codex_provider_id_from_entry(requested_provider, entry)


# ── identity recovery (bare "custom" -> durable ``custom:<name>``) ─────────────────────────


def _find_custom_entry(
    matches: Callable[[dict[str, Any], str], bool],
    *,
    config: Optional[dict[str, Any]] = None,
    resolve_credentials: bool = False,
) -> Optional[dict[str, Any]]:
    """First enabled entry in ``providers:`` then legacy ``custom_providers:`` where
    ``matches(raw_entry, name_hint)`` holds, materialized directly from the matched entry
    without re-resolving by display-name alias."""
    from hermes_cli.config import is_provider_enabled
    from hermes_cli.config_providers import _normalize_custom_provider_entry
    rp = _rp()
    try:
        config = rp.load_config() if config is None else config
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None
    owned = set()
    providers = config.get("providers")
    if isinstance(providers, dict):
        for ep_name, entry in providers.items():
            if not (isinstance(entry, dict) and is_provider_enabled(entry)):
                continue
            normalized = _normalize_custom_provider_entry(entry, provider_key=str(ep_name))
            if normalized is None:
                continue
            slug = custom_provider_slug(str(ep_name), str(ep_name))
            owned.add(slug)
            if matches(normalized, str(ep_name)):
                materialized = _materialize_new_style_provider(
                    str(ep_name), normalized, resolve_credentials=resolve_credentials,
                )
                if materialized is not None:
                    return materialized
    try:
        custom_providers = rp.get_compatible_custom_providers(config)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        custom_providers = None
    for entry in custom_providers or []:
        name = entry.get("name") if isinstance(entry, dict) else None
        if not (isinstance(name, str) and name.strip()):
            continue
        slug = custom_provider_slug(name, str(entry.get("provider_key", "") or ""))
        if slug in owned and not entry.get("provider_key"):
            continue
        if matches(entry, str(entry.get("provider_key") or name)):
            materialized = _materialize_legacy_custom_provider(entry)
            if materialized is not None:
                return materialized
    return None


def _matching_custom_identities(matches: Callable[[dict[str, Any]], bool],
                                config: Optional[dict[str, Any]] = None) -> list[str]:
    """Every enabled entry where ``matches(entry)`` holds, in config order, as canonical
    ``custom:<name>`` slugs. A legacy entry whose slug a ``providers:`` entry with an endpoint owns
    never matches: runtime resolution runs that one. *config* defaults to the active profile's.

    Separate from :func:`_find_custom_identity` because some signals (a model id) can select more
    than one entry, and the caller has to know that rather than take the first."""
    from hermes_cli.config import is_provider_enabled
    rp = _rp()
    try:
        config = rp.load_config() if config is None else config
    except Exception:
        logger.debug("custom identity lookup could not load config", exc_info=True)
        return []
    found: list[str] = []
    owned = set()
    providers = config.get("providers")
    if isinstance(providers, dict):
        for ep_name, entry in providers.items():
            if not (isinstance(entry, dict) and is_provider_enabled(entry)):
                continue
            slug = custom_provider_slug(str(ep_name), str(ep_name))
            if _entry_url(entry):
                owned.add(slug)
            if matches(entry):
                found.append(slug)
    try:
        custom_providers = rp.get_compatible_custom_providers(config)
    except Exception:
        logger.debug("custom identity lookup could not read custom_providers", exc_info=True)
        custom_providers = None
    for entry in custom_providers or []:
        name = entry.get("name") if isinstance(entry, dict) else None
        if isinstance(name, str) and name.strip() and matches(entry):
            slug = custom_provider_slug(name, str(entry.get("provider_key", "") or ""))
            if slug in owned and not entry.get("provider_key"):
                continue
            found.append(slug)
    return list(dict.fromkeys(found))


def _find_custom_identity(matches: Callable[[dict[str, Any]], bool],
                          config: Optional[dict[str, Any]] = None, prefer: Optional[str] = None) -> Optional[str]:
    """First enabled entry in ``providers:`` then legacy ``custom_providers:`` where ``matches(entry)``
    holds (*prefer* when it is one of them), as its canonical ``custom:<name>`` slug. A legacy entry
    whose slug a ``providers:`` entry with an endpoint owns never matches: runtime resolution runs that one.
    *config* defaults to the active profile's."""
    found = _matching_custom_identities(matches, config)
    if prefer is not None and prefer in found:
        return prefer
    return found[0] if found else None


def find_custom_provider_identity(base_url: str) -> Optional[str]:
    """Map an endpoint URL back to its canonical ``custom:<name>`` menu key. Session persistence
    stores the agent's *resolved* provider, which for every named custom endpoint is the literal
    string ``"custom"`` — the entry name is lost, and the api_key is deliberately never persisted."""
    target = _route_key(base_url)
    if not target:
        return None
    return _find_custom_identity(lambda entry: _route_key(_entry_url(entry)) == target)


def _model_id_matches(value: Any, target: str) -> bool:
    return isinstance(value, str) and value.strip().lower() == target


def find_custom_provider_identity_by_model(model: str) -> Optional[str]:
    """Map a model id back to the ``custom:<name>`` entry that serves it — companion to
    :func:`find_custom_provider_identity` for persistence paths where no base_url survived the
    round-trip (the session row always stores the model name).

    A model id is a *weak* signal: two scopes of one relay routinely offer the same model per
    account, and several entries then serve it. Answering the first would name whichever entry sits
    first in ``providers:`` and bill its credential — the same wrong-scope failure as #118285, one
    layer down. Ambiguity answers ``None`` so the caller can fall through to a signal that does name
    a scope (the configured provider) instead of inventing one. Only entries with an endpoint compete:
    a built-in settings block listing the model (``providers.openai: {models: ...}``) routes nowhere,
    so it never makes a relay's model ambiguous."""
    target = str(model or "").strip().lower()
    if not target:
        return None
    found = (_matching_custom_identities(lambda entry: bool(_entry_url(entry)) and _entry_serves_model(entry, target))
             or _matching_custom_identities(lambda entry: _entry_serves_model(entry, target)))
    return found[0] if len(found) == 1 else None


def _entry_serves_model(entry: dict[str, Any], target: str) -> bool:
    if any(_model_id_matches(entry.get(key), target) for key in ("model", "default_model")):
        return True
    models = entry.get("models")
    if isinstance(models, dict):
        return any(str(mid).strip().lower() == target for mid in models)
    if isinstance(models, list):
        return any(_model_id_matches(item.get("id") or item.get("name") if isinstance(item, dict) else item, target)
                   for item in models)
    return False


def routed_custom_identity(base_url: Optional[str], model: Optional[str],
                           config: Optional[dict[str, Any]] = None, held: Optional[str] = None) -> Optional[str]:
    """The configured ``custom:<name>`` entry a bare ``custom`` pick (the billing class every named
    endpoint reports) names: on *base_url*, the entry also serving *model* beats the first one there;
    without a URL the model alone names it. Among entries serving *model*, the *held* one (the
    profile's own; by default the entry holding a bare ``custom`` block's own key) wins over config order."""
    url = _route_key(base_url)
    target = str(model or "").strip().lower()
    if held is None and url:
        decided, keyed = bare_custom_key_owner(base_url, config)
        if decided and keyed:
            held = custom_provider_slug(str(keyed[1].get("name") or ""), str(keyed[1].get("provider_key") or ""))

    def on_url(entry: dict[str, Any]) -> bool:
        return not url or _route_key(_entry_url(entry)) == url
    return ((target and _find_custom_identity(lambda e: on_url(e) and _entry_serves_model(e, target), config, held))
            or (url and _find_custom_identity(on_url, config, held)) or None)


def _endpoint_identity(base_url: str) -> Optional[str]:
    """The menu identity that owns ``base_url``: a configured entry, else the managed server."""
    identity = find_custom_provider_identity(base_url)
    if identity:
        return identity
    # The managed server has no custom-provider config entry. Recover its menu key
    # from the ownership-checked endpoint, never from a model name or a fixed port.
    from hermes_cli.local_runtime.endpoint import _state_endpoint
    endpoint = _state_endpoint()
    if endpoint and _route_key(base_url) == _route_key(endpoint["base_url"]):
        return "llamacpp"
    return None


def empty_provider_identity(base_url: Optional[str], model: Optional[str]) -> Optional[str]:
    """The entry a row with a model but no provider ran on (#132648). Its saved URL/api_mode may be
    stamps from turns that already went to the wrong provider, so an entry that declares the model wins;
    the URL's owner is the fallback for entries that list no models."""
    target = str(model or "").strip().lower()
    if target and (identity := find_custom_provider_identity_by_model(target)):
        return identity
    url = _route_key(base_url)
    return _find_custom_identity(lambda entry: _route_key(_entry_url(entry)) == url) if url else None


def canonical_custom_identity(*, base_url: Optional[str] = None, config_provider: Optional[str] = None,
                              model: Optional[str] = None, requested: Optional[str] = None) -> Optional[str]:
    """Recover the durable menu identity for a bare custom provider. Match a configured
    endpoint first, then the ownership-checked managed server, then a configured model or
    provider. Every session persistence/restore path shares this lookup."""
    rp = _rp()
    if base_url and _clean(requested).lower() in ("", "custom") and bare_custom_withheld(base_url):
        return None  # a bare block with its own key beside another account's entries stays bare
    # The entry the live agent resolved (*requested*) while it still serves base_url, else its owner.
    identity = session_provider_identity("custom", requested, base_url) if base_url else "custom"
    if identity != "custom":
        # Entries sharing one relay URL differ by key and model: healing onto the URL's first entry
        # bills its key for a model it never declared (#143568), so the one serving *model* wins.
        if identity != _clean(requested):  # no model: the URL's owner (the bare key's entry, routed_custom_identity)
            identity = routed_custom_identity(base_url, model) or identity
        return identity
    identity = find_custom_provider_identity_by_model(model) if model else None
    if identity:
        return identity
    candidate = str(config_provider or "").strip()
    if not candidate:
        try:
            candidate = str(rp._get_model_config().get("provider") or "").strip()
        except Exception:
            candidate = ""
    if not candidate:
        candidate = os.environ.get("HERMES_INFERENCE_PROVIDER", "").strip()
    candidate_norm = _normalize_custom_provider_name(candidate)
    # A bare/non-routable candidate cannot heal a bare custom override.
    if not candidate_norm or candidate_norm in {"custom", "auto", "openrouter"}:
        return None
    # Only when it resolves to a configured entry — never invent a ``custom:<x>`` resolution
    # can't honor. ``candidate`` may be the entry's DISPLAY NAME, not the durable identity of a
    # keyed ``providers:`` entry — re-resolve via its endpoint so every path returns the same
    # config-key slug.
    try:
        entry = rp._get_named_custom_provider(candidate)
    except Exception:
        return None
    if entry is None:
        return None
    # The candidate's OWN identity. A base_url reverse lookup returns the first scope on a shared
    # endpoint — naming, and billing, the wrong one (#118285). The endpoint stays a fallback for an
    # entry that carries no identity of its own.
    identity = custom_provider_slug(str(entry.get("name") or ""), str(entry.get("provider_key") or ""))
    if identity:
        return identity
    try:
        identity = find_custom_provider_identity(str(entry.get("base_url") or ""))
    except Exception:
        return None
    return identity or custom_provider_slug(candidate_norm)


def session_provider_identity(provider: Any, requested_provider: Any, base_url: Any, model: Any = None, *,
                              config: Optional[dict[str, Any]] = None) -> str:
    """A session's identity: the requested entry while it still serves ``base_url``, else the endpoint's
    owner, else the adapter. A name for an entry that left ``base_url`` pairs its new key with the old
    endpoint on resume, so with an endpoint known the model and config fallbacks never apply."""
    adapter = _clean(provider)
    if adapter.lower() != "custom":
        return adapter
    requested = _clean(requested_provider)
    url = _route_key(base_url)
    if url and requested.lower() not in {"", "custom", "auto"}:
        entry = _get_named_custom_provider(requested, config=config, resolve_credentials=False)
        if entry and _route_key(_entry_url(entry)) == url:
            return requested
    if url:
        return _endpoint_identity(_clean(base_url)) or adapter
    return canonical_custom_identity(model=_clean(model) or None) or adapter


def is_routable_provider(provider: Optional[str]) -> bool:
    """Whether a provider name currently resolves to a routable route. Empty/None/``auto`` is
    vacuously routable (agent build falls back to the configured default). Bare ``custom`` is the
    resolved billing class shared by every named entry — not a routable identity; restore paths
    must heal it (:func:`canonical_custom_identity`) or fall back. Anything else is routable iff the
    full chain (built-in -> ``providers:`` -> ``custom_providers:`` -> models.dev) resolves it."""
    name = str(provider or "").strip()
    if not name or name.lower() == "auto":
        return True
    if name.lower() == "custom":
        return False
    try:
        from hermes_cli.providers import resolve_provider_full
        rp = _rp()
        config = rp.load_config()
        return resolve_provider_full(name, config.get("providers"), rp.get_compatible_custom_providers(config)) is not None
    except Exception:
        return False


# ── runtime builders ───────────────────────────────────────────────────────────────────────


def _owning_entry(rp, base_url: str, provider_name: Optional[str] = None) -> Optional[dict[str, Any]]:
    """The ``providers:`` entry that owns a custom endpoint, from the frozen route's config when the
    session froze one (a live edit then neither drops nor reassigns it)."""
    frozen = rp._FROZEN_RUNTIME_CONFIG.get()
    match = custom_entry_for_endpoint(base_url, provider_name, frozen)
    return match[1] if match else None


def _owning_entry_credential(rp, base_url: str) -> tuple[bool, Any]:
    """``(declared, key)`` for a route whose URL a ``providers:`` entry owns (a bare ``custom``
    route, or a built-in route whose URL came from ``model.base_url``).
    ``declared`` is False when no entry owns the URL or it names no credential; the caller then keeps
    its implicit env fallbacks. Otherwise ``key`` is the entry's own (key_cmd first, as on the named
    path), or "" when it resolves to nothing: no other account's env key may stand in for it."""
    entry = _owning_entry(rp, base_url)
    if entry is None or not entry_declares_credential(entry):
        return False, ""
    return True, _entry_credential(rp, entry, str(entry.get("name") or "custom"))


def owned_config_url_credential(
    base_url: str, model_cfg: dict[str, Any], provider: str, *, declaration_only: bool = False,
) -> tuple[bool, Any]:
    """:func:`_owning_entry_credential` for a built-in route running on ``model.base_url``: an entry
    that owns that URL and declares a credential supplies it, never the built-in's env/pool key.
    A built-in's own canonical endpoint is the exception: no ``providers:`` row owns that URL."""
    rp = _rp()
    cfg_url = rp._config_base_url_for_provider(model_cfg, provider)
    if not cfg_url or cfg_url != _clean(base_url).rstrip("/"):
        return False, ""
    # A built-in's own endpoint is not a custom entry's to own. A picker-pinned session carries that
    # canonical URL explicitly; a ``providers:`` row that merely points at the same host must not
    # take the built-in route's credential (its Console key then goes out as an OAuth bearer).
    from hermes_cli.auth import PROVIDER_REGISTRY
    builtin = PROVIDER_REGISTRY.get(str(provider).strip().lower())
    if builtin and _clean(builtin.inference_base_url).rstrip("/") == cfg_url:
        return False, ""
    if declaration_only:
        # A preview must not resolve a key or construct a command token provider.
        entry = _owning_entry(rp, base_url)
        return entry is not None and entry_declares_credential(entry), ""
    return _owning_entry_credential(rp, base_url)


def declared_endpoint_key(provider: str, base_url: str, config: dict[str, Any]) -> str | None:
    """No declaration returns None. Ambiguous or unusable declarations veto automatic reads."""
    from hermes_cli.config_providers import get_compatible_custom_providers
    from hermes_cli.providers import _is_static_canonical

    def destination(url: str) -> str:
        if provider == "openai-codex":
            from agent.account_usage import _codex_backend_urls
            return _codex_backend_urls(url)[0]
        return url.rstrip("/")

    # Count owners before checking credentials or provider, using the same
    # usage endpoint as the fetcher. Never select the first matching alias.
    target = destination(base_url)
    matches = [entry for entry in get_compatible_custom_providers(config)
               if (url := _clean(entry.get("base_url"))) and _route_key(destination(url)) == _route_key(target)]
    if not matches:
        return None
    if len(matches) != 1:
        return ""
    entry = matches[0]
    name = _clean(entry.get("name"))
    # A retained chat, not the mutable default, names the adapter. A named
    # built-in declaration may not be used as another adapter's mirror.
    owner = normalize_provider(_clean(entry.get("provider_key")) or name, overlay_profiles=[])
    if _is_static_canonical(owner) and owner != provider:
        return ""
    if _clean(entry.get("key_cmd")) or destination(_clean(entry.get("base_url"))) != target:
        return ""
    return _declared_usage_key(entry, name)


def _declared_usage_key(entry: dict[str, Any], name: str) -> str:
    from hermes_cli.config_providers import provider_declaration_current, provider_declaration_source
    from hermes_cli.runtime_provider_backends import current_env_binding

    source = provider_declaration_source(entry)
    if source is None:
        return ""
    rp = _rp()
    key = _entry_credential(rp, entry, name)
    inline = rp.has_usable_secret(_clean(entry.get("api_key")))
    if not key or not provider_declaration_current(source, entry, inline=inline, binding_current=current_env_binding):
        return ""
    if inline:
        return key
    variable = _clean(entry.get("key_env") or entry.get("api_key_env"))
    return key if variable and current_env_binding(variable, key) else ""


def _entry_credential(rp, entry: dict[str, Any], name: str) -> Any:
    """A ``providers:`` entry's own credential, for the named and the URL-matched bare routes alike:
    ``key_cmd`` (minted per request) first, else the first usable of ``api_key`` / ``key_env``, else "".
    A placeholder ``api_key`` never hides a working ``key_env``."""
    key_cmd = _clean(entry.get("key_cmd"))
    if key_cmd:
        from agent.command_token_source import build_command_token_provider
        if (token_provider := build_command_token_provider(key_cmd, name)) is not None:
            return token_provider
    candidates = (_clean(entry.get("api_key")), _key_env_secret(entry, f"custom provider '{name}'"))
    return next((c for c in candidates if rp.has_usable_secret(c)), "")


def _custom_pool_pick(
    rp, base_url: str, provider_name: Any, *, probe: bool = False,
    owner_entry: Optional[dict[str, Any]] = None, api_mode: Optional[str] = None,
) -> Optional[tuple[str, Any, str]]:
    """``(pool_key, pool, key)`` from the first credential pool that owns this custom endpoint, else
    None. A pool the owning entry shares with a same-named built-in yields only the entry's rows,
    and only those bound to this endpoint's origin (entry_scoped_pool). ``probe`` takes the row the
    pool's strategy would select (``choose``) without counting it or rotating the pool."""
    try:
        if owner_entry is not None:
            from agent.credential_pool import _norm_url, _normalize_custom_pool_name, _pool_keys_for_custom_entry
            from agent.custom_entry_pool import same_custom_pool_endpoint
            entry_url = _norm_url(owner_entry.get("base_url"))
            hint = (
                _custom_entry_opencode_family(owner_entry, entry_url)
                or str(owner_entry.get("provider_key") or owner_entry.get("name") or "")
            )
            allow_oc = not (owner_entry.get("api_mode") or owner_entry.get("transport"))
            if entry_url and not same_custom_pool_endpoint(
                _norm_url(base_url), entry_url, provider_name=hint, allow_opencode=allow_oc,
            ):
                return None
            norm_name = _normalize_custom_pool_name(str(owner_entry.get("name") or owner_entry.get("provider_key") or ""))
            raw_keys, owner = _pool_keys_for_custom_entry(norm_name, owner_entry), owner_entry
        else:
            # A frozen route's entry owns the pool, never the live one (a live URL edit would drop it).
            frozen = rp._FROZEN_RUNTIME_CONFIG.get()
            scope = {} if frozen is None else {"config": frozen}
            raw_keys = list(rp.custom_provider_pool_key_candidates(base_url, provider_name, **scope))
            owner = _owning_entry(rp, base_url, provider_name)
    except Exception:  # an unreadable config or auth store leaves the route to its config credential
        logger.debug("Custom pool lookup for %s failed", base_url, exc_info=True)
        raw_keys, owner = [], None
    # Order-preserving dedupe of normalized keys.
    candidates = list(dict.fromkeys(k for k in (str(key or "").strip().lower() for key in raw_keys) if k))
    from agent.credential_pool import CredentialPool
    for pool_key in candidates:
        try:
            if (pool := entry_scoped_pool(rp.load_pool(pool_key), pool_key, owner, base_url, api_mode=api_mode)) is None:
                continue
            if not pool.has_credentials():
                entry = None
            elif isinstance(pool, CredentialPool):
                pick_kw = {"endpoint_url": base_url, "api_mode": api_mode, "owner_entry": owner}
                entry = pool.choose(**pick_kw) if probe else pool.select(**pick_kw)
            else:
                entry = pool.choose() if probe else pool.select()
            pool_api_key = rp._pool_entry_api_key(entry) if entry is not None else ""
            if pool_api_key:
                return pool_key, pool, pool_api_key
        except Exception:  # one unreadable pool must not hide the next candidate's
            logger.debug("Custom pool %s unreadable", pool_key, exc_info=True)
            continue
    return None


def _named_entry_key(rp, entry: dict[str, Any], base_url: str, name: str) -> Any:
    """A named entry's credential when no pool serves it: its own (:func:`_entry_credential`), else,
    for an entry that declares none, the host-gated env keys."""
    return _entry_credential(rp, entry, name) or next(
        (c for c in ([] if entry_declares_credential(entry) else rp._host_gated_env_key_candidates(base_url, ollama=False))
         if rp.has_usable_secret(c)), "")


def _try_resolve_from_custom_pool(
    base_url: str, provider_label: str, api_mode_override: Optional[str] = None,
    provider_name: Optional[str] = None, *, owner_entry: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Runtime dict from the first credential pool that owns this custom endpoint (see
    :func:`_custom_pool_pick`), else None."""
    rp = _rp()
    resolved_mode = api_mode_override or rp._detect_api_mode_for_url(base_url) or "chat_completions"
    picked = _custom_pool_pick(rp, base_url, provider_name, owner_entry=owner_entry, api_mode=resolved_mode)
    if picked is None:
        return None
    pool_key, pool, pool_api_key = picked
    if not rp.has_usable_secret(pool_api_key) and rp._loopback_hostname(base_url_hostname(base_url)):
        # Legacy configs used short placeholder keys ('123', 'm') for local no-auth services;
        # has_usable_secret's 4-char floor rejects them. Every other resolution path substitutes
        # "no-key-required" for a loopback endpoint with no usable secret; this pool path was the
        # one gap (issue #86864).
        pool_api_key = "no-key-required"
    return rp._runtime(provider_label, resolved_mode,
                       base_url, pool_api_key, source=f"pool:{pool_key}", credential_pool=pool)


def _resolve_custom_entry_credentials(
    entry: dict[str, Any], base_url: str, *, api_mode: Optional[str] = None,
) -> tuple[Any, Any]:
    """Resolve ``(api_key, credential_pool)`` for an already-selected custom entry without
    re-searching by bare URL (which could pick a legacy ``custom_providers`` entry sharing the URL)."""
    rp = _rp()
    url = base_url.strip().rstrip("/")
    provider_name = entry.get("provider_key") or entry.get("name")
    pool_result = rp._try_resolve_from_custom_pool(
        url, "custom", api_mode or entry.get("api_mode"), provider_name=provider_name, owner_entry=entry,
    )
    if pool_result is not None:
        return pool_result.get("api_key") or "no-key-required", pool_result.get("credential_pool")
    name = str(entry.get("name") or entry.get("provider_key") or "custom")
    return _named_entry_key(rp, entry, url, name) or "no-key-required", None


def _custom_provider_request_overrides(custom_provider: dict[str, Any]) -> dict[str, Any]:
    extra_body = custom_provider.get("extra_body")
    if not isinstance(extra_body, dict) or not extra_body:
        return {}
    return {"extra_body": dict(extra_body)}


def _apply_custom_provider_extras(custom_provider: dict[str, Any], target_model: Optional[str], result: dict[str, Any]) -> None:
    """Copy model / capabilities / extra_headers / request_overrides onto a
    resolved custom runtime. An explicit ``target_model`` wins over the provider's configured
    default (auxiliary slots / background-review resolve a concrete model and must not fall back to
    ``default_model``). ``extra_headers`` may carry credentials — NEVER log them."""
    model_name = target_model or custom_provider.get("model")
    if model_name:
        result["model"] = model_name
    _lift_model_capabilities(custom_provider, model_name, result)

    if custom_provider.get("extra_headers"):
        result["extra_headers"] = dict(custom_provider["extra_headers"])
    request_overrides = _custom_provider_request_overrides(custom_provider)
    if request_overrides:
        result["request_overrides"] = {**(result.get("request_overrides") or {}), **request_overrides}


class LocalRuntimeUnavailableError(ValueError):
    """The selected model is the managed local runtime and its server is not serving.

    Typed so readiness probes can say "configured, but the local server is down" instead of
    "nothing configured": provider onboarding cannot start a local server.
    """

    error_code = "local_runtime_unavailable"

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


def _resolve_llamacpp_runtime(requested_provider: str, explicit_api_key: Optional[str]) -> dict[str, Any]:
    """Managed llama.cpp runtime: the supervised (or detected external) server, or a typed error.
    No server => say so and stop; falling through to the generic custom path would surface "local
    server is off" as OpenRouter's baffling "401 Invalid API key". The switch's state picks the
    message (server off → point at the switch; else the setup pane)."""
    rp = _rp()
    try:
        from hermes_cli.local_runtime.endpoint import resolve_llamacpp_endpoint
        endpoint = resolve_llamacpp_endpoint(config=rp.load_config())
    except Exception:
        endpoint = None
    if endpoint:
        return rp._runtime("custom", "chat_completions", endpoint["base_url"],
                           (explicit_api_key or "").strip() or endpoint["api_key"] or "no-key-required", source="local-runtime",
                           requested_provider=requested_provider)
    try:
        enabled = bool((rp.load_config().get("local_runtime") or {}).get("enabled"))
    except Exception:
        enabled = False
    if enabled:
        raise LocalRuntimeUnavailableError("The local model server isn't running. It may still be "
                                           "starting — try again in a moment, or switch to another "
                                           "model with /model.", retryable=True)
    # Every chat surface (messaging, TUI, Webapp) shows this sentence, so it names both places a
    # user can start the server and no Desktop-only pane; the Desktop client links its pane itself.
    raise LocalRuntimeUnavailableError("The local model server is turned off. Start it from the Hermes "
                                       "desktop app or `hermes model` → Local models, or switch to "
                                       "another model with /model.")


def _custom_runtime(rp, base_url: str, api_key: Any, api_mode: Optional[str], **extra: Any) -> dict[str, Any]:
    """``custom`` runtime dict with URL-detected api_mode fallback and the no-auth placeholder."""
    return rp._runtime("custom", api_mode or rp._detect_api_mode_for_url(base_url) or "chat_completions", base_url,
                       api_key or "no-key-required", **extra)


# Aliases for direct REST APIs not modeled in PROVIDER_REGISTRY, so ``provider: openai`` (aux slots,
# background review, curator, MoA slots, the main model) resolves to a working ``custom`` endpoint
# instead of "Unknown provider" and a silent fall-back to the main model (#116055).
_DIRECT_API_BASE_URLS: dict[str, str] = {"openai": "https://api.openai.com/v1"}


def expand_direct_api_alias(provider: Optional[str], existing_base: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """``provider: openai`` → custom + the user's OpenAI endpoint, api.openai.com/v1 only as the last resort.

    The ONE normalization both aux paths (``agent.auxiliary_client`` and ``resolve_runtime_provider``)
    apply, so the same ``auxiliary.<task>.provider`` value routes identically everywhere. A
    ``providers.openai`` entry keeps the provider name so the named-custom branch applies its base_url
    and key; otherwise ``OPENAI_BASE_URL`` (a proxy/gateway the OPENAI_API_KEY was issued for) wins over
    the public endpoint — sending the proxy key to api.openai.com 401s and then quarantines a valid key.
    """
    if not provider:
        return provider, existing_base
    target_base = _DIRECT_API_BASE_URLS.get(provider.strip().lower())
    if target_base is None or _rp()._get_named_custom_provider(provider) is not None:
        return provider, existing_base
    return "custom", (existing_base or "").strip() or get_secret_str("OPENAI_BASE_URL", "").strip().rstrip("/") or target_base


def _resolve_direct_alias_runtime(requested_provider: str, explicit_api_key: Optional[str],
                                  explicit_base_url: str) -> dict[str, Any]:
    """Bare ``custom`` + explicit base_url (e.g. a ``model_aliases:`` direct alias)."""
    rp = _rp()
    base_url = explicit_base_url.strip().rstrip("/")
    # Pool first — mirrors the named-custom path so bare `provider: custom` with a configured
    # custom_providers entry gets its api_key from the pool instead of env fallbacks. An explicit
    # launch key still wins over the pool (R2-M1).
    explicit_key = (explicit_api_key or "").strip()
    has_explicit_key = rp.has_usable_secret(explicit_key)
    pool_result = None if has_explicit_key else rp._try_resolve_from_custom_pool(base_url, "custom", None)
    if pool_result:
        pool_result["source"] = "direct-alias"
        pool_result["requested_provider"] = requested_provider
        return pool_result
    # OLLAMA_API_KEY gets its own gate here: without it a `model_aliases:` entry pointing at
    # Ollama Cloud resolved no key at all.
    # ``model.api_key`` / ``model.key_env`` only when this alias endpoint IS the configured bare
    # ``custom`` model.base_url (#67453); a same-URL entry with another key no longer lends its pool.
    # A ``providers:`` entry that owns the URL and declares a credential supplies it instead of
    # the host-gated env keys (on the entry's built-in's host those are another account's).
    declared, entry_key = _owning_entry_credential(rp, base_url)
    model_cfg = rp._get_model_config()
    own_block = _is_model_base_url(model_cfg, base_url) and _clean(model_cfg.get("provider")).lower() == "custom"
    model_literal = _clean(model_cfg.get("api_key") or model_cfg.get("api")) if own_block else ""
    candidates = [(explicit_api_key or "").strip(), "" if "${" in model_literal else model_literal,
                  _model_cfg_key_env_for(model_cfg, base_url),
                  *([] if declared else rp._host_gated_env_key_candidates(base_url, ollama=True))]
    api_key = next((c for c in candidates if rp.has_usable_secret(c)), "") or entry_key
    result = _custom_runtime(rp, base_url, api_key, None, source="direct-alias", requested_provider=requested_provider)
    if has_explicit_key:
        result["explicit_route_api_key"] = True
    return result


def _opencode_family_for_custom(requested_provider: str, base_url: str) -> Optional[str]:
    """OpenCode family by provider name, else by opencode.ai host (``/zen/go`` => opencode-go)."""
    # Custom providers in the OpenCode family (name extends opencode-go/zen, or base_url hosted on
    # opencode.ai) serve models behind different API surfaces per model — a static api_mode 503s for
    # /v1/responses-only models like grok-4.5 (#85589). Re-derive api_mode from the effective model and
    # normalize the /v1 suffix, exactly like the built-in opencode-zen/go paths do.
    from hermes_cli.models import opencode_provider_family
    family = opencode_provider_family(requested_provider)
    if family is not None:
        return family
    try:
        if base_url_hostname(base_url).lower() == "opencode.ai":
            return "opencode-go" if "/zen/go" in base_url.lower() else "opencode-zen"
    except Exception:
        pass
    return None


def _custom_entry_opencode_family(
    entry: Optional[dict[str, Any]], base_url: str, *extra_hints: Any,
) -> Optional[str]:
    """OpenCode family for a custom entry from any of its names (``extra_hints``, ``provider_key``,
    ``name``) or its ``opencode.ai`` host. Shared by initial selection, HTTP alias rebinding,
    and pool row admissibility."""
    hints: list[Any] = list(extra_hints)
    if isinstance(entry, dict):
        hints.extend((entry.get("provider_key"), entry.get("name")))
    for hint in hints:
        text = str(hint or "").strip()
        if text.lower().startswith("custom:"):
            text = text[len("custom:"):].strip()
        if text and (family := _opencode_family_for_custom(text, base_url)) is not None:
            return family
    return _opencode_family_for_custom("", base_url)


def _resolve_custom_entry_http_wire(
    entry: dict[str, Any], base_url: str, *, model: str = "", requested_provider: str = "",
) -> tuple[str, str]:
    """Effective HTTP ``(api_mode, wire_base_url)`` for a custom entry without I/O.
    Shared by ``_resolve_named_custom_runtime`` and ``route_transport_override``."""
    rp = _rp()
    if entry.get("api_mode"):
        return str(entry["api_mode"]), base_url
    mode = rp._detect_api_mode_for_url(base_url) or "chat_completions"
    wire_url = base_url
    family = _custom_entry_opencode_family(entry, base_url, requested_provider)
    if family is not None:
        from hermes_cli.models import normalize_opencode_base_url, opencode_model_api_mode
        effective_model = str(model or entry.get("model") or rp._get_model_config().get("default") or "").strip()
        if effective_model:
            mode = opencode_model_api_mode(family, effective_model)
        wire_url = normalize_opencode_base_url(family, mode, base_url)
    return mode, wire_url


def _resolve_named_custom_runtime(*, requested_provider: str, explicit_api_key: Optional[str] = None,
                                  explicit_base_url: Optional[str] = None,
                                  target_model: Optional[str] = None, config=None) -> Optional[dict[str, Any]]:
    """Runtime for a llamacpp alias, a bare-custom direct alias, or a configured custom entry.
    Aliases resolving to "custom" (ollama, vllm, llamacpp, …) are treated like bare ``custom``. A
    llamacpp alias with no explicit base_url resolves to the managed server first; an explicit
    base_url always wins."""
    rp = _rp()
    # Bare `provider="custom"` with an explicit base_url (e.g. propagated from a `model_aliases:`
    # direct-alias resolution) — build a runtime directly so the alias's base_url actually takes effect.
    # GitHub #27132: provider aliases that resolve to "custom" at runtime (ollama, vllm, llamacpp, …) are
    # treated identically here, so a YAML `provider: ollama` with a LAN/WireGuard `base_url` doesn't
    # silently fall through to OpenRouter.
    requested_norm = (requested_provider or "").strip().lower()
    custom_provider = None
    if requested_norm in _LLAMACPP_ALIASES and not explicit_base_url:
        custom_provider = rp._get_named_custom_provider(requested_provider)
        if not custom_provider:
            return _resolve_llamacpp_runtime(requested_provider, explicit_api_key)
    if requested_norm and requested_norm != "custom" and rp._resolves_to_custom(requested_norm):
        requested_norm = "custom"
    if requested_norm == "custom" and explicit_base_url:
        return _resolve_direct_alias_runtime(requested_provider, explicit_api_key, explicit_base_url)
    if custom_provider is None:
        custom_provider = (rp._get_named_custom_provider(requested_provider) if config is None
                           else _get_named_custom_provider(requested_provider, config=config))
    if not custom_provider:
        return None
    base_url = ((explicit_base_url or "").strip() or custom_provider.get("base_url", "")).rstrip("/")
    if not base_url:
        return None
    explicit_key = (explicit_api_key or "").strip()
    # Derive effective HTTP api_mode and wire URL (including OpenCode shaping) before pool
    # selection so shared-pool admissibility matches rotation's active-mode check on select().
    family = _custom_entry_opencode_family(custom_provider, base_url, requested_provider)
    effective_api_mode = custom_provider.get("api_mode")
    pool_base_url = base_url
    if family is not None and not effective_api_mode:
        effective_api_mode, pool_base_url = _resolve_custom_entry_http_wire(
            custom_provider, base_url, model=target_model or "", requested_provider=requested_provider,
        )
    # The credential pool is the profile's auth store (``hermes auth add``), not config: a frozen
    # config snapshot still owes a pooled ``providers:`` entry its keys, or the turn ships the
    # ``no-key-required`` placeholder to a host that wants one (C11 pool rows). An explicit launch
    # key is the operator's credential for this route and wins over the pool (R2-M1). An entry
    # that names its own credential never borrows a same-named built-in's env-seeded pool rows.
    has_explicit_key = rp.has_usable_secret(explicit_key)
    if has_explicit_key:
        pool_result = None
    elif rp._try_resolve_from_custom_pool is _try_resolve_from_custom_pool:
        pool_result = _try_resolve_from_custom_pool(
            pool_base_url, "custom", effective_api_mode,
            provider_name=custom_provider.get("provider_key") or custom_provider.get("name"),
            owner_entry=custom_provider,
        )
    else:
        pool_result = rp._try_resolve_from_custom_pool(
            pool_base_url, "custom", effective_api_mode,
            provider_name=custom_provider.get("provider_key") or custom_provider.get("name"),
        )
    if pool_result:
        result = pool_result
        result["requested_provider"] = requested_provider
    else:
        # An explicit --api-key wins as the one-off recovery escape hatch. ``key_cmd`` credentials are
        # minted per request (short-lived bearers would go stale mid-session); both wire clients accept a
        # callable api_key (the Entra ID contract). A declared credential that resolves to nothing gets no
        # implicit host-gated env key: on the entry's built-in's host that is another account's key.
        api_key: Any = explicit_key if has_explicit_key else _named_entry_key(
            rp, custom_provider, base_url, str(custom_provider.get("name", requested_provider) or "custom"))
        result = _custom_runtime(rp, pool_base_url, api_key, effective_api_mode,
                                 source=f"custom_provider:{custom_provider.get('name', requested_provider)}",
                                 requested_provider=requested_provider)
        if has_explicit_key:
            result["explicit_route_api_key"] = True
    _apply_custom_provider_extras(custom_provider, target_model, result)
    # Re-apply OpenCode shaping on the final result too (covers monkeypatched pool returns).
    if family is not None and not custom_provider.get("api_mode"):
        from hermes_cli.models import normalize_opencode_base_url
        if effective_api_mode:
            result["api_mode"] = effective_api_mode
        result["base_url"] = normalize_opencode_base_url(family, result["api_mode"], result["base_url"])
    return result
