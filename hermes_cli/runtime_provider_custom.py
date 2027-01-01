"""Custom-provider resolution: ``providers:`` / ``custom_providers:`` lookup, identity recovery,
custom credential pools, and the named-custom runtime builder. Extracted from
:mod:`hermes_cli.runtime_provider`; origin-internal collaborators
(``load_config``, ``_get_model_config``, ``load_pool``, ``has_usable_secret``, …) are looked up on
the origin module AT CALL TIME via :func:`_rp` so ``monkeypatch.setattr(runtime_provider, name, …)``
keeps working for moved bodies."""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from hermes_cli.providers import custom_provider_aliases, custom_provider_slug, normalize_provider, provider_identity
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
        logger.debug("Config backend unavailable; probing the main endpoint without a key")
        return None


def _main_endpoint_probe_key(rp, model_cfg: dict[str, Any], base_url: str) -> Optional[str]:
    provider = _clean(model_cfg.get("provider")).lower()
    implicit = provider in ("", "auto")
    entry = None if implicit else rp._get_named_custom_provider(provider)
    if entry and _clean(entry.get("base_url")).rstrip("/") == _clean(base_url).rstrip("/"):
        return _named_entry_probe_key(rp, entry, base_url)
    custom = not implicit and (provider == "custom" or rp._resolves_to_custom(provider))
    return _model_block_probe_key(rp, model_cfg, base_url, custom=custom, env_keys=custom or implicit)


def _named_entry_probe_key(rp, entry: dict[str, Any], base_url: str) -> Optional[str]:
    """:func:`_resolve_named_custom_runtime`'s credential for *entry*, as a probe sends it; a pool's
    pick as :func:`_pool_probe_key` returns it, else the entry's own string key or None."""
    pooled = _pool_probe_key(rp, base_url, entry.get("provider_key") or entry.get("name"))
    if pooled is not None:
        return pooled
    key = _named_entry_key(rp, entry, base_url, str(entry.get("name") or "custom"))
    return key if isinstance(key, str) and key else None


def _model_block_probe_key(rp, model_cfg: dict[str, Any], base_url: str, *, custom: bool,
                           env_keys: bool) -> Optional[str]:
    """``_resolve_openrouter_runtime``'s credential for the bare route at ``model.base_url``; a pool's
    pick as :func:`_pool_probe_key` returns it, else the first usable string key or None."""
    if custom and (pooled := _pool_probe_key(rp, base_url, None)) is not None:
        return pooled
    declared, entry_key = _owning_entry_credential(rp, base_url) if custom else (False, "")
    implicit = rp._host_gated_env_key_candidates(base_url, ollama=True) if env_keys and not declared else []
    candidates = (_clean(model_cfg.get("api_key") or model_cfg.get("api")), _key_env_secret(model_cfg, "model"), *implicit)
    key = next((c for c in candidates if rp.has_usable_secret(c)), "") or entry_key
    return key if isinstance(key, str) and key else None


def _pool_probe_key(rp, base_url: str, provider_name: Any) -> Optional[str]:
    """The key of the row the custom pool owning *base_url* would select, None when no pool serves it; a loopback
    endpoint's unusable legacy key is "" (the runtime sends its ``no-key-required`` placeholder)."""
    picked = _custom_pool_pick(rp, base_url, provider_name, probe=True)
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
    return next((v.strip() for k in ("api", "url", "base_url") if isinstance((v := entry.get(k)), str) and v.strip()), "")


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


def persisted_provider_id(provider: str, providers: Any, base_url: str = "") -> str:
    """The ``model.provider`` a switch saves: a bare built-in name that resolved to the user's
    ``providers:`` entry persists as that entry's ``custom:<key>`` identity, the name the runtime
    and every picker read back as the same endpoint. So does bare ``custom`` where ``providers.custom`` serves
    *base_url*. Anything else is kept as given."""
    if named_entry_serving("custom", base_url):
        return configured_custom(provider, "")
    owner = builtin_name_user_entry(provider, providers)
    return provider if owner is None else custom_provider_slug(owner, owner)


def _match_new_style_provider(
    requested_norm: str, providers: dict[str, Any], *, resolve_credentials: bool = True,
) -> Optional[tuple[dict[str, Any], Any]]:
    """Scan ``providers:`` (new-style, keyed) for ``requested_norm``; ``(entry, config key)``."""
    from hermes_cli.config import is_provider_enabled
    rp = _rp()
    for ep_name, entry in providers.items():
        # ``providers.<name>.enabled: false`` entries stay in config but are invisible here.
        if not isinstance(entry, dict) or not is_provider_enabled(entry):
            continue
        if requested_norm not in custom_provider_aliases(str(entry.get("name", "") or ep_name), str(ep_name)):
            continue
        base_url = _entry_url(entry)
        if not base_url:
            continue
        # Resolve credentials only after identity and endpoint validation. Merely scanning an
        # unrelated entry must not read its profile-scoped secret.
        key_env = _clean(entry.get("key_env") or entry.get("api_key_env"))
        api_key = get_secret_str(key_env, "").strip() if key_env and resolve_credentials else ""
        result: dict[str, Any] = {"name": entry.get("name", ep_name), "base_url": base_url.strip(),
                                  "api_key": api_key or _clean(entry.get("api_key", "")), "model": entry.get("default_model", "")}
        # Command that PRINTS a short-lived credential; wrapped in a per-request token provider.
        key_cmd = _clean(entry.get("key_cmd", ""))
        if key_cmd:
            result["key_cmd"] = key_cmd
        # v12 migration writes ``transport``; hand-edited configs may still use ``api_mode``.
        # Accept both or migrated configs silently downgrade to chat_completions.
        _lift_common_custom_fields(
            entry, result, provider_key=_clean(ep_name), key_env=key_env,
            api_mode=rp._parse_api_mode(entry.get("api_mode") or entry.get("transport")),
        )
        return result, ep_name
    return None


def _match_legacy_custom_provider(requested_norm: str, custom_providers) -> Optional[tuple[dict[str, Any], dict]]:
    """Scan the legacy ``custom_providers:`` list for ``requested_norm``; ``(result, matched entry)``."""
    for entry in custom_providers:
        name, base_url = (entry.get("name"), entry.get("base_url")) if isinstance(entry, dict) else (None, None)
        if not isinstance(name, str) or not isinstance(base_url, str):
            continue
        provider_key = _clean(entry.get("provider_key", ""))
        if requested_norm not in custom_provider_aliases(name, provider_key):
            continue
        result = {"name": name.strip(), "base_url": base_url.strip(), "api_key": _clean(entry.get("api_key", ""))}
        model_name = _clean(entry.get("model", ""))
        if model_name:
            result["model"] = model_name
        _lift_common_custom_fields(entry, result, provider_key=provider_key, key_env=_clean(entry.get("key_env", "")),
                                   api_mode=_rp()._parse_api_mode(entry.get("api_mode")))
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


def unique_custom_pick(config: dict, slug: str, url: str | None, model: str) -> bool:
    """A picker label is not an identity. Require one config path, even before display grouping."""
    found = _select_named_custom_provider(slug, config=config, resolve_credentials=False)
    if not found or not url or _route_key(found[0]["base_url"]) != _route_key(url):
        return False
    # A suffix invented for display may actually name a different server. Neither
    # a second spelling of the same route nor another seller of this model is unique.
    key = _normalize_custom_provider_name(slug)
    candidates = [path for path, entry in _enabled_entries(config)
                  if _entry_claims(entry, key) or _entry_serves_model(entry, model.lower())]
    return candidates == [found[1]]


def _enabled_entries(config: dict[str, Any]) -> list[tuple[tuple, dict[str, Any]]]:
    """``(config path, normalized entry)`` of every enabled entry, before any display grouping."""
    from hermes_cli.config_providers import _normalize_custom_provider_entry, is_provider_enabled
    providers = config.get("providers")
    legacy = config.get("custom_providers")
    entries = [(('providers', k), _normalize_custom_provider_entry(v, provider_key=k))
               for k, v in (providers.items() if isinstance(providers, dict) else ())
               if isinstance(v, dict) and is_provider_enabled(v)]
    entries.extend((('custom_providers', i), _normalize_custom_provider_entry(v))
                   for i, v in enumerate(legacy if isinstance(legacy, list) else ()))
    return [(path, entry) for path, entry in entries if entry]


def _entry_claims(entry: dict[str, Any], requested_norm: str) -> bool:
    return requested_norm in custom_provider_aliases(entry["name"], entry.get("provider_key", ""))


def named_custom_provider_config_path(requested_provider: str, config: dict[str, Any]) -> Optional[tuple]:
    """The config path (``("providers", key)`` / ``("custom_providers", index)``) of the ONE entry
    the runtime routes *requested_provider* through, else None. Reads no credential."""
    found = _select_named_custom_provider(requested_provider, config=config, resolve_credentials=False)
    return found[1] if found else None


def startup_pin_keeps_prefix(
    pinned_provider: str,
    qualified_provider: str,
    raw_model: str,
    *,
    user_providers: Any = None,
    custom_providers: Any = None,
    has_custom_endpoint: bool = False,
) -> bool:
    """Whether a config-pinned ``model.provider`` keeps a ``<provider>:`` prefix in ``raw_model``
    instead of rerouting startup or profile delegation to ``qualified_provider`` (#125578, #179812).

    Resolves both sides through ``named_custom_provider_config_path`` (no credential reads) so a
    legacy ``custom_providers:`` entry named ``custom`` satisfies a bare ``custom`` pin and a
    ``providers:`` entry named after a built-in alias (e.g. ``providers.glm``) compares as its
    config entry rather than the built-in."""
    from hermes_cli.config import is_provider_enabled
    pin_raw = _clean(pinned_provider)
    if not qualified_provider or not pin_raw:
        return False
    if raw_model.split(":", 1)[0].strip().lower() in ("custom", "moa"):
        return False
    pin_id = provider_identity(pin_raw)
    if pin_id == "auto":
        return False
    if isinstance(user_providers, dict):
        block = user_providers.get(pin_raw.lower())
        if isinstance(block, dict) and not is_provider_enabled(block):
            # Mirror _raise_if_provider_disabled: keep the prefix so runtime refuses the disabled
            # pin instead of rewriting requested_provider to the built-in and bypassing enabled: false.
            return True
    bypass = _rp()._ENTRY_BYPASSING_NAMES
    config = {"providers": user_providers or {}, "custom_providers": custom_providers or []}
    pin_path = None if pin_raw.lower() in bypass else named_custom_provider_config_path(pin_raw, config)
    if pin_raw.lower() == "custom" and not (has_custom_endpoint or pin_path):
        return False
    qual_path = (None if qualified_provider.strip().lower() in bypass
                 else named_custom_provider_config_path(qualified_provider, config))
    pin_route = ("entry", pin_path) if pin_path else ("builtin", pin_id)
    qual_route = ("entry", qual_path) if qual_path else ("builtin", provider_identity(qualified_provider))
    return pin_route != qual_route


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


def startup_provider_identity(name: str, base_url: Optional[str], model: Optional[str] = None) -> Optional[tuple]:
    """The provider agent start resolves *name* to, when that runs *model* at *base_url*: ``("builtin", id)``, else the
    config path of the user's entry with the wire mode it gets. Two names with one identity there are one route.

    None when startup would refuse the name or send it to another URL, when several entries claim it, and for a name that
    selects no provider by itself (``auto``, bare ``custom`` and the local-server aliases). Each step is the resolver's
    own, in its order; no key is minted and no pool row is counted, refreshed or rotated."""
    rp = _rp()
    requested = name.strip().lower()
    if not requested or requested == "auto" or not _route_key(base_url):
        return None
    try:
        rp._raise_if_provider_disabled(requested)
    except ValueError:
        return None
    if requested not in rp._ENTRY_BYPASSING_NAMES:
        config = rp.load_config()
        if found := _select_named_custom_provider(requested, config=config, resolve_credentials=False):
            entry, path = found
            claims = [p for p, e in _enabled_entries(config) if _entry_claims(e, _normalize_custom_provider_name(requested))]
            api_mode, url = _named_entry_wire(rp, requested, entry, model)
            return (*path, api_mode) if path and claims == [path] and _route_key(url) == _route_key(base_url) else None
    expanded, _ = expand_direct_api_alias(requested, None)
    try:
        provider = rp.auth_mod.resolve_provider(expanded)
    except rp.AuthError:
        return None
    return ("builtin", provider) if provider != "custom" and _builtin_runs_at(rp, provider, requested, base_url, model) else None


def _named_entry_wire(rp, requested_provider: str, entry: dict[str, Any], model: Optional[str]) -> tuple[str, str]:
    """``(api_mode, base_url)`` :func:`_resolve_named_custom_runtime` gives *entry* under this spelling of its name."""
    base_url = _clean(entry.get("base_url")).rstrip("/")
    api_mode = entry.get("api_mode") or rp._detect_api_mode_for_url(base_url) or "chat_completions"
    routed = _opencode_entry_wire(rp, requested_provider, entry, model, api_mode, base_url)
    if routed != (api_mode, base_url) and _custom_pool_pick(
            rp, base_url, entry.get("provider_key") or entry.get("name"), probe=True) is not None:
        return api_mode, base_url  # a pooled entry returns before the OpenCode rule
    return routed


def _builtin_runs_at(rp, provider: str, requested: str, base_url: Optional[str], model: Optional[str]) -> bool:
    """Whether a built-in's name reaches *base_url*: a stored login's endpoint when startup picks one, Bedrock's for the
    configured region, else the URL configured for it when startup uses one, else its own host."""
    from hermes_cli.route_identity import provider_owns_route
    from hermes_cli.runtime_provider_backends import (_bedrock_endpoint, _is_external_process_provider, _openrouter_endpoint,
                                                      _openrouter_env_key, pickable_login_urls)
    model_cfg = rp._get_model_config()
    live = _route_key(base_url).removesuffix("/v1")  # the resolvers strip or add the version suffix per wire
    if provider == "openrouter":
        # Only the literal name gets the configured mirror and the pool: an alias also needs an env key.
        url = _openrouter_endpoint(requested, model_cfg, None)[0]
        return _route_key(url).removesuffix("/v1") == live and (requested == provider or bool(_openrouter_env_key(url)))
    if provider == "azure-foundry" and requested != provider and _clean(model_cfg.get("auth_mode")).lower() == "entra_id":
        return False  # only the literal name signs in with Entra ID
    if requested not in rp._ENTRY_BYPASSING_NAMES and not _is_external_process_provider(provider):  # these read no login
        urls = pickable_login_urls(rp, provider, model, model_cfg)
        if live in {_route_key(url).removesuffix("/v1") for url in urls if url is not None}:
            return True
        if urls and None not in urls:
            return False
    if provider == "bedrock":
        section = rp.load_config().get("bedrock")
        if section and not isinstance(section, dict):
            return False  # startup cannot read it either
        url = _bedrock_endpoint(section, rp._effective_model(model_cfg, model))[1]
        return _route_key(url) == _route_key(base_url)
    pconfig = rp.PROVIDER_REGISTRY.get(provider)
    configured = [url for url in (_builtin_config_url(rp, provider, model_cfg),
                                  rp.provider_env_base_url(pconfig) if pconfig else "") if url]
    if configured:
        return all(_route_key(url).removesuffix("/v1") == live for url in configured)
    own = pconfig.inference_base_url if pconfig else ""
    return _route_key(own).removesuffix("/v1") == live or provider_owns_route(provider, base_url, {}) is True


def _builtin_config_url(rp, provider: str, model_cfg: dict[str, Any]) -> str:
    """``model.base_url`` when startup sends *provider* there; some built-ins ignore it, or ignore a foreign one."""
    if provider == "anthropic":
        return rp._anthropic_cfg_base_url(model_cfg)
    if provider == "openai-codex":
        return rp._codex_config_base_url(model_cfg)
    return rp._config_base_url_for_provider(model_cfg, provider)


def has_named_custom_provider(requested_provider: str) -> bool:
    """True when config defines a ``providers:`` / ``custom_providers:`` entry matching the request
    (public wrapper so e.g. the cronjob tool need not reach into a private helper)."""
    try:
        return _rp()._get_named_custom_provider(requested_provider) is not None
    except Exception:
        return False


def codex_model_provider_id(requested_provider: str) -> Optional[str]:
    """Codex ``[model_providers.<id>]`` key for a configured named custom provider — its ``custom:``
    identity without the prefix (the ``providers:`` config key; legacy ``custom_providers:`` entries
    use their normalized display name). None for bare ``custom``, aliases that resolve to custom
    (ollama, vllm, …) and unknown names: codex has no stable id to look up for those (#75186)."""
    if _normalize_custom_provider_name(requested_provider or "") in {"", "custom"}:
        return None
    try:
        entry = _rp()._get_named_custom_provider(requested_provider)
    except Exception:
        return None
    if not entry:
        return None
    return custom_provider_slug(str(entry.get("name") or ""), str(entry.get("provider_key") or "")).split(":", 1)[1] or None


# ── identity recovery (bare "custom" -> durable ``custom:<name>``) ─────────────────────────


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


def custom_endpoint_source(config: Optional[dict[str, Any]] = None) -> str:
    """The endpoint the credential ladder prefers over its OpenRouter rung for bare ``custom``:
    ``CUSTOM_BASE_URL``, else the config's ``model.base_url`` when that config backs bare custom.
    Non-empty means a resolved URL matching the mirror came from a configured custom endpoint (two
    env vars pointed at one proxy), so the mirror guard must not call it a fallback."""
    try:
        env_url = (get_secret_str("CUSTOM_BASE_URL", "") or "").strip()
        if env_url:
            return env_url
        from hermes_cli.runtime_provider import (
            _config_base_url_trustworthy_for_bare_custom, _get_model_config)
        raw_model = config.get("model") if isinstance(config, dict) else _get_model_config()
        model_cfg = raw_model if isinstance(raw_model, dict) else {}
        base = model_cfg.get("base_url") if isinstance(model_cfg.get("base_url"), str) else ""
        provider = model_cfg.get("provider") if isinstance(model_cfg.get("provider"), str) else ""
        base = (base or "").strip()
        return base if base and _config_base_url_trustworthy_for_bare_custom(base, provider) else ""
    except Exception:  # health: allow BLE001 -- a guard read: unreadable means no configured endpoint, never a failed switch
        return ""


def named_entry_serving(name: str, base_url: Any, *, config: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
    """The user's entry called *name*, while it still serves *base_url*."""
    entry = _get_named_custom_provider(name, config=config, resolve_credentials=False)
    return entry if entry and _route_key(_entry_url(entry)) == _route_key(base_url) else None


def named_entry_not_serving(name: str, resolved: str, current: str) -> bool:
    """Whether *name* resolved to its own entry (*resolved*) while the chat runs on another address, *current*."""
    return _route_key(resolved) != _route_key(current) and named_entry_serving(name, resolved) is not None


def configured_custom(provider: Any, origin: Any) -> str:
    """The name of a saved bare ``custom`` route: ``providers.custom``, unless it was saved as ``typed``. An older
    version recorded neither, and then as before: a pick in that chat follows the entry."""
    entry = None
    if _clean(provider).lower() == "custom" and origin != "typed":
        entry = _get_named_custom_provider("custom", resolve_credentials=False)
    return custom_provider_slug(entry["name"], entry.get("provider_key", "")) if entry else provider


def route_origin(provider: Any, requested: Any, base_url: Any) -> str:
    """Who supplied a custom route's address, saved beside it: ``managed`` (the local runtime Hermes runs), ``typed``
    (the user, with the launch or the pick), or empty when config names the address."""
    from hermes_cli.providers import on_managed_local_route
    asked = _clean(requested).lower()
    if _clean(provider).lower() not in {"custom", *_LLAMACPP_ALIASES} or not base_url or find_custom_provider_identity(base_url):
        return ""
    if on_managed_local_route(asked, base_url):
        return "managed"
    configured = _is_model_base_url(_rp()._get_model_config(), base_url) or (
        _route_key(get_secret_str("CUSTOM_BASE_URL", "")) == _route_key(base_url))
    return "typed" if asked == "custom" and not configured else ""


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
        if named_entry_serving(requested, base_url, config=config):
            return requested
    if url:
        from hermes_cli.providers import on_managed_local_route
        # A stopped or moved local server owns no address, but the chat's own record still names it. Saved as
        # bare ``custom``, the reopened chat ran on the user's ``providers.custom``.
        local = "llamacpp" if on_managed_local_route(requested, base_url) else None
        return _endpoint_identity(_clean(base_url)) or local or adapter
    return canonical_custom_identity(model=_clean(model) or None) or adapter


def is_routable_provider(provider: Optional[str]) -> bool:
    """Whether a provider name currently resolves to a routable route. Empty/None/``auto`` is
    vacuously routable (agent build falls back to the configured default). Bare ``custom`` is the
    resolved billing class shared by every named entry — not a routable identity; restore paths
    must heal it (:func:`canonical_custom_identity`) or fall back. The local aliases always are: with the
    server off and no model left, their own resolver says what is missing, and a healed or default route
    would receive the chat. Anything else is routable iff the full chain (built-in -> ``providers:`` ->
    ``custom_providers:`` -> models.dev) resolves it."""
    name = str(provider or "").strip()
    if not name or name.lower() in ("auto", *_LLAMACPP_ALIASES):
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


def provider_removed(provider: str) -> bool:
    """True only when a new chat naming *provider* is certain to fail with "Unknown provider". A client drops
    a user's saved pick on this answer and its next message goes to the default model, so every doubt is False
    (or raises): an entry that is switched off or incomplete, a file that does not read, a provider plugin
    that is here but not serving. Reads no credential; never derived from the picker's rows, which fold
    several entries on one endpoint into one (``model_switch_providers._lap_user_provider_rows``)."""
    from hermes_cli.config import get_config_path
    from hermes_cli.config_backend import config_exists
    from hermes_cli.config_store import ConfigLayer, ConfigStore, OnReadError
    from hermes_cli.left_core_migration import provider_install_hint
    rp = _rp()
    name = _normalize_custom_provider_name(provider)
    if name in {"", "auto", "custom", "moa", *_LLAMACPP_ALIASES, *_DIRECT_API_BASE_URLS, *rp._VERTEX_NAMES}:
        return False
    if not config_exists(get_config_path()):
        return False
    ConfigStore.active().read(ConfigLayer.RAW, on_error=OnReadError.RAISE, readonly=True)
    config = rp.load_config()
    keyed, listed = config.get("providers") or {}, config.get("custom_providers") or []
    if not isinstance(keyed, dict) or not isinstance(listed, list) or not all(isinstance(e, dict) for e in listed):
        return False
    entries = [(v.get("name") if isinstance(v, dict) else "", k) for k, v in keyed.items()]
    entries += [(e.get("name"), e.get("provider_key")) for e in listed]
    if any(name in custom_provider_aliases(label or "", str(key or "")) for label, key in entries):
        return False
    try:
        rp.auth_mod.resolve_provider(provider)
        return False
    except rp.AuthError as exc:
        if exc.code != "invalid_provider":
            raise
    return not (provider_install_hint(name) or _provider_plugin_not_serving(name))


def _provider_plugin_not_serving(name: str) -> bool:
    """Whether this home has a provider plugin that could be *name*: its directory (switched off, say), or any
    that failed to load, since a plugin that did not run never says which names it serves."""
    from hermes_constants import get_hermes_home
    from providers import plugin_load_errors
    plugins = get_hermes_home() / "plugins"
    folder = name.replace("/", "_").replace("\\", "_")
    return bool(plugin_load_errors()) or any((d / folder).is_dir() for d in (plugins, plugins / "model-providers"))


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


def _custom_pool_pick(rp, base_url: str, provider_name: Any, *, probe: bool = False) -> Optional[tuple[str, Any, str]]:
    """``(pool_key, pool, key)`` from the first credential pool that owns this custom endpoint, else
    None. A pool the owning entry shares with a same-named built-in yields only the entry's rows,
    and only those bound to this endpoint's origin (entry_scoped_pool). ``probe`` takes the row the
    pool's strategy would select (``choose``) without counting it or rotating the pool."""
    try:
        # A frozen route's entry owns the pool, never the live one (a live URL edit would drop it).
        frozen = rp._FROZEN_RUNTIME_CONFIG.get()
        scope = {} if frozen is None else {"config": frozen}
        raw_keys = list(rp.custom_provider_pool_key_candidates(base_url, provider_name, **scope))
        owner = _owning_entry(rp, base_url, provider_name)
    except Exception:  # health: allow BLE001 -- preserve config fallback; tracebacks can repeat endpoint secrets
        logger.debug("Custom pool lookup failed")
        raw_keys, owner = [], None
    # Order-preserving dedupe of normalized keys.
    candidates = list(dict.fromkeys(k for k in (str(key or "").strip().lower() for key in raw_keys) if k))
    for pool_key in candidates:
        try:
            if (pool := entry_scoped_pool(rp.load_pool(pool_key), pool_key, owner, base_url)) is None:
                continue
            entry = (pool.choose() if probe else pool.select()) if pool.has_credentials() else None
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
    base_url: str, provider_label: str, api_mode_override: Optional[str] = None, provider_name: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Runtime dict from the first credential pool that owns this custom endpoint (see
    :func:`_custom_pool_pick`), else None."""
    rp = _rp()
    picked = _custom_pool_pick(rp, base_url, provider_name)
    if picked is None:
        return None
    pool_key, pool, pool_api_key = picked
    if not rp.has_usable_secret(pool_api_key) and rp._loopback_hostname(base_url_hostname(base_url)):
        # Legacy configs used short placeholder keys ('123', 'm') for local no-auth services;
        # has_usable_secret's 4-char floor rejects them. Every other resolution path substitutes
        # "no-key-required" for a loopback endpoint with no usable secret; this pool path was the
        # one gap (issue #86864).
        pool_api_key = "no-key-required"
    return rp._runtime(provider_label, api_mode_override or rp._detect_api_mode_for_url(base_url) or "chat_completions",
                       base_url, pool_api_key, source=f"pool:{pool_key}", credential_pool=pool)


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
    # The picked local model a held chat waits for ("" when unnamed): what failed, not the model it still has.
    waiting_model: Optional[str] = None

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class LocalPickPendingError(LocalRuntimeUnavailableError):
    """The user picked the managed local model, and that switch has not taken effect for another reason than its
    server: it waits for a confirmation, or failed. What they type now is meant for the local model, so the turn
    stops instead of running on the previous one."""

    error_code = "local_pick_pending"

    def __init__(self, reason: str = "") -> None:
        super().__init__(" ".join(filter(None, (
            "The switch to the local model has not taken effect, so your message was not sent.", reason,
            "Confirm the switch or pick another model, then send it again."))), retryable=True)


class LocalModelNotFoundError(LocalRuntimeUnavailableError):
    """The managed local server runs, but has no model of the picked name (deleted, or mistyped)."""

    error_code = "local_model_not_found"

    def __init__(self, reason: str) -> None:
        super().__init__(f"{reason} It may have been deleted, or its name mistyped. Pick another model with /model.")


def local_pick_error(failed: Any, reason: str) -> LocalRuntimeUnavailableError:
    """Why a pick of the managed local model failed, from ``ModelSwitchResult.local_pick_failed``."""
    kinds: dict[Any, type] = {"model": LocalModelNotFoundError, "server": LocalRuntimeUnavailableError}
    return kinds.get(failed, LocalPickPendingError)(reason)


def _resolve_llamacpp_runtime(requested_provider: str, explicit_api_key: Optional[str]) -> dict[str, Any]:
    """Managed llama.cpp runtime: the supervised (or detected external) server, or a typed error.
    No server => say so and stop; falling through to the generic custom path would surface "local
    server is off" as OpenRouter's baffling "401 Invalid API key"."""
    rp = _rp()
    config = {}
    try:
        from hermes_cli.local_runtime.endpoint import resolve_llamacpp_endpoint
        config = rp.load_config() or {}
        endpoint = resolve_llamacpp_endpoint(config=config)
    except Exception:
        endpoint = None
    if endpoint:
        return rp._runtime("custom", "chat_completions", endpoint["base_url"],
                           (explicit_api_key or "").strip() or endpoint["api_key"] or "no-key-required", source="local-runtime",
                           requested_provider=requested_provider)
    if (config.get("local_runtime") or {}).get("enabled"):
        from hermes_cli.local_runtime.binaries import missing_engine_hint

        try:
            hint = missing_engine_hint(config)
        except Exception:
            hint = None  # A failed lookup is not evidence that the user needs to install anything.
        if hint:
            raise LocalRuntimeUnavailableError(hint)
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


def mark_launch_key(runtime: dict[str, Any], explicit_api_key: Optional[str]) -> dict[str, Any]:
    """Record whether a runtime's credential is the caller's own launch key (CLI ``--api-key``) rather
    than a stored one. The rung that wins names itself in ``source`` — a named custom provider or a
    ``model_aliases`` direct alias does not say ``explicit`` — so the key itself decides (#180741)."""
    key = str(explicit_api_key or "").strip()
    runtime["explicit_credential"] = bool(key and (runtime.get("api_key") == key or runtime.get("source") == "explicit"))
    return runtime


def runtime_credential_source(runtime: Mapping[str, Any]) -> Optional[str]:
    """The provenance an agent records for a resolved runtime: ``"explicit"`` when the launch's own key
    is its credential, else the rung's ``source``. A runtime the resolver marked non-explicit names no
    source — that route's key came from the store, the environment or its pool (#180741)."""
    if "explicit_credential" in runtime:
        return "explicit" if runtime["explicit_credential"] else None
    return runtime.get("source")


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


def typed_address_provider(requested: str, base_url: str) -> str:
    """The provider of a route asked for by name AND address. With a local alias that is the user's own server,
    ``custom``: only a route the managed runtime supplied keeps the local name (``on_managed_local_route``)."""
    if (requested.strip().lower() in _LLAMACPP_ALIASES and not named_entry_serving(requested, base_url)
            and _endpoint_identity(base_url) != "llamacpp"):
        return "custom"
    return requested


def _resolve_direct_alias_runtime(requested_provider: str, explicit_api_key: Optional[str],
                                  explicit_base_url: str, target_model: Optional[str] = None) -> dict[str, Any]:
    """Bare ``custom`` + explicit base_url (e.g. a ``model_aliases:`` direct alias)."""
    rp = _rp()
    base_url = explicit_base_url.strip().rstrip("/")
    requested_provider = typed_address_provider(requested_provider, base_url)
    # Pool first — mirrors the named-custom path so bare `provider: custom` with a configured
    # custom_providers entry gets its api_key from the pool instead of env fallbacks. An explicit
    # launch key still wins over the pool (R2-M1).
    explicit_key = (explicit_api_key or "").strip()
    model_cfg = rp._get_model_config()
    own_block = _is_model_base_url(model_cfg, base_url) and _clean(model_cfg.get("provider")).lower() == "custom"
    # ``model.api_mode`` describes the block's own endpoint AND its configured model: take the plain
    # custom route's own verdict there (it drops a stale ``codex_responses`` on a chat-only relay and
    # keeps a host-mandated transport), but never carry it onto another URL or another model sharing
    # this one (a direct alias, or a secondary model pointed at the same gateway). #180500
    configured_model = _clean(model_cfg.get("default") or model_cfg.get("model"))
    same_model = not _clean(target_model) or _model_id_matches(configured_model, _clean(target_model).lower())
    if own_block and same_model:
        # A host-mandated wire protocol outranks the persisted mode, as it did when this route passed
        # no mode at all; detection also covers a ``/anthropic`` gateway path. Otherwise take the plain
        # custom route's verdict (it drops a stale ``codex_responses`` on a chat-only relay). #180500
        configured_api_mode = (rp._detect_api_mode_for_url(base_url)
                               or rp._resolve_plain_custom_api_mode(model_cfg, base_url))
    else:
        configured_api_mode = None
    pool_result = None if rp.has_usable_secret(explicit_key) else rp._try_resolve_from_custom_pool(
        base_url, "custom", configured_api_mode)
    if pool_result:
        pool_result.update(source="direct-alias", requested_provider=requested_provider)
        return pool_result
    # OLLAMA_API_KEY gets its own gate here: without it a `model_aliases:` entry pointing at
    # Ollama Cloud resolved no key at all.
    # ``model.api_key`` / ``model.key_env`` only when this alias endpoint IS the configured bare
    # ``custom`` model.base_url (#67453); a same-URL entry with another key no longer lends its pool.
    # A ``providers:`` entry that owns the URL and declares a credential supplies it instead of
    # the host-gated env keys (on the entry's built-in's host those are another account's).
    declared, entry_key = _owning_entry_credential(rp, base_url)
    model_literal = _clean(model_cfg.get("api_key") or model_cfg.get("api")) if own_block else ""
    candidates = [(explicit_api_key or "").strip(), "" if "${" in model_literal else model_literal,
                  _model_cfg_key_env_for(model_cfg, base_url),
                  *([] if declared else rp._host_gated_env_key_candidates(base_url, ollama=True))]
    api_key = next((c for c in candidates if rp.has_usable_secret(c)), "") or entry_key
    return _custom_runtime(rp, base_url, api_key, configured_api_mode, source="direct-alias",
                           requested_provider=requested_provider)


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


def _opencode_entry_wire(rp, requested_provider: str, custom_provider: dict[str, Any], target_model: Optional[str],
                         api_mode: str, base_url: str) -> tuple[str, str]:
    """``(api_mode, base_url)`` after the OpenCode rule. OpenCode-family custom providers (opencode-go/zen names, or
    opencode.ai hosts) serve models on different API surfaces — a static api_mode 503s for /v1/responses-only models.
    Re-derive api_mode from the model and normalize /v1 like the built-in paths."""
    family = _opencode_family_for_custom(requested_provider, base_url)
    if family is None or custom_provider.get("api_mode"):
        return api_mode, base_url
    from hermes_cli.models import normalize_opencode_base_url, opencode_model_api_mode
    effective_model = str(target_model or custom_provider.get("model") or rp._get_model_config().get("default") or "").strip()
    if effective_model:
        api_mode = opencode_model_api_mode(family, effective_model)
    return api_mode, normalize_opencode_base_url(family, api_mode, base_url)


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
        return _resolve_direct_alias_runtime(requested_provider, explicit_api_key, explicit_base_url, target_model)
    if custom_provider is None:
        custom_provider = (rp._get_named_custom_provider(requested_provider) if config is None
                           else _get_named_custom_provider(requested_provider, config=config))
    if not custom_provider:
        return None
    if requested_norm == "custom" and not explicit_base_url:
        # The address is config's, and the route says so by the entry's own name from here on: a bare ``custom``
        # route is one whose address the user typed. Compared with a later config, the two look the same.
        requested_provider = custom_provider_slug(custom_provider["name"], custom_provider.get("provider_key", ""))
    base_url = ((explicit_base_url or "").strip() or custom_provider.get("base_url", "")).rstrip("/")
    if not base_url:
        return None
    explicit_key = (explicit_api_key or "").strip()
    # The credential pool is the profile's auth store (``hermes auth add``), not config: a frozen
    # config snapshot still owes a pooled ``providers:`` entry its keys, or the turn ships the
    # ``no-key-required`` placeholder to a host that wants one (C11 pool rows). An explicit launch
    # key is the operator's credential for this route and wins over the pool (R2-M1). An entry
    # that names its own credential never borrows a same-named built-in's env-seeded pool rows.
    pool_result = None if rp.has_usable_secret(explicit_key) else rp._try_resolve_from_custom_pool(
        base_url, "custom", custom_provider.get("api_mode"),
        provider_name=custom_provider.get("provider_key") or custom_provider.get("name"),
    )
    if pool_result:
        # The pool doesn't know the custom_providers fields — propagate them here too, and the route's
        # name as the non-pool result carries it: the client binds this entry's headers by it.
        _apply_custom_provider_extras(custom_provider, target_model, pool_result)
        pool_result.setdefault("requested_provider", requested_provider)
        return pool_result
    # An explicit --api-key wins as the one-off recovery escape hatch. ``key_cmd`` credentials are
    # minted per request (short-lived bearers would go stale mid-session); both wire clients accept a
    # callable api_key (the Entra ID contract). A declared credential that resolves to nothing gets no
    # implicit host-gated env key: on the entry's built-in's host that is another account's key.
    api_key: Any = explicit_key if rp.has_usable_secret(explicit_key) else _named_entry_key(
        rp, custom_provider, base_url, str(custom_provider.get("name", requested_provider) or "custom"))
    result = _custom_runtime(rp, base_url, api_key, custom_provider.get("api_mode"),
                             source=f"custom_provider:{custom_provider.get('name', requested_provider)}",
                             requested_provider=requested_provider)
    _apply_custom_provider_extras(custom_provider, target_model, result)
    result["api_mode"], result["base_url"] = _opencode_entry_wire(
        rp, requested_provider, custom_provider, target_model, result["api_mode"], result["base_url"])
    return result
