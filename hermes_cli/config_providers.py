"""Custom-provider entry normalization and per-route lookups (TLS, headers, context length, capabilities).

Split out of ``hermes_cli/config.py``; every name is re-imported there, so
``hermes_cli.config.<name>`` keeps resolving (and monkeypatching) as before. Functions that call
``get_compatible_custom_providers`` / ``load_config*`` import them lazily from ``hermes_cli.config``
so tests patching that module still intercept the call.
"""

import logging
import re
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple
from urllib.parse import urlparse

from agent.header_merge import merge_headers_ci
from hermes_cli.route_identity import normalize_route_base_url

# Log-record parity with the origin module.
logger = logging.getLogger("hermes_cli.config")


# ``_normalize_custom_provider_entry`` runs on every ``load_picker_context()`` call, so a warning
# it emits would fire repeatedly for the same static config; on Windows that storm contends on
# ``concurrent-log-handler``'s cross-process rotation lock and can stall the gateway/serve event
# loop. Deduplicate per (provider, signature) for the process lifetime.
_PROVIDER_NORMALIZE_WARNED: set = set()


def _warn_once_per_provider(provider_key: str, signature: str, msg: str, *args: Any) -> None:
    """Emit ``logger.warning(msg, *args)`` at most once per (provider, signature)."""
    dedup_key = (provider_key or "?", signature)
    if dedup_key in _PROVIDER_NORMALIZE_WARNED:
        return
    _PROVIDER_NORMALIZE_WARNED.add(dedup_key)
    logger.warning(msg, *args)


# Values accepted by earlier releases (and natural spellings) → canonical transport names consumed
# by agent_init. Without this map an unrecognized api_mode was silently ignored and the transport
# fell through to hostname-based guessing, so ``api_mode: openai`` could flip to
# ``codex_responses`` after an update and break the provider.
_API_MODE_ALIASES = {
    # See #66543.
    "openai": "chat_completions",
    "openai_chat": "chat_completions",
    "openai-chat": "chat_completions",
    "chat-completions": "chat_completions",
    "chatcompletions": "chat_completions",
    "responses": "codex_responses",
    "openai_responses": "codex_responses",
    "openai-responses": "codex_responses",
    "anthropic": "anthropic_messages",
    "anthropic-messages": "anthropic_messages",
    "messages": "anthropic_messages",
    "bedrock": "bedrock_converse",
    "bedrock-converse": "bedrock_converse"}

_FALSE_WORDS = frozenset({"false", "0", "no", "off"})
_TRUE_WORDS = frozenset({"true", "1", "yes", "on"})


def _canonical_api_mode(api_mode: str) -> str:
    """Map alias ``api_mode`` spellings to canonical transport names (unknown pass through)."""
    cleaned = api_mode.strip()
    return _API_MODE_ALIASES.get(cleaned.lower(), cleaned)


def coerce_provider_id(value: Any) -> str:
    """Provider identity fields are strings."""
    if value is None:
        return ""
    return str(value).strip()


def stringify_provider_map(providers: Any) -> dict:
    """Copy a ``providers:`` mapping so keys are strings (unquoted YAML ``2070:`` loads as int)."""
    if not isinstance(providers, dict):
        return {}
    out: dict[str, Any] = {}
    for stored, value in providers.items():
        key = coerce_provider_id(stored)
        if key:
            out[key] = value
    return out


def find_provider_entry(providers: Any, key: Any) -> tuple[Any, Optional[dict[str, Any]]]:
    """Return ``(stored_key, entry)`` matching *key* by string identity (exact hit, then scan)."""
    if not isinstance(providers, dict):
        return None, None
    want = coerce_provider_id(key)
    if not want:
        return None, None
    exact = providers.get(want)
    if isinstance(exact, dict):
        return want, exact
    for stored, entry in providers.items():
        if coerce_provider_id(stored) == want and isinstance(entry, dict):
            return stored, entry
    return None, None


# camelCase aliases commonly used in hand-written provider configs.
_CAMEL_ALIASES: dict[str, str] = {
    "apiKey": "api_key",
    "baseUrl": "base_url",
    "apiMode": "api_mode",
    "keyEnv": "key_env",
    "apiKeyEnv": "key_env",  # OpenClaw-compatible + docs variant
    "defaultModel": "default_model",
    "contextLength": "context_length",
    "rateLimitDelay": "rate_limit_delay",
    "sessionAffinityHeader": "session_affinity_header"}

# Every field a provider entry may store its address under (v12 migrations write ``api``).
ENDPOINT_ADDRESS_FIELDS = ("base_url", "url", "api",
                           *(camel for camel, snake in _CAMEL_ALIASES.items() if snake == "base_url"))


_KNOWN_PROVIDER_KEYS = {
    # ``provider`` duplicates the ``providers.<name>`` mapping key and is unused here, but Hermes'
    # own config writer has historically emitted it. Accept it so self-written configs don't warn.
    "provider",
    "name", "api", "url", "base_url", "api_key", "key_env", "api_key_env", "key_cmd",
    "api_mode", "transport", "model", "default_model", "models", "models_discovered",
    "context_length", "rate_limit_delay", "request_timeout_seconds", "stale_timeout_seconds",
    "discover_models", "extra_body", "extra_headers", "capabilities", "ssl_ca_cert", "ssl_verify",
    "catalog_provider", "session_affinity_header", "label",
    "gemini_api"}  # read by the gemini provider plugin (which Gemini API a model's calls use)


def _pick_provider_base_url(entry: dict[str, Any], provider_key: str) -> str:
    """First usable URL among ``base_url``/``url``/``api``, or "".

    URLs with unresolved ``${ENV_VAR}`` / ``{region}`` placeholders are accepted unvalidated: they
    expand at runtime, and rejecting them here would silently drop the provider.
    """
    for url_key in ("base_url", "url", "api"):
        raw_url = entry.get(url_key)
        if not (isinstance(raw_url, str) and raw_url.strip()):
            continue
        candidate = raw_url.strip()
        # Accept URLs containing unresolved placeholder tokens — both ``${ENV_VAR}`` env-refs and bare
        # ``{region}``-style templates — without URL validation. They are expanded at runtime, so a caller
        # reaching this normalizer with raw (un-expanded) config would otherwise see the provider silently
        # dropped (#14457).
        if re.search(r"\{[^}]+\}", candidate):
            return candidate
        try:
            parsed = urlparse(candidate)
        except ValueError:  # e.g. "http://[::1/v1" — one bad entry must not break every caller
            parsed = None
        if parsed and parsed.scheme and parsed.netloc:
            return candidate
        logger.warning(
            "providers.%s: '%s' value '%s' is not a valid URL "
            "(no scheme or host) — skipped",
            provider_key or "?", url_key, candidate)
    return ""


def _normalize_provider_models(models: Any) -> tuple[dict[str, Any], bool]:
    """Normalize an entry's ``models`` to ``(models_dict, discovered_flag)``.

    The legacy in-mapping ``__discovered_model_catalog__`` sentinel is accepted and stripped; a
    plain list of ids or ``[{id: ...}]`` rows is converted so /model doesn't show (0) models.
    """
    discovered = False
    if isinstance(models, dict) and models:
        # Shallow-copy: `models` may alias a cached config sub-dict, and the normalized entry
        # escapes into long-lived runtime state.
        models_copy = dict(models)
        if models_copy.pop("__discovered_model_catalog__", None) is True:
            discovered = True
        models_copy.pop("__explicit_model_allowlist__", None)
        return models_copy, discovered
    if isinstance(models, list) and models:
        normalized_models: dict[str, Any] = {}
        for item in models:
            if isinstance(item, str) and item.strip():
                normalized_models[item.strip()] = {}
                continue
            if not isinstance(item, dict):
                continue
            model_id = item.get("id")
            if not isinstance(model_id, str) or not model_id.strip():
                model_id = item.get("name")
            if not isinstance(model_id, str) or not model_id.strip():
                continue
            normalized_models[model_id.strip()] = {
                k: v for k, v in item.items() if k not in {"id", "name"}}
        return normalized_models, discovered
    return {}, discovered


def _normalize_custom_provider_entry(
    entry: Any, *, provider_key: str = "") -> Optional[dict[str, Any]]:
    """Return a runtime-compatible custom provider entry or ``None``."""
    if not isinstance(entry, dict):
        return None
    # Shallow-copy before alias normalization writes into the entry: callers pass live sub-dicts
    # from load_config_readonly()'s shared cache; mutating those violates its no-mutation contract
    # and leaks alias keys back into config.yaml on a later save_config(load_config()).
    entry = dict(entry)
    provider_key = coerce_provider_id(provider_key)
    # api_key_env is a documented snake_case alias for key_env (azure-foundry guide).
    if "api_key_env" in entry and "key_env" not in entry:
        entry["key_env"] = entry["api_key_env"]
    for camel, snake in _CAMEL_ALIASES.items():
        if camel in entry and snake not in entry:
            _warn_once_per_provider(
                provider_key, f"camel:{camel}",
                "providers.%s: camelCase key '%s' auto-mapped to '%s' "
                "(use snake_case to avoid this warning)",
                provider_key or "?", camel, snake)
            entry[snake] = entry[camel]
    unknown = set(entry.keys()) - _KNOWN_PROVIDER_KEYS - set(_CAMEL_ALIASES.keys())
    if unknown:
        _warn_once_per_provider(
            provider_key, "unknown:" + ",".join(sorted(unknown)),
            "providers.%s: unknown config keys ignored: %s",
            provider_key or "?", ", ".join(sorted(unknown)))

    base_url = _pick_provider_base_url(entry, provider_key)
    name = coerce_provider_id(entry.get("name")) or provider_key
    if not base_url or not name:
        return None
    normalized: dict[str, Any] = {"name": name, "base_url": base_url}
    if provider_key:
        normalized["provider_key"] = provider_key

    def _stripped(*keys: str) -> str:
        val = None
        for k in keys:
            val = entry.get(k)
            if val:
                break
        return val.strip() if isinstance(val, str) else ""

    def _put(field: str, value: Any) -> None:
        if value:
            normalized[field] = value

    _put("api_key", _stripped("api_key"))
    _put("key_cmd", _stripped("key_cmd"))
    key_env = _stripped("key_env", "api_key_env")
    _put("key_env", key_env)
    if key_env and entry.get("api_key_env") and not entry.get("key_env"):
        normalized["api_key_env"] = key_env
    api_mode = _stripped("api_mode", "transport")
    _put("api_mode", _canonical_api_mode(api_mode) if api_mode else "")
    _put("model", _stripped("model", "default_model"))
    # Catalogued vendor whose models this endpoint resells (metadata lookups only, never routing).
    _put("catalog_provider", _stripped("catalog_provider"))

    # ``models_discovered`` marks a mapping auto-discovered by Hermes, not hand-curated.
    models_dict, discovered = _normalize_provider_models(entry.get("models"))
    _put("models", models_dict)
    if entry.get("models_discovered") is True or discovered:
        normalized["models_discovered"] = True

    capabilities = entry.get("capabilities")
    if isinstance(capabilities, dict):
        _put("capabilities", {
            key: value for key, value in capabilities.items()
            if isinstance(key, str) and isinstance(value, bool)})

    for field, ok in (
        ("context_length", lambda v: isinstance(v, int) and v > 0),
        ("rate_limit_delay", lambda v: isinstance(v, (int, float)) and v >= 0),
        ("discover_models", lambda v: isinstance(v, (bool, str))),
    ):
        if ok(entry.get(field)):
            normalized[field] = entry[field]
    if isinstance(entry.get("extra_body"), dict):
        normalized["extra_body"] = dict(entry["extra_body"])

    # Per-provider extra HTTP headers may carry credentials — never log them downstream.
    _put("extra_headers", normalize_extra_headers(entry.get("extra_headers")))
    _put("session_affinity_header", _stripped("session_affinity_header"))
    _put("ssl_ca_cert", _stripped("ssl_ca_cert"))

    ssl_verify = entry.get("ssl_verify")
    if isinstance(ssl_verify, bool):
        normalized["ssl_verify"] = ssl_verify
    elif isinstance(ssl_verify, str) and ssl_verify.strip():
        normalized["ssl_verify"] = ssl_verify.strip()

    return normalized


def _custom_provider_entry_to_provider_config(
    entry: Any, *, provider_key: str = "") -> Optional[dict[str, Any]]:
    """Translate a legacy custom provider entry to the v12 providers shape."""
    normalized = _normalize_custom_provider_entry(entry, provider_key=provider_key)
    if normalized is None:
        return None

    provider_entry: dict[str, Any] = {"api": normalized["base_url"]}
    for field in (
        "name", "api_key", "key_env", "key_cmd", "models", "models_discovered", "context_length",
        "rate_limit_delay", "discover_models", "extra_body", "extra_headers",
        "session_affinity_header", "ssl_ca_cert", "ssl_verify", "catalog_provider"):
        if field in normalized:
            provider_entry[field] = normalized[field]
    if "model" in normalized:
        provider_entry["default_model"] = normalized["model"]
    if "api_mode" in normalized:
        provider_entry["transport"] = normalized["api_mode"]
    return provider_entry


def providers_dict_to_custom_providers(providers_dict: Any) -> list[dict[str, Any]]:
    """Normalize enabled ``providers`` config entries into the legacy custom-provider shape."""
    if not isinstance(providers_dict, dict):
        return []
    custom_providers: list[dict[str, Any]] = []
    for key, entry in providers_dict.items():
        if isinstance(entry, dict) and not is_provider_enabled(entry):
            continue
        normalized = _normalize_custom_provider_entry(entry, provider_key=coerce_provider_id(key))
        if normalized is not None:
            custom_providers.append(normalized)
    return custom_providers


def get_compatible_custom_providers(
    config: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
    """Deduplicated list view over legacy ``custom_providers`` and v12+ ``providers``.

    Never materialised back into config.yaml (it would duplicate entries in UIs).
    """
    from hermes_cli.config import load_config
    if config is None:
        config = load_config()

    custom_providers = config.get("custom_providers")
    if custom_providers is not None and not isinstance(custom_providers, list):
        # A malformed legacy value (a string written by an old `config set`) used to empty the
        # whole view silently — Desktop showed "Custom Endpoints 0" while valid v12+ `providers:`
        # entries still existed. Skip only the legacy list, and say so.
        logger.warning(
            "custom_providers is a %s, expected a list — skipping legacy entries; "
            "'providers:' entries are still used. Move provider configs to the 'providers:' section.",
            type(custom_providers).__name__)
        custom_providers = []
    candidates = [_normalize_custom_provider_entry(e) for e in (custom_providers or [])]
    candidates += providers_dict_to_custom_providers(config.get("providers"))

    def _norm(entry: dict[str, Any], field: str) -> str:
        return str(entry.get(field, "") or "").strip().lower()

    compatible: list[dict[str, Any]] = []
    seen_provider_keys: set = set()
    seen_name_url_pairs: set = set()
    for entry in candidates:
        if entry is None:
            continue
        provider_key = _norm(entry, "provider_key")
        name = _norm(entry, "name")
        base_url = str(entry.get("base_url", "") or "").strip().rstrip("/").lower()
        pair = (name, base_url, _norm(entry, "model"))
        if provider_key and provider_key in seen_provider_keys:
            continue
        if name and base_url and pair in seen_name_url_pairs:
            continue
        compatible.append(entry)
        if provider_key:
            seen_provider_keys.add(provider_key)
        if name and base_url:
            seen_name_url_pairs.add(pair)
    return compatible


def _entries_for_route(
    base_url: str,
    custom_providers: Optional[list[dict[str, Any]]],
    config: Optional[dict[str, Any]]):
    """Yield entries whose normalized route identity equals *base_url*.

    None *custom_providers* → ``get_compatible_custom_providers(config)`` (failure → none).
    """
    from hermes_cli.config import get_compatible_custom_providers
    if custom_providers is None:
        try:
            custom_providers = get_compatible_custom_providers(config)
        except Exception:
            custom_providers = []
    if not base_url or not isinstance(custom_providers, list):
        return
    target_url = normalize_route_base_url(base_url)
    if not target_url:
        return
    for entry in custom_providers:
        if not isinstance(entry, dict):
            continue
        entry_url = normalize_route_base_url(entry.get("base_url"))
        if entry_url and entry_url == target_url:
            yield entry


def get_custom_provider_api_mode(
    base_url: str,
    custom_providers: Optional[list[dict[str, Any]]] = None,
    config: Optional[dict[str, Any]] = None,
) -> str:
    """Canonical ``api_mode`` of the first custom entry serving *base_url*, or ``""``.

    Route identity is the URL, not the host: a Codex proxy on ``127.0.0.1`` declares its wire
    protocol here and nowhere else, so metadata lookups keyed on the transport read it from the
    entry instead of guessing from the hostname (#116191).
    """
    for entry in _entries_for_route(base_url, custom_providers, config):
        for field in ("api_mode", "transport"):
            value = entry.get(field)
            if isinstance(value, str) and value.strip():
                return _canonical_api_mode(value)
    return ""


def _route_model_cfg(entry: dict[str, Any], model: str) -> Optional[dict[str, Any]]:
    """Return ``entry.models[model]`` when both are mappings, else None."""
    models = entry.get("models")
    if not isinstance(models, dict):
        return None
    model_cfg = models.get(model)
    return model_cfg if isinstance(model_cfg, dict) else None


def _route_model_cfgs(
    model: str,
    base_url: str,
    custom_providers: Optional[list[dict[str, Any]]],
    config: Optional[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Yield the ``models.<model>`` mapping of every entry matching *base_url*."""
    for entry in _entries_for_route(base_url, custom_providers, config):
        model_cfg = _route_model_cfg(entry, model)
        if model_cfg is not None:
            yield model_cfg


def _coerce_ssl_verify(value: Any) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        return False if lowered in _FALSE_WORDS else True if lowered in _TRUE_WORDS else None
    return None


def get_custom_provider_tls_settings(
    base_url: str,
    custom_providers: Optional[list[dict[str, Any]]] = None,
    config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Return TLS settings from a matching ``custom_providers`` / ``providers`` entry."""
    for entry in _entries_for_route(base_url, custom_providers, config):
        out: dict[str, Any] = {}
        ca = entry.get("ssl_ca_cert")
        if isinstance(ca, str) and ca.strip():
            out["ssl_ca_cert"] = ca.strip()
        verify = _coerce_ssl_verify(entry.get("ssl_verify"))
        if verify is not None:
            out["ssl_verify"] = verify
        return out
    return {}


def apply_custom_provider_tls_to_client_kwargs(
    client_kwargs: dict[str, Any],
    base_url: str,
    custom_providers: Optional[list[dict[str, Any]]] = None,
    config: Optional[dict[str, Any]] = None) -> None:
    """Attach per-provider TLS knobs to OpenAI client kwargs when matched."""
    tls = get_custom_provider_tls_settings(base_url, custom_providers, config)
    if tls.get("ssl_ca_cert"):
        client_kwargs["ssl_ca_cert"] = tls["ssl_ca_cert"]
    if "ssl_verify" in tls:
        client_kwargs["ssl_verify"] = tls["ssl_verify"]


def normalize_extra_headers(extra_headers: Any) -> dict[str, str]:
    """Normalize a raw ``extra_headers`` value into a ``dict[str, str]``.

    SECURITY: header values routinely carry credentials (Cloudflare Access service tokens, proxy
    auth, custom bearer schemes). Callers must never log the returned values.
    """
    if not isinstance(extra_headers, dict) or not extra_headers:
        return {}
    return {str(k): str(v) for k, v in extra_headers.items() if v is not None}


def _named_route_entry(entries: list[dict[str, Any]], provider_name: Optional[str]) -> Optional[dict[str, Any]]:
    """The entry among *entries* (one URL's) that the route named *provider_name* runs on, else None."""
    from hermes_cli.providers import custom_provider_aliases
    wanted = str(provider_name or "").strip().lower().replace(" ", "-")
    if not wanted:
        return None
    return next((e for e in entries if wanted in custom_provider_aliases(
        str(e.get("name") or ""), str(e.get("provider_key") or ""))), None)


def get_custom_provider_extra_headers(
    base_url: str,
    custom_providers: Optional[list[dict[str, Any]]] = None,
    config: Optional[dict[str, Any]] = None,
    provider_name: Optional[str] = None) -> dict[str, str]:
    """``extra_headers`` of the route's entry: the one *provider_name* names when it serves
    *base_url* (its own block or none: two named routes on one URL are two accounts, and one's
    header never rides with the other's key), else the first route-matching entry declaring any.
    SECURITY: values may carry credentials — callers must never log them."""
    entries = list(_entries_for_route(base_url, custom_providers, config))
    if str(provider_name or "").strip().lower() == "custom":  # a bare custom runtime (custom_header_name)
        from agent.custom_entry_pool import bare_custom_key_owner
        decided, keyed = bare_custom_key_owner(base_url, config)
        if decided:  # its own key picked its entry, or none: another account's header never rides along
            return normalize_extra_headers(keyed[1].get("extra_headers")) if keyed else {}
        provider_name = None
    owner = _named_route_entry(entries, provider_name)
    if owner is not None:
        return normalize_extra_headers(owner.get("extra_headers"))
    for entry in entries:
        headers = normalize_extra_headers(entry.get("extra_headers"))
        if headers:
            return headers
    return {}


def apply_custom_provider_extra_headers_to_client_kwargs(
    client_kwargs: dict[str, Any],
    base_url: str,
    custom_providers: Optional[list[dict[str, Any]]] = None,
    config: Optional[dict[str, Any]] = None,
    provider_name: Optional[str] = None) -> None:
    """Merge per-provider ``extra_headers`` onto OpenAI client ``default_headers`` (provider wins
    over SDK defaults, most specific level). SECURITY: values may carry credentials; never log."""
    extra_headers = get_custom_provider_extra_headers(base_url, custom_providers, config, provider_name)
    if not extra_headers:
        return
    client_kwargs["default_headers"] = merge_headers_ci(client_kwargs.get("default_headers"), extra_headers)


def get_custom_provider_session_affinity_header(
    base_url: str,
    custom_providers: Optional[list[dict[str, Any]]] = None,
    config: Optional[dict[str, Any]] = None) -> str:
    """Header NAME declared as ``session_affinity_header`` on the route-matching entry, else "".

    Opt-in per provider (default off): Hermes never ships a session identifier to an endpoint
    that did not ask for one (#86241).
    """
    if custom_providers is None and config is None:
        # Asked on every request build: the read-only loader skips the whole-config deepcopy
        # load_config() pays (same pattern as get_custom_provider_context_length).
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()
    for entry in _entries_for_route(base_url, custom_providers, config):
        header = entry.get("session_affinity_header")
        if isinstance(header, str) and header.strip():
            return header.strip()
    return ""


def get_custom_provider_context_length(
    model: str,
    base_url: str,
    custom_providers: Optional[list[dict[str, Any]]] = None,
    config: Optional[dict[str, Any]] = None) -> Optional[int]:
    """Per-model ``context_length`` override from a route-matching entry, or ``None``.

    Before this helper existed, the lookup was duplicated in ``run_agent.py``'s startup path only; every
    other path (notably ``/model`` switch) fell back to the 128K default. See #15779.
    """
    from hermes_cli.config import get_compatible_custom_providers, load_config_readonly
    if not model or not base_url:
        return None
    if custom_providers is None:
        try:
            # Step 0c now runs for every route with a base_url; the read-only loader skips the
            # per-call deepcopy load_config() pays (same pattern as get_custom_provider_model_capability).
            custom_providers = get_compatible_custom_providers(load_config_readonly() if config is None else config)
        except Exception:
            if config is None:
                return None
            raw = config.get("custom_providers")
            custom_providers = raw if isinstance(raw, list) else []

    def _positive_int(raw: Any) -> Optional[int]:
        try:
            ctx = int(raw)
        except (TypeError, ValueError):
            return None
        return ctx if ctx > 0 else None

    for model_cfg in _route_model_cfgs(model, base_url, custom_providers, config):
        ctx = _positive_int(model_cfg.get("context_length"))
        if ctx is not None:
            return ctx
    # Entry-level ``context_length`` (a documented key) backs every model the entry serves when no
    # per-model override exists; without it the /model switch re-derivation fell to the hardcoded
    # catalog while a cold start honoured the same setting via model.context_length (#98387).
    for entry in _entries_for_route(base_url, custom_providers, config):
        ctx = _positive_int(entry.get("context_length"))
        if ctx is not None:
            return ctx
    return None


def get_custom_provider_model_capability(
    model: str,
    base_url: str,
    capability: str,
    custom_providers: Optional[list[dict[str, Any]]] = None,
    config: Optional[dict[str, Any]] = None) -> Optional[bool]:
    """Explicit boolean capability for one custom-provider model, or ``None``. Scoped to the
    normalized route + exact runtime model id so aliases can declare capabilities."""
    from hermes_cli.config import get_compatible_custom_providers, load_config_readonly
    if not model or not base_url or not capability:
        return None
    if custom_providers is None:
        try:
            if config is None:
                # Read-only path: entries are never mutated and get_compatible_custom_providers
                # shallow-copies each one, so the no-deepcopy cache is safe (~135us saved per call).
                config = load_config_readonly()
            custom_providers = get_compatible_custom_providers(config)
        except Exception:
            return None

    for model_cfg in _route_model_cfgs(model, base_url, custom_providers, config):
        value = model_cfg.get(capability)
        if isinstance(value, bool):
            return value
    return None


def is_provider_enabled(provider_cfg: Optional[dict[str, Any]]) -> bool:
    """Whether a ``providers.<name>`` block is enabled: default True; only an explicit
    ``enabled: false`` hides it from the picker, ``/models``, runtime resolver and doctor."""
    if not isinstance(provider_cfg, dict):
        return True
    flag = provider_cfg.get("enabled", True)
    if isinstance(flag, bool):
        return flag
    # YAML can produce strings for "true"/"false" depending on quoting.
    if isinstance(flag, str):
        return flag.strip().lower() not in _FALSE_WORDS
    return bool(flag)


def _matches_declaration(source: dict[str, Any], entry: dict[str, Any], fields: Iterable[str]) -> bool:
    from hermes_cli.config import _expand_env_vars

    return all(str(_expand_env_vars(source.get(k)) or "").strip() == str(entry.get(k) or "").strip()
               for k in fields)


def provider_declaration_source(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Recover the selected provider's unexpanded declaration; never infer origin from key equality."""
    from hermes_cli import config, managed_scope
    from hermes_cli.config_backend import user_config_ignored
    from hermes_cli.config_store import ConfigStore

    # A worker's already-expanded snapshot cannot prove the original source.
    if config._worker_config_snapshot() is not None:
        return None
    user = {} if user_config_ignored() else ConfigStore.active().read("raw", on_error="raise", backup=False)
    # Managed leaves override user leaves. Keep their templates intact until
    # the same provider normalizer has handled both maps and legacy lists.
    raw = managed_scope.apply_managed_overlay(user, strict=True, expand=False)
    # Match on route identity only: neither a reused key nor a coincidentally
    # equal expansion can disambiguate competing sources.
    fields = ("provider_key", "name", "base_url")
    matches = [source for source in get_compatible_custom_providers(raw)
               if _matches_declaration(source, entry, fields)]
    return matches[0] if len(matches) == 1 else None


def provider_declaration_current(
    source: dict[str, Any], entry: dict[str, Any], *, inline: bool, binding_current: Callable[[str, str], bool],
) -> bool:
    """Re-attest the route and selected grant, never an unused fallback variable."""
    from hermes_cli.config import _env_ref_snapshot
    from hermes_cli.config_env_refs import env_snapshot_current

    fields = ["name", "base_url", "api_key", "key_cmd"]
    if not inline:
        fields.append("key_env")
    refs = _env_ref_snapshot([source.get(k) for k in fields])
    if not all(value and binding_current(name, value) for name, value in refs.items()):
        return False
    # Reject a change between the effective config and the raw source read,
    # including a rotation during re-attestation.
    return _matches_declaration(source, entry, fields) and env_snapshot_current(refs)


def provider_label_key(provider_id: Any) -> str:
    """The id a provider label is keyed on: the slug its picker row and status line use.

    Hermes' own provider id (case-insensitive; aliases resolve through ``hermes_cli.models``'
    alias table, the one behind picker slugs). Not ``hermes_cli.providers.normalize_provider``:
    that maps to models.dev ids and folds distinct Hermes providers together (kimi-coding and
    kimi-coding-cn -> kimi-for-coding). Local runtimes the alias table sends to the generic
    ``custom`` route keep their own name (llama.cpp spellings -> ``llamacpp``, the Local row's
    slug); ``custom`` and ``auto`` are routes, not providers, and get ``""`` (never labelled).
    """
    if not isinstance(provider_id, str) or not provider_id.strip():
        return ""
    from hermes_cli.models import normalize_provider as hermes_provider_id
    from hermes_cli.providers import LLAMACPP_ALIASES

    raw = provider_id.strip().lower()
    if raw in LLAMACPP_ALIASES:
        return "llamacpp"
    canonical = hermes_provider_id(raw)
    if canonical == "custom":
        return "" if raw == "custom" else raw
    return "" if canonical == "auto" else canonical


def user_provider_labels(providers: Any) -> dict[str, str]:
    """``{provider_label_key(id): label}`` from enabled ``providers.<id>.label`` entries.

    Display only: pickers and status lines show the label; routing never reads it (an entry with
    no endpoint stays a tuning block, and ``name`` keeps its role as the routing identity). A label
    must be a string that is printable as written, so no line break or control character can
    reach a picker row, and non-empty after trimming spaces; anything else is ignored.
    """
    if not isinstance(providers, dict):
        return {}
    labels: dict[str, str] = {}
    for key, entry in providers.items():
        label_key = provider_label_key(key)
        if not label_key or not isinstance(entry, dict):
            continue
        label = entry.get("label")
        if not isinstance(label, str) or not label.isprintable() or not is_provider_enabled(entry):
            continue
        if label.strip():
            labels[label_key] = label.strip()
    return labels


def apply_user_provider_labels(rows: Any, providers: Any) -> None:
    """Rename built-in provider rows (``is_user_defined`` false) that have a user label, in place.
    User-defined endpoint rows keep their ``name``: it is already the user's choice."""
    labels = user_provider_labels(providers)
    if not labels or not isinstance(rows, list):
        return
    for row in rows:
        if not isinstance(row, dict) or row.get("is_user_defined"):
            continue
        label = labels.get(provider_label_key(row.get("slug")))
        if label:
            row["name"] = label


def provider_label_for(labels: dict[str, str], provider_id: str) -> str:
    """``labels`` entry for ``provider_id``, which may be a Hermes id or a models.dev id
    (``hermes model`` resolves kilocode to ``kilo``); the id itself when neither has a label."""
    return labels.get(provider_id) or labels.get(provider_label_key(provider_id)) or provider_id


def provider_labels_for_config(config: Any) -> dict[str, str]:
    """The ``hermes model`` picker's slug -> label map: built-in labels, then user labels."""
    from hermes_cli.models_catalog_static import _PROVIDER_LABELS

    providers = config.get("providers") if isinstance(config, dict) else None
    return {**_PROVIDER_LABELS, **user_provider_labels(providers)}
