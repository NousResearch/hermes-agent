"""Copy the model and its selected custom endpoint into a new profile, and merge that endpoint
over same-identity entries the new profile already has. Also says which key that model still needs."""

import re
from pathlib import Path

from hermes_cli.config import _expand_env_vars
from hermes_cli.config_env_refs import _ENV_REF_RE, _env_ref_var_name
from hermes_cli.config_providers import _CAMEL_ALIASES, ENDPOINT_ADDRESS_FIELDS
from hermes_cli.providers import custom_provider_aliases
from hermes_cli.runtime_provider_custom import (
    _compatible_entry_path,
    _get_named_custom_provider,
    _normalize_custom_provider_name,
    _shadowed_by_builtin,
    expand_direct_api_alias,
    main_endpoint_key_for,
    named_custom_provider_config_path,
)

_ENV_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _requested_provider(model_cfg) -> str | None:
    provider = model_cfg.get("provider") if isinstance(model_cfg, dict) else None
    # Runtime expands ``model.provider: ${VAR}`` before resolving; select with the same value.
    return str(_expand_env_vars(provider)) if isinstance(provider, str) else None


# Fields name lookups match on. Runtime sees them ``${VAR}``-expanded (load_config expands the
# whole file), so matching expands only these; copied entries stay raw and secrets stay refs.
_ROUTING_FIELDS = ("name", "provider_key", "base_url", "baseUrl", "url", "api", "enabled")


def _expand_routing_fields(entry):
    if not isinstance(entry, dict):
        return entry
    return {k: _expand_env_vars(v) if k in _ROUTING_FIELDS else v for k, v in entry.items()}


def _routing_view(cfg: dict) -> dict:
    """*cfg* with endpoint routing fields expanded; same keys and list order, so a key or index
    found here addresses the raw entry in *cfg*."""
    view = dict(cfg)
    providers = cfg.get("providers")
    if isinstance(providers, dict):
        view["providers"] = {k: _expand_routing_fields(v) for k, v in providers.items()}
    custom = cfg.get("custom_providers")
    if isinstance(custom, list):
        view["custom_providers"] = [_expand_routing_fields(e) for e in custom]
    return view


def _resolve(provider: str, view: dict):
    """Runtime named-endpoint lookup on a routing *view* without reading any credential."""
    return _get_named_custom_provider(provider, config=view, resolve_credentials=False)


def launch_model_seed(source_cfg: dict) -> dict:
    """The config a fresh profile needs to run the launch profile's model: its ``model`` block plus
    the endpoint definition it points at. ``model.provider: custom:lab`` alone is "Unknown provider"
    on the first turn. The selected ``providers:`` or ``custom_providers:`` entry is copied as
    written (``${VAR}`` refs stay refs), and an exact ``providers.<built-in>`` / ``providers.custom``
    key travels for its tuning even without a URL. ``{}`` when the launch profile has no model."""
    return _selected_model_seed(source_cfg)[0]


def _runs_as_custom(requested: str) -> bool:
    """Bare ``custom``, or a local-server alias (``ollama``, ``vllm``) the runtime routes the same way."""
    from hermes_cli.runtime_provider import _resolves_to_custom
    return requested == "custom" or (requested not in {"", "auto"} and _resolves_to_custom(requested))


def _url_owner_path(source_cfg: dict) -> tuple | None:
    """The config path of the entry a bare ``custom`` route takes from its URL. A same-URL entry
    holding another account's key is no owner, so this compares keys the way the runtime does: on
    the expanded config, in the launch profile's own secret scope."""
    from contextlib import nullcontext

    from agent.custom_entry_pool import bare_custom_owner
    from agent.runtime_scope import bind_profile_scope
    from agent.secret_scope import current_secret_scope
    from hermes_constants import get_hermes_home

    if not source_cfg["model"].get("base_url"):
        return None
    scoped = current_secret_scope() is not None
    with nullcontext() if scoped else bind_profile_scope(get_hermes_home(), hydrate_secrets=False):
        cfg = _expand_env_vars({k: source_cfg[k] for k in ("model", "providers", "custom_providers")
                                if k in source_cfg})
        # The owner check reads the model block's key only for ``custom``, which an alias runs as.
        cfg["model"] = {**cfg["model"], "provider": "custom"}
        owner = bare_custom_owner(cfg["model"]["base_url"], cfg)
        return _compatible_entry_path(cfg, owner[1]) if owner else None


def _selected_model_seed(source_cfg: dict) -> tuple[dict, bool]:
    model_cfg = source_cfg.get("model")
    if not model_cfg:
        return {}, False
    seed = {"model": model_cfg}
    provider = _requested_provider(model_cfg)
    if provider is None:
        return seed, False
    requested = _normalize_custom_provider_name(provider)
    providers = source_cfg.get("providers")
    providers = providers if isinstance(providers, dict) else {}
    found = named_custom_provider_config_path(provider, _routing_view(source_cfg))
    if found is None:
        exact = providers.get(provider)
        # Bare ``custom`` runs as provider ``custom`` and reads ``providers.custom`` tuning too.
        if (
            isinstance(exact, dict)
            and requested not in {"", "auto"}
            and (requested == "custom" or _shadowed_by_builtin(requested))
        ):
            seed["providers"] = {provider: exact}
        found = _url_owner_path(source_cfg) if _runs_as_custom(requested) else None
        if found is None:
            return seed, False
    section, where = found
    if section == "providers":
        seed["providers"] = {**seed.get("providers", {}), where: providers[where]}
    else:
        seed["custom_providers"] = [source_cfg["custom_providers"][where]]
    return seed, True


def _aliases(entry, key: str = "") -> frozenset[str]:
    """Every identity name-based lookups (runtime, ``/model`` pinning, pickers) accept for *entry*."""
    if not isinstance(entry, dict):
        return frozenset()
    entry = _expand_routing_fields(entry)
    key = key or str(entry.get("provider_key") or "")
    return custom_provider_aliases(str(entry.get("name") or key), key)


def merge_endpoint_seed(dst_cfg: dict, seed: dict, *, claimed: frozenset[str] | None = None) -> dict:
    """Return a copy of *dst_cfg* with the seeded endpoint written first; a same-key destination
    entry is replaced whole. When the seed is an endpoint (it resolves), destination entries that
    claim any of its identities are dropped in both sections: Hermes has several name lookups with
    different skip rules (URL validation, ``enabled``, keyed-first), so only removing every
    same-identity entry guarantees each of them lands on the inherited endpoint. A URL-less tuning
    seed (``providers.custom``) claims no identity and replaces only its own key. Dropped entries
    include URL-less or disabled ones sharing a name (e.g. ``providers.openrouter`` tuning under a
    custom endpoint named OpenRouter); this only runs for a new profile without a model.

    *claimed*: identities captured in the source scope (:func:`prepare_inherited_endpoint_seed`);
    the seed is then never re-resolved here, where a different .env could hide a collision."""
    if claimed is None:
        provider = _requested_provider(seed.get("model"))
        selected = bool(provider) and _resolve(provider, _routing_view(seed)) is not None
        claimed = _claimed_aliases(seed) if selected else frozenset()
    return _merge_endpoint_seed(dst_cfg, seed, claimed)


def _claimed_aliases(seed: dict) -> frozenset[str]:
    # ``providers.custom`` tuning can travel beside a URL-matched endpoint and claims nothing.
    return frozenset().union(
        *(_aliases(e, str(k)) for k, e in (seed.get("providers") or {}).items()
          if any(e.get(f) for f in ENDPOINT_ADDRESS_FIELDS)),
        *(_aliases(e) for e in seed.get("custom_providers") or []),
    )


def prepare_inherited_endpoint_seed(source_cfg: dict) -> tuple[dict, frozenset[str]]:
    """``(seed, claimed)`` prepared in the source scope for :func:`merge_endpoint_seed`:
    identity/eligibility fields are expanded here, URL and credential refs stay raw.

    Unlike fresh seeding, inheritance can retain a different destination .env. Capture claims
    now: resolving again there would let an empty URL or disabled selector hide collisions.
    """
    seed, selected = _selected_model_seed(source_cfg)
    if not selected:
        return seed, frozenset()

    def freeze(entry):
        return {k: _expand_env_vars(v) if k in {"name", "provider_key", "enabled"} else v
                for k, v in entry.items()}

    if "providers" in seed:
        seed["providers"] = {k: freeze(v) for k, v in seed["providers"].items()}
    if "custom_providers" in seed:
        seed["custom_providers"] = [freeze(v) for v in seed["custom_providers"]]
    return seed, _claimed_aliases(seed)


def _merge_endpoint_seed(dst_cfg: dict, seed: dict, claimed: frozenset[str]) -> dict:
    seed_providers = seed.get("providers") or {}
    seed_custom = seed.get("custom_providers") or []
    merged = dst_cfg.copy()  # EmptyConfigRead.copy keeps the blank-read guard (#166276)
    dst_providers = dst_cfg.get("providers")
    if isinstance(dst_providers, dict) or seed_providers:
        kept = {
            k: v for k, v in (dst_providers if isinstance(dst_providers, dict) else {}).items()
            if k not in seed_providers and not (claimed and claimed & _aliases(v, str(k)))
        }
        merged["providers"] = {**seed_providers, **kept}
    dst_custom = dst_cfg.get("custom_providers")
    if isinstance(dst_custom, list) or seed_custom:
        merged["custom_providers"] = seed_custom + [
            e for e in (dst_custom if isinstance(dst_custom, list) else [])
            if not (claimed and claimed & _aliases(e))
        ]
    return merged


def _ref_name(value) -> str | None:
    """The variable a value that is only ``${VAR}`` / ``${env:VAR}`` reads, else None: text around a
    reference, or a default inside it, can be a key."""
    match = _ENV_REF_RE.fullmatch(value.strip()) if isinstance(value, str) else None
    name = _env_ref_var_name(match[1]) if match else None
    return name if name and _ENV_NAME_RE.fullmatch(name) else None


_KEY_FIELDS = frozenset({"key_env", "api_key_env", "api_key", "key_cmd"})


def credential_refs(block: dict, *, model: bool = False) -> dict[str, str]:
    """The fields of a model block or endpoint entry that name where its key is kept, as written.
    Never an inline key, nor a ``key_cmd``: even as ``${VAR}`` it names a command, not a key. Only a
    model block's ``api`` is a credential; an entry's is its address."""
    refs = {}
    for key, value in block.items():
        field = _CAMEL_ALIASES.get(key, key)
        named = field in {"key_env", "api_key_env"} and isinstance(value, str) and _ENV_NAME_RE.fullmatch(value.strip())
        if named or ((field in _KEY_FIELDS - {"key_cmd"} or (model and field == "api")) and _ref_name(value)):
            refs[key] = value
    return refs


def _holds_uncarried_key(block: dict, *, model: bool = False) -> bool:
    kept = credential_refs(block, model=model)
    return any(value and key not in kept and (_CAMEL_ALIASES.get(key, key) in _KEY_FIELDS or (model and key == "api"))
               for key, value in block.items())


def _auto_choice(provider: str) -> str | None:
    """The provider ``auto`` picks in the bound profile; None when it picks none or *provider* is named."""
    from hermes_cli import auth

    if provider.lower() != "auto":
        return None
    try:
        return auth.resolve_provider(provider)
    except auth.AuthError:
        return None


def _model_key(provider: str, chosen: str | None = None) -> tuple[bool, str | None] | None:
    """``(has a key, the variable it came from)`` for the bound profile's saved model, asked of the
    runtime's own lookups. None when the provider signs in some other way than with a key. *chosen*:
    what ``auto`` picked in another profile, checked here instead of picking again."""
    from agent.secret_scope import current_secret_scope, get_secret
    from hermes_cli import auth
    from hermes_cli.config import load_config_readonly
    from hermes_cli.models_detect import provider_has_credentials

    model = load_config_readonly().get("model")
    model = model if isinstance(model, dict) else {}
    auto = provider.lower() == "auto"
    entry = None if auto else _get_named_custom_provider(provider, resolve_credentials=False)
    alias_url = None if entry else expand_direct_api_alias(provider, None)[1]
    url = str((entry or model).get("base_url") or alias_url or "")
    custom = bool(alias_url) or _runs_as_custom(provider.lower())
    if entry or custom or (auto and url):
        route = provider if entry or not custom else "custom"
        key = main_endpoint_key_for({**model, "provider": route, "base_url": url}, url)
        if not key or "${" in key:
            return False, None
        return True, next((name for name, value in (current_secret_scope() or {}).items() if value == key), None)
    try:
        resolved = chosen or auth.resolve_provider(provider)
    except auth.AuthError:
        return None
    config = auth.PROVIDER_REGISTRY.get(resolved)
    if resolved != "openrouter" and (config is None or config.auth_type != "api_key"):
        return None
    names = config.api_key_env_vars if config else ("OPENROUTER_API_KEY",)
    return provider_has_credentials(resolved), next((name for name in names if get_secret(name)), None)


def model_key_warnings(source_cfg: dict, home: Path) -> list[str]:
    """What the new profile at *home* still needs before the launch profile's model answers there.
    Run in the launch profile's scope. Names variables, never a key."""
    from agent.runtime_scope import bind_profile_scope
    from agent.secret_scope import get_secret
    from hermes_cli.runtime_provider import resolve_requested_provider

    plain = source_cfg.get("model")
    if isinstance(plain, str) and plain.strip():  # the runtime reads plain text as the model's name
        source_cfg = {**source_cfg, "model": {"default": plain.strip()}}
    seed, _ = _selected_model_seed(source_cfg)
    model = seed.get("model")
    if not isinstance(model, dict):
        return []
    entries = [*(seed.get("providers") or {}).values(), *(seed.get("custom_providers") or [])]
    provider = (_requested_provider(model) or resolve_requested_provider()).strip()
    # A named entry's route reads that entry's key, never the model block's.
    named = _resolve(provider, _routing_view(seed)) is not None
    blocks = [(entry, False) for entry in entries] + ([] if named else [(model, True)])
    names = list(dict.fromkeys(
        _ref_name(value) or value.strip()
        for block, is_model in blocks for value in credential_refs(block, model=is_model).values()))
    uncarried = any(_holds_uncarried_key(block, model=is_model) for block, is_model in blocks)
    settings = dict.fromkeys(
        name for block in (model, *entries) for field in ("provider", *_ROUTING_FIELDS)
        if isinstance(block.get(field), str) and not (block is model and field == "api")
        for ref in _ENV_REF_RE.findall(block[field]) if (name := _env_ref_var_name(ref)))
    chosen = None if model.get("base_url") else _auto_choice(provider)  # a saved URL is the route
    launch = _model_key(provider, chosen)
    held = [name for name in names if get_secret(name)]
    with bind_profile_scope(home, hydrate_secrets=False):
        missing = [name for name in settings if not get_secret(name)]
        ready = launch is None or (_model_key(provider, chosen) or (True, None))[0]
    if not ready:
        has_key, variable = launch or (False, None)
        wanted = held or ([variable] if variable else names)
        if wanted:
            missing.append(" or ".join(wanted))
        elif has_key or uncarried:
            return [*map(_needs, missing), "The selected model's key does not carry over to a new agent. "
                    "Set up the model for this agent before starting a chat."]
    return [_needs(name) for name in dict.fromkeys(missing)]


def _needs(name: str) -> str:
    return f"The selected model needs {name}. Set it for this agent before starting a chat."
