"""``-m <alias | provider:model | provider/model>`` at ``session.create``, resolved by the owner."""
from __future__ import annotations


def trial_pick_provider(params: dict, config: dict) -> str | None:
    """Welcome cannot serve a bare pick. Only an exact, unique configured picker row can take it, and an
    endpoint named without a key or a provider is a ``custom`` one."""
    model = params['model'] if isinstance(params.get('model'), str) else ''
    if 'api_key' in params or not (model.strip() or 'base_url' in params):
        return None
    from gateway.session_policy import _without_auto_pick, profile_target
    if 'provider' in _without_auto_pick(params) or profile_target(config)[1]:
        return None
    from hermes_cli.anon_auth import GUEST_MODEL
    from hermes_cli.runtime_provider import nous_welcome_selected, uses_local_endpoint
    if 'base_url' in params:
        return 'custom' if nous_welcome_selected(model, auto=True) else None
    route = config.get('model')
    if model == GUEST_MODEL or (isinstance(route, dict) and uses_local_endpoint(route)) or not nous_welcome_selected(model, auto=True):
        return None
    from hermes_cli.inventory import build_models_payload, load_picker_context
    incomplete: set[str] = set()
    try:
        catalog = build_models_payload(load_picker_context(config=config), explicit_only=True,
                                       probe_custom_providers=False, non_blocking_catalogs=True,
                                       strip_aggregator_overlaps=False, incomplete_catalogs=incomplete)
    except Exception:  # health: allow BLE001 -- an unavailable catalog must not block session creation
        import logging
        logging.getLogger(__name__).debug('Launch model catalog unavailable', exc_info=True)
        return None
    # A cold peer may also offer this ID. A curated fallback cannot prove absence.
    rows = [row for row in catalog['providers'] if row.get('authenticated', True)]
    matches = [row for row in rows if model in row.get('models', ())]
    if len(matches) != 1:
        return None
    row = matches[0]
    slug = row['slug']
    if any(peer['slug'] in incomplete and peer['slug'] != slug for peer in rows):
        return None
    from hermes_cli.runtime_provider_custom import named_custom_provider_config_path, unique_custom_pick
    if row.get('is_user_defined'):
        return slug if unique_custom_pick(config, slug, row.get('api_url'), model) else None
    # A built-in row may include vendor cache entries even when the runtime
    # sends this slug to an unrelated relay. Only its own row can prove a match.
    return None if named_custom_provider_config_path(slug, config) else slug


def resolve_launch_route(params: dict, config: dict) -> dict:
    """Return ``params`` with an explicit launch model decoded the way every other startup path does.

    The client sends the raw ``-m`` string; the authority owns the profile whose ``model_aliases:``
    / ``providers:`` define it. Unresolved, the alias name becomes the model sent to the profile
    DEFAULT provider, and the alias's own endpoint/key are never used (#103933/#107191/#109440).
    Same owner as HermesCLI / oneshot / the TUI factory: ``resolve_startup_model_route``. A plain
    model id (no alias, no qualifier) is returned untouched; explicit ``--base-url``/``--api-key``
    launches already carry their route.
    """
    model = params.get('model')
    if not isinstance(model, str) or not model.strip() or 'base_url' in params or 'api_key' in params:
        return params
    from gateway.session_policy import _without_auto_pick
    from hermes_cli.model_switch import resolve_startup_model_route
    model_cfg = config.get('model')
    if not isinstance(model_cfg, dict):
        model_cfg = {}
    explicit_provider = str(_without_auto_pick(params).get('provider') or '').strip()
    route = resolve_startup_model_route(
        model, explicit_provider=explicit_provider,
        current_provider=(explicit_provider or str(model_cfg.get('provider') or '')).strip().lower(),
        user_providers=config.get('providers'), custom_providers=config.get('custom_providers'),
        alias_config=config)  # this snapshot's aliases, not a cache keyed on config.yaml alone
    if route is None:
        return params
    resolved = dict(params, model=route.model)
    if route.provider:
        resolved['provider'] = route.provider
    if route.base_url:
        resolved['base_url'] = route.base_url
    if route.api_key:
        # An alias key is a launch key: authority memory only, revoked by restart (bind_launch_key).
        resolved['api_key'] = route.api_key
    return resolved


def entry_default_model(params: dict, config: dict) -> str:
    """The model a ``--provider <entry>`` pick without ``-m`` runs: that entry's own default model, as the
    classic CLI resolves it (#86978), since the profile default was chosen for another endpoint. ``''`` for
    no pick, a typed model, no configured entry or an entry without a default (the profile default stands)."""
    provider = params.get('provider')
    if 'model' in params or not isinstance(provider, str) or not provider.strip():
        return ''
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider
    entry = _get_named_custom_provider(provider.strip(), config=config, resolve_credentials=False)
    return str((entry or {}).get('model') or '').strip()


def launch_default_model(params: dict, config: dict, policy) -> str:
    """The model a launch without ``-m`` runs on the provider or endpoint it named; ``''``: the profile's stands."""
    return entry_default_model(params, config) or _named_route_model(params, config, policy)


def _named_route_model(params: dict, config: dict, policy) -> str:
    """The welcome trial's model is never sent to another provider or endpoint the client named: its entry's
    configured model runs there, else the built-in provider's default, else the launch is refused. ``''`` when
    the profile has a model, or the request names no route, only Nous, or the profile's own provider."""
    from contextlib import suppress
    from gateway.run import _resolve_gateway_model
    from gateway.session_policy import _keeps_profile_route, _refuse, _without_auto_pick
    from hermes_cli.anon_auth import GUEST_MODEL
    from hermes_cli.auth import AuthError, resolve_provider
    from hermes_cli.config_providers import _normalize_custom_provider_entry
    from hermes_cli.models import get_default_model_for_provider
    from hermes_cli.runtime_provider_custom import named_custom_provider_config_path
    picked = _without_auto_pick(params)
    if not {'provider', 'base_url'} & set(picked) or _resolve_gateway_model(policy.config()) != GUEST_MODEL:
        return ''
    name = policy.provider or ''  # resolved: an endpoint a configured entry serves is that entry
    path = named_custom_provider_config_path(name, config)
    if name and not path:
        with suppress(AuthError):  # an unknown name has no default either
            name = resolve_provider(name)
    if 'base_url' not in picked and (name == 'nous' or _keeps_profile_route(name, config)):
        return ''
    if path:
        entry = _normalize_custom_provider_entry(config[path[0]][path[1]], provider_key=str(path[1])) or {}
        model = entry.get('model') or next(iter(entry.get('models') or ()), '')
    else:  # Nous at another endpoint: its default there is unknown
        model = '' if name in {'', 'nous'} else get_default_model_for_provider(name)
    if not model:
        # Never the URL itself: a proxy's can carry an access token.
        _refuse('model', f"no model is known for {'--base-url' if 'base_url' in picked else picked['provider']}: add -m <model>")
    return model
