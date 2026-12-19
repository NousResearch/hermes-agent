"""``-m <alias | provider:model | provider/model>`` at ``session.create``, resolved by the owner."""
from __future__ import annotations


def _trial_pick_provider(model: str, config: dict) -> str | None:
    """Welcome cannot serve a bare pick. Only an exact, unique configured picker row can take it."""
    from hermes_cli.anon_auth import GUEST_MODEL, free_tier_route
    if model == GUEST_MODEL or not free_tier_route():
        return None
    from hermes_cli.inventory import build_models_payload, load_picker_context
    try:
        catalog = build_models_payload(load_picker_context(config=config), explicit_only=True,
                                       probe_custom_providers=False, non_blocking_catalogs=True,
                                       strip_aggregator_overlaps=False)
    except Exception:  # health: allow BLE001 -- an unavailable catalog must not block session creation
        import logging
        logging.getLogger(__name__).debug('Launch model catalog unavailable', exc_info=True)
        return None
    providers = {row['slug'] for row in catalog['providers']
                 if row.get('authenticated', True) and model in row.get('models', ())}
    return next(iter(providers)) if len(providers) == 1 else None


def resolve_launch_route(params: dict, config: dict) -> dict:
    """Return ``params`` with an explicit launch model decoded the way every other startup path does.

    The client sends the raw ``-m`` string; the authority owns the profile whose ``model_aliases:``
    / ``providers:`` define it. Unresolved, the alias name becomes the model sent to the profile
    DEFAULT provider, and the alias's own endpoint/key are never used (#103933/#107191/#109440).
    Same owner as HermesCLI / oneshot / the TUI factory: ``resolve_startup_model_route``. A plain
    model id stays on its route unless auto would replace it with Welcome; explicit ``--base-url``/``--api-key``
    launches already carry their route.
    """
    model = params.get('model')
    if not isinstance(model, str) or not model.strip() or 'base_url' in params or 'api_key' in params:
        return params
    from hermes_cli.model_switch import resolve_startup_model_route
    model_cfg = config.get('model')
    if not isinstance(model_cfg, dict):
        model_cfg = {}
    explicit_provider = str(params.get('provider') or '').strip()
    route = resolve_startup_model_route(
        model, explicit_provider=explicit_provider,
        current_provider=(explicit_provider or str(model_cfg.get('provider') or '')).strip().lower(),
        user_providers=config.get('providers'), custom_providers=config.get('custom_providers'),
        alias_config=config)  # this snapshot's aliases, not a cache keyed on config.yaml alone
    if route is None:
        from hermes_cli.runtime_provider import uses_local_endpoint
        if (explicit_provider.lower() in {'', 'auto'} and not uses_local_endpoint(model_cfg)
                and str(model_cfg.get('provider') or '').strip().lower() in {'', 'auto'}):
            if picked := _trial_pick_provider(model, config):
                return dict(params, provider=picked)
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
