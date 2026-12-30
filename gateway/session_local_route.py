"""``-m <alias | provider:model | provider/model>`` at ``session.create``, resolved by the owner."""
from __future__ import annotations


def typed_url_route(params: dict, config: dict) -> tuple[str | bool | None, str | None]:
    """``(mark, provider)`` for a ``base_url`` the client typed without a provider: whose saved key goes there.

    In order: the ``providers:`` entry serving that URL; else the profile's provider, when the URL is on the origin
    (scheme, host and port) of an endpoint it runs on now, unless another entry's path is nearer; else nobody, and
    *mark* ``KEYLESS`` keeps every later lookup from filling a key in. Only ``--provider`` pairs a saved key with a
    new host. A mark also keeps the headers saved under ``model:`` home. ``(None, None)``: the profile's route stands.
    """
    from gateway.session_policy import KEYLESS, _without_auto_pick, profile_target
    from gateway.session_route_identity import held_block, profile_route_identity
    from hermes_cli.auth import _plugin_aliases
    from hermes_cli.runtime_provider_backends import own_endpoints
    from hermes_cli.runtime_provider_custom import _enabled_entries, _route_key, routed_custom_identity
    from utils import base_url_origin, same_base_url_origin
    url = params.get('base_url')
    if not isinstance(url, str) or not url.strip() or 'provider' in _without_auto_pick(params):
        return None, None
    try:
        base_url_origin(url)
    except ValueError:  # malformed (an unclosed ``[``): the launch's own check refuses it by name
        return None, None
    held, model, typed = profile_route_identity(config), params.get('model') or profile_target(config)[0], _route_key(url)
    default, owner = _default_provider(params, config, held), None
    if default:
        homes = own_endpoints(default, model, {**config, 'model': held_block(config)})
    else:  # nothing is configured: the environment's key is at home on that whole origin, as without a profile
        owner = _env_key_owner(url, config)
        homes = {'{}://{}:{}'.format(*base_url_origin(url))} if owner is not None else ()
    own = {_route_key(home) for home in homes if same_base_url_origin(home, url)}
    if 'api_key' in params:
        # These sign-ins answer only at their own address and would drop the typed URL and key.
        signed_in = _plugin_aliases().get(default.lower(), default.lower()) in ('minimax-oauth', 'xai-oauth')
        return (None if own else True), 'custom' if signed_in else None
    nearest = typed
    if own:
        near = own | {_route_key(entry['base_url']) for _, entry in _enabled_entries(config)}
        nearest = max((home for home in near if f'{typed}/'.startswith(f'{home}/')), key=len, default='')
    if nearest and not (nearest in own and held == 'custom'):
        entry = routed_custom_identity(nearest, model, config, held=held if held.startswith('custom:') else None)
        if entry and entry != held and not (own and _keyless_entry(entry, config)):
            return True, entry
        if entry:
            return None, None
    return (None, owner or None) if own else (KEYLESS, 'custom')


def _default_provider(params: dict, config: dict, held: str) -> str:
    """The provider a launch naming none runs on: the profile's, else ``HERMES_INFERENCE_PROVIDER`` (the client's
    own when it sent its environment)."""
    from agent.secret_scope import get_secret_str
    from gateway.session_policy import profile_target
    if held != 'auto':
        return profile_target(config)[1] or held
    client = params.get('client_env')
    name = client.get('HERMES_INFERENCE_PROVIDER') if isinstance(client, dict) else get_secret_str('HERMES_INFERENCE_PROVIDER', '')
    return '' if str(name or '').strip().lower() == 'auto' else str(name or '').strip()


def _env_key_owner(url: str, config: dict) -> str | None:
    """The provider whose API key, in the environment or stored with ``hermes auth add``, belongs to *url*: it runs on
    that origin now. ``''`` for a vendor Hermes has no provider for: known by its host name only, so its key needs
    ``https`` on the standard port. None: nobody's."""
    from hermes_cli.auth import PROVIDER_REGISTRY, read_credential_pool
    from hermes_cli.config import get_env_value_prefer_dotenv
    from hermes_cli.runtime_provider import _host_derived_api_key
    from hermes_cli.runtime_provider_backends import own_endpoints
    from utils import base_url_origin, same_base_url_origin
    names = {'openrouter': ('OPENROUTER_API_KEY',), **{
        pid: row.api_key_env_vars for pid, row in PROVIDER_REGISTRY.items() if pid == row.id}}
    known = {pid: keys for pid, env in names.items() if (keys := [key for name in env if (key := get_env_value_prefer_dotenv(name))])}
    stored = read_credential_pool()
    for pid in dict.fromkeys((*known, *(pid for pid in names if pid in stored))):
        if any(same_base_url_origin(home, url) for home in own_endpoints(pid, 'm', {**config, 'model': {}})):
            return pid
    scheme, _, port = base_url_origin(url)
    vendor = _host_derived_api_key(url) if (scheme, port) == ('https', 443) else ''
    return '' if vendor and not any(vendor in keys for keys in known.values()) else None


def _keyless_entry(name: str, config: dict) -> bool:
    from agent.custom_entry_pool import entry_declares_credential
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider
    return not entry_declares_credential(_get_named_custom_provider(name, config=config, resolve_credentials=False))


def launch_marks(sent: dict, params: dict, config: dict) -> tuple[dict, str | None]:
    """The owner's marks for the launch the client *sent*, and the provider it infers when the client named none.
    A launch an alias resolved (*params* is another dict) has its provider already."""
    from gateway.session_policy import TYPED_ENDPOINT
    if params is not sent:
        return {}, None
    mark, provider = typed_url_route(params, config)
    return ({TYPED_ENDPOINT: mark} if mark else {}), provider or trial_pick_provider(params, config)


def trial_pick_provider(params: dict, config: dict) -> str | None:
    """Welcome cannot serve a bare pick. Only an exact, unique configured picker row can take it."""
    model = params.get('model')
    if not isinstance(model, str) or not model.strip() or 'base_url' in params or 'api_key' in params:
        return None
    from gateway.session_policy import _without_auto_pick, profile_target
    if 'provider' in _without_auto_pick(params) or profile_target(config)[1]:
        return None
    from hermes_cli.anon_auth import GUEST_MODEL
    from hermes_cli.runtime_provider import nous_welcome_selected, uses_local_endpoint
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
