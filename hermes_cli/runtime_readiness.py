"""Provider readiness probe for the session authority's ``setup.runtime_check``.

Answers with the legacy ``tui_gateway/methods_config.py`` handler's payload so a client reads one
contract whichever backend it reached: ``ok``/``provider``/``model``/``source``, ``error`` on
failure (naming the configured pin, never the fallback chain's tail), ``free_tier_route`` on success.
"""

import logging

logger = logging.getLogger(__name__)


def missing_credentials_suffix(provider) -> str:
    """``" <hint>"`` from *provider*'s profile (``ProviderProfile.missing_credentials_hint``) for a
    "No usable credentials found" message, else ``""``. Plugin boundary: a raising hook (or a plugin
    host that is down) or a non-string answer yields ``""`` and is logged once per provider, so the
    AuthError it decorates (and the fallback chain walking on it) is never replaced."""
    from providers import get_provider_profile
    name = str(provider or "").strip().lower()
    profile = get_provider_profile(name) if name else None
    if profile is None:
        return ""
    try:
        hint = profile.missing_credentials_hint()
    except Exception:  # health: allow BLE001 -- plugin hook boundary; logged with traceback once below
        if name not in _HINT_FAILURES_LOGGED:
            _HINT_FAILURES_LOGGED.add(name)
            logger.warning("%s missing_credentials_hint failed; showing the error without it", name, exc_info=True)
        return ""
    return f" {hint.strip()}" if isinstance(hint, str) and hint.strip() else ""


_HINT_FAILURES_LOGGED: set[str] = set()


def readiness_failure(exc) -> dict:
    """``setup.runtime_check``'s answer when resolving the runtime raised *exc*.

    ``error_code`` rides along only for a failure provider setup cannot repair, so a client keeps
    the app open with the error instead of sending the user back through provider sign-in.
    """
    from hermes_cli.runtime_provider_custom import LocalRuntimeUnavailableError
    code = {'error_code': exc.error_code} if isinstance(exc, LocalRuntimeUnavailableError) else {}
    return {'ok': False, 'error': str(exc), **code}


# Never offered: Anthropic and Qwen pick up the login of Claude Code and the Qwen CLI, and which region's address a Z.AI
# or Alibaba key belongs to shows only when it is tried.
_NEVER_OFFERED = ('anthropic', 'qwen-oauth', 'zai', 'alibaba')


def _own_addresses() -> dict[str, str]:
    """The listed chat providers that may be offered, each with its own host: those with a key or a sign-in Hermes
    stores. Not host credentials (AWS, gcloud), local servers, or a name the user gave to an endpoint of their own."""
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_cli.models_catalog_static import listed_canonical_providers
    from hermes_cli.runtime_provider import has_named_custom_provider
    from hermes_constants import OPENROUTER_BASE_URL
    from providers import list_providers
    from utils.urls import base_url_hostname
    ambient = {profile.name for profile in list_providers() if profile.ambient_credentials}
    rows = {name: row.inference_base_url for name, row in PROVIDER_REGISTRY.items()
            if row.auth_type.startswith(('api_key', 'oauth'))} | {'openrouter': OPENROUTER_BASE_URL}
    return {entry.slug: base_url_hostname(rows[entry.slug]) for entry in listed_canonical_providers()
            if entry.slug not in ambient and not entry.slug.startswith(_NEVER_OFFERED) and rows.get(entry.slug, '').startswith('https://')
            and not has_named_custom_provider(entry.slug)}


def other_ready_provider(blamed: str) -> str | None:
    """A provider besides *blamed* on which the gateway would certainly accept a turn now, or None. Each one is put to
    the resolver a session is built with, which the caller holds to the stored credentials (``stored_logins_only``), and counts
    only if every login a turn may pick goes to its own address with its own key. Nothing is selected or changed."""
    from hermes_cli.anon_auth import has_guest
    from hermes_cli.auth import _plugin_aliases
    from hermes_cli.runtime_provider import _resolve_runtime_from_pool_entry, resolve_runtime_provider, stored_pool
    from utils.urls import base_url_hostname
    skipped = {blamed, _plugin_aliases().get(blamed, blamed)} | ({'nous'} if has_guest() else set())
    for name, host in _own_addresses().items():
        if name in skipped:
            continue
        try:
            routes = [resolve_runtime_provider(requested=name), *(
                _resolve_runtime_from_pool_entry(provider=name, entry=entry, requested_provider=name)
                for entry in stored_pool(name).entries())]
        except Exception as exc:  # health: allow BLE001 -- not ready, disabled or misconfigured: not this one
            logger.debug('%s cannot take the chat: %s', name, type(exc).__name__)
            continue
        # codex_app_server signs in with the Codex CLI's login, not the one checked here.
        if all(route.get('provider') == name and base_url_hostname(route.get('base_url') or '') == host
               and str(route.get('api_key')).startswith('sk-or-') == (name == 'openrouter')
               and route.get('api_mode') != 'codex_app_server' for route in routes):
            return name
    return None


def _failed_provider() -> str | None:
    """The provider the user's chats run on: the one selected, else (automatic) the active login if its stored state says
    it needs a new sign-in. None when nothing says which one failed."""
    from hermes_cli.auth import _load_auth_store
    from hermes_cli.model_switch_providers import _cleared_login
    from hermes_cli.runtime_provider import resolve_requested_provider
    if (selected := resolve_requested_provider()) != 'auto':
        return selected
    store = _load_auth_store()
    active = store.get('active_provider')
    return active if active and _cleared_login((store.get('providers') or {}).get(active)) else None


def name_other_provider(answer: dict) -> dict:
    """Name the failed provider and another that could serve the chat (``other_provider``) in a failed check, so a client
    offers a model switch instead of first-time setup (#176266). Unchanged when either is in doubt. Not for a check of
    one named provider."""
    if answer.get('ok'):
        return answer
    from hermes_cli.runtime_provider import stored_logins_only
    try:
        with stored_logins_only():
            failed = _failed_provider()
            other = other_ready_provider(failed) if failed else None
    except Exception:  # health: allow BLE001 -- a hint on a failure already being reported
        logger.debug('looking for another provider failed', exc_info=True)
        return answer
    if not other:
        return answer
    from hermes_cli.models import provider_label
    return {**answer, 'provider': failed, 'other_provider': other, 'other_provider_label': provider_label(other)}


def runtime_has_credentials(runtime) -> bool:
    """Whether a resolved runtime carries a credential a request can use: a usable secret, a key
    callable, an SDK/keyless placeholder (``aws-sdk``, ``no-key-required``) or an external-process
    ``command``. The one predicate session readiness and ``hermes fallback check`` share."""
    from hermes_cli.auth import has_usable_secret
    api_key = runtime.get('api_key')
    if callable(api_key) or runtime.get('command'):
        return True
    text = str(api_key or '').strip()
    return text in {'aws-sdk', 'no-key-required'} or has_usable_secret(text)


def check_runtime_readiness(requested=None, *, strict_profile_scope=False, resolve=None):
    """ok/error verdict for the runtime a session would be built with.

    Without ``requested`` the probe runs the SAME resolver as session creation (the configured
    model + provider pin, then the configured fallback chain) — a probe that ignores the chain
    shows onboarding for a backend whose sessions build fine (#111775). ``resolve`` replaces that
    resolver with the caller's own ``() -> (model, runtime)``. An explicit ``requested`` provider
    stays a strict single-provider check so onboarding can verify the provider just connected
    without another provider's fallback masking a failed connection. Both branches report the model.
    """
    from hermes_cli.config import load_config
    from hermes_cli.main import _has_any_provider_configured
    from hermes_cli.runtime_provider import resolve_runtime_provider, resolve_runtime_with_fallback

    config = load_config()
    cfg_model = config.get('model')
    if isinstance(cfg_model, dict):
        configured_model = str(cfg_model.get('default') or cfg_model.get('model') or '') or None
    else:
        configured_model = cfg_model if isinstance(cfg_model, str) and cfg_model else None
    if resolve is not None:
        model, runtime = resolve()
    elif requested:
        model = configured_model
        runtime = resolve_runtime_provider(requested=requested, target_model=configured_model)
    else:
        runtime, entry = resolve_runtime_with_fallback(config, target_model=configured_model)
        model = (entry or {}).get('model') or configured_model or runtime.get('model')
    configured = bool(_has_any_provider_configured(strict_profile_scope=strict_profile_scope))
    provider = runtime.get('provider') or 'provider'
    source = str(runtime.get('source') or '')
    # When the chain only resolves at its tail the runtime stops there; a failure must name the
    # provider the user pinned, not a tail they never chose (#124939). Auto mode names the route.
    pinned = requested or (str(cfg_model.get('provider') or '').strip() if isinstance(cfg_model, dict) else '')
    blamed = pinned or provider

    def fail(error, src):
        return {'ok': False, 'provider': blamed, 'model': model, 'source': src, 'error': error}

    if not configured and provider == 'bedrock' and source in {'iam-role', 'aws-sdk-default-chain'}:
        return fail('No Hermes provider is configured.', source)
    if not runtime_has_credentials(runtime):
        return fail(f'No usable credentials found for {blamed}.{missing_credentials_suffix(blamed)}', runtime.get('source'))
    from hermes_cli.anon_auth import route_is_welcome_host
    # free_tier_route is keyed on the SELECTED route (the welcome host serves only nous/welcome), not
    # on profile state: a paid Nous key beside a free-tier identity must not read as free.
    return {'ok': True, 'provider': runtime.get('provider'), 'model': model, 'source': runtime.get('source'),
            'free_tier_route': provider == 'nous' and route_is_welcome_host(runtime.get('base_url'))}
