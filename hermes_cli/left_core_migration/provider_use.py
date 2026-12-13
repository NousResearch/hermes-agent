"""Inference-provider predicates: the routes a home configures (main model, fallback chain, auxiliary
slots, delegation, MoA, cron) and whether any selects a provider or a host whose plugin left core.
"""

from __future__ import annotations

import logging
from pathlib import Path

from hermes_cli.left_core_migration.homes import _auth_store, _home_env

logger = logging.getLogger(__name__)


def _route_slots(home: Path) -> list[dict]:
    """Every inference route *home* configures, read with core's own loaders: config.yaml with the managed
    overlay (``read_yaml_layers``): ``model``, the fallback chain (``get_fallback_chain``: legacy
    ``fallback_model`` merged), each ``auxiliary.<task>``, ``delegation`` and its fallback chain, every
    delegation backend route (:func:`_delegation_backend_routes`) and its chain, every MoA preset's reference
    models and aggregator (``normalize_moa_config``), the cron-wide ``cron.model_provider``, each cron job's pin
    and the user's own ``providers:`` / ``custom_providers:`` endpoints (``get_compatible_custom_providers``)."""
    from gateway import config_loader
    from hermes_cli.config_providers import get_compatible_custom_providers
    from hermes_cli.fallback_config import get_fallback_chain
    from hermes_cli.moa_config import normalize_moa_config
    try:
        cfg = config_loader.read_yaml_layers_readonly(home)
    except Exception:  # malformed config.yaml: the agent reads nothing from it either
        logger.debug("left-core: unreadable config for %s", home, exc_info=True)
        cfg = {}
    cfg = cfg if isinstance(cfg, dict) else {}

    def block(value) -> dict:
        return value if isinstance(value, dict) else {}

    def with_chain(slot: dict) -> list[dict]:
        return [slot, *get_fallback_chain({"fallback_providers": slot.get("fallback_providers")})]
    cron_block = block(cfg.get("cron"))
    cron_provider = str(cron_block.get("model_provider") or "").strip()
    delegation = block(cfg.get("delegation"))
    slots = [block(cfg.get("model")), *get_fallback_chain(cfg), *map(block, block(cfg.get("auxiliary")).values()),
             *with_chain(delegation), {"provider": cron_provider}]
    for preset in normalize_moa_config(cfg.get("moa"))["presets"].values():
        slots += [*map(block, preset.get("reference_models") or []), block(preset.get("aggregator"))]
    for route in _delegation_backend_routes(delegation):
        slots += with_chain(route)
    slots += [{"base_url": entry.get("base_url")} for entry in get_compatible_custom_providers(cfg)]
    import json
    try:
        jobs = json.loads((home / "cron" / "jobs.json").read_text(encoding="utf-8-sig")).get("jobs")
    except (OSError, ValueError, AttributeError):  # no (readable) job store: no pins
        jobs = None
    return slots + ([block(job) for job in jobs] if isinstance(jobs, list) else [])


def _provider_choices(home: Path) -> set[str]:
    """Every provider *home* routes inference through (:func:`_route_slots`), plus the ``auth.json``
    ``active_provider`` the resolver's auto rung follows."""
    chosen = {str(slot.get("provider") or "").strip().lower() for slot in _route_slots(home)}
    chosen.add(str(_auth_store(home).get("active_provider") or "").strip().lower())
    return chosen - {""}


def routes_at_hosts(home: Path, hosts: tuple[str, ...]) -> bool:
    """A route *home* configures (:func:`_route_slots`) has its ``base_url`` at one of *hosts* (the host or
    a subdomain), whatever provider name it goes by (``custom``, a named endpoint)."""
    urls = {str(slot.get("base_url") or "").strip() for slot in _route_slots(home)} - {""} if hosts else set()
    return any(_at_host(url, host) for url in urls for host in hosts)


def _at_host(url: str, host: str) -> bool:
    """*url* is at *host* or a subdomain. A URL ``urlparse`` rejects (an unclosed IPv6 bracket) is at no host:
    that route fails on its own, and one bad slot must not abort the home's other migrations."""
    from utils import base_url_host_matches
    try:
        return base_url_host_matches(url, host)
    except ValueError:
        return False


def _delegation_backend_routes(delegation: dict) -> list[dict]:
    """The routes of every ``delegation.backends.<name>`` block: each entry of its ``options`` list (the
    ``model_map`` backend's titled provider/model routes, the shape ``web_routers/delegation.py`` writes).
    While a backend is active, these are the only routes delegated children take. The backends are
    plugins, so no core loader reads them; any backend using the ``options`` shape counts."""
    backends = delegation.get("backends")
    blocks = [b for b in backends.values() if isinstance(b, dict)] if isinstance(backends, dict) else []
    return [o for b in blocks if isinstance(b.get("options"), list) for o in b["options"] if isinstance(o, dict)]


def providers_selected(home: Path, names: tuple[str, ...], *, process_env: bool = False) -> set[str]:
    """The provider *names* (ids or aliases) *home* routes inference through (:func:`_provider_choices`),
    or names in its ``HERMES_INFERENCE_PROVIDER`` (dotenv layers; the process env too for the launch home
    with *process_env*). A credential alone is not a choice: core never routed to a provider for a key, and
    a name that is the user's own custom endpoint (``custom_providers: [{name: github, ...}]``) is not one."""
    chosen = _provider_choices(home) | {_home_env(home, "HERMES_INFERENCE_PROVIDER", process_env=process_env).lower()}
    chosen &= {name.lower() for name in names}
    return {name for name in chosen if not _names_custom_endpoint(home, name)} if chosen else chosen


def _names_custom_endpoint(home: Path, name: str) -> bool:
    """*name* resolves to one of *home*'s own ``providers:`` / ``custom_providers:`` endpoints (the
    resolver's named-custom rung: ``named_custom_provider_config_path``), not to the provider it aliases."""
    from gateway import config_loader
    from hermes_cli.runtime_provider_custom import named_custom_provider_config_path
    try:
        return named_custom_provider_config_path(name, config_loader.read_yaml_layers_readonly(home)) is not None
    except Exception:  # malformed config.yaml: the resolver finds no custom entry in it either
        logger.debug("left-core: unreadable config for %s", home, exc_info=True)
        return False


# GitHub Copilot: the API provider and the Copilot CLI over ACP, ids and every alias their profiles declared.
_COPILOT_API = ("copilot", "github-copilot", "github-models", "github-model", "github")
_COPILOT_ACP = ("copilot-acp", "github-copilot-acp", "copilot-acp-agent")


def copilot_in_use(home: Path, *, process_env: bool = False) -> bool:
    """Core routed inference through GitHub Copilot for *home*: ``copilot`` or ``copilot-acp`` (any alias)
    is a provider it chose (:func:`providers_selected`). A GH_TOKEN in ``.env`` alone is not use."""
    return bool(providers_selected(home, _COPILOT_API + _COPILOT_ACP, process_env=process_env))


# Google (Gemini API key + Google AI Ultra plan): ids and every alias their profiles declare.
_GOOGLE_PROVIDERS = (
    "gemini", "google", "google-gemini", "google-ai-studio",
    "google-ai-ultra", "google-account", "solstice", "solstice-oauth",
)
_GOOGLE_PREEMPTING_ENV_KEYS = ("OPENROUTER_API_KEY", "OPENAI_API_KEY")


def _main_model_cfg(home: Path) -> dict:
    from gateway import config_loader
    try:
        cfg = config_loader.read_yaml_layers_readonly(home)
    except Exception:
        logger.debug("left-core: unreadable config for %s", home, exc_info=True)
        cfg = {}
    model_cfg = cfg.get("model") if isinstance(cfg, dict) else None
    return model_cfg if isinstance(model_cfg, dict) else {}


def _configured_main_route(home: Path, *, process_env: bool = False) -> bool:
    """True when *home* explicitly pins a non-auto main provider or a custom ``model.base_url``."""
    env_provider = _home_env(home, "HERMES_INFERENCE_PROVIDER", process_env=process_env).strip().lower()
    if env_provider and env_provider != "auto":
        return True
    model_cfg = _main_model_cfg(home)
    cfg_provider = str(model_cfg.get("provider") or "").strip().lower()
    if cfg_provider and cfg_provider != "auto":
        return True
    return bool(str(model_cfg.get("base_url") or "").strip())


def _openrouter_pool_configured(home: Path) -> bool:
    """True when ``auth.json`` has a usable OpenRouter credential-pool row (outranks env keys)."""
    from hermes_cli.auth import has_usable_secret
    pool = _auth_store(home).get("credential_pool")
    rows = pool.get("openrouter") if isinstance(pool, dict) else None
    if not isinstance(rows, list):
        return False
    return any(
        isinstance(row, dict) and any(
            has_usable_secret(str(row.get(k) or "")) for k in ("api_key", "access_token", "agent_key")
        )
        for row in rows
    )


def google_in_use(home: Path, *, process_env: bool = False) -> bool:
    """Core routed inference through Google (Gemini or Solstice) for *home*:
    1. Explicit selection of any Gemini/Solstice id or alias (:func:`providers_selected`).
    2. A configured route targeting a native Gemini or Vertex Express URL (excludes ``/openai``
       and Vertex OAuth ``…/endpoints/openapi``).
    3. Env-key auto-detection: ``GOOGLE_API_KEY`` / ``GEMINI_API_KEY`` would win ``resolve_provider("auto")``
       (no explicit main provider/custom base_url, no OpenRouter pool row, and no higher-priority
       auto-detected key such as OpenRouter/OpenAI), so a Google key used only for TTS alongside
       another selected provider does not trigger."""
    if providers_selected(home, _GOOGLE_PROVIDERS, process_env=process_env):
        return True
    from agent.gemini_urls import is_native_gemini_base_url
    if any(is_native_gemini_base_url(str(slot.get("base_url") or "")) for slot in _route_slots(home)):
        return True
    if _configured_main_route(home, process_env=process_env) or _openrouter_pool_configured(home):
        return False
    from hermes_cli.auth import has_usable_secret
    if any(has_usable_secret(_home_env(home, var, process_env=process_env)) for var in _GOOGLE_PREEMPTING_ENV_KEYS):
        return False
    return any(has_usable_secret(_home_env(home, var, process_env=process_env)) for var in ("GOOGLE_API_KEY", "GEMINI_API_KEY"))


def copilot_relogin_notice(home: Path, *, process_env: bool = False) -> str:
    """The Copilot API provider is in use in *home* with no token the plugin reads: no
    COPILOT_GITHUB_TOKEN / GH_TOKEN / GITHUB_TOKEN in its dotenv layers (process env too for the launch home
    with *process_env*) and no Hermes login in its ``auth.json`` (a ``manual`` credential-pool row from
    ``hermes auth add copilot``, or ``providers.copilot``). Core also took ``gh auth token`` and the
    GitHub/Copilot CLI's token files, which the plugin does not; read-only, never runs ``gh``."""
    if not providers_selected(home, _COPILOT_API, process_env=process_env):
        return ""
    if any(_home_env(home, name, process_env=process_env)
           for name in ("COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")):
        return ""
    store = _auth_store(home)
    pool = store.get("credential_pool")
    rows = pool.get("copilot") if isinstance(pool, dict) else None
    if isinstance(rows, list) and any(
            isinstance(row, dict) and str(row.get("source") or "").split(":", 1)[0] == "manual" for row in rows):
        return ""
    providers = store.get("providers")
    if isinstance(providers, dict) and isinstance(providers.get("copilot"), dict) and providers["copilot"]:
        return ""
    return ("This profile's Copilot login came from `gh auth token` or the GitHub/Copilot CLI, which the plugin "
            "no longer reads: run `hermes auth add copilot` to sign in.")
