"""A plugin's own model as the main one: `services.models.offer`, and the restore once the plugin is off.

The route an offer replaces is recorded under `plugins.model_offers.<plugin>` in the same config.yaml
transaction that switches the model, so neither exists without the other. Plugins cannot write that key. Hermes
runs no plugin code when a plugin is disabled or removed, so every such path runs inside `withdrawing_models`.
Discovery calls `restore_turned_off` for a plugin turned off elsewhere: by an update, or a hand edit.
"""

import logging
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from .backends import _refuse_model_turn, _refuse_pinned, edit_user_config

if TYPE_CHECKING:
    from hermes_cli.plugins_context import PluginContext
    from hermes_cli.plugins_manifest import PluginManifest
    from hermes_sdk.models import ModelRoute

logger = logging.getLogger(__name__)

OFFERS = "model_offers"
_RULE = ("the main model can be offered only by plugins bundled with Hermes or installed from the Hermes plugin "
         "catalog at tier verified or official")
# What makes up a route in the `model` block. Every other key there is the user's and stays through both switches.
_ROUTE_KEYS = ("default", "model", "provider", "base_url", "api_mode", "context_length",
               "api_key", "api", "key_env", "api_key_env")


def _loopback(url: str) -> bool:
    from agent.proxy_bypass import is_loopback_host

    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 -- urllib checks the port only when it is read
    except ValueError:
        return False
    return (parts.scheme in ("http", "https") and is_loopback_host(parts.hostname)
            and parts.username is None and parts.password is None)


def _provider(block: object) -> str:
    return str(block.get("provider") or "").strip().lower() if isinstance(block, dict) else ""


def _route_of(block: object) -> dict[str, Any]:
    """The route part of a raw `model` value, which may also be a bare model name."""
    if not isinstance(block, dict):
        return {"default": block} if block else {}
    return {key: deepcopy(block[key]) for key in _ROUTE_KEYS if key in block}


def _with_route(block: object, route: Mapping[str, Any]) -> dict[str, Any]:
    from hermes_cli.model_assignment import drop_model_key

    after = dict(block) if isinstance(block, dict) else {}
    for key in _ROUTE_KEYS:
        if key not in route:
            drop_model_key(after, key)
    return {**after, **deepcopy(dict(route))}


def _store(config: dict[str, Any], section: str, block: dict[str, Any]) -> None:
    """Save *block* in place: a YAML anchor on the section is one dict shared with its aliases."""
    held = config.get(section)
    if isinstance(held, dict):
        held.clear()
        held.update(block)
    else:
        config[section] = block


def _offers(config: Mapping[str, Any]) -> dict[str, Any]:
    plugins = config.get("plugins")
    offers = plugins.get(OFFERS) if isinstance(plugins, dict) else None
    return offers if isinstance(offers, dict) else {}


def _save_offers(config: dict[str, Any], offers: dict[str, Any]) -> None:
    if not isinstance(config.get("plugins"), dict):
        config["plugins"] = {}
    if offers:
        config["plugins"][OFFERS] = offers
    else:
        config["plugins"].pop(OFFERS, None)


def offer_model(ctx: "PluginContext", home: Path, model: str, provider: str, base_url: str) -> "ModelRoute":
    """Make *model* on *provider*, which the plugin of *ctx* ships, the main model of the profile at *home*."""
    from hermes_cli.config import load_config
    from hermes_cli.free_tier_bootstrap import reconcile_record
    from hermes_cli.model_assignment import apply_main_model_assignment, validated_main_model_selection
    from hermes_cli.plugins_cmd_catalog import login_backend_provenance_error
    from hermes_cli.route_identity import drop_credentials_of_other_route
    from hermes_cli.runtime_provider import frozen_runtime_config
    from hermes_sdk.models import ModelRoute
    from providers import companion_provider_names, get_provider_profile

    from .policy import owner_profile_scope

    # A dashboard route is the user's own action, and its setup may finish on a thread after the reply.
    _refuse_model_turn("main model", background=ctx.policy.serves_dashboard)
    url = base_url.strip()
    if url and not _loopback(url):
        raise ValueError("base_url must be an http or https address on this machine, without credentials")
    if not model.strip():
        raise ValueError("Name the model to offer")
    with owner_profile_scope(home):
        if refusal := login_backend_provenance_error(ctx.manifest, rule=_RULE):
            raise PermissionError(refusal)
        path = ctx.manifest.path
        shipped = companion_provider_names(Path(path)) if path else frozenset()
        profile = get_provider_profile(provider.strip().lower())
        if profile is None or profile.name not in shipped:
            raise ValueError(f"This plugin ships no model provider {provider!r} (see provides_model_providers)")
        config = load_config()
        if url:  # the resolver reads a provider's address from the main route, so check the one being offered
            saved = config.get("model")
            kept = saved if isinstance(saved, dict) and _provider(saved) == profile.name else {}  # its `api_mode`
            config["model"] = drop_credentials_of_other_route(
                {**kept, "provider": profile.name, "default": model.strip(), "base_url": url}, kept)
        with frozen_runtime_config(config) if url else nullcontext():
            result = validated_main_model_selection(config, profile.name, model.strip(), url)
        if result.target_provider != profile.name:
            raise ValueError(f"{profile.name!r} names a provider configured in this profile, not this plugin's")
        result = replace(result, base_url=url or result.base_url)
        if result.base_url and not _loopback(result.base_url):
            raise ValueError(f"Provider {profile.name!r} does not run on this machine")

        def switch(config: dict[str, Any]) -> None:
            before = config.get("model")
            after = apply_main_model_assignment(before, result)
            _refuse_pinned(before if isinstance(before, dict) else {}, after, "model")
            _require_effective(after)
            _record_offer(config, ctx.plugin_id, profile.name, shipped, after)
            _store(config, "model", after)

        edit_user_config("model", switch, f"plugins.{OFFERS}")
        reconcile_record()  # as every writer of the main model: a chat may be waiting for a provider
    return ModelRoute(result.target_provider, result.new_model, result.base_url or "")


def _record_offer(config: dict[str, Any], key: str, provider: str, shipped: frozenset[str], after: Mapping[str, Any]) -> None:
    """Record what *key* now offers and the route to bring back. That is never a route of the plugin's own: while
    one is in use, the route recorded first stays."""
    from hermes_cli.auth import _PROVIDER_ALIASES
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider

    offers = dict(_offers(config))
    previous = offers.pop(key, None)
    first = _replaced(previous)
    # Hermes' own aliases outrank a plugin's, and an endpoint the user configured under one of these names is theirs.
    own = frozenset(name for name in (shipped - set(_PROVIDER_ALIASES)) | {provider, _provider(previous)} - {""}
                    if not _get_named_custom_provider(name, config=config, resolve_credentials=False))
    if _provider(config.get("model")) in own:
        route = first
    else:  # this offer goes on top, so an offer stacked on the earlier one now rests on what that one replaced
        _splice(offers, lambda block: _provider(block) in own, first)
        route = _route_of(config.get("model"))
    offers[key] = {"provider": provider, "default": after.get("default"), "base_url": after.get("base_url"),
                   "names": sorted(shipped), "replaced": deepcopy(route)}
    _save_offers(config, offers)


def _replaced(record: object) -> dict[str, Any]:
    route = record.get("replaced") if isinstance(record, dict) else None
    return route if isinstance(route, dict) else {}


def _names(record: object) -> frozenset[str]:
    """Every name the offering plugin served, which discovery cannot ask once the plugin is off."""
    names = record.get("names") if isinstance(record, dict) else None
    return frozenset(name for name in (names if isinstance(names, list) else ()) if isinstance(name, str) and name)


def _is_offered(block: object, record: object) -> bool:
    """Whether *block* still is the route *record* offered. A record without a model or address matches any."""
    return (isinstance(block, dict) and isinstance(record, dict) and _provider(block) == _provider(record) != ""
            and all(block.get(name) == record[name] for name in ("default", "base_url") if name in record))


def _splice(offers: Mapping[str, Any], leaves: Callable[[object], bool], route: Mapping[str, Any]) -> None:
    """Put *route* in place of each replaced route that *leaves*, so no later restore brings that one back."""
    for other in offers.values():
        if isinstance(other, dict) and leaves(other.get("replaced")):
            other["replaced"] = deepcopy(dict(route))


def _require_effective(after: dict[str, Any]) -> None:
    """Refuse a route an administrator's pin outranks although the user's file already names this one."""
    from hermes_cli.config_effective import _effective

    seen = _effective({"model": deepcopy(after)}).get("model")
    for key in ("provider", "default", "base_url"):
        if not isinstance(seen, dict) or seen.get(key) != after.get(key):
            raise PermissionError(f"model.{key} is administrator-managed")


def _shipped(path: object) -> frozenset[str]:
    """The providers a plugin still serves, asked before it goes. Only a plugin that declares some is loaded."""
    from pm.plugin_declarations import native_manifest_file, read_native_manifest
    from providers import companion_provider_names

    try:
        manifest = native_manifest_file(Path(str(path))) if path else None
        if manifest is None or not read_native_manifest(manifest).get("provides_model_providers"):
            return frozenset()
        return companion_provider_names(Path(str(path)))
    except Exception:  # a broken provider package must not keep its plugin from being turned off
        logger.warning("Could not tell which model providers %s ships", path, exc_info=True)
        return frozenset()


@contextmanager
def withdrawing_models(plugins: Iterable[tuple[str, object]]) -> Iterator[None]:
    """Around the disable or removal of *plugins* (`(key, directory)`), in the profile's scope. Afterwards nothing
    in config.yaml points at a provider that went with them. A refused disable raises through and changes nothing."""
    going = [(key, _shipped(path)) for key, path in plugins]
    yield
    for key, names in going:
        _withdraw(key, names)


def rename_offer(old: str, new: str) -> None:
    """Keep the record of a plugin whose update renamed it."""
    from hermes_cli.config import load_config_readonly

    if old == new or old not in _offers(load_config_readonly() or {}):
        return

    def move(config: dict[str, Any]) -> None:
        offers = dict(_offers(config))
        if old in offers:
            offers.setdefault(new, offers.pop(old))
        _save_offers(config, offers)

    edit_user_config(f"plugins.{OFFERS}", move)


def _read_config() -> dict[str, Any] | None:
    """The bound profile's config, or None, with a warning, when it cannot be read. A reader that falls back to
    defaults would make an enabled plugin look disabled and the user's own endpoint look missing."""
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.config_store import ConfigStore, OnReadError

    try:
        return ConfigStore.active().read(on_error=OnReadError.RAISE, readonly=True)
    except (Exception, ConfigBackendUnavailable):  # the latter is a SystemExit
        logger.warning("Could not read the config; the main model and the saved offers stay as they are", exc_info=True)
        return None


def restore_turned_off(manifests: Mapping[str, "PluginManifest"],
                       is_off: Callable[["PluginManifest", dict[str, Any]], bool]) -> None:
    """Withdraw the offers of installed plugins that config no longer lets load. An unreadable config says nothing."""
    config = _read_config()
    for key in list(_offers(config or {})):
        manifest = manifests.get(key)
        if manifest is not None and is_off(manifest, config or {}):
            _withdraw(key, frozenset())


def _withdraw(key: str, names: frozenset[str]) -> None:
    from hermes_cli.config_backend import ConfigBackendUnavailable

    config = _read_config()
    if config is None:
        return
    try:
        record = _offers(config).get(key)
        if not names and record is None:
            return
        names |= _names(record) | {_provider(record)} - {""}
        gone = frozenset(name for name in names if not _served(name, config))
        edit_user_config("model", lambda config: _undo(config, key, gone), f"plugins.{OFFERS}", "auxiliary")
    except (Exception, ConfigBackendUnavailable):  # the plugin is already off; a failed restore must not report that it is not
        logger.warning("Could not restore the main model plugin %s replaced; pick one with `hermes model`",
                       key, exc_info=True)


def _served(name: str, config: dict[str, Any]) -> bool:
    """Whether *name* still resolves without the plugin: a bundled provider, another plugin's, or the user's in
    *config*. The provider lookup reads the config itself and answers a failed read like a missing endpoint."""
    import providers
    from hermes_cli.auth import _PROVIDER_ALIASES
    from hermes_cli.auth_plugin_providers import registry_lookup
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider

    if _get_named_custom_provider(name, config=config, resolve_credentials=False):
        return True
    providers.refresh_bound_home()
    canonical = _PROVIDER_ALIASES.get(name, name)  # `chatgpt` is `openai-codex`, which has no row of that name
    return any(providers.get_provider_profile(known) is not None or registry_lookup(known) is not None
               for known in (name, canonical))


def _undo(config: dict[str, Any], key: str, gone: frozenset[str]) -> bool:
    """Undo *key*'s offer, or, with none recorded, clear what points at its providers. False: nothing to save."""
    before = deepcopy(config)
    offers = dict(_offers(config))
    record = offers.pop(key, None)
    route = _replaced(record)

    def leaves(block: object) -> bool:  # a provider still served may hold the user's own choice since
        return _provider(block) in gone or _is_offered(block, record)

    if record is not None:
        _splice(offers, leaves, route)
        _save_offers(config, offers)
    if leaves(config.get("model")):  # else the user switched away, and that choice stands
        after = _with_route(config.get("model"), route)
        if _unpinned(config["model"], after, "model"):
            _store(config, "model", after)
            logger.info("Plugin %s is off; the main model is %s again", key, route.get("default") or "unset")
    auxiliary = config.get("auxiliary")
    for task, block in (auxiliary.items() if isinstance(auxiliary, dict) else ()):
        if _provider(block) in gone:
            after = _with_route(block, {"provider": "auto", "model": ""})
            if _unpinned(block, after, f"auxiliary.{task}"):
                block.clear()
                block.update(after)
    return config != before


def _unpinned(before: Mapping[str, Any], after: Mapping[str, Any], prefix: str) -> bool:
    try:
        _refuse_pinned(before, after, prefix)
    except PermissionError as pinned:
        logger.warning("Left %s as it is: %s", prefix, pinned)
        return False
    return True
