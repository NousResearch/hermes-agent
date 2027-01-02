"""Cron scheduler provider discovery: bundled ``plugins/cron_providers/<name>/`` then user
``$HERMES_HOME/plugins/<name>/`` (bundled wins on collision). The built-in InProcessCronScheduler
is core, not discovered here, so the fallback can't be removed; one provider is active
(``cron.provider`` in config.yaml, empty = built-in)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

from plugins import plugin_loader as _loader

logger = logging.getLogger(__name__)

_CRON_PLUGINS_DIR = Path(__file__).parent
# Synthetic parent package for user-installed providers (keeps them out of the bundled namespace);
# each user provider dir gets its own subpackage, so profiles' same-named providers never share a module.
_USER_NAMESPACE = "_hermes_user_cron"
# The ``cron.provider`` values that keep the built-in ticker and load no plugin (the check in
# ``cron.scheduler_provider.resolve_cron_scheduler``).
_BUILTIN_PROVIDER_NAMES = frozenset({"", "builtin", "in-process", "inprocess"})


def _is_cron_provider_dir(path: Path) -> bool:
    """Cheap text heuristic: ``__init__.py`` mentions the cron scheduler contract.

    The whole file is read: registration sits at the bottom of the module, after
    whatever docstring the author wrote, so a length cap hides documented providers.
    """
    init_file = path / "__init__.py"
    if not init_file.exists():
        return False
    try:
        source = init_file.read_text(errors="replace", encoding="utf-8-sig")
        return "register_cron_scheduler" in source or "CronScheduler" in source
    except Exception:
        return False


def _user_provider_dirs() -> list[Path]:
    """User-installed ``$HERMES_HOME/plugins/<name>/`` dirs that look like cron providers."""
    user_dir = _loader.user_plugins_dir()
    return [c for c in _loader.iter_plugin_dirs(user_dir) if _is_cron_provider_dir(c)] if user_dir else []


def _iter_provider_dirs() -> list[tuple[str, Path]]:
    """``(name, path)`` for bundled then user providers; bundled wins on collisions."""
    dirs = [(child.name, child) for child in _loader.iter_plugin_dirs(_CRON_PLUGINS_DIR)]
    seen = {name for name, _ in dirs}
    dirs.extend((child.name, child) for child in _user_provider_dirs() if child.name not in seen)
    return dirs


def find_provider_dir(name: str) -> Optional[Path]:
    """Resolve a provider name to its directory (bundled first, then user-installed)."""
    bundled = _loader.plugin_child_dir(_CRON_PLUGINS_DIR, name)
    if bundled is None:
        return None
    if bundled.is_dir() and (bundled / "__init__.py").exists():
        return bundled
    user_dir = _loader.user_plugins_dir()
    user = user_dir / name if user_dir else None
    return user if user and user.is_dir() and _is_cron_provider_dir(user) else None


def discover_cron_schedulers() -> list[tuple[str, str, bool]]:
    """Return ``[(name, description, is_available), ...]`` for all discovered providers. A user
    provider's code runs only when it is turned on (``cron.provider`` or ``plugins.enabled``, not
    ``plugins.disabled``); any other is listed from its manifest as not available."""
    choice = _loader.read_plugin_choice("cron", "provider", builtin=_BUILTIN_PROVIDER_NAMES)
    return _loader.list_category(_iter_provider_dirs(), choice, _is_bundled, _load_provider_from_dir)


def _is_bundled(provider_dir: Path) -> bool:
    return _loader.is_direct_child(provider_dir, _CRON_PLUGINS_DIR)


def load_cron_scheduler(name: str) -> Optional[CronScheduler]:
    """Load a CronScheduler instance by name; None if not found or it fails to load."""
    provider_dir = find_provider_dir(name)
    if not provider_dir:
        logger.debug("Cron provider '%s' not found in bundled or user plugins", name)
        return None
    if _loader.refused_as_disabled(name, provider_dir, bundled=_is_bundled(provider_dir), kind="Cron provider",
                                   logger=logger):
        return None
    return _loader.load_named(
        name, provider_dir, _load_provider_from_dir,
        kind="Cron provider", noun="provider", logger=logger)


def _load_provider_from_dir(provider_dir: Path) -> Optional[CronScheduler]:
    """Import a provider module and extract its CronScheduler (register(ctx) or subclass)."""
    from cron.scheduler_provider import CronScheduler
    name = provider_dir.name
    is_bundled = _is_bundled(provider_dir)
    namespace = None if is_bundled else _loader.user_namespace(_USER_NAMESPACE, provider_dir)
    module_name = f"{__package__}.{name}" if namespace is None else f"{namespace}.{name}"
    from hermes_cli.plugin_isolation import user_plugin_host
    host = None if is_bundled else user_plugin_host()
    if host is not None:
        return host.load_instance(provider_dir, module_name=module_name, capture="register_cron_scheduler",
                                  base_ref="cron.scheduler_provider:CronScheduler")
    mod = _loader.load_plugin_module(
        module_name, provider_dir, parents=(__package__.rpartition(".")[0], __package__), logger=logger,
        synthetic_namespace=namespace)
    return mod and _loader.instance_from_module(
        mod, collector=_ProviderCollector(), collected_attr="provider",
        base_cls=CronScheduler, name=name, logger=logger)


class _ProviderCollector(_loader.NoopPluginContext):
    """Fake plugin context that captures register_cron_scheduler calls."""

    def __init__(self):
        self.provider = None

    def register_cron_scheduler(self, provider):
        self.provider = provider
