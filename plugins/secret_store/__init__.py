"""Secret store provider discovery: bundled ``plugins/secret_store/<name>/`` then user
``$HERMES_HOME/plugins/<name>/`` (bundled wins on collision). The local backend is core
(``hermes_secret_port.local``), not discovered here. Hosted backends are standalone plugins built
on the ``hermes_secret_port`` ABCs and run the shared suite in ``hermes_conformance.secrets``; no
production caller uses a provider yet (``hermes_secret_port``).

Providers load in-process only: under ``plugins.isolation: host`` a user provider is refused
(:class:`SecretStoreRefused`) rather than returned as a host proxy, whose calls would not carry
the caller's scope. Typed proxies with a scope envelope on every call are a follow-up.

A user provider's module is named after its canonical directory, so same-named providers in two
profiles (and their sibling modules) never share a module or its import-time state.

A user provider's ``plugin.yaml`` declares ``kind: exclusive`` or no ``kind`` at all (its
``register_secret_store`` / ``SecretStoreProvider`` markers then make it exclusive): the general
plugin manager leaves an exclusive plugin to this loader, but imports one declared
``kind: standalone`` itself when ``plugins.enabled`` lists it, so its code would run twice."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from plugins import plugin_loader as _loader

if TYPE_CHECKING:
    from hermes_secret_port import SecretStoreProvider

logger = logging.getLogger(__name__)


class SecretStoreRefused(RuntimeError):
    """A secret store provider that exists but may not be loaded here (the reason is the
    message)."""

_PLUGINS_DIR = Path(__file__).parent
# Synthetic parent package for user-installed providers (keeps them out of the bundled namespace).
_USER_NAMESPACE = "_hermes_user_secret_store"


def _is_provider_dir(path: Path) -> bool:
    """Cheap text heuristic: ``__init__.py`` mentions the secret store contract."""
    init_file = path / "__init__.py"
    if not init_file.exists():
        return False
    try:
        source = init_file.read_text(errors="replace", encoding="utf-8-sig")[:8192]
    except OSError:
        return False
    return "register_secret_store" in source or "SecretStoreProvider" in source


def find_provider_dir(name: str) -> Optional[Path]:
    """Resolve a provider name to its directory (bundled first, then user-installed). A name that
    is not a plain directory name is not found: it never leaves the plugin roots."""
    bundled = _loader.plugin_child_dir(_PLUGINS_DIR, name)
    if bundled is None:
        return None
    if bundled.is_dir() and (bundled / "__init__.py").exists():
        return bundled
    user_dir = _loader.user_plugins_dir()
    user = user_dir / name if user_dir else None
    return user if user and user.is_dir() and _is_provider_dir(user) else None


def load_secret_store(name: str) -> Optional[SecretStoreProvider]:
    """Load a provider instance by name; ``None`` if not found or it fails to load. Raises
    :class:`SecretStoreRefused` for a user provider ``plugins.disabled`` lists, the plugin catalog
    has recalled, or under ``plugins.isolation: host``, before any of its code runs."""
    provider_dir = find_provider_dir(name)
    if not provider_dir:
        logger.debug("Secret store provider '%s' not found in bundled or user plugins", name)
        return None
    if _loader.refused_as_disabled(name, provider_dir, bundled=_is_bundled(provider_dir),
                                   kind="Secret store provider", logger=logger):
        raise SecretStoreRefused(f"secret store provider {name!r} is turned off: plugins.disabled lists it")
    if not _is_bundled(provider_dir):
        # A provider recalled after it was installed stops loading here as in the general loader
        # (gate_manifest): the same offline check, honouring an install made with --allow-removed.
        from hermes_cli.plugins_cmd_catalog import installed_plugin_removal
        removed = installed_plugin_removal(_manifest_name(provider_dir) or name, provider_dir)
        if removed is not None:
            error = f"removed from the Hermes plugin catalog: {removed.reason or 'no reason recorded'}"
            logger.warning("Refusing to load secret store provider '%s' — %s; run `hermes plugins remove`",
                           name, error)
            raise SecretStoreRefused(f"secret store provider {name!r} is {error}")
        from hermes_cli.plugin_isolation import in_process_import_refusal
        refusal = in_process_import_refusal(f"secret store provider {name!r}")
        if refusal:
            logger.error("%s", refusal)
            raise SecretStoreRefused(refusal)
    return _loader.load_named(name, provider_dir, _load_provider_from_dir,
                              kind="Secret store provider", noun="provider", logger=logger)


def _manifest_name(provider_dir: Path) -> Optional[str]:
    """The provider's native manifest ``name`` (what the general gate checks against the catalog's
    recall list), read as discovery reads it: ``plugin.yaml``, else ``plugin.yml``. ``None``
    without a manifest that parses."""
    from hermes_cli.plugins_manifest import parse_manifest_file
    manifest_file = next((f for f in (provider_dir / "plugin.yaml", provider_dir / "plugin.yml") if f.exists()),
                         None)
    manifest = parse_manifest_file(manifest_file, provider_dir, "user", "") if manifest_file else None
    return manifest.name if manifest else None


def _is_bundled(provider_dir: Path) -> bool:
    # As written and resolved: a symlink in the bundled root that leads elsewhere is not bundled.
    return _loader.is_direct_child(provider_dir, _PLUGINS_DIR)


def _user_namespace(provider_dir: Path) -> str:
    """The synthetic package a user provider loads under: one per canonical provider directory,
    so profile A's ``<name>`` and profile B's ``<name>`` are different modules (a directory alias
    of the same profile resolves to the same one)."""
    digest = hashlib.sha256(str(provider_dir.resolve()).encode("utf-8", "surrogatepass")).hexdigest()[:16]
    return f"{_USER_NAMESPACE}.p{digest}"


def _load_provider_from_dir(provider_dir: Path) -> Optional[SecretStoreProvider]:
    """Import a provider module in-process and extract its provider (``register(ctx)`` or a
    subclass). ``load_plugin_module`` refuses a user module under host isolation as well."""
    from hermes_secret_port import SecretStoreProvider
    name = provider_dir.name
    namespace = None if _is_bundled(provider_dir) else _user_namespace(provider_dir)
    module_name = f"plugins.secret_store.{name}" if namespace is None else f"{namespace}.{name}"
    if namespace is not None:
        _loader.register_synthetic_package(_USER_NAMESPACE, [])
    mod = _loader.load_plugin_module(
        module_name, provider_dir, parents=("plugins", "plugins.secret_store"), logger=logger,
        synthetic_namespace=namespace)
    return mod and _loader.instance_from_module(
        mod, collector=_ProviderCollector(), collected_attr="provider",
        base_cls=SecretStoreProvider, name=name, logger=logger)


class _ProviderCollector(_loader.NoopPluginContext):
    """Fake plugin context that captures ``register_secret_store`` calls."""

    def __init__(self):
        self.provider = None

    def register_secret_store(self, provider):
        self.provider = provider
