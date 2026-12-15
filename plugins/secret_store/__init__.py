"""Load secret stores by name, preferring bundled providers over user installs.

User providers run in-process only: a host proxy cannot carry the caller's
scope. Check policy before importing any provider or its sibling modules.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from hermes_cli.plugin_identity import _manifest_name
from hermes_cli.plugin_isolation import in_process_import_refusal
from hermes_cli.plugins_cmd_catalog import installed_plugin_removal
from hermes_secret_port import SecretStoreProvider
from plugins import plugin_loader as _loader

logger = logging.getLogger(__name__)
_PLUGINS_DIR = Path(__file__).parent
_USER_NAMESPACE = "_hermes_user_secret_store"
_KIND = "Secret store provider"


class SecretStoreRefused(RuntimeError):
    """A provider was found but policy forbids loading it."""


def find_provider_dir(name: str) -> Path | None:
    """Look up a single directory name without importing plugin code."""
    bundled = _loader.plugin_child_dir(_PLUGINS_DIR, name)
    if bundled is None:
        return None
    if (bundled / "__init__.py").is_file():
        return bundled

    root = _loader.user_plugins_dir()
    if root is None:
        return None
    user = root / name  # validated by plugin_child_dir above
    try:
        with (user / "__init__.py").open(encoding="utf-8-sig", errors="replace") as source:
            prefix = source.read(8192)
    except OSError:
        return None
    if "register_secret_store" in prefix or "SecretStoreProvider" in prefix:
        return user
    return None


def load_secret_store(name: str) -> SecretStoreProvider | None:
    """Return a provider, None on a miss or load failure, or raise on refusal."""
    directory = find_provider_dir(name)
    if directory is None:
        return None
    bundled = _loader.is_direct_child(directory, _PLUGINS_DIR)
    if _loader.refused_as_disabled(name, directory, bundled=bundled, kind=_KIND, logger=logger):
        raise SecretStoreRefused(f"secret store provider {name!r} is turned off: plugins.disabled lists it")
    if not bundled:
        removed = installed_plugin_removal(_manifest_name(directory) or name, directory)
        if removed is not None:
            reason = removed.reason or "no reason recorded"
            raise SecretStoreRefused(
                f"secret store provider {name!r} is removed from the Hermes plugin catalog: {reason}"
            )
        refusal = in_process_import_refusal(f"secret store provider {name!r}")
        if refusal:
            raise SecretStoreRefused(refusal)
    return _loader.load_named(name, directory, _load_provider_from_dir, kind=_KIND, noun="provider", logger=logger)


def _user_namespace(directory: Path) -> str:
    """Keep same-named packages and their relative imports separate across profiles."""
    path = str(directory.resolve()).encode("utf-8", "surrogatepass")
    return f"{_USER_NAMESPACE}.p{hashlib.sha256(path).hexdigest()[:16]}"


def _load_provider_from_dir(directory: Path) -> SecretStoreProvider | None:
    namespace = None
    if not _loader.is_direct_child(directory, _PLUGINS_DIR):
        _loader.register_synthetic_package(_USER_NAMESPACE, [])
        namespace = _user_namespace(directory)
    module = _loader.load_plugin_module(
        f"{namespace or 'plugins.secret_store'}.{directory.name}",
        directory,
        parents=("plugins", "plugins.secret_store"),
        logger=logger,
        synthetic_namespace=namespace,
    )
    if module is None:
        return None
    return _loader.instance_from_module(
        module,
        collector=_ProviderCollector(),
        collected_attr="provider",
        base_cls=SecretStoreProvider,
        name=directory.name,
        logger=logger,
    )


class _ProviderCollector(_loader.NoopPluginContext):
    """Capture register(ctx) without enabling unrelated plugin registrations."""

    provider: SecretStoreProvider | None = None

    def register_secret_store(self, provider: SecretStoreProvider) -> None:
        self.provider = provider
