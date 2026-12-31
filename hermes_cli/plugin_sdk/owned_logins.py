"""Which model package may use a provider's pooled logins: the one that published it, at a reviewed catalog pin.

Decided in the Hermes process on every operation, for the profile the call serves, so neither a plugin host
nor a handle kept across profiles or an update can widen it.
"""

import dataclasses
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from hermes_cli.plugins_manifest import PluginManifest

OWNED_LOGINS_RULE = ("a provider's pooled logins are available only to plugins bundled with Hermes or installed "
                     "from the Hermes plugin catalog at tier verified or official")


@dataclasses.dataclass(frozen=True, slots=True)
class ModelPackage:
    """An installed model package. *published* names its profiles, and counts only for a bundled package."""

    manifest: "PluginManifest"
    directory: Path
    published: Collection[str] = ()

    def _bundled(self) -> bool:
        from hermes_cli.plugins import get_bundled_plugins_dir

        return self.directory.resolve().is_relative_to(get_bundled_plugins_dir().resolve())

    def require_reviewed(self) -> None:
        """Raise ``PermissionError`` unless the bound profile's install of this package is bundled or reviewed."""
        from hermes_cli.plugins_cmd_catalog import login_backend_provenance_error

        # A companion package has no install record of its own: its plugin's covers it.
        companion = self.manifest.key == f"{self.directory.parent.name}/{self.directory.name}"
        installed = dataclasses.replace(
            self.manifest, source="bundled" if self._bundled() else "user",
            path=str(self.directory.parent if companion else self.directory))
        if problem := login_backend_provenance_error(installed, rule=OWNED_LOGINS_RULE):
            raise PermissionError(problem)

    def _publishes(self, provider: str) -> bool:
        """Whether *provider*'s live registration in the bound profile is this package's."""
        import providers

        if self._bundled():
            return provider in self.published and providers.provider_source(provider) == "bundled"
        package = providers.user_provider_package(provider)
        return package is not None and package.resolve() == self.directory.resolve()

    def logins(self, provider: str, operation: str, arguments: Mapping[str, object]) -> object:
        """Run one operation of ``hermes_sdk.models.OwnedLogins`` on *provider*'s pool in the bound profile."""
        from agent.credential_pool.entries import CUSTOM_POOL_PREFIX
        from agent.credential_pool.owned_logins import ExternalLoginPool, OwnedLoginPool
        from hermes_cli.auth import BUILTIN_PROVIDER_IDS
        from hermes_cli.auth_plugin_providers import _REGISTRY_PLUGIN_SKIP, registry_lookup

        self.require_reviewed()
        # The pool folds case, and Hermes signs in to its own providers itself, whoever overrides their profile.
        if (provider != provider.strip().lower() or provider in BUILTIN_PROVIDER_IDS | _REGISTRY_PLUGIN_SKIP
                or provider.startswith(CUSTOM_POOL_PREFIX) or not self._publishes(provider)):
            raise PermissionError(f"This package did not publish a provider {provider!r} with logins of its own")
        row = registry_lookup(provider)
        auth_type = row.auth_type if row is not None else ""
        options = dict(arguments)
        subject_keys = tuple(cast("Iterable[str]", options.pop("subject_extra_keys", ())))
        if auth_type == "external_process":
            pool: OwnedLoginPool = ExternalLoginPool(provider, subject_keys)
        elif auth_type.startswith("oauth"):
            pool = OwnedLoginPool(provider, subject_keys)
        else:
            raise ValueError(f"{provider!r} has no account logins: its auth_type is {auth_type!r}")
        run = pool.operations().get(operation)
        if run is None:
            raise ValueError(f"{provider!r} is not an external-process provider")
        return run(**options)
