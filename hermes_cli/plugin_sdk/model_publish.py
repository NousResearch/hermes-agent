"""Publish the profiles a model-provider package declares into its caller's registry."""

from collections.abc import Callable, Mapping
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

from .model_host import ModelSecrets, ProfileModelHost, model_manifest
from .runtime import _declaration

if TYPE_CHECKING:
    from hermes_cli.plugins_manifest import PluginManifest
    from hermes_sdk.providers import ProviderProfile
    from .model_host import ModelHost


class _GatedModelHost:
    """Refuses ``ModelHost`` queries while a model-provider factory is executing during discovery."""

    def __init__(self, inner: "ModelHost", active: Callable[[], bool]) -> None:
        self._inner = inner
        self._active = active

    def _guard(self) -> None:
        if not self._active():
            raise RuntimeError("Model services answer only inside a provider call")

    def login_dir(self) -> Path:
        self._guard()
        return self._inner.login_dir()

    def inherited_login_dir(self) -> Path | None:
        self._guard()
        return self._inner.inherited_login_dir()

    def cli_prefix(self) -> str:
        self._guard()
        return self._inner.cli_prefix()

    def owner_setting(self, key: str) -> tuple[object, ...]:
        self._guard()
        return self._inner.owner_setting(key)

    def plugin_setting(self, key: str) -> tuple[object, ...]:
        self._guard()
        return self._inner.plugin_setting(key)

    def process_env(self, keep: tuple[str, ...]) -> dict[str, str]:
        self._guard()
        return self._inner.process_env(keep)

    def env_present(self, names: tuple[str, ...]) -> frozenset[str]:
        self._guard()
        return self._inner.env_present(names)

    def logins(self, provider: str, operation: str, arguments: Mapping[str, object]) -> object:
        self._guard()
        return self._inner.logins(provider, operation, arguments)

    def serves_other_profile(self) -> bool:
        self._guard()
        return self._inner.serves_other_profile()

    def owner_secret(self, name: str) -> str | None:
        self._guard()
        return self._inner.owner_secret(name)

    def is_owner_path(self, name: str, path: str) -> bool | None:
        self._guard()
        return self._inner.is_owner_path(name, path)


def publish_profiles(
    module: object, publish: Callable[["ProviderProfile"], None], *,
    read_secret: Callable[[str], str | None] | None = None, host: "ModelHost | None" = None,
    installed: Path | None = None, manifest: "PluginManifest | None" = None,
) -> None:
    """Replay a model package into its caller's existing staging or capture layer.

    *host* answers the package's host facts; by default the profile scope of each calling thread does.
    *installed* is the package's installed directory when *module* was imported from a copy.
    *manifest* is the one Hermes loaded the package with; by default it is read from disk.
    """
    declaration = _declaration(module)
    if declaration is None:
        return
    from hermes_sdk.models import ExternalProcess, ModelProvider
    from hermes_sdk.providers import ProviderProfile
    from providers.model import bind_process_env

    if (
        declaration.tools
        or declaration.subscriptions
        or declaration.wrappers
        or declaration.platforms
        or declaration.endpoints
        or declaration.blueprints
        or declaration.surfaces
        or declaration.extensions
        or declaration.initializer
        or declaration.memory_factory
        or declaration.provider_factories
        or declaration.speech_factories
    ):
        raise ValueError("A model-provider package may declare only model profiles")
    seen: set[str] = set()
    profiles: list[object] = [*declaration.providers]
    clients = any(isinstance(p, ModelProvider) and isinstance(p.transport, ExternalProcess)
                  for p in profiles)
    if declaration.model_factories or clients:
        from agent.secret_scope import get_secret
        from hermes_cli.plugins_state import PluginState
        from hermes_cli.version_info import get_version_info
        from hermes_sdk import ModelServices

        if not isinstance(module, ModuleType) or not module.__file__:
            raise ValueError("Model providers require a package directory")
        manifest = manifest or model_manifest(Path(module.__file__).parent, installed)
        host = host or ProfileModelHost(manifest, installed or Path(module.__file__).parent, seen)
        state = PluginState(manifest.key)
        in_factory = True
        secret_reader = get_secret if read_secret is None else read_secret

        def scoped_read(name: str) -> str | None:
            return None if in_factory else secret_reader(name)

        services = ModelServices(
            lambda: state.sdk_data_dir, ModelSecrets(manifest, scoped_read), get_version_info().base_version,
            _host=_GatedModelHost(host, lambda: not in_factory),
        )
        try:
            profiles.extend(factory(services) for factory in declaration.model_factories)
        finally:
            in_factory = False
    for declared in profiles:
        profile = declared.profile() if isinstance(declared, ModelProvider) else declared
        if not isinstance(profile, ProviderProfile):
            raise TypeError("Expected a ModelProvider or ProviderProfile in a model-provider package")
        if profile.name in seen:
            raise ValueError(f"Duplicate provider: {profile.name}")
        seen.add(profile.name)
        if host is not None:
            bind_process_env(profile, host.process_env)
        publish(profile)
