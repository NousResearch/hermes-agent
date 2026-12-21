"""Select native or SDK entry points for activation, inspection and provider discovery."""

import logging
import threading
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Protocol

from .activation import Activation

if TYPE_CHECKING:
    from hermes_cli.plugins import PluginManager
    from hermes_cli.plugins_context import PluginContext
    from hermes_sdk import Plugin
    from hermes_sdk.providers import ComputerUseProvider, ContextEngine, MemoryProvider, Provider, ProviderProfile
    from .activation import Registrar
    from .services import ModelHost


class _MemoryRegistry(Protocol):
    def register_memory_provider(self, provider: "MemoryProvider") -> object: ...


def _declaration(module: object) -> "Plugin | None":
    declaration = vars(module).get("plugin") if isinstance(module, ModuleType) else None
    if declaration is None:
        return None
    from hermes_sdk import Plugin

    if not isinstance(declaration, Plugin):
        return None
    legacy = vars(module).get("register")
    return None if callable(legacy) and not declaration.owns(legacy) else declaration


def legacy_entry(module: object) -> bool:
    """Only a module with an active register function needs the author migration note."""
    return (
        isinstance(module, ModuleType)
        and callable(vars(module).get("register"))
        and _declaration(module) is None
    )


class LegacyNotices:
    """Shared by the parent process's profile managers, never by a plugin worker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seen: set[str] = set()

    def report(self, name: str, source: str) -> None:
        if source not in {"user", "project"}:
            return
        with self._lock:
            if name in self._seen:
                return
            self._seen.add(name)
        logging.getLogger("hermes_cli.plugins").warning(
            "Plugin %s uses register(ctx). New Python catalog entries use hermes_sdk.Plugin. "
            "No removal is scheduled; support continues for at least one full calendar month "
            "and through two subsequent minor releases after notice.",
            name,
        )


def declared_capabilities(module: object) -> dict[str, list[str]] | None:
    """Read only the exported Plugin that the native loader would select."""
    declaration = _declaration(module)
    if declaration is None:
        return None
    return declaration.declarations()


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

    def owner_setting(self, key: str) -> tuple[object, ...]:
        self._guard()
        return self._inner.owner_setting(key)

    def process_env(self, keep: tuple[str, ...]) -> dict[str, str]:
        self._guard()
        return self._inner.process_env(keep)


def publish_profiles(
    module: object, publish: Callable[["ProviderProfile"], None], *,
    read_secret: Callable[[str], str | None] | None = None, host: "ModelHost | None" = None,
) -> None:
    """Replay a model package into its caller's existing staging or capture layer.

    *host* answers the package's host facts; by default the profile scope of each calling thread does.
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
    profiles: list[object] = [*declaration.providers]
    clients = any(isinstance(p, ModelProvider) and isinstance(p.transport, ExternalProcess)
                  for p in profiles)
    if declaration.model_factories or clients:
        from agent.secret_scope import get_secret
        from hermes_cli.plugins_state import PluginState
        from hermes_cli.version_info import get_version_info
        from hermes_sdk import ModelServices
        from .services import ModelSecrets, ProfileModelHost, model_manifest

        if not isinstance(module, ModuleType) or not module.__file__:
            raise ValueError("Model providers require a package directory")
        manifest = model_manifest(Path(module.__file__).parent)
        host = host or ProfileModelHost(manifest)
        state = PluginState(manifest.name)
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
    seen: set[str] = set()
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


def category_context(directory: Path, manager: "PluginManager") -> "PluginContext | None":
    """Bind category factories to the selected package without running its general setup."""
    from hermes_cli.plugins_context import PluginContext
    from hermes_cli.plugins_manifest import parse_manifest_file
    from .manifest import _manifest

    try:
        path = _manifest(directory)
    except ValueError:
        return None
    manifest = parse_manifest_file(path, directory, "user", "")
    return PluginContext(manifest, manager) if manifest is not None else None


def _category_providers(module: object, declaration: "Plugin", ctx: "Registrar | None") -> "tuple[Provider, ...]":
    if not declaration.provider_factories:
        return declaration.providers
    if ctx is None and isinstance(module, ModuleType) and module.__file__:
        from hermes_cli.plugins import get_plugin_manager

        ctx = category_context(Path(module.__file__).parent, get_plugin_manager())
    if ctx is None:
        raise ValueError("Provider factories require a plugin manifest")
    from .services import bind_services

    services = bind_services(ctx)
    return (*declaration.providers, *(factory(services) for factory in declaration.provider_factories))


def declared_engine(module: object, ctx: "Registrar | None" = None) -> "ContextEngine | None":
    """A category lookup needs only a fresh engine, never unrelated tools or profile setup."""
    declaration = _declaration(module)
    if declaration is None:
        return None
    from hermes_sdk.providers import ContextEngine

    engines = [p for p in _category_providers(module, declaration, ctx) if isinstance(p, ContextEngine)]
    if len(engines) != 1:
        raise ValueError("Expected one declared context engine")
    return engines[0].clone_for_agent()


def declared_computer_use(module: object, ctx: "Registrar | None" = None) -> "ComputerUseProvider | None":
    """The first computer-use provider a ``computer_use.backend`` package declares, without its other extensions."""
    declaration = _declaration(module)
    if declaration is None:
        return None
    from hermes_sdk.providers import ComputerUseProvider

    providers = _category_providers(module, declaration, ctx)
    return next((p for p in providers if isinstance(p, ComputerUseProvider)), None)


def memory_registration(module: object) -> Callable[[_MemoryRegistry], None] | None:
    """Memory managers request fresh instances without repeating profile setup or tool registration."""
    declaration = _declaration(module)
    if declaration is None:
        return None
    factory = declaration.memory_factory

    if factory is None:
        raise ValueError("A memory package must declare plugin.memory(factory)")

    def collect(ctx: _MemoryRegistry) -> None:
        from hermes_sdk.providers import MemoryProvider

        provider = factory()
        if not isinstance(provider, MemoryProvider):
            raise TypeError("A memory factory must return a MemoryProvider")
        ctx.register_memory_provider(provider)

    return collect


def _resolve(
    module: object, bind: Callable[[Activation, "Plugin"], None]
) -> Callable[["Registrar"], object] | None:
    """A native entry point wins unless it is itself one of the exported declarations."""
    legacy = getattr(module, "register", None)
    declaration = _declaration(module)
    if declaration is None:
        return legacy if callable(legacy) else None

    def register(ctx: "Registrar") -> None:
        bind(Activation(ctx), declaration)

    return register


def registration(module: object) -> Callable[["Registrar"], object] | None:
    return _resolve(module, Activation.start)


def inspection(module: object) -> Callable[["PluginContext"], object] | None:
    bind = _resolve(module, Activation.bind)
    declaration = _declaration(module)
    if bind is None or declaration is None or declaration.memory_factory is None:
        return bind
    collect = memory_registration(module)

    def inspect(ctx: "PluginContext") -> None:
        bind(ctx)
        if collect is not None:
            collect(ctx)

    return inspect
