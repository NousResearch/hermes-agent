"""Select native or SDK entry points for activation, inspection and provider discovery."""

import logging
import threading
from collections.abc import Callable
from types import ModuleType
from typing import TYPE_CHECKING, Protocol

from .activation import Activation

if TYPE_CHECKING:
    from hermes_cli.plugins_context import PluginContext
    from hermes_sdk import Plugin
    from hermes_sdk.providers import ContextEngine, MemoryProvider, ProviderProfile
    from .activation import Registrar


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


def publish_profiles(
    module: object, publish: Callable[["ProviderProfile"], None]
) -> None:
    """Replay a model package into its caller's existing staging or capture layer."""
    declaration = _declaration(module)
    if declaration is None:
        return
    from hermes_sdk.providers import ProviderProfile

    if (
        declaration.tools
        or declaration.subscriptions
        or declaration.wrappers
        or declaration.platforms
        or declaration.platform_handlers
        or declaration.surfaces
        or declaration.extensions
        or declaration.initializer
        or declaration.memory_factory
        or declaration.speech_factories
    ):
        raise ValueError("A model-provider package may declare only model profiles")
    profiles = list(declaration.providers)
    if declaration.model_factories:
        from pathlib import Path
        from hermes_cli.plugins_manifest import parse_manifest_file
        from hermes_cli.plugins_state import PluginState
        from hermes_sdk import ModelServices
        from .manifest import _manifest

        if not isinstance(module, ModuleType) or not module.__file__:
            raise ValueError("Model providers require a package directory")
        directory = Path(module.__file__).parent
        manifest = parse_manifest_file(_manifest(directory), directory, "user", "")
        if manifest is None or manifest.kind != "model-provider":
            raise ValueError("Expected a model-provider manifest")
        state = PluginState(manifest.name)
        services = ModelServices(lambda: state.data_dir)
        profiles.extend(factory(services) for factory in declaration.model_factories)
    seen: set[str] = set()
    for profile in profiles:
        if not isinstance(profile, ProviderProfile):
            raise TypeError("Expected a ProviderProfile in a model-provider package")
        if profile.name in seen:
            raise ValueError(f"Duplicate provider: {profile.name}")
        seen.add(profile.name)
        publish(profile)


def declared_engine(module: object) -> "ContextEngine | None":
    """A category lookup needs only a fresh engine, never unrelated tools or profile setup."""
    declaration = _declaration(module)
    if declaration is None:
        return None
    from hermes_sdk.providers import ContextEngine

    engines = [p for p in declaration.providers if isinstance(p, ContextEngine)]
    if len(engines) != 1:
        raise ValueError("Expected one declared context engine")
    return engines[0].clone_for_agent()


def _non_memory_declarations(declaration: "Plugin") -> list[str]:
    return [
        label
        for label, value in (
            ("tools", declaration.tools),
            ("hooks", declaration.subscriptions),
            ("middleware", declaration.wrappers),
            ("extensions", declaration.extensions),
            ("platforms", declaration.platforms),
            ("platform_handlers", declaration.platform_handlers),
            ("surfaces", declaration.surfaces),
            ("providers", declaration.providers),
            ("speech_factories", declaration.speech_factories),
            ("model_factories", declaration.model_factories),
            ("setup", declaration.initializer),
        )
        if value
    ]


def memory_registration(module: object) -> Callable[[_MemoryRegistry], None] | None:
    """Memory managers request fresh instances without repeating profile setup or tool registration."""
    declaration = _declaration(module)
    if declaration is None:
        return None
    factory = declaration.memory_factory

    if factory is None:
        raise ValueError("A memory package must declare plugin.memory(factory)")
    extras = _non_memory_declarations(declaration)
    if extras:
        logging.getLogger("hermes_cli.plugins").warning(
            "SDK memory plugin declares %s alongside plugin.memory(factory); "
            "only the memory provider is loaded at runtime",
            ", ".join(extras),
        )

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


def _explicit_manifest_kind(ctx: object, module: object) -> str | None:
    manifest = getattr(ctx, "manifest", None)
    explicit = getattr(manifest, "kind", None)
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip().lower()
    from pathlib import Path

    root = getattr(manifest, "path", None)
    if not root and isinstance(module, ModuleType) and module.__file__:
        root = str(Path(module.__file__).parent)
    if not root:
        return None
    from pm.plugin_declarations import native_manifest_file, read_native_manifest

    manifest_file = native_manifest_file(Path(root))
    if manifest_file is None:
        return None
    try:
        raw = read_native_manifest(manifest_file).get("kind")
    except (OSError, ValueError):
        return None
    return raw.strip().lower() if isinstance(raw, str) and raw.strip() else None


def inspection(module: object) -> Callable[["PluginContext"], object] | None:
    declaration = _declaration(module)
    if declaration is None or declaration.memory_factory is None:
        return _resolve(module, Activation.bind)
    extras = _non_memory_declarations(declaration)
    collect = None if extras else memory_registration(module)

    def inspect(ctx: "PluginContext") -> None:
        kind = _explicit_manifest_kind(ctx, module)
        if kind is not None and kind != "exclusive":
            raise ValueError("Memory providers require kind: exclusive in plugin.yaml")
        if extras:
            raise ValueError(
                "An exclusive SDK memory plugin cannot also declare "
                f"{', '.join(extras)}; only plugin.memory(factory) is loaded at runtime"
            )
        if collect is not None:
            collect(ctx)

    return inspect
