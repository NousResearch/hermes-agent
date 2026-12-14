"""Context engine plugin discovery: bundled ``plugins/context_engine/<name>/`` then user
``$HERMES_HOME/plugins/<name>/`` (bundled wins on collision) → ``ContextEngine``. Separate from the
general plugin system: ``context.engine`` in config.yaml names the active engine (default
``"compressor"``, the built-in ContextCompressor), so a user-installed engine needs no
``plugins.enabled`` entry to be selectable."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Tuple

from plugins import plugin_loader as _loader

if TYPE_CHECKING:
    from agent.context_engine import ContextEngine

logger = logging.getLogger(__name__)

_CONTEXT_ENGINE_PLUGINS_DIR = Path(__file__).parent
# Synthetic parent package for user-installed engines (keeps them out of the bundled namespace).
_USER_NAMESPACE = "_hermes_user_context_engine"
#: The ``context.engine`` value that keeps the built-in ContextCompressor and loads no plugin.
BUILTIN_ENGINE = "compressor"
# Values that select the built-in: the name itself, unset, and ``default``, the placeholder the
# dashboard and Desktop pickers offered before they listed the discovered engines. Read-side, like
# ``memory.provider``'s sentinels, so a saved ``default`` needs no config rewrite; it was never an engine.
_BUILTIN_ENGINE_NAMES = frozenset({BUILTIN_ENGINE, "", "default"})


def normalize_engine_name(value: object) -> str:
    """A ``context.engine`` value as every reader must take it: a plugin engine's name, or
    :data:`BUILTIN_ENGINE` for an unset value or a built-in alias."""
    name = value.strip() if isinstance(value, str) else ""
    return BUILTIN_ENGINE if name.lower() in _BUILTIN_ENGINE_NAMES else name


def configured_engine(config: object) -> str:
    """The engine a config dict's ``context.engine`` selects (see :func:`normalize_engine_name`)."""
    context_cfg = config.get("context") if isinstance(config, dict) else None
    return normalize_engine_name(context_cfg.get("engine") if isinstance(context_cfg, dict) else None)


def _is_context_engine_dir(path: Path) -> bool:
    """Cheap text heuristic: ``__init__.py`` mentions the context engine contract."""
    init_file = path / "__init__.py"
    try:
        source = init_file.read_text(errors="replace", encoding="utf-8-sig")[:8192]
    except OSError:
        return False
    return "register_context_engine" in source or "ContextEngine" in source


def _iter_engine_dirs() -> list[tuple[str, Path]]:
    """``(name, path)`` for bundled then user engines; bundled wins on collisions."""
    dirs = [(child.name, child) for child in _loader.iter_plugin_dirs(_CONTEXT_ENGINE_PLUGINS_DIR)]
    seen = {name for name, _ in dirs}
    user_dir = _loader.user_plugins_dir()
    if user_dir:
        dirs.extend((child.name, child) for child in _loader.iter_plugin_dirs(user_dir)
                    if child.name not in seen and _is_context_engine_dir(child))
    return dirs


def discover_context_engines() -> list[tuple[str, str, bool]]:
    """Return ``[(name, description, is_available), ...]`` for every bundled and user engine. A user
    engine's code runs only when it is turned on (``context.engine`` or ``plugins.enabled``, not
    ``plugins.disabled``); any other is listed from its manifest as not available."""
    choice = _loader.read_plugin_choice("context", "engine", builtin=_BUILTIN_ENGINE_NAMES)
    return _loader.list_category(
        _iter_engine_dirs(), choice, _is_bundled, lambda child: _load_engine_from_dir(child, register=False))


def _is_bundled(engine_dir: Path) -> bool:
    return _loader.is_direct_child(engine_dir, _CONTEXT_ENGINE_PLUGINS_DIR)


def find_engine_dir(name: str) -> Optional[Path]:
    """Resolve an engine name to its directory (bundled first, then user-installed)."""
    bundled = _loader.plugin_child_dir(_CONTEXT_ENGINE_PLUGINS_DIR, name)
    if bundled is None:
        return None
    if bundled.is_dir():
        return bundled
    user_dir = _loader.user_plugins_dir()
    user = user_dir / name if user_dir else None
    return user if user and user.is_dir() and _is_context_engine_dir(user) else None


def is_turned_off(name: str) -> bool:
    """True for a user engine parked in ``plugins.disabled``: ``load_context_engine`` refuses it even when
    ``context.engine`` names it, so a picker must not offer it."""
    engine_dir = find_engine_dir(name)
    return (engine_dir is not None and not _is_bundled(engine_dir)
            and _loader.read_plugin_choice().is_disabled(engine_dir, name))


def load_context_engine(name: str) -> Optional[ContextEngine]:
    """Load a ContextEngine instance by name; None if not found or it fails to load."""
    engine_dir = find_engine_dir(name)
    if engine_dir is None:
        logger.debug("Context engine '%s' not found in bundled or user plugins", name)
        return None
    if _loader.refused_as_disabled(name, engine_dir, bundled=_is_bundled(engine_dir), kind="Context engine",
                                   logger=logger):
        return None
    return _loader.load_named(
        name, engine_dir, _load_engine_from_dir, kind="Context engine", noun="engine", logger=logger
    )


def _load_engine_from_dir(engine_dir: Path, *, register: bool = True) -> Optional[ContextEngine]:
    """Import an engine module and extract its ContextEngine (register(ctx) or subclass).
    ``register=False`` (listing) keeps the engine's hooks, tools and commands out of the plugin manager."""
    from agent.context_engine import ContextEngine
    name = engine_dir.name
    is_bundled = _is_bundled(engine_dir)
    module_name = f"{__package__}.{name}" if is_bundled else f"{_USER_NAMESPACE}.{name}"
    from hermes_cli.plugin_isolation import user_plugin_host
    host = None if is_bundled else user_plugin_host()
    capture, base_ref = "register_context_engine", "agent.context_engine:ContextEngine"
    if host is not None and register:
        return _EngineCollector(name).collect_in_host(host, engine_dir, module_name, capture=capture,
                                                      base_ref=base_ref)
    if host is not None:
        return host.load_instance(engine_dir, module_name=module_name, capture=capture, base_ref=base_ref)
    mod = _loader.load_plugin_module(
        module_name, engine_dir, parents=(__package__.rpartition(".")[0], __package__), logger=logger,
        synthetic_namespace=None if is_bundled else _USER_NAMESPACE)
    # Key the hook group on this profile's directory: a module cached under the same name may have
    # been imported from another profile's home (#134347), and general discovery keys by this path.
    return mod and _loader.instance_from_module(
        mod, collector=_EngineCollector(name, forward=register), collected_attr="engine",
        base_cls=ContextEngine, name=name, logger=logger, source=str(engine_dir / "__init__.py"))


class _EngineCollector(_loader.ForwardingPluginContext):
    """Captures register_context_engine; forwards register_command to the global plugin command
    registry so engine slash commands behave like plugin ones. Hooks and other ``register_*``
    calls are forwarded by the base (hooks as a fallback group, so a reload replaces them)."""

    label = "Context engine"

    def __init__(self, engine_name: str = "", *, forward: bool = True):
        super().__init__(engine_name or "context_engine", forward=forward)
        self.engine = None
        self._engine_name = self.name

    def register_context_engine(self, engine):
        self.engine = engine

    def register_command(self, name: str, handler, description: str = "", args_hint: str = "") -> None:
        if not self._forward:
            return
        clean = (name or "").lower().strip().lstrip("/").replace(" ", "-")
        if not clean:
            logger.warning("Context engine '%s' tried to register a command with an empty name.",
                           self._engine_name)
            return
        conflict = "Context engine '%s' tried to register command '/%s' which %s Skipping."
        try:
            from hermes_cli.commands import resolve_command
            if resolve_command(clean) is not None:
                logger.warning(conflict, self._engine_name, clean, "conflicts with a built-in command.")
                return
        except Exception:
            pass
        try:
            from hermes_cli.plugins import get_plugin_manager
            manager = get_plugin_manager()
            if clean in manager._plugin_commands:
                logger.warning(conflict, self._engine_name, clean, "is already registered by a plugin.")
                return
            manager._plugin_commands[clean] = {
                "handler": handler, "description": description or "Context engine command",
                "plugin": f"context-engine:{self._engine_name}", "args_hint": (args_hint or "").strip()}
            logger.debug("Context engine '%s' registered command: /%s", self._engine_name, clean)
        except Exception as exc:
            logger.debug("Context engine '%s' could not register /%s: %s", self._engine_name, clean, exc)
