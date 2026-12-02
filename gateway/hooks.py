"""Gateway event hooks: a config adapter from ``HOOK.yaml`` directories onto the plugin hook bus.

Hooks live in ~/.hermes/hooks/<name>/ with HOOK.yaml (name, description, events) and
handler.py (``def handle(event_type, context)``, sync or async); each declared event
becomes a callback on the active profile's plugin manager, keyed by the event name, and
:func:`fire` dispatches through ``PluginManager.ainvoke_hook``. Errors never block
the pipeline.  Events: gateway:startup, session:start/end/reset, agent:start,
agent:step (each tool-loop turn), agent:end, command:* (wildcard).  agent:* context:
platform, user_id, chat_id, thread_id ("" outside a thread), chat_type
("dm"|"group"|"forum"|""), session_id, message (500 chars); agent:end adds response,
model, provider.  Forum follow-ups pass ``message_thread_id=int(thread_id)``.
"""

import threading
import weakref
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import hermes_yaml as yaml

from hermes_cli.config import get_hermes_home
from hermes_cli.plugin_isolation import import_user_code


HOOKS_DIR = get_hermes_home() / "hooks"
_HOOKS_DIR_AT_IMPORT = HOOKS_DIR


def _resolve_hooks_dir() -> Path:
    """Active profile's hooks dir at call time: the patched ``HOOKS_DIR`` when a test changed it,
    else ``get_hermes_home()/hooks``. The import-time constant is the LAUNCH profile's; under
    ``gateway.multiplex_profiles`` every served profile has its own ``hooks/``, and a registry
    loaded from the launch home would run the default profile's handlers (arbitrary Python) on
    every other profile's messages, responses and user ids."""
    configured = Path(HOOKS_DIR)
    return configured if configured != _HOOKS_DIR_AT_IMPORT else get_hermes_home() / "hooks"


def _skip(name: str, reason: str) -> None:
    print(f"[hooks] Skipping {name}: {reason}", flush=True)


def _load_hook_dir(hook_dir: Path) -> Optional[tuple]:
    """``(name, events, handle_fn, description)`` for a valid hook dir, else None (reason printed)."""
    manifest_path, handler_path = hook_dir / "HOOK.yaml", hook_dir / "handler.py"
    if not manifest_path.exists() or not handler_path.exists():
        return None
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8-sig"))
    if not manifest or not isinstance(manifest, dict):
        return _skip(hook_dir.name, "invalid HOOK.yaml")
    hook_name = manifest.get("name", hook_dir.name)
    events = manifest.get("events", [])
    if not events:
        return _skip(hook_name, "no events declared")
    # Registered in sys.modules while the body runs so Pydantic/dataclass forward references
    # (``from __future__ import annotations``) resolve; otherwise a handler declaring a
    # BaseModel fails at first dispatch with "TypeAdapter ... is not fully defined".
    module = import_user_code(handler_path, f"hermes_hook_{hook_name}")
    if module is None:
        return _skip(hook_name, "could not load handler.py")
    handle_fn = getattr(module, "handle", None)
    if handle_fn is None:
        return _skip(hook_name, "no 'handle' function found")
    return hook_name, events, handle_fn, manifest.get("description", "")


def _bus_callback(event: str, handle_fn: Callable) -> Callable:
    """``handle(event_type, context)`` as a plugin-bus callback (the bus calls with keywords)."""
    def callback(*, event_type: str, context: dict, **_extra: Any) -> Any:
        return handle_fn(event_type, context)  # a coroutine is awaited by ainvoke_hook

    name = getattr(handle_fn, "__name__", "handle")
    callback.__name__, callback.__qualname__ = name, f"{event}:{name}"
    callback.__module__ = getattr(handle_fn, "__module__", __name__)
    return callback


class HookRegistry:
    """One profile's ``HOOK.yaml`` directories, loaded as plugin-bus callbacks."""

    def __init__(self):
        self._registrations: list[tuple[str, Callable]] = []  # (event, bus callback), load order
        self._loaded_hooks: list[dict] = []  # metadata for listing

    @property
    def loaded_hooks(self) -> list[dict]:
        return list(self._loaded_hooks)

    def discover_and_load(self) -> None:
        """Load every valid hook dir under the active profile's ``hooks/``."""
        hooks_dir = _resolve_hooks_dir()
        if not hooks_dir.exists():
            return
        for hook_dir in sorted(hooks_dir.iterdir()):
            if not hook_dir.is_dir():
                continue
            try:
                loaded = _load_hook_dir(hook_dir)
            except Exception as e:
                print(f"[hooks] Error loading hook {hook_dir.name}: {e}", flush=True)
                continue
            if loaded is None:
                continue
            hook_name, events, handle_fn, description = loaded
            for event in events:
                self._registrations.append((event, _bus_callback(event, handle_fn)))
            self._loaded_hooks.append(
                {"name": hook_name, "description": description, "events": events, "path": str(hook_dir)}
            )
            print(f"[hooks] Loaded hook '{hook_name}' for events: {events}", flush=True)

    def wire(self, manager: Any) -> None:
        """Put each callback on ``manager``'s hook bus unless it is there already. Idempotent, so it
        also restores them after a forced plugin reload cleared the manager's hooks."""
        for event, callback in self._registrations:
            callbacks = manager._hooks.setdefault(event, [])
            if not any(existing is callback for existing in callbacks):
                callbacks.append(callback)


# The plugin manager is per profile home, so keying on it gives each served profile its own
# ``hooks/``; a rebuilt manager (tests, a dropped profile) loads afresh.
_by_manager: "weakref.WeakKeyDictionary[Any, HookRegistry]" = weakref.WeakKeyDictionary()
_lock = threading.Lock()


def _active_manager() -> Any:
    from hermes_cli.plugins import get_plugin_manager  # lazy: hermes_cli.plugins is heavy
    return get_plugin_manager()


def _registry_for(manager: Any) -> HookRegistry:
    """The manager's registry, loaded on first use inside the active profile's scope (so handler
    imports see its HERMES_HOME) and wired onto its bus."""
    registry = _by_manager.get(manager)
    if registry is None:
        with _lock:
            registry = _by_manager.get(manager)
            if registry is None:
                registry = HookRegistry()
                registry.discover_and_load()
                _by_manager[manager] = registry
    registry.wire(manager)
    return registry


async def fire(event_type: str, context: Optional[dict[str, Any]] = None) -> list[Any]:
    """Dispatch a gateway event through the active profile's plugin hook bus: exact-match callbacks
    first, then ``<base>:*`` wildcards (a bare base type, "agent", never fires for "agent:start").
    Returns the non-None results in order (``command:<name>`` decisions); a failing handler is
    logged by the bus, never raised."""
    if context is None:
        context = {}
    names = [event_type] + ([f"{event_type.split(':')[0]}:*"] if ":" in event_type else [])
    results: list[Any] = []
    try:
        manager = _active_manager()
        _registry_for(manager)
        for name in names:
            if manager._hooks.get(name):
                results.extend(await manager.ainvoke_hook(name, event_type=event_type, context=context))
    except Exception as e:  # health: allow BLE001 -- gateway hooks never block the pipeline (as before)
        print(f"[hooks] Error dispatching '{event_type}': {e}", flush=True)
    return results


class ProfileHookRegistries:
    """The gateway's view of the active profile's ``HOOK.yaml`` hooks (``runner.hooks``).

    Every gateway event already fires inside the routed profile's ``_profile_runtime_scope``
    (message handlers, /new, turn wiring), so resolving by the active home's plugin manager gives
    each profile its own ``hooks/`` and keeps the default profile's handlers from seeing other
    profiles' messages; multiplexing off means a single entry for the launch home.
    """

    def _active(self) -> HookRegistry:
        return _registry_for(_active_manager())

    @property
    def loaded_hooks(self) -> list[dict]:
        return self._active().loaded_hooks

    def discover_and_load(self) -> None:
        """Load the active home's hooks now (startup, or a secondary profile's scoped startup)."""
        self._active()
