"""Dropdown choices for a plugin's ``str`` settings: static, labelled, or computed by the plugin.

Static ``choices``/``enum`` entries are strings or ``{value, label}`` mappings. ``choices_from:
"<module>:<function>"`` names a function in the plugin's own package, called with a small context mapping
when fields are built (cached briefly) and fresh when a save is validated. It runs only for a plugin this
profile's manager has loaded into this process and enabled (a disabled plugin, or one running in the plugin
host, is never called), on a worker thread under a deadline. A failure, timeout or malformed return falls
back to the static choices when declared, else to a free-text field, and a save accepts exactly what that
fallback renders plus the unchanged stored value.
"""

from __future__ import annotations

import contextvars
import importlib
import logging
import threading
import time
from typing import Any, Callable, Mapping, Optional

from hermes_cli.plugins_manifest import CHOICES_FROM_RE, normalize_choices

logger = logging.getLogger(__name__)

# ``choices_from`` resolution. A slot is ``(hermes_home_key, package, key)``, so profiles and homes served
# by one process never share a result or block each other. Python cannot kill a thread: a call that
# overruns is abandoned as a daemon and its slot is not started again until it returns (no pile-up per
# list refresh). A save re-resolves its field fresh under ``SAVE_TIMEOUT_SECS``; a listing runs all
# its uncached calls concurrently under ONE ``LIST_BUDGET_SECS`` deadline. A finished call caches
# its result per slot (failures for the shorter ``FAILURE_TTL_SECS``), even when the caller had
# stopped waiting; saving a plugin's settings drops its entries.
SAVE_TIMEOUT_SECS = 2.0
LIST_BUDGET_SECS = 2.0
CACHE_TTL_SECS = 30.0
FAILURE_TTL_SECS = 5.0
_LOCK = threading.Lock()  # guards the three tables below
_INFLIGHT: set = set()  # slots with a live worker
_CACHE: dict[tuple, tuple] = {}  # slot -> (monotonic expiry, choices or None for a failure)
_GENERATION: dict[tuple, int] = {}  # (home_key, package) -> save count; stale workers don't cache


def _enabled_plugin_package(plugin_id: str) -> Optional[str]:
    """Import name of the package this profile's manager loaded for *plugin_id*, or ``None`` when the
    plugin is not loaded and enabled — plugin code never runs for a disabled or failed plugin."""
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    discover_plugins()  # idempotent; the settings RPC may be the first plugin-state reader in this scope
    loaded = get_plugin_manager()._plugins.get(plugin_id)
    module = getattr(loaded, "module", None)
    if loaded is None or not loaded.enabled or loaded.error or module is None:
        return None
    # A directory plugin is the package itself; an entry point may resolve to a module inside one.
    return module.__name__ if hasattr(module, "__path__") else (module.__package__ or None)


# Waits for one field's dynamic choices until a ``time.monotonic()`` deadline; ``None`` means "use the fallback".
ChoicesWait = Callable[[float], Optional[list[tuple]]]


def _answer(choices: Optional[list[tuple]]) -> ChoicesWait:
    return lambda _deadline: choices


def begin_choices_from(plugin_id: str, key: str, ref: str, current: Mapping[str, Any], *,
                        use_cache: bool) -> ChoicesWait:
    """Start resolving one ``choices_from`` field and return a waiter for its result.

    Answers at once for a cache hit (when *use_cache*), a plugin that is not loaded/enabled, or a slot whose
    previous call is still running. Otherwise the function starts on a worker thread now, so several fields
    resolve concurrently and the caller decides how long to wait for them."""
    try:
        package = _enabled_plugin_package(plugin_id)
    except Exception:
        logger.warning("plugin settings: cannot resolve %s for choices_from", plugin_id, exc_info=True)
        return _answer(None)
    if package is None:
        logger.debug("plugin settings: %s is not loaded/enabled; not calling choices_from for %r", plugin_id, key)
        return _answer(None)
    from hermes_constants import get_hermes_home, hermes_home_key
    home = get_hermes_home()
    scope = (hermes_home_key(home), package)
    slot = (*scope, key)
    with _LOCK:
        cached = _CACHE.get(slot) if use_cache else None
        if cached is not None and cached[0] > time.monotonic():
            return _answer(cached[1])
        if slot in _INFLIGHT:
            logger.warning("plugin settings: %s choices_from %s is still running; using fallback", plugin_id, ref)
            return _answer(None)
        _INFLIGHT.add(slot)
        generation = _GENERATION.get(scope, 0)
    context = {"plugin_id": plugin_id, "key": key, "settings": dict(current), "hermes_home": str(home)}
    module_name, _, func_name = ref.partition(":")
    outcome: list[Optional[list[tuple]]] = []

    def _worker() -> None:
        choices: Optional[list[tuple]] = None
        try:
            raw = getattr(importlib.import_module(f"{package}.{module_name}"), func_name)(context)
            choices = normalize_choices(raw) or None
            if choices is None:
                logger.warning("plugin settings: %s choices_from %s returned %s, not a non-empty list of strings "
                               "or {value, label} mappings; using fallback", plugin_id, ref, type(raw).__name__)
        except BaseException:  # a plugin's SystemExit must not end the RPC worker either
            logger.warning("plugin settings: %s choices_from %s raised; using fallback", plugin_id, ref, exc_info=True)
        finally:
            with _LOCK:
                _INFLIGHT.discard(slot)
                if _GENERATION.get(scope, 0) == generation:  # not superseded by a save meanwhile
                    ttl = CACHE_TTL_SECS if choices else FAILURE_TTL_SECS
                    _CACHE[slot] = (time.monotonic() + ttl, choices)
            outcome.append(choices)

    # Same thread shape as the plugin-load deadline (``run_with_load_deadline`` in
    # hermes_cli/plugins_loader.py): the Hermes-home override is a ContextVar, so the worker runs in the
    # caller's (profile-scoped) context.
    worker = threading.Thread(target=contextvars.copy_context().run, args=(_worker,),
                              name=f"plugin-choices:{plugin_id}:{key}", daemon=True)
    worker.start()

    def _wait(deadline: float) -> Optional[list[tuple]]:
        worker.join(max(0.0, deadline - time.monotonic()))
        if worker.is_alive():
            logger.warning("plugin settings: %s choices_from %s did not return in time; using fallback", plugin_id, ref)
            return None
        # A worker that died before its ``finally`` could record a result (it cannot normally) still
        # means "use the fallback", never an IndexError out of the listing RPC.
        return outcome[0] if outcome else None

    return _wait


def invalidate_choices(plugin_id: str) -> None:
    """Drop this home's cached ``choices_from`` results for *plugin_id* (its saved settings changed)."""
    try:
        package = _enabled_plugin_package(plugin_id)
    except Exception:
        logger.warning("plugin settings: cannot drop %s's cached choices", plugin_id, exc_info=True)
        return
    if package is None:
        return
    from hermes_constants import hermes_home_key
    scope = (hermes_home_key(), package)
    with _LOCK:
        _GENERATION[scope] = _GENERATION.get(scope, 0) + 1
        for slot in [slot for slot in _CACHE if slot[:2] == scope]:
            del _CACHE[slot]


def choices_from_ref(spec: Mapping[str, Any]) -> Optional[str]:
    """The well-formed ``choices_from`` of a ``str`` field's *spec*, else ``None``."""
    ref = spec.get("choices_from")
    return ref if isinstance(ref, str) and CHOICES_FROM_RE.fullmatch(ref) else None


def static_choices(spec: Mapping[str, Any]) -> Optional[list[tuple]]:
    """The declared ``choices``/``enum`` as ``[(value, label), ...]``; ``None`` when absent, empty or malformed."""
    return normalize_choices(spec.get("choices", spec.get("enum"))) or None


def offered(choices: list[tuple], value: Any) -> list[tuple]:
    """*choices*, plus the stored *value* when it is no longer among them (model unloaded, voice deleted):
    a dropdown keeps showing it instead of nothing, and saving it unchanged stays allowed."""
    if isinstance(value, str) and value and value not in {v for v, _label in choices}:
        return [*choices, (value, f"{value} (unavailable)")]
    return choices
