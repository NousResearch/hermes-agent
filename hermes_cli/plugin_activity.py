"""Local, content-free record of when each plugin component was last observed doing work.

Desktop uses it to surface plugins that may no longer be useful. Only component identities and
timestamps are stored (``hook:pre_tool_call``, ``tool:<name>``, ``command:<name>``), never
arguments, results or session text, and nothing leaves the machine.

Rules that keep the verdict honest:

* Observations are keyed by the OWNING plugin's registry key at record time; nothing that is not
  plugin-owned (core tools, the user's own MCP servers) is ever written.
* A plugin with no observation window yet (a fresh install, or one just enabled again) is
  ``unknown``, never ``idle``: absence of evidence is not inactivity. Enabling or disabling a
  plugin forgets its record, so a re-enabled plugin never starts out with stale observations.
* Any component counts. A hook that fires in the background is use, even if nothing the user
  typed ever named the plugin. Looking a command up is not use; running it is.
* Plugins Hermes needs to run (default-on bundled backends/platforms, the selected memory provider
  or context engine) are ``required`` and never offered for disable.
* Only what is counted can go idle: a plugin whose registrations (the loader's ownership ledger)
  include anything beyond tools, hooks, middleware and commands, or that this process did not load
  as a general plugin, stays ``unknown`` (:func:`observable`).
* Processes sharing a home (gateway, CLI, TUI backend) write through the cross-process plugin
  state lock, and a malformed file reads as empty instead of failing the listing.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

from hermes_constants import get_hermes_home
from hermes_cli.plugins_state import _locked_plugin_state

logger = logging.getLogger(__name__)

FILE_NAME = "plugin_activity.json"
SCHEMA_VERSION = 1
#: How long a plugin must have been observed, silent, before it reads as idle.
IDLE_WINDOW_SECONDS = 30 * 24 * 3600
#: Repeat observations of one component inside this window skip the disk write.
_WRITE_THROTTLE_SECONDS = 300

_throttle_lock = threading.Lock()
_last_written: dict[tuple[str, str, str], float] = {}


def _path() -> Path:
    return Path(get_hermes_home()) / FILE_NAME


def _stamp(value: Any) -> Optional[float]:
    """A finite numeric timestamp, else None (bools and strings are malformed, not times)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:
        return None


def _empty_row() -> dict[str, Any]:
    return {"observed_since": None, "components": {}}


def _clean_row(row: Any) -> Optional[dict[str, Any]]:
    if not isinstance(row, Mapping):
        return None
    components = row.get("components")
    pairs = components.items() if isinstance(components, Mapping) else ()
    clean = {k: s for k, v in pairs if isinstance(k, str) and (s := _stamp(v)) is not None}
    return {"observed_since": _stamp(row.get("observed_since")), "components": clean}


def _load(path: Path) -> dict[str, Any]:
    """The stored record with every malformed part dropped (BOM-tolerant: Windows tools add one)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        data = None
    plugins = data.get("plugins") if isinstance(data, Mapping) else None
    pairs = plugins.items() if isinstance(plugins, Mapping) else ()
    rows = {k: r for k, v in pairs if isinstance(k, str) and k and (r := _clean_row(v)) is not None}
    return {"version": SCHEMA_VERSION, "plugins": rows}


def _save(path: Path, data: Mapping[str, Any]) -> None:
    from utils import atomic_json_write
    atomic_json_write(path, data, indent=None, sort_keys=True, mode=0o600)


def _mutate(mutator: Callable[[dict[str, Any]], bool]) -> None:
    """Read-modify-write under the cross-process lock: a concurrent writer's observations survive."""
    path = _path()
    with _locked_plugin_state(path):
        data = _load(path)
        if mutator(data["plugins"]):
            _save(path, data)


def _record(owner: str, component: str, now: Optional[float]) -> None:
    stamp = time.time() if now is None else now
    throttle_key = (str(_path()), owner, component)
    with _throttle_lock:
        if now is None and stamp - _last_written.get(throttle_key, float("-inf")) < _WRITE_THROTTLE_SECONDS:
            return

    def _apply(plugins: dict[str, Any]) -> bool:
        row = plugins.setdefault(owner, _empty_row())
        if row["observed_since"] is None:
            row["observed_since"] = stamp
        row["components"][component] = max(stamp, row["components"].get(component, stamp))
        return True

    _mutate(_apply)
    with _throttle_lock:
        _last_written[throttle_key] = stamp


def _safe_record(owner: Optional[str], kind: str, name: str, now: Optional[float]) -> None:
    """Never raises: observation must not break dispatch."""
    if not owner or not name:
        return
    try:
        _record(owner, f"{kind}:{name}", now)
    except Exception:  # health: allow BLE001 -- best-effort local bookkeeping on a hot path
        logger.debug("plugin activity: could not record %s %s for %s", kind, name, owner, exc_info=True)


def record_hook(plugin_key: Optional[str], hook_name: str, *, now: Optional[float] = None) -> None:
    """A hook callback owned by *plugin_key* ran."""
    _safe_record(plugin_key, "hook", hook_name, now)


def record_command(plugin_key: Optional[str], command: str, *, now: Optional[float] = None) -> None:
    """A CLI or slash command owned by *plugin_key* was invoked (never a mere lookup)."""
    _safe_record(plugin_key, "command", command, now)


def record_middleware(plugin_key: Optional[str], kind: str, *, now: Optional[float] = None) -> None:
    """A middleware callback owned by *plugin_key* ran (request or execution middleware)."""
    _safe_record(plugin_key, "middleware", kind, now)


def record_tool(plugin_key: Optional[str], tool_name: str, *, now: Optional[float] = None) -> None:
    """A tool owned by *plugin_key* ran (the caller resolves the owner; unowned tools are skipped)."""
    _safe_record(plugin_key, "tool", tool_name, now)


def forget(plugin_keys: Iterable[str]) -> None:
    """Drop the record of plugins just enabled, disabled or removed: their next window starts fresh."""
    keys = {k for k in plugin_keys if k}
    if not keys:
        return
    with _throttle_lock:
        for throttle_key in [t for t in _last_written if t[1] in keys]:
            del _last_written[throttle_key]

    def _apply(plugins: dict[str, Any]) -> bool:
        gone = keys & set(plugins)
        for key in gone:
            del plugins[key]
        return bool(gone)

    try:
        _mutate(_apply)
    except Exception:  # health: allow BLE001 -- a read-only home must not break enable/disable
        logger.debug("plugin activity: could not forget %s", sorted(keys), exc_info=True)


def reconcile(enabled_keys: Iterable[str], *, now: Optional[float] = None) -> None:
    """Keep records only for enabled plugins; open a window for enabled ones seen for the first time."""
    stamp = time.time() if now is None else now
    live = {k for k in enabled_keys if k}

    def _apply(plugins: dict[str, Any]) -> bool:
        stale = set(plugins) - live
        for key in stale:
            del plugins[key]
        fresh = [k for k in live if plugins.setdefault(k, _empty_row())["observed_since"] is None]
        for key in fresh:
            plugins[key]["observed_since"] = stamp
        return bool(stale or fresh)

    try:
        _mutate(_apply)
    except Exception:  # health: allow BLE001 -- a read-only home must not break the listing
        logger.debug("plugin activity: could not reconcile the plugin record", exc_info=True)


#: Registration kinds whose every use is recorded here (a portable package's MCP tools are credited
#: as tool use). Anything else a plugin registered (providers, context engines, skills, prompt
#: sections, platform handlers, ...) does work Hermes does not count, so its silence proves nothing.
MEASURED_KINDS = frozenset({"tool", "hook", "middleware", "command", "cli_command", "portable_mcp"})
#: Loader bookkeeping every plugin carries (cleanup callbacks, the per-module override policy).
_BOOKKEEPING_KINDS = frozenset({"on_unload", "tool_override_policy"})


def observable(manager: Any, plugin_key: str) -> bool:
    """True only when *manager* loaded *plugin_key* as a general plugin and everything it registered
    is a measured kind, so a silent record really means unused.

    Read from the loader's ownership ledger, never the manifest: a plugin this process did not load
    (or loaded deferred / failed), a backend, platform, memory or model-provider package, and one
    that registered nothing the ledger can see all stay unobservable (``unknown``, never ``idle``).
    """
    loaded = getattr(manager, "_plugins", {}).get(plugin_key)
    if loaded is None or not loaded.enabled or loaded.deferred or loaded.load_failed:
        return False
    if getattr(loaded.manifest, "kind", "standalone") != "standalone":
        return False
    ledger = getattr(manager, "_ownership_ledger", {}).get(plugin_key, ())
    kinds = {r.kind for r in ledger if r.active} - _BOOKKEEPING_KINDS
    return bool(kinds) and kinds <= MEASURED_KINDS


def classify(plugin_key: str, *, required: bool = False, now: Optional[float] = None,
             data: Optional[Mapping[str, Any]] = None, measured: bool = True) -> dict[str, Any]:
    """Activity verdict for one plugin: ``required`` | ``active`` | ``idle`` | ``unknown``.

    ``last_used`` is the newest observation across its components; ``components`` lists each
    observed component with its own timestamp (newest first) for the dependency review.
    ``measured=False`` (see :func:`observable`): the plugin does work Hermes does not count, so a
    silent record is never ``idle``.
    """
    stamp = time.time() if now is None else now
    store = data if data is not None else load()
    plugins = store.get("plugins")
    row = _clean_row(plugins.get(plugin_key) if isinstance(plugins, Mapping) else None) or _empty_row()
    components = row["components"]
    last_used = max(components.values(), default=None)
    observed_since = row["observed_since"]
    if required:
        state = "required"
    elif last_used is not None and stamp - last_used < IDLE_WINDOW_SECONDS:
        state = "active"
    elif not measured or observed_since is None or stamp - observed_since < IDLE_WINDOW_SECONDS:
        state = "unknown"
    else:
        state = "idle"
    return {
        "state": state,
        "last_used": last_used,
        "observed_since": observed_since,
        "window_days": IDLE_WINDOW_SECONDS // 86400,
        "components": [{"component": k, "last_used": v}
                       for k, v in sorted(components.items(), key=lambda kv: -kv[1])],
    }


def load() -> dict[str, Any]:
    return _load(_path())
