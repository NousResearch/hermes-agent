"""Local, content-free record of when each plugin component was last observed doing work.

Desktop uses it to surface plugins that may no longer be useful. Only component identities and
timestamps are stored (``hook:pre_tool_call``, ``tool:<name>``), never arguments, results or
session text, and nothing leaves the machine.

Three rules keep the verdict honest:

* A plugin with no observation window yet (first seen recently, e.g. a fresh install or a home
  that only just started recording) is ``unknown``, never ``idle``: absence of evidence is not
  inactivity.
* Any component counts. A hook that fires in the background is use, even if nothing the user
  typed ever named the plugin.
* Plugins Hermes needs to run (default-on bundled backends/platforms, the selected category
  provider) are ``required`` and never offered for disable.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

logger = logging.getLogger(__name__)

FILE_NAME = "plugin_activity.json"
SCHEMA_VERSION = 1
#: How long a plugin must have been observed, silent, before it reads as idle.
IDLE_WINDOW_SECONDS = 30 * 24 * 3600
#: Repeat observations of one component inside this window skip the disk write.
_WRITE_THROTTLE_SECONDS = 300

_lock = threading.Lock()
_last_written: dict[tuple[str, str], float] = {}


def _path() -> Path:
    from hermes_constants import get_hermes_home

    return Path(get_hermes_home()) / FILE_NAME


def _load(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": SCHEMA_VERSION, "plugins": {}, "tools": {}}
    if not isinstance(data, dict):
        return {"version": SCHEMA_VERSION, "plugins": {}, "tools": {}}
    data.setdefault("plugins", {})
    data.setdefault("tools", {})
    return data


def _save(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _record(bucket: str, owner: str, component: str, now: Optional[float]) -> None:
    stamp = time.time() if now is None else now
    path = _path()
    throttle_key = (f"{path}:{bucket}:{owner}", component)
    with _lock:
        if now is None and stamp - _last_written.get(throttle_key, 0.0) < _WRITE_THROTTLE_SECONDS:
            return
        data = _load(path)
        if bucket == "tools":
            data["tools"][component] = stamp
        else:
            row = data["plugins"].setdefault(owner, {})
            row.setdefault("observed_since", stamp)
            row.setdefault("components", {})[component] = stamp
        _save(path, data)
        _last_written[throttle_key] = stamp


def record_hook(plugin_key: str, hook_name: str, *, now: Optional[float] = None) -> None:
    """A hook callback owned by *plugin_key* ran. Never raises: observation must not break dispatch."""
    if not plugin_key or not hook_name:
        return
    try:
        _record("plugins", plugin_key, f"hook:{hook_name}", now)
    except Exception:  # health: allow BLE001 -- best-effort local bookkeeping on a hot path
        logger.debug("plugin activity: could not record hook %s for %s", hook_name, plugin_key, exc_info=True)


def record_command(plugin_key: str, command: str, *, now: Optional[float] = None) -> None:
    """A slash command owned by *plugin_key* was resolved for dispatch. Never raises."""
    if not plugin_key or not command:
        return
    try:
        _record("plugins", plugin_key, f"command:{command}", now)
    except Exception:  # health: allow BLE001 -- best-effort local bookkeeping on a hot path
        logger.debug("plugin activity: could not record command %s for %s", command, plugin_key, exc_info=True)


def record_tool(tool_name: str, *, now: Optional[float] = None) -> None:
    """A tool ran; attributed to its owning plugin when the listing knows the owner."""
    if not tool_name:
        return
    try:
        _record("tools", "", tool_name, now)
    except Exception:  # health: allow BLE001 -- best-effort local bookkeeping on a hot path
        logger.debug("plugin activity: could not record tool %s", tool_name, exc_info=True)


def note_present(plugin_keys: Iterable[str], *, now: Optional[float] = None) -> None:
    """Start the observation window for plugins seen for the first time (install or first listing)."""
    stamp = time.time() if now is None else now
    try:
        path = _path()
        with _lock:
            data = _load(path)
            fresh = [k for k in plugin_keys if k and k not in data["plugins"]]
            if not fresh:
                return
            for key in fresh:
                data["plugins"][key] = {"observed_since": stamp, "components": {}}
            _save(path, data)
    except Exception:  # health: allow BLE001 -- a read-only home must not break the listing
        logger.debug("plugin activity: could not note new plugins", exc_info=True)


def classify(plugin_key: str, *, tools: Iterable[str] = (), required: bool = False,
             now: Optional[float] = None, data: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """Activity verdict for one plugin: ``required`` | ``active`` | ``idle`` | ``unknown``.

    ``last_used`` is the newest observation across hooks and owned tools; ``components`` lists each
    observed component with its own timestamp (newest first) for the dependency review.
    """
    stamp = time.time() if now is None else now
    store = data if data is not None else _load(_path())
    row = store.get("plugins", {}).get(plugin_key) or {}
    components = {k: float(v) for k, v in (row.get("components") or {}).items()}
    tool_marks = store.get("tools", {})
    for name in tools:
        if name in tool_marks:
            components[f"tool:{name}"] = float(tool_marks[name])
    last_used = max(components.values(), default=None)
    observed_since = row.get("observed_since")
    if required:
        state = "required"
    elif last_used is not None and stamp - last_used < IDLE_WINDOW_SECONDS:
        state = "active"
    elif observed_since is None or stamp - float(observed_since) < IDLE_WINDOW_SECONDS:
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
