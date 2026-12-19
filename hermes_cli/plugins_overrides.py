"""User copies that override a bundled plugin, made visible (#125437 R).

A same-named copy under the profile's ``plugins/`` overrides the bundled plugin by design. If such a copy fails
to load, it is simply off, exactly as before; Hermes never switches copies on its own. This module only makes
the failure visible. A WARNING, `hermes doctor` and the dashboard Plugins page all name the copy's exact path
and its error, and say what to do: delete or rename that folder to use the built-in copy.

Only copies that discovery actually accepted as overriding a bundled plugin are reported. For agent plugins
these are the winning user/project manifests that shadow a bundled one (category paths such as
``web/firecrawl`` included). For dashboards they are the user entries the dashboard discovery selected under
a bundled dashboard's name. Failures are kept in memory for this process only; nothing is written to disk.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import threading
from typing import Optional

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_FAILED: dict[tuple[str, str], dict] = {}  # (kind, normalised copy dir) -> {kind, name, path, error}


def _norm(path: str | os.PathLike) -> str:
    try:
        path = Path(path).resolve()  # Windows may spell the same folder 8.3-short or long
    except OSError:
        pass
    return os.path.normcase(os.path.abspath(path))


def message(record: dict) -> str:
    return (f"Your copy of '{record['name']}' at {record['path']} failed to load ({record['error']}), so it is off. "
            "Delete or rename that folder to use the built-in copy.")


def note_failure(kind: str, name: str, path: str | os.PathLike, error: str) -> None:
    """An accepted user copy of the bundled plugin *name* failed to load in this process: it stays off; say so."""
    record = {"kind": kind, "name": name, "path": str(path), "error": str(error)[:300]}
    with _LOCK:
        _FAILED[(kind, _norm(path))] = record
    logger.warning("%s", message(record))


def note_loaded(kind: str, path: str | os.PathLike) -> None:
    with _LOCK:
        _FAILED.pop((kind, _norm(path)), None)


def failure_for(kind: str, path: str | os.PathLike) -> Optional[dict]:
    with _LOCK:
        return _FAILED.get((kind, _norm(path)))


def _under(path: str | os.PathLike, root: Path) -> bool:
    try:
        Path(_norm(path)).relative_to(_norm(root))
        return True
    except ValueError:
        return False


def _dashboard_name(plugin_dir: Path) -> Optional[str]:
    try:
        data = json.loads((plugin_dir / "dashboard" / "manifest.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return str(data.get("name", plugin_dir.name)) if isinstance(data, dict) else None


def bundled_dashboard_names() -> frozenset:
    from hermes_cli.plugins import get_bundled_plugins_dir

    root = get_bundled_plugins_dir()
    return frozenset(filter(None, (_dashboard_name(d.parent.parent)
                                   for d in root.glob("*/dashboard/manifest.json")))) if root.is_dir() else frozenset()


def agent_overrides(root: Path) -> list[tuple[str, Path]]:
    """``(key, copy dir)`` for each agent-plugin winner under *root* that discovery accepted over a bundled plugin
    with the same key (``resolve_manifest_winners``, the rules the loader applies; category keys included)."""
    from hermes_cli.plugins_discovery import collect_directory_manifests, shadowed_bundled_manifests

    return sorted((key, Path(override.path))
                  for key, (override, _b) in shadowed_bundled_manifests(collect_directory_manifests()).items()
                  if override.path and _under(override.path, root))


def dashboard_overrides(root: Path, entries: Optional[list] = None) -> list[tuple[str, Path]]:
    """``(name, copy dir)`` for each user dashboard entry under *root* that the dashboard discovery selected under
    a bundled dashboard's name (*entries*: the dashboard's current plugin list; a fresh discovery when None).
    A plugin whose tab claims a bundled name and is refused is not an override."""
    if entries is None:
        try:
            from hermes_cli.web_server_dashboard import _discover_dashboard_plugins
        except ImportError:  # no web stack installed: no dashboard plugins
            return []
        entries = _discover_dashboard_plugins()
    bundled = bundled_dashboard_names()
    return sorted((str(p["name"]), Path(p["_dir"]).parent) for p in entries
                  if p.get("source") != "bundled" and p.get("name") in bundled and _under(Path(p["_dir"]).parent, root))


def current_notices(root: Path, dashboard_entries: Optional[list] = None) -> list[str]:
    """Notices for the copies that are the current accepted overrides under *root* (the requested profile's
    plugins dir). A record whose copy is gone is retired; one that is no longer the winner is not shown."""
    current = {("agent", _norm(path)) for _k, path in agent_overrides(root)}
    current |= {("dashboard", _norm(path)) for _n, path in dashboard_overrides(root, dashboard_entries)}
    with _LOCK:
        for key in [k for k, r in _FAILED.items() if not Path(r["path"]).is_dir()]:
            del _FAILED[key]  # the user deleted or renamed the copy
        return sorted(message(r) for k, r in _FAILED.items() if k in current)
