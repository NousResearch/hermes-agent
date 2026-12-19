"""User copies that override a bundled plugin, and the one explicit remedy (#125437 R).

A same-named copy under the active profile's ``plugins/`` overrides the bundled plugin by design. When such a
copy fails to load, it is simply off, as before. Hermes never switches to the bundled copy on its own. The
failure is made visible instead: a WARNING, `hermes doctor` and the dashboard Plugins page all name the copy,
its error, and the remedy. The remedy is ``hermes plugins reset <name>``, which moves the copy aside (never
deletes it), so that the bundled copy is used from the next start.

Failures are kept in memory for this process only; nothing is written to disk.
"""

from __future__ import annotations

from datetime import datetime
import json
import logging
import os
from pathlib import Path
import shutil
import threading
from typing import Optional

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_FAILED: dict[tuple[str, str], dict] = {}  # (kind, normcased copy dir) -> {kind, name, path, error}


def _norm(path: str | os.PathLike) -> str:
    return os.path.normcase(os.path.abspath(path))


def remedy(name: str) -> str:
    return f"run `hermes plugins reset {name}` to use the built-in copy"


def message(record: dict) -> str:
    label = "Dashboard plugin" if record["kind"] == "dashboard" else "Plugin"
    return (f"{label} '{record['name']}': your copy at {record['path']} failed to load ({record['error']}), so it "
            f"is off; {remedy(record['name'])}.")


def note_failure(kind: str, name: str, path: str | os.PathLike, error: str) -> None:
    """A user copy of the bundled plugin *name* failed to load in this process: it stays off; say so."""
    record = {"kind": kind, "name": name, "path": str(path), "error": str(error)[:300]}
    with _LOCK:
        _FAILED[(kind, _norm(path))] = record
    logger.warning("%s", message(record))


def note_loaded(kind: str, path: str | os.PathLike) -> None:
    with _LOCK:
        _FAILED.pop((kind, _norm(path)), None)


def failures() -> list[dict]:
    with _LOCK:
        return sorted(_FAILED.values(), key=lambda r: (r["name"], r["kind"]))


def notices() -> list[str]:
    return [message(record) for record in failures()]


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


def active_overrides() -> list[tuple[str, str, Path]]:
    """``(name, kind, copy dir)`` for each copy in the ACTIVE profile's plugins dir that shadows a bundled plugin."""
    from hermes_cli.plugins_discovery import collect_directory_manifests, shadowed_bundled_manifests
    from hermes_constants import get_hermes_home

    root = get_hermes_home() / "plugins"
    out: list[tuple[str, str, Path]] = []
    here = _norm(root.resolve()) if root.is_dir() else None
    for key, (override, _bundled) in shadowed_bundled_manifests(collect_directory_manifests()).items():
        # Resolved on both sides: on Windows one spelling may be 8.3-short, the other long.
        if override.path and here is not None and _norm(Path(override.path).resolve().parent) == here:
            out.append((key, "agent", Path(override.path)))
    agent_dirs = {_norm(path.resolve()) for _k, _kind, path in out}
    dashboards = bundled_dashboard_names()
    for manifest in sorted(root.glob("*/dashboard/manifest.json")) if root.is_dir() else []:
        copy = manifest.parent.parent
        name = _dashboard_name(copy)
        if name is not None and name in dashboards and _norm(copy.resolve()) not in agent_dirs:
            out.append((name, "dashboard", copy))
    return sorted(out)


def reset(name: str) -> tuple[Path, Path, str]:
    """Move the active profile's user copy of bundled plugin *name* aside to
    ``<home>/plugins.disabled/<dir>.disabled-<timestamp>``. Returns ``(copy, destination, kind)``. Raises
    ValueError when there is no such copy or no bundled twin."""
    from hermes_constants import get_hermes_home

    matches = [(kind, path) for found, kind, path in active_overrides() if name in (found, path.name)]
    if not matches:
        copy = get_hermes_home() / "plugins" / name
        if copy.is_dir():
            raise ValueError(f"'{name}' at {copy} has no built-in copy to go back to; nothing was changed. "
                             f"To stop using it, run `hermes plugins disable {name}` or `hermes plugins remove {name}`.")
        raise ValueError(f"No copy of '{name}' in {get_hermes_home() / 'plugins'} overrides a built-in plugin; "
                         "nothing was changed.")
    kind, copy = matches[0]
    aside = get_hermes_home() / "plugins.disabled"
    aside.mkdir(parents=True, exist_ok=True)
    destination = aside / f"{copy.name}.disabled-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    shutil.move(str(copy), str(destination))
    note_loaded(kind, copy)
    return copy, destination, kind
