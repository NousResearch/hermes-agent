"""User copies that override a bundled plugin, made visible (#125437 R).

A same-named copy under the profile's ``plugins/`` overrides the bundled plugin by design. If such a copy fails
to load, it is simply off, exactly as before, and Hermes never switches copies on its own. Nothing is stored.
At the place the load fails (the agent loader and the dashboard API mount), ONE warning names the copy's path
as discovered and its error, and says what to do. `hermes doctor` lists, for the active profile, every
override that discovery accepts.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def message(name: str, path: str | os.PathLike, error: str) -> str:
    """Doctor's failure line."""
    return (f"Your copy of '{name}' at {path} failed to load ({error}), so it is off. "
            "Delete or rename that folder to use the built-in copy.")


def remedy(name: str, path: str | os.PathLike) -> str:
    """The extra line logged after the loader's own failure warning."""
    return f"Your copy of '{name}' at {path} is off. Delete or rename that folder to use the built-in copy."


def has_bundled_twin(key: str) -> bool:
    """A bundled plugin the agent scanner ACCEPTS has this key: the bundled scan exactly as
    ``collect_directory_manifests`` runs it (its own BUNDLED_OWN_DISCOVERY exclusions), not file existence."""
    from hermes_cli.plugin_identity import BUNDLED_OWN_DISCOVERY
    from hermes_cli.plugins import get_bundled_plugins_dir
    from hermes_cli.plugins_discovery import scan_directory
    from hermes_cli.plugins_manifest import manifest_key

    found = scan_directory(get_bundled_plugins_dir(), "bundled", skip_names=set(BUNDLED_OWN_DISCOVERY))
    return any(manifest_key(m) == key for m in found)


def warn_if_override(manifest) -> None:
    """Called at the moment an attempt to load *manifest* failed (after the loader's own warning, which is left
    as it is). Decided from this manifest alone: a user/project copy whose key a bundled plugin also has gets one
    extra line naming its path as discovered and the remedy. Nothing is stored."""
    from hermes_cli.plugins_manifest import manifest_key

    key = manifest_key(manifest)
    if manifest.source in ("user", "project") and manifest.path and has_bundled_twin(key):
        logger.warning("%s", remedy(key, manifest.path))


def warn_if_dashboard_override(plugin: dict) -> None:
    """The same, at the moment a dashboard plugin's API failed to mount."""
    if plugin.get("source") != "bundled" and plugin.get("name") in bundled_dashboard_names():
        logger.warning("%s", remedy(str(plugin["name"]), Path(plugin["_dir"]).parent))


def _under(path: str | os.PathLike, root: Path) -> bool:
    """*path*, as discovered, lies under *root*. Neither side is resolved: a copy that is a link to a checkout
    elsewhere is still the profile's copy, and profiles sharing one plugins dir each see their own path."""
    try:
        Path(os.path.normcase(os.path.abspath(path))).relative_to(os.path.normcase(os.path.abspath(root)))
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
    """``(key, copy dir as discovered)`` for each agent-plugin winner under *root* that discovery accepts over a
    bundled plugin with the same key (``resolve_manifest_winners``; category keys such as web/firecrawl too)."""
    from hermes_cli.plugins_discovery import collect_directory_manifests, shadowed_bundled_manifests

    return sorted((key, Path(override.path))
                  for key, (override, _b) in shadowed_bundled_manifests(collect_directory_manifests()).items()
                  if override.path and _under(override.path, root))


def dashboard_overrides(root: Path) -> list[tuple[str, Path]]:
    """``(name, copy dir as discovered)`` for each user dashboard entry under *root* that the dashboard discovery
    selects under a bundled dashboard's name. A plugin whose tab claims a bundled name and is refused is not one."""
    try:
        from hermes_cli.web_server_dashboard import _discover_dashboard_plugins
    except ImportError:  # no web stack installed: no dashboard plugins
        return []
    bundled = bundled_dashboard_names()
    return sorted((str(p["name"]), Path(p["_dir"]).parent) for p in _discover_dashboard_plugins()
                  if p.get("source") != "bundled" and p.get("name") in bundled and _under(Path(p["_dir"]).parent, root))
