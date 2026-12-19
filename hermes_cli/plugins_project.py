"""Project plugin recommendations: a repository names installed plugins it suggests, and the user's
consent turns their tools on for new chats started in that project only.

The boundary this keeps (the gateway never loads project-local code):

* The repository contributes data only: ``<root>/.hermes/recommended-plugins.yaml`` lists plugin
  names (``plugins: [name, ...]``). It is parsed with ``hermes_yaml.safe_load``, bounded, and never imports,
  installs or enables anything.
* Consent lives outside the repository, in ``<HERMES_HOME>/project_plugin_consent.json`` keyed by a
  hash of the resolved project root, so a cloned repo cannot ship a forged acceptance.
* Only session-scoped components qualify: an installed, enabled plugin whose sole registrations are
  tools. Its toolsets join the new session's toolset set; nothing in the profile's config changes.
  A plugin with hooks, middleware or slash commands runs process-wide for every session, so a
  recommendation of it is refused here (use a separate profile for it instead).
* Opt-in: ``plugins.project_recommendations: true``. Off (the default) nothing is read.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

RECOMMENDATIONS_FILE = Path(".hermes") / "recommended-plugins.yaml"
CONSENT_FILE_NAME = "project_plugin_consent.json"
_MAX_FILE_BYTES = 16 * 1024
_MAX_NAMES = 32
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")

# Per-recommendation states, in the order a status listing shows them.
ACTIVE = "active"              # accepted and eligible: its tools join new chats in this project
ALREADY_ON = "already_on"      # accepted, but its toolset is already on for every chat of the profile
PENDING = "pending"            # eligible, not accepted yet
NOT_INSTALLED = "not_installed"  # not installed or not enabled in this profile: install it yourself
PROCESS_WIDE = "process_wide"  # registers hooks/middleware/commands: refused (use another profile)
NO_TOOLS = "no_tools"          # loaded, but registers no tools a session could scope


def feature_enabled(config: Optional[dict]) -> bool:
    plugins = (config or {}).get("plugins")
    return isinstance(plugins, dict) and plugins.get("project_recommendations") is True


def project_root(cwd: str | Path) -> Optional[Path]:
    from agent.skill_utils import find_project_root
    return find_project_root(Path(cwd))


def read_recommendations(root: Path) -> list[str]:
    """Plugin names the project's recommendation file lists (deduplicated, file order). A missing,
    oversized or malformed file recommends nothing."""
    path = root / RECOMMENDATIONS_FILE
    try:
        if not path.is_file() or path.stat().st_size > _MAX_FILE_BYTES:
            return []
        from hermes_yaml import safe_load
        data = safe_load(path.read_text(encoding="utf-8-sig"))
    except Exception:  # unreadable or malformed YAML recommends nothing
        logger.debug("ignoring unreadable %s", path, exc_info=True)
        return []
    names = data.get("plugins") if isinstance(data, dict) else None
    if not isinstance(names, list):
        return []
    out: list[str] = []
    for name in names[:_MAX_NAMES]:
        if isinstance(name, str) and _NAME_RE.match(name) and name not in out:
            out.append(name)
    return out


def _consent_path(home: Optional[Path] = None) -> Path:
    from hermes_constants import get_hermes_home
    return (home or get_hermes_home()) / CONSENT_FILE_NAME


def project_key(root: Path) -> str:
    return hashlib.sha256(str(Path(root).resolve()).encode("utf-8", "surrogateescape")).hexdigest()


def accepted_names(root: Path, home: Optional[Path] = None) -> list[str]:
    from utils.files import read_json_or_empty
    entry = read_json_or_empty(_consent_path(home)).get(project_key(root))
    names = entry.get("accepted") if isinstance(entry, dict) else None
    return [n for n in names if isinstance(n, str)] if isinstance(names, list) else []


def set_accepted(root: Path, names: list[str], home: Optional[Path] = None) -> None:
    """Record *names* as this project's accepted recommendations (empty clears the project)."""
    from utils.files import atomic_json_write, read_json_or_empty
    path = _consent_path(home)
    data = read_json_or_empty(path)
    key = project_key(root)
    if names:
        data[key] = {"accepted": sorted(set(names))}
    else:
        data.pop(key, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(path, data, mode=0o600)


@dataclass(frozen=True)
class Recommendation:
    name: str
    state: str
    toolsets: tuple[str, ...] = ()


def _loaded_plugin(manager: Any, name: str):
    plugins = getattr(manager, "_plugins", {}) or {}
    if name in plugins:
        return plugins[name]
    return next((p for p in plugins.values() if getattr(p.manifest, "name", None) == name), None)


def _plugin_toolsets(loaded) -> tuple[str, ...]:
    from tools.registry import registry
    from tools.toolsets import TOOLSETS
    found = set()
    for tool in loaded.tools_registered:
        entry = registry.get_entry(tool)
        if entry is not None and entry.toolset not in TOOLSETS:
            found.add(entry.toolset)
    return tuple(sorted(found))


def classify(name: str, accepted: bool, profile_toolsets: set[str], manager: Any) -> Recommendation:
    loaded = _loaded_plugin(manager, name)
    if loaded is None or not getattr(loaded, "enabled", False) or getattr(loaded, "load_failed", False):
        return Recommendation(name, NOT_INSTALLED)
    if loaded.hooks_registered or loaded.middleware_registered or loaded.commands_registered or (
            getattr(loaded.manifest, "kind", "standalone") not in ("standalone", "")):
        return Recommendation(name, PROCESS_WIDE)
    toolsets = _plugin_toolsets(loaded)
    if not toolsets:
        return Recommendation(name, NO_TOOLS)
    if not accepted:
        return Recommendation(name, PENDING, toolsets)
    return Recommendation(name, ALREADY_ON if set(toolsets) <= profile_toolsets else ACTIVE, toolsets)


def project_status(cwd: str | Path, profile_toolsets: set[str], *, home: Optional[Path] = None
                   ) -> tuple[Optional[Path], list[Recommendation]]:
    """``(root, recommendations)`` for the project containing *cwd* (root None outside a project)."""
    root = project_root(cwd)
    if root is None:
        return None, []
    names = read_recommendations(root)
    if not names:
        return root, []
    from hermes_cli.plugins import get_plugin_manager
    manager = get_plugin_manager()
    accepted = set(accepted_names(root, home))
    return root, [classify(n, n in accepted, profile_toolsets, manager) for n in names]


def session_toolsets(cwd: str | Path, config: Optional[dict], profile_toolsets: set[str]) -> tuple[str, ...]:
    """Toolsets a NEW session started in *cwd* adds on top of the profile's: the accepted, eligible
    recommendations of its project. Empty when the feature is off or nothing qualifies; never raises
    (an unreadable project or store is no recommendation, not a refused session)."""
    if not feature_enabled(config):
        return ()
    try:
        _root, recs = project_status(cwd, profile_toolsets)
    except Exception:
        logger.warning("project plugin recommendations skipped for %s", cwd, exc_info=True)
        return ()
    return tuple(sorted({t for r in recs if r.state == ACTIVE for t in r.toolsets} - profile_toolsets))


def session_notice(cwd: str | Path, config: Optional[dict], profile_toolsets: set[str],
                   applied: tuple[str, ...] = ()) -> Optional[str]:
    """One plain session-start line about this project's recommendations, or None. *applied* is the
    session's own frozen project toolsets: an accept after the chat started applies to new chats."""
    if not feature_enabled(config):
        return None
    try:
        _root, recs = project_status(cwd, profile_toolsets)
    except Exception:
        logger.debug("project plugin notice skipped for %s", cwd, exc_info=True)
        return None
    by_state: dict[str, list[str]] = {}
    for rec in recs:
        state = rec.state
        if state == ACTIVE and not set(rec.toolsets) <= set(applied):
            state = "accepted_later"
        by_state.setdefault(state, []).append(rec.name)
    parts = []
    if by_state.get(ACTIVE):
        parts.append(f"project plugins on for this chat: {', '.join(by_state[ACTIVE])}.")
    if by_state.get("accepted_later"):
        parts.append(f"accepted for this project, on in new chats here: {', '.join(by_state['accepted_later'])}.")
    if by_state.get(PENDING):
        parts.append(f"this project recommends {', '.join(by_state[PENDING])}; run "
                     "`hermes plugins project accept` in it to use them in new chats here.")
    if by_state.get(NOT_INSTALLED):
        parts.append(f"recommended but not installed: {', '.join(by_state[NOT_INSTALLED])}.")
    if by_state.get(PROCESS_WIDE):
        parts.append(f"not applied (they affect every session; use a separate profile): "
                     f"{', '.join(by_state[PROCESS_WIDE])}.")
    return " ".join(parts) or None


_STATE_LABELS = {
    ACTIVE: "accepted: on in new chats in this project",
    ALREADY_ON: "accepted: already on in every chat of this profile",
    PENDING: "not accepted",
    NOT_INSTALLED: "not installed or not enabled (install it yourself: hermes plugins install <name>)",
    PROCESS_WIDE: "refused: hooks, middleware or commands affect every session (use a separate profile)",
    NO_TOOLS: "refused: registers no tools a single chat could use",
}


def cmd_project(args) -> int:
    """``hermes plugins project [status|accept|revoke] [NAME...] [--dir PATH]``."""
    import os
    from hermes_cli.config import load_config
    from hermes_cli.plugins import discover_plugins
    from tools.toolsets import _get_platform_tools
    action = getattr(args, "project_action", None) or "status"
    cwd = Path(getattr(args, "dir", None) or os.getcwd()).resolve()
    config = load_config()
    root = project_root(cwd)
    if root is None:
        print(f"{cwd} is not inside a project (no .git folder above it).")
        return 1
    names = read_recommendations(root)
    if not feature_enabled(config):
        print("Project plugin recommendations are off. Turn them on with:\n"
              "  hermes config set plugins.project_recommendations true")
    if not names:
        print(f"{root} recommends no plugins ({RECOMMENDATIONS_FILE} is missing, empty or unreadable).")
        return 0 if action == "status" else 1
    picked = list(getattr(args, "names", None) or [])
    unknown = [n for n in picked if n not in names]
    if unknown:
        print(f"Not recommended by this project: {', '.join(unknown)}")
        return 1
    discover_plugins()
    profile_toolsets = set(_get_platform_tools(config, "cli"))
    accepted = set(accepted_names(root))
    if action == "accept":
        # Only what qualifies now: a refused or missing plugin installed later is asked about again.
        _root, recs = project_status(root, profile_toolsets)
        eligible = {r.name for r in recs if r.state in (PENDING, ACTIVE, ALREADY_ON)}
        set_accepted(root, sorted(accepted | (set(picked or names) & eligible)))
    elif action == "revoke":
        set_accepted(root, sorted(accepted - set(picked or names)))
    _root, recs = project_status(root, profile_toolsets)
    print(f"Plugins recommended by {root}:")
    for rec in recs:
        print(f"  {rec.name}: {_STATE_LABELS[rec.state]}")
    if action != "status":
        print("Applies to new chats started in this project; open chats keep their tools.")
    return 0
