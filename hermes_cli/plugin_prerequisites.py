"""Plugins a plugin requires (``requires_plugins``), resolved before it is enabled or a prerequisite goes.

The graph is read from the INSTALLED trees (the exact revision the user selected), never from catalog
metadata, so a catalog refresh cannot change what an installed plugin needs. A required id is
satisfied only by the plugin that owns that identity: its directory/key, or a catalog install
record naming it. Another package that merely declares the same manifest ``name:`` from an unreviewed
source is a conflict, never a substitute, and a missing prerequisite is fetched only from the Hermes
catalog entry of that exact name. A cycle, or a graph past :data:`MAX_PLUGINS`, refuses before anything
is enabled. ``optional: true`` entries are reported, never installed or enabled for the user.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

MAX_PLUGINS = 16  # the bound on one resolution: deeper/wider graphs are refused, not truncated
_USER_SOURCES = frozenset({"user", "git"})  # _discover_all_plugins labels for ~/.hermes/plugins
_MAX_ROUNDS = 4   # placing catalog prerequisites reveals their own requirements; re-plan at most this often


class Action(Enum):
    READY = "ready"      # installed and enabled
    ENABLE = "enable"    # installed, not enabled
    INSTALL = "install"  # not installed; the Hermes catalog has an entry of this exact name


@dataclass(frozen=True)
class Prerequisite:
    id: str
    action: Action
    key: str             # the plugin key to enable (the catalog name for INSTALL)
    source: str          # where the code comes from, as shown to the user
    grants: str          # what enabling it adds (declared capabilities / catalog capability summary)
    required_by: str


@dataclass(frozen=True)
class PrerequisitePlan:
    root: str
    steps: tuple[Prerequisite, ...] = ()   # dependencies first
    optional: tuple[str, ...] = ()          # optional prerequisites that are not active
    missing: tuple[str, ...] = ()           # required, not installed, not in the catalog (advisory)
    problems: tuple[str, ...] = ()          # refusals: cycle, substitution, size bound

    @property
    def pending(self) -> tuple[Prerequisite, ...]:
        return tuple(s for s in self.steps if s.action is not Action.READY)


class PrerequisitesRefused(Exception):
    """Enabling was refused before anything changed; the message says why."""


def _pc():
    from hermes_cli import plugins_cmd
    return plugins_cmd


def required_entries(plugin_dir: Any) -> list[dict[str, Any]]:
    """Normalized ``requires_plugins`` of the installed tree at *plugin_dir* (empty when unreadable)."""
    from hermes_cli.plugins_manifest import _dependency_entry
    if not plugin_dir or not Path(str(plugin_dir)).is_dir():
        return []
    try:
        raw = _pc()._read_manifest(Path(str(plugin_dir))).get("requires_plugins")
    except Exception:  # an unreadable manifest declares nothing; the loader reports it
        return []
    return [dep for item in (raw if isinstance(raw, list) else []) if (dep := _dependency_entry(item))]


def _catalog_name(entry: tuple) -> Optional[str]:
    from hermes_cli.plugins_cmd_catalog import catalog_install_record
    if entry[3] not in _USER_SOURCES or not entry[4]:
        return None
    return (catalog_install_record(Path(str(entry[4]))) or {}).get("catalog_name")


def _owns_identity(dep_id: str, entry: tuple) -> bool:
    """Identities nobody but Hermes or the user chose: a bundled/entry-point key, an installed plugin's
    directory, a catalog install record. A user plugin's key is its manifest ``name:``, which any
    package can declare, so it does not count here."""
    if entry[3] not in _USER_SOURCES:
        return dep_id in {entry[5], entry[5].split("/")[-1]}
    return bool(entry[4]) and Path(str(entry[4])).name == dep_id or _catalog_name(entry) == dep_id


def match_installed(dep_id: str, entries: list) -> tuple[Optional[tuple], Optional[tuple]]:
    """``(entry satisfying dep_id, impostor)``. A manifest ``name:`` claim counts only for a bundled
    or catalog-installed plugin; an unreviewed package claiming the name comes back as the impostor."""
    owner = next((e for e in entries if _owns_identity(dep_id, e)), None)
    if owner is not None:
        return owner, None
    claims = [e for e in entries if e[0] == dep_id]
    trusted = [e for e in claims if e[3] in {"bundled", "entrypoint"} or _catalog_name(e)]
    if len(trusted) == 1:
        return trusted[0], None
    return None, (claims[0] if claims else None)


def _is_enabled(entry: tuple, entries: list, enabled: set, disabled: set) -> bool:
    aliases = _pc()._plugin_aliases(entry[5], entries)
    return bool(aliases & enabled) and not aliases & disabled


def _installed_source(entry: tuple) -> str:
    if entry[3] not in _USER_SOURCES:
        return entry[3]
    from hermes_cli.plugins_cmd_catalog import catalog_install_record
    record = catalog_install_record(Path(str(entry[4]))) or {}
    if record.get("catalog_name"):
        return f"installed from the Hermes catalog ({record['catalog_name']} @ {str(record.get('sha') or '')[:8]})"
    return "installed from a custom (unreviewed) source"


def _installed_grants(entry: tuple) -> str:
    if not entry[4] or not Path(str(entry[4])).is_dir():
        return ""
    caps = _pc()._declared_capabilities_from_manifest(_pc()._read_manifest(Path(str(entry[4]))), entry[0])
    return f"capabilities: {', '.join(caps)}" if caps else "declares no capabilities"


class _Walk:
    """One depth-first resolution; collects steps in dependency order."""

    def __init__(self, entries: list, catalog_lookup: Callable[[str], Any]):
        pc = _pc()
        self.entries, self.lookup = entries, catalog_lookup
        self.enabled, self.disabled = pc._get_enabled_set(), pc._get_disabled_set()
        self.steps: dict[str, Prerequisite] = {}
        self.optional: list[str] = []
        self.missing: list[str] = []
        self.problems: list[str] = []

    def visit(self, key: str, plugin_dir: Any, path: tuple[str, ...]) -> None:
        for dep in required_entries(plugin_dir):
            if self.problems:
                return
            self._resolve(dep, key, path)

    def _resolve(self, dep: dict, parent: str, path: tuple[str, ...]) -> None:
        dep_id = dep["id"]
        owner, impostor = match_installed(dep_id, self.entries)
        if dep.get("optional"):
            if owner is None or not _is_enabled(owner, self.entries, self.enabled, self.disabled):
                self.optional.append(dep_id)
            return
        if owner is not None:
            self._installed(dep_id, owner, parent, path)
        elif impostor is not None:
            self.problems.append(
                f"'{parent}' requires '{dep_id}', which is not installed. plugins/{Path(str(impostor[4])).name} declares the "
                f"name '{dep_id}' but came from an unreviewed source; Hermes will not use it in its place.")
        elif (entry := self.lookup(dep_id)) is not None:
            self._add(Prerequisite(dep_id, Action.INSTALL, entry.name,
                                   f"Hermes catalog [{entry.tier}] pinned @ {entry.sha[:8]}",
                                   _catalog_grants(entry), parent))
        elif dep_id not in self.missing:
            self.missing.append(dep_id)

    def _installed(self, dep_id: str, owner: tuple, parent: str, path: tuple[str, ...]) -> None:
        key = owner[5]
        if key == parent:
            return  # a self-dependency is ignored, as the loader does
        if key in path:
            cycle = " -> ".join((*path[path.index(key):], key))
            self.problems.append(f"Plugin requirements form a cycle ({cycle}); nothing was enabled.")
            return
        if key in self.steps:
            return
        action = Action.READY if _is_enabled(owner, self.entries, self.enabled, self.disabled) else Action.ENABLE
        self.visit(key, owner[4], (*path, key))
        self._add(Prerequisite(dep_id, action, key, _installed_source(owner),
                               _installed_grants(owner) if action is Action.ENABLE else "", parent))

    def _add(self, step: Prerequisite) -> None:
        if len(self.steps) >= MAX_PLUGINS:
            self.problems.append(f"Plugin requirements reach more than {MAX_PLUGINS} plugins; nothing was enabled.")
            return
        self.steps.setdefault(step.key, step)


def _catalog_grants(entry: Any) -> str:
    caps = entry.capabilities
    parts = [f"{label} {', '.join(items)}" for label, items in (
        ("tools:", caps.provides_tools), ("hooks:", caps.provides_hooks),
        ("middleware:", caps.provides_middleware), ("env:", caps.requires_env)) if items]
    return "; ".join(parts) or "declares no tools, hooks, middleware or env vars"


def _live_catalog_entry(name: str) -> Any:
    from hermes_cli.plugin_catalog import get_live_catalog_entry
    return get_live_catalog_entry(name)


def plan_prerequisites(root: str, *, catalog_lookup: Optional[Callable[[str], Any]] = None) -> PrerequisitePlan:
    """The prerequisite plan for installed plugin *root* (a key, manifest or catalog name)."""
    pc = _pc()
    entries = pc._discover_all_plugins()
    root_entry = pc._find_plugin_entry(root)
    if root_entry is None:
        return PrerequisitePlan(root)
    walk = _Walk(entries, catalog_lookup or _live_catalog_entry)
    walk.visit(root_entry[5], root_entry[4], (root_entry[5],))
    return PrerequisitePlan(root_entry[5], tuple(walk.steps.values()), tuple(dict.fromkeys(walk.optional)),
                            tuple(walk.missing), tuple(dict.fromkeys(walk.problems)))


def render_plan(console, plan: PrerequisitePlan) -> None:
    """The approval screen: each prerequisite's action, source and what it adds, plus this profile."""
    from rich.markup import escape

    from hermes_constants import display_hermes_home
    if plan.pending:
        console.print(f"[bold]{escape(plan.root)}[/bold] needs other plugins in this profile "
                      f"({escape(display_hermes_home())}):")
        for step in plan.pending:
            verb = "install + enable" if step.action is Action.INSTALL else "enable"
            console.print(f"  [cyan]{verb}[/cyan] [bold]{escape(step.key)}[/bold] "
                          f"[dim](required by {escape(step.required_by)})[/dim]")
            console.print(f"      source: {escape(step.source)}")
            if step.grants:
                console.print(f"      adds: {escape(step.grants)}")
    for dep_id in plan.missing:
        console.print(f"[yellow]Missing prerequisite:[/yellow] '{escape(dep_id)}' is not installed and is "
                      "not in the Hermes catalog. Install it yourself if you trust its source.")
    for dep_id in plan.optional:
        console.print(f"[dim]Optional: '{escape(dep_id)}' is not enabled; it is never enabled for you.[/dim]")


def _place_catalog_prerequisites(console, steps: tuple[Prerequisite, ...]) -> None:
    """Install each catalog prerequisite at its reviewed pin WITHOUT enabling it (the existing transactional
    catalog install: clone, scan, publish). Enablement happens later, all at once, or not at all."""
    from hermes_cli import plugins_cmd_catalog as catalog
    from hermes_cli.plugins_cmd_install import interactive_scan_decision
    for step in steps:
        entry = catalog.get_live_catalog_entry(step.key)
        if entry is None:
            raise PrerequisitesRefused(f"'{step.key}' left the Hermes catalog; nothing was enabled.")
        console.print(f"[dim]Installing prerequisite {step.key} from the Hermes catalog…[/dim]")
        try:
            catalog.install_catalog_entry(entry, force=False,
                                          scan_decision_cb=interactive_scan_decision(console, "Install"))
        except _pc().PluginOperationError as exc:
            raise PrerequisitesRefused(f"Could not install prerequisite '{step.key}': {exc}. "
                                       "Nothing was enabled.") from exc


def settle_prerequisites(console, root: str, *, interactive: bool,
                         catalog_lookup: Optional[Callable[[str], Any]] = None,
                         ask: Optional[Callable[[str], bool]] = None) -> tuple[str, ...]:
    """Keys to enable together with *root*, after the user approved them. Raises
    :class:`PrerequisitesRefused` on a cycle, substitution, size bound or a declined approval, before
    anything is enabled. Non-interactive callers keep the advisory behaviour: the plan prints and the
    root is enabled alone, because installing or enabling other code needs a person's yes."""
    ask = ask or (lambda prompt: _pc()._ask_yes(prompt))
    approved: set[str] = set()
    plan = plan_prerequisites(root, catalog_lookup=catalog_lookup)
    for _ in range(_MAX_ROUNDS):
        if plan.problems:
            raise PrerequisitesRefused(" ".join(plan.problems))
        new = [s for s in plan.pending if s.key not in approved]
        if not new:
            break
        render_plan(console, plan)
        if not interactive:
            console.print("[yellow]Prerequisites were not changed (non-interactive). Run "
                          f"`hermes plugins enable {plan.root}` in a terminal to review and apply them.[/yellow]")
            return ()
        if not ask(f"  Apply these {len(plan.pending)} prerequisite change(s) and enable '{plan.root}'? [y/N]: "):
            raise PrerequisitesRefused("Prerequisites declined; nothing was enabled.")
        approved.update(s.key for s in plan.pending)
        installs = tuple(s for s in new if s.action is Action.INSTALL)
        if not installs:
            break
        _place_catalog_prerequisites(console, installs)
        plan = plan_prerequisites(root, catalog_lookup=catalog_lookup)
    else:
        raise PrerequisitesRefused("Plugin requirements did not settle; nothing was enabled.")
    if not plan.pending:
        render_plan(console, plan)  # missing / optional notes only
    return tuple(s.key for s in plan.pending if s.action is Action.ENABLE)


def enabled_dependents(key: str) -> list[str]:
    """Enabled plugins whose installed tree requires *key* (optional requirements excluded)."""
    pc = _pc()
    entries = pc._discover_all_plugins()
    enabled, disabled = pc._get_enabled_set(), pc._get_disabled_set()
    out = []
    for entry in entries:
        if entry[5] == key or not _is_enabled(entry, entries, enabled, disabled):
            continue
        for dep in required_entries(entry[4]):
            owner = match_installed(dep["id"], entries)[0]
            if not dep.get("optional") and owner is not None and owner[5] == key:
                out.append(entry[5])
                break
    return out


def confirm_dependents(console, key: str, verb: str, *, interactive: bool,
                       ask: Optional[Callable[[str], bool]] = None) -> bool:
    """Name the enabled plugins that require *key* before it is disabled/removed; False = cancelled.
    Non-interactive callers are warned and proceed, as before."""
    dependents = enabled_dependents(key)
    if not dependents:
        return True
    console.print(f"[yellow]'{key}' is required by enabled plugin(s): {', '.join(dependents)}.[/yellow] "
                  f"{verb.capitalize()} it leaves them without it.")
    if not interactive:
        return True
    ask = ask or (lambda prompt: _pc()._ask_yes(prompt))
    if ask(f"  {verb.capitalize()} '{key}' anyway? [y/N]: "):
        return True
    console.print("[dim]Cancelled; nothing changed.[/dim]")
    return False
