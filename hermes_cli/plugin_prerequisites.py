"""Plugins a plugin requires (``requires_plugins``), resolved before it is enabled or a prerequisite goes.

The graph is read from the INSTALLED trees (the exact revision the user selected), never from catalog
metadata, so a catalog refresh cannot change what an installed plugin needs. A required id is
satisfied only by the plugin that owns that identity: its directory, its path-derived key
(``team/beta``), a bundled/entry-point name, or a catalog install record naming it. Another package
that merely declares the same manifest ``name:`` from an unreviewed source is a conflict, never a
substitute, and a missing prerequisite is fetched only from the Hermes catalog entry of that exact
name, at the pin the user approved. Whether a prerequisite is already on follows the loader's own
status rules (:func:`hermes_cli.plugins_cmd._plugin_status`). A cycle, a required plugin that cannot be
found, or a graph past :data:`MAX_PLUGINS` refuses before anything is enabled; so does a pending
prerequisite nobody approved. ``optional: true`` entries are reported, never installed or enabled.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

MAX_PLUGINS = 16  # the bound on one resolution: deeper/wider graphs are refused, not truncated
_USER_SOURCES = frozenset({"user", "git"})  # _discover_all_plugins labels for ~/.hermes/plugins


class Action(Enum):
    READY = "ready"      # installed and on, by the loader's rules
    ENABLE = "enable"    # installed, not on
    INSTALL = "install"  # not installed; the Hermes catalog has an entry of this exact name


@dataclass(frozen=True)
class Prerequisite:
    id: str
    action: Action
    key: str             # the plugin key to enable (the catalog name for INSTALL)
    source: str          # where the code comes from, as shown to the user
    grants: str          # what enabling it adds (declared capabilities / catalog capability summary)
    required_by: str
    pin: str = ""        # INSTALL: the reviewed catalog commit that will be installed, nothing else
    catalog_entry: Any = field(default=None, compare=False, repr=False)
    revision: str = ""   # ENABLE: the installed commit (git HEAD or install record), when known
    capabilities: tuple[str, ...] = ()  # ENABLE: declared capability ids; approving the plan grants them

    @property
    def token(self) -> str:
        """What the user approves for this step. The digest binds the reviewed source, revision, profile
        and permissions: if any of them changes between the question and the answer, the token no longer
        matches and the plan is asked again."""
        from hermes_constants import display_hermes_home
        seen = "\0".join((self.source, self.pin, self.revision, self.grants, ",".join(self.capabilities),
                          display_hermes_home()))
        digest = hashlib.sha256(seen.encode("utf-8")).hexdigest()[:12]
        return f"{self.action.value}:{self.key}@{self.pin or self.revision or '-'}#{digest}"


@dataclass(frozen=True)
class PrerequisitePlan:
    root: str
    steps: tuple[Prerequisite, ...] = ()   # dependencies first
    optional: tuple[str, ...] = ()          # optional prerequisites that are not active
    problems: tuple[str, ...] = ()          # refusals: cycle, substitution, missing, size bound

    @property
    def pending(self) -> tuple[Prerequisite, ...]:
        return tuple(s for s in self.steps if s.action is not Action.READY)

    @property
    def approval(self) -> str:
        """What a client echoes back to apply exactly this plan (keys + catalog pins); empty when nothing is pending."""
        return " ".join(sorted(s.token for s in self.pending))


class PrerequisitesRefused(Exception):
    """Enabling was refused before anything changed; the message says why."""


def _pc():
    from hermes_cli import plugins_cmd
    return plugins_cmd


def required_entries(plugin_dir: Any) -> list[dict[str, Any]]:
    """Normalized ``requires_plugins`` of the installed tree at *plugin_dir* (empty when unreadable)."""
    if not plugin_dir or not Path(str(plugin_dir)).is_dir():
        return []
    return manifest_requirements(_pc()._read_manifest(Path(str(plugin_dir))))  # {} when unreadable


def manifest_requirements(manifest: Any) -> list[dict[str, Any]]:
    """Normalized ``requires_plugins`` entries of a manifest mapping."""
    from hermes_cli.plugins_manifest import _dependency_entry
    raw = manifest.get("requires_plugins") if isinstance(manifest, dict) else None
    return [dep for item in (raw if isinstance(raw, list) else []) if (dep := _dependency_entry(item))]


def _catalog_name(entry: tuple) -> Optional[str]:
    from hermes_cli.plugins_cmd_catalog import catalog_install_record
    if entry[3] not in _USER_SOURCES or not entry[4]:
        return None
    return (catalog_install_record(Path(str(entry[4]))) or {}).get("catalog_name")


def _owns_identity(dep_id: str, entry: tuple) -> bool:
    """Identities nobody but Hermes or the user chose: a bundled/entry-point key, an installed plugin's
    directory or path-derived key (``team/beta`` under ``plugins/team/``), a catalog install record. A
    flat user plugin's key is its manifest ``name:``, which any package can declare, so it does not count."""
    if entry[3] not in _USER_SOURCES:
        return dep_id in {entry[5], entry[5].split("/")[-1]}
    if not entry[4]:
        return False
    return (Path(str(entry[4])).name == dep_id or ("/" in entry[5] and entry[5] == dep_id)
            or _catalog_name(entry) == dep_id)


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


@dataclass(frozen=True)
class _Status:
    """One read of the selection, judged by the loader's status rules for every discovered plugin."""
    entries: list
    enabled: frozenset
    disabled: frozenset
    active: frozenset

    @classmethod
    def read(cls) -> _Status:
        pc = _pc()
        return cls(pc._discover_all_plugins(), frozenset(pc._get_enabled_set()), frozenset(pc._get_disabled_set()),
                   frozenset(pc._category_active_names()))

    def on(self, entry: tuple) -> bool:
        from hermes_cli.plugins_cmd_listing import _entry_status
        keys = {e[5] for e in self.entries}
        return _entry_status(entry, set(self.enabled), set(self.disabled), set(self.active), keys) == "enabled"


def _installed_source(entry: tuple) -> str:
    if entry[3] not in _USER_SOURCES:
        return entry[3]
    from hermes_cli.plugins_cmd_catalog import catalog_install_record
    record = catalog_install_record(Path(str(entry[4]))) or {}
    if record.get("catalog_name"):
        return f"installed from the Hermes catalog ({record['catalog_name']} @ {str(record.get('sha') or '')[:8]})"
    revision = _installed_revision(entry)
    return f"installed from a custom (unreviewed) source{f' @ {revision[:8]}' if revision else ''}"


def _declared_capabilities(entry: tuple) -> tuple[str, ...]:
    if not entry[4] or not Path(str(entry[4])).is_dir():
        return ()
    return tuple(_pc()._declared_capabilities_from_manifest(_pc()._read_manifest(Path(str(entry[4]))), entry[0]))


def _installed_grants(caps: tuple[str, ...]) -> str:
    return f"capabilities: {', '.join(caps)}" if caps else "declares no capabilities"


def _installed_revision(entry: tuple) -> str:
    if entry[3] not in _USER_SOURCES or not entry[4]:
        return ""
    from hermes_cli.plugins_cmd_install import _installed_revision_for_consent
    return _installed_revision_for_consent(Path(str(entry[4])), entry[5])


class _Walk:
    """One depth-first resolution; collects steps in dependency order."""

    def __init__(self, status: _Status, catalog_lookup: Callable[[str], Any]):
        self.status, self.lookup = status, catalog_lookup
        self.steps: dict[str, Prerequisite] = {}
        self.optional: list[str] = []
        self.problems: list[str] = []

    def visit(self, key: str, plugin_dir: Any, path: tuple[str, ...]) -> None:
        for dep in required_entries(plugin_dir):
            if self.problems:
                return
            self._resolve(dep, key, path)

    def _resolve(self, dep: dict, parent: str, path: tuple[str, ...]) -> None:
        dep_id = dep["id"]
        owner, impostor = match_installed(dep_id, self.status.entries)
        if dep.get("optional"):
            if owner is None or not self.status.on(owner):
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
                                   _catalog_grants(entry), parent, pin=entry.sha, catalog_entry=entry))
        else:
            self.problems.append(f"'{parent}' requires '{dep_id}', which is not installed and is not in the Hermes "
                                 f"catalog. Install it yourself if you trust its source, then try again.")

    def _installed(self, dep_id: str, owner: tuple, parent: str, path: tuple[str, ...]) -> None:
        key = owner[5]
        if key == parent:
            return  # a self-dependency is ignored, as the loader does
        if key in path:
            cycle = " -> ".join((*path[path.index(key):], key))
            self.problems.append(f"Plugin requirements form a cycle ({cycle}).")
            return
        if key in self.steps:
            return
        action = Action.READY if self.status.on(owner) else Action.ENABLE
        self.visit(key, owner[4], (*path, key))
        if action is Action.READY:
            self._add(Prerequisite(dep_id, action, key, _installed_source(owner), "", parent))
            return
        caps = _declared_capabilities(owner)
        self._add(Prerequisite(dep_id, action, key, _installed_source(owner), _installed_grants(caps), parent,
                               revision=_installed_revision(owner), capabilities=caps))

    def _add(self, step: Prerequisite) -> None:
        if len(self.steps) >= MAX_PLUGINS:
            self.problems.append(f"Plugin requirements reach more than {MAX_PLUGINS} plugins.")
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
    root_entry = _pc()._find_plugin_entry(root)
    if root_entry is None:
        return PrerequisitePlan(root)
    walk = _Walk(_Status.read(), catalog_lookup or _live_catalog_entry)
    walk.visit(root_entry[5], root_entry[4], (root_entry[5],))
    problems = tuple(dict.fromkeys(walk.problems))
    return PrerequisitePlan(root_entry[5], () if problems else tuple(walk.steps.values()),
                            tuple(dict.fromkeys(walk.optional)), problems)


def refusal(plan: PrerequisitePlan) -> str:
    return " ".join(plan.problems) + " Nothing was enabled."


def plan_payload(plan: PrerequisitePlan) -> dict[str, Any]:
    """The plan as the dashboard/Desktop wire carries it (``PluginPrerequisitePlan``)."""
    from hermes_constants import display_hermes_home
    return {"root": plan.root, "profile_home": display_hermes_home(), "approval": plan.approval,
            "steps": [{"id": s.id, "action": s.action.value, "key": s.key, "source": s.source, "adds": s.grants,
                       "required_by": s.required_by, "pin": s.pin} for s in plan.pending],
            "optional": list(plan.optional), "problems": list(plan.problems)}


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
    for dep_id in plan.optional:
        console.print(f"[dim]Optional: '{escape(dep_id)}' is not enabled; it is never enabled for you.[/dim]")


def _place_catalog_prerequisites(console, steps: tuple[Prerequisite, ...]) -> None:
    """Install each catalog prerequisite at the pin the user approved WITHOUT enabling it (the existing
    transactional catalog install: clone, scan, publish), then ask the usual package-setup questions
    (Node sidecar, Python deps) an install asks. Enablement happens later, all at once, or not at all."""
    from hermes_cli import plugins_cmd_catalog as catalog
    from hermes_cli.plugins_cmd_install import _install_plugin_python_deps, interactive_scan_decision, recorded_install
    for step in steps:
        console.print(f"[dim]Installing prerequisite {step.key} from the Hermes catalog…[/dim]")
        entry = step.catalog_entry
        try:
            target, manifest, _name = recorded_install(
                lambda: catalog.install_catalog_entry(entry, force=False, inspected_sha=step.pin,
                                                      scan_decision_cb=interactive_scan_decision(console, "Install")),
                catalog_name=entry.name, identifier=entry.name)
        except _pc().PluginOperationError as exc:
            raise PrerequisitesRefused(f"Could not install prerequisite '{step.key}': {exc}. "
                                       "Nothing was enabled.") from exc
        ok, reason = _install_plugin_python_deps(manifest, target, console)
        if not ok:
            raise PrerequisitesRefused(f"Prerequisite '{step.key}' was installed but not set up ({reason}). "
                                       "Nothing was enabled.")


def settle_prerequisites(console, root: str, *, interactive: bool,
                         catalog_lookup: Optional[Callable[[str], Any]] = None,
                         ask: Optional[Callable[[str], bool]] = None, preapproved: str = "") -> tuple[str, ...]:
    """Keys to enable together with *root*, after the user approved them. Raises
    :class:`PrerequisitesRefused` on a cycle, substitution, missing requirement, size bound, a declined
    approval, or pending prerequisites with nobody to approve them (*interactive* False), all before
    anything is enabled. Placing catalog prerequisites reveals their own requirements, so the plan is
    re-read after each placement and approved again only for what is new; every placement adds a plugin,
    so :data:`MAX_PLUGINS` bounds the rounds, and the completed graph is checked before returning.
    *preapproved* is the :attr:`PrerequisitePlan.approval` of a plan the caller already showed and the user
    accepted (``plugins install``'s single "Enable now?" question): that exact plan is not asked again."""
    ask = ask or (lambda prompt: _pc()._ask_yes(prompt))
    approved: set[str] = set()
    plan = plan_prerequisites(root, catalog_lookup=catalog_lookup)
    for _ in range(MAX_PLUGINS + 1):
        if plan.problems:
            raise PrerequisitesRefused(refusal(plan))
        new = [s for s in plan.pending if s.key not in approved]
        if not new:
            break
        if preapproved and plan.approval == preapproved:
            preapproved = ""
        else:
            render_plan(console, plan)
            if not interactive:
                raise PrerequisitesRefused(f"'{plan.root}' needs the plugins above and nobody is here to approve "
                                           f"them. Run `hermes plugins enable {plan.root}` in a terminal. Nothing was "
                                           "enabled.")
            if not ask(f"  Enable '{plan.root}' with the prerequisites above? [y/N]: "):
                raise PrerequisitesRefused("Prerequisites declined; nothing was enabled.")
        approved.update(s.key for s in plan.pending)
        installs = tuple(s for s in new if s.action is Action.INSTALL)
        if not installs:
            break
        _place_catalog_prerequisites(console, installs)
        plan = plan_prerequisites(root, catalog_lookup=catalog_lookup)
    else:
        raise PrerequisitesRefused(f"Plugin requirements reach more than {MAX_PLUGINS} plugins. Nothing was enabled.")
    if not plan.pending:
        render_plan(console, plan)  # optional notes only
    return tuple(s.key for s in plan.pending if s.action is Action.ENABLE)


def enabled_dependents(key: str) -> list[str]:
    """Plugins that are on (by the loader's rules) whose installed tree requires *key* (optional excluded)."""
    status = _Status.read()
    out = []
    for entry in status.entries:
        if entry[5] == key or not status.on(entry):
            continue
        for dep in required_entries(entry[4]):
            owner = match_installed(dep["id"], status.entries)[0]
            if not dep.get("optional") and owner is not None and owner[5] == key:
                out.append(entry[5])
                break
    return out


def confirm_dependents(console, key: str, verb: str, *, interactive: bool,
                       ask: Optional[Callable[[str], bool]] = None) -> bool:
    """Name the plugins that are on and require *key* before the command *verb* (``disable``/``remove``)
    runs; False = cancelled. Without a terminal nobody can confirm, so it refuses."""
    from rich.markup import escape
    dependents = enabled_dependents(key)
    if not dependents:
        return True
    console.print(f"[yellow]'{escape(key)}' is required by enabled plugin(s): {escape(', '.join(dependents))}.[/yellow] "
                  f"If you {verb} it, they run without it.")
    if not interactive:
        console.print(f"[dim]Not changed (non-interactive). Run `hermes plugins {verb} {escape(key)}` in a terminal "
                      "to confirm, or disable the plugins above first.[/dim]")
        return False
    ask = ask or (lambda prompt: _pc()._ask_yes(prompt))
    if ask(f"  {verb.capitalize()} '{key}' anyway? [y/N]: "):
        return True
    console.print("[dim]Cancelled; nothing changed.[/dim]")
    return False


def _placed_as_approved(step: Prerequisite, pin: str) -> bool:
    """A catalog prerequisite just placed needs no second question when it landed at the pin the user
    approved and declares no capability: anything it asks for beyond that is a new execution surface."""
    from hermes_cli.plugins_cmd_catalog import catalog_install_record
    entry = _pc()._find_plugin_entry(step.key)
    if step.action is not Action.ENABLE or step.capabilities or entry is None or not entry[4]:
        return False
    return str((catalog_install_record(Path(str(entry[4]))) or {}).get("sha") or "") == pin


def _grant_approved_capabilities(steps: tuple[Prerequisite, ...]) -> None:
    """The plan the user approved listed each prerequisite's declared capabilities, and its approval token
    binds that list: approving it is the capability consent the CLI asks for one plugin at a time."""
    from hermes_cli.plugin_capabilities import pending_capabilities, record_consent
    for step in steps:
        if step.capabilities:
            record_consent(step.key, pending_capabilities(step.key, step.capabilities), step.capabilities)


def dashboard_prerequisites(root: str, approval: Optional[str]) -> tuple[tuple[str, ...], Optional[dict[str, Any]]]:
    """The Desktop/dashboard half of :func:`settle_prerequisites`: ``(keys to enable with root, None)`` or
    ``((), refusal result)``. Pending prerequisites apply only when *approval* equals the plan the client
    showed (:attr:`PrerequisitePlan.approval`), whose tokens bind each step's source, revision, profile and
    permissions; the capabilities it listed are granted. Catalog prerequisites install at exactly the
    approved pin through the same non-interactive install the catalog card uses; one that landed elsewhere
    or declares capabilities, and any requirement it revealed, comes back for approval (left installed, off)."""
    from hermes_cli.plugins_cmd_install import dashboard_install_plugin
    plan = plan_prerequisites(root)
    accepted: Optional[set[str]] = None  # tokens approved in this request, carried across placements
    for _ in range(MAX_PLUGINS + 1):
        if plan.problems:
            return (), {"ok": False, "error": refusal(plan), "prerequisites": plan_payload(plan)}
        if not plan.pending:
            return (), None
        approved = (bool(approval) and approval == plan.approval) if accepted is None else (
            {s.token for s in plan.pending} <= accepted)
        if not approved:
            return (), {"ok": False, "prerequisites_required": True, "prerequisites": plan_payload(plan),
                        "error": f"'{plan.root}' needs other plugins; review them before it is enabled."}
        installs = {s.key: s.pin for s in plan.pending if s.action is Action.INSTALL}
        if not installs:
            _grant_approved_capabilities(plan.pending)
            return tuple(s.key for s in plan.pending), None
        for key, pin in installs.items():
            placed = dashboard_install_plugin("", force=False, enable=False, catalog_name=key, inspected_sha=pin)
            if not placed.get("ok"):
                return (), {"ok": False, "error": f"Could not install prerequisite '{key}': "
                                                  f"{placed.get('error')}. Nothing was enabled."}
        accepted = {s.token for s in plan.pending if s.action is Action.ENABLE}
        plan = plan_prerequisites(root)
        accepted |= {s.token for s in plan.pending if s.key in installs and _placed_as_approved(s, installs[s.key])}
    return (), {"ok": False, "error": f"Plugin requirements reach more than {MAX_PLUGINS} plugins. Nothing was enabled."}


def activate_with_prerequisites(key: str, prerequisites: tuple[str, ...]) -> dict[str, Any]:
    """Load the approved prerequisites (dependencies first, as the loader orders them) and then *key* in this
    process and the running gateway: :func:`~hermes_cli.plugins_activation.activate_plugin_now`'s result for
    *key*, with a prerequisite's restart or missing Python packages kept (``prerequisites_restart_required``
    names which prerequisite needs the restart)."""
    from hermes_cli.plugins_activation import activate_plugin_now
    restart, missing = [], set()
    for each in prerequisites:
        outcome = activate_plugin_now(each)
        restart += [each] if outcome.get("restart_required") else []
        missing |= set((outcome.get("activation") or {}).get("missing_dependencies") or [])
    result = dict(activate_plugin_now(key))
    if not prerequisites:
        return result
    result["prerequisites_enabled"] = list(prerequisites)
    if restart:
        result.update(restart_required=True, prerequisites_restart_required=restart)
    if missing:
        activation: dict[str, Any] = dict(result.get("activation") or {"name": key, "key": key})
        activation["missing_dependencies"] = sorted(missing | set(activation.get("missing_dependencies") or []))
        result["activation"] = activation
    return result


def dashboard_dependents_refusal(key: str, verb: str, confirmed: bool) -> Optional[dict[str, Any]]:
    """The refusal a Desktop/dashboard disable or remove returns until the user confirmed the dependents."""
    dependents = [] if confirmed else enabled_dependents(key)
    if not dependents:
        return None
    return {"ok": False, "dependents": dependents, "name": key,
            "error": f"'{key}' is required by enabled plugin(s): {', '.join(dependents)}. If you {verb} it, they run "
                     "without it."}


def requirement_states(ids: list[str]) -> list[str]:
    """``id (state)`` for each required id, as the loader would find it today."""
    status = _Status.read()

    def state(dep_id: str) -> str:
        owner, impostor = match_installed(dep_id, status.entries)
        if owner is None:
            return "only a lookalike from an unreviewed source" if impostor else "not installed"
        return "enabled" if status.on(owner) else "installed, off"
    return [f"{dep_id} ({state(dep_id)})" for dep_id in ids]


def requirements_gate(name: str, target: Path, confirm: Callable[[list[str]], bool]):
    """The update preflight that compares the INSTALLED tree's required plugins with the staged
    candidate's, before publication: ``confirm(added)`` decides on plugins the new revision needs that
    the installed one did not; a no raises ``RepinConsentRequired`` with the installed revision untouched,
    so the running version keeps working."""
    from hermes_cli.plugins_cmd_catalog import RepinConsentRequired
    installed = {dep["id"] for dep in required_entries(target) if not dep.get("optional")}

    def gate(manifest: dict, _tree: Path) -> None:
        added = sorted({dep["id"] for dep in manifest_requirements(manifest) if not dep.get("optional")} - installed)
        if added and not confirm(added):
            raise RepinConsentRequired(name, "", {"requires_plugins": added})
    return gate


def confirm_new_requirements(console, name: str, *, interactive: bool,
                             ask: Optional[Callable[[str], bool]] = None) -> Callable[[list[str]], bool]:
    """The terminal half of :func:`requirements_gate`: name what the update would need and ask."""
    from rich.markup import escape

    def confirm(added: list[str]) -> bool:
        console.print(f"\n  [yellow]The update of [bold]{escape(name)}[/bold] requires plugins the installed "
                      "version does not:[/yellow]")
        for line in requirement_states(added):
            console.print(f"    {escape(line)}")
        if not interactive:
            console.print("  [yellow]Non-interactive session: update NOT applied; the installed version keeps "
                          "running. Re-run `hermes plugins update` in a terminal to review it.[/yellow]")
            return False
        console.print(f"  [dim]After updating, run `hermes plugins enable {escape(name)}` to set them up.[/dim]")
        return (ask or (lambda prompt: _pc()._ask_yes(prompt)))("  Apply this update? [y/N]: ")
    return confirm
