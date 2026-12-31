"""``hermes plugins update`` plus the provenance verbs around it: ``adopt``, ``trust-update-url`` and the
read-only ``check-updates``; the dashboard update path shares the same pull/re-clone core.

Sibling of :mod:`hermes_cli.plugins_cmd` (the facade re-exports the names other modules use and is
imported late here, never at module level).
"""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from agent.redaction.url_display import mask_url_credentials, reusable_source
from hermes_cli.plugin_catalog import refresh_catalog_once

if TYPE_CHECKING:
    from hermes_cli.plugins_transaction import ReviewGate, UpdateReview


def _pc():
    """The facade, read at call time: tests patch ``plugins_cmd.<name>`` and sibling calls must see it."""
    from hermes_cli import plugins_cmd
    return plugins_cmd


def _pull_plugin_update(target: Path, pinned_msg, not_git_msg, before_pull=None, *, interactive: bool = False,
                        force: bool = False, scan_decision_cb=None, surface_gate=None,
                        review: ReviewGate | None = None) -> str:
    """Shared ``update`` core: refuse pinned checkouts, ``git pull`` (or re-install from the
    recorded source when the tree carries no ``.git`` — subdirectory installs), record the new
    revision. Returns the pull output; raises :class:`PluginOperationError` on any refusal.
    *pinned_msg(install_record)* / *not_git_msg()* build the caller-specific error text. Both paths
    scan the candidate tree the same way: *force* or a truthy *scan_decision_cb* accepts a caution
    verdict, nothing accepts a dangerous one. *surface_gate(manifest, tree)* may refuse the candidate
    before publication (unattended updates: :func:`~hermes_cli.plugins_auto_update.unattended_gate`).
    *review* settles the Python and activation questions for a client with no terminal."""
    metadata = _pc()._read_install_metadata()
    install_record = metadata.get(target.name, {})
    if install_record.get("pinned") is True:
        raise _pc().PluginOperationError(pinned_msg(install_record))
    # A URL install whose name/repo later landed on the kill list must not keep pulling or
    # re-cloning new code, including subdirectory installs that carry no local .git directory.
    from hermes_cli import plugins_cmd_catalog as catalog
    catalog.refuse_if_installed_removed(target.name, target)
    if not (target / ".git").exists():
        source = install_record.get("source")
        if not isinstance(source, str) or not source:
            raise _pc().PluginOperationError(not_git_msg())
        if before_pull is not None:
            before_pull()
        return _reclone_plugin_update(target, source, install_record.get("revision"), interactive=interactive,
                                      force=force, scan_decision_cb=scan_decision_cb, surface_gate=surface_gate,
                                      review=review, allow_removed=install_record.get("allow_removed") is True)
    if before_pull is not None:
        before_pull()
    from hermes_cli.plugins_transaction import update_plugin

    return update_plugin(target, interactive=interactive, force=force, scan_decision_cb=scan_decision_cb,
                         review=review, **({"surface_gate": surface_gate} if surface_gate else {}))


def _disclosing_gate(target: Path, added: list[str]):
    """The surface gate of a NAMED custom-Git update: the user chose this source and named the plugin, so
    a widened candidate still applies (a6efd813), but what it adds (hooks, tools, MCP launch lines,
    required env names, ...) is collected into *added* for the caller to report instead of going live
    unmentioned. Catalog re-pins and unattended updates keep their refusing gates."""
    from hermes_cli.plugins_cmd_catalog import plugin_surface, surface_delta, surface_delta_lines
    installed = plugin_surface(_pc()._read_manifest(target), target)

    def gate(manifest: dict, tree: Path) -> None:
        added.extend(f"This update adds {line}" for line in surface_delta_lines(
            surface_delta(installed, plugin_surface(manifest, tree))))
    return gate


def _reclone_plugin_update(target: Path, source: str, previous_revision: object, *, interactive: bool = False,
                           force: bool = False, scan_decision_cb=None, surface_gate=None,
                           review: ReviewGate | None = None, allow_removed: bool = False) -> str:
    """Update a subdirectory install by re-cloning its source and atomically replacing the tree.

    These installs carry no local ``.git``, so the staged replacement also carries user-owned
    config/data from *target* before publication instead of silently deleting it (#122006).
    Replacing the tree needs the install core's ``force``; accepting a caution scan is a separate
    decision (*force* / *scan_decision_cb*), the same as the git-pull path. *allow_removed* is the
    install record's saved ``--allow-removed`` exemption; the core re-records it on publication.
    A re-clone that would turn the installed plugin on asks as a pull does (*interactive*, or *review*,
    which also answers the install core's Python question right before publication, and asks
    about changed packaging).
    """
    from hermes_cli.plugins_cmd_catalog import RepinConsentRequired, _carry_user_files
    from hermes_cli.plugins_transaction import (
        _refresh_declared_dependencies, consent_turning_on, refresh_recloned_dependencies)
    review = None if review is None else replace(review, review_packaging=True)
    candidate = ""

    def _before_swap(manifest, tree):
        nonlocal candidate
        candidate = _pc()._git_head_revision(tree, _pc()._resolve_git_executable())
        if surface_gate is not None:
            surface_gate(manifest, tree)
        # The install core (which has parsed *source* by now) publishes under this name; a different one
        # would be a new plugin, as on git pull.
        git_url, subdir = _pc()._resolve_git_url(source)
        default_name = subdir.rstrip("/").rsplit("/", 1)[-1] if subdir else _pc()._repo_name_from_url(git_url)
        if str(manifest.get("name") or default_name) != target.name:
            raise _pc().PluginOperationError("The updated plugin changed its installed name; reinstall it explicitly.")
        if review is None:
            consent_turning_on(target, tree, manifest, interactive=interactive)
        return _carry_user_files(target, tree, None)

    def _prepare_update(manifest, tree) -> bool:
        if review is None:
            return refresh_recloned_dependencies(target, tree, manifest, interactive=interactive)
        return _refresh_declared_dependencies(target, tree, manifest, interactive=False,
                                              settle=lambda final: review.settle(
                                                  candidate, manifest, tree, final=final))

    def _accepted_for_candidate(_result) -> bool:  # known only once the source is cloned
        return force and review is not None and review.covers(candidate)

    try:
        new_target, _manifest, _name = _pc()._install_plugin_core(
            source,
            force=True,
            accept_caution=force and review is None,
            scan_decision_cb=scan_decision_cb if review is None else _accepted_for_candidate,
            allow_removed=allow_removed,
            before_swap=_before_swap,
            prepare_update=_prepare_update,
        )
    except _pc().PluginScanBlocked as exc:
        exc.revision = candidate
        raise
    except _pc().PluginOperationError as exc:
        if isinstance(exc.__cause__, RepinConsentRequired):  # the core wraps whatever publication raises
            raise exc.__cause__
        raise
    revision = str(_pc()._read_install_metadata().get(new_target.name, {}).get("revision") or "")
    previous = previous_revision if isinstance(previous_revision, str) else ""
    if revision and revision == previous:
        return "Already up to date."
    return f"Re-installed from {mask_url_credentials(source)}: {previous[:8]}..{revision[:8]}"


def update_one(name: str, target: Path, console, *, interactive: bool = True, force: bool = False,
               unattended: bool = False) -> bool:
    """:func:`_update_one_locked` under the plugin's one-updater lock (a terminal update, the gateway's
    auto-apply and a Desktop click never pull the same plugin at once; the loser changes nothing).
    *unattended* (the auto-apply tick) applies :func:`~hermes_cli.plugins_auto_update.unattended_gate`
    inside the lock: a hold recorded during the check, or a Git update that widens the plugin, refuses."""
    from hermes_cli.plugins_auto_update import plugin_update_lock, unattended_gate
    with plugin_update_lock(target):
        gate = unattended_gate(name, target) if unattended else None
        return _update_one_locked(name, target, console, interactive=interactive, force=force, surface_gate=gate)


def _update_one_locked(name: str, target: Path, console, *, interactive: bool = True, force: bool = False,
                       surface_gate=None) -> bool:
    """Update one installed plugin, printing progress and consent prompts; True when it moved.

    Every update is scanned. A caution verdict on a git update asks ``Update anyway? [y/N]`` when
    *interactive*; *force* (``--force``) accepts it without asking. A dangerous verdict always blocks.
    Refusals raise :class:`~hermes_cli.plugins_cmd_catalog.RepinConsentRequired` or
    ``PluginOperationError`` with nothing changed; :func:`cmd_update` turns them into exit 1 and
    ``hermes plugins update`` with no name records them per plugin and moves on.
    """
    from rich.markup import escape
    from hermes_cli import plugins_cmd_catalog as catalog
    from hermes_cli.plugins_cmd_install import interactive_scan_decision, updated_node_deps_warning
    sidecar = catalog.catalog_install_record(target, linked=True)
    if sidecar:  # catalog installs re-pin to the reviewed SHA — never `git pull`
        return catalog.cmd_update_catalog(name, target, sidecar, console, interactive=interactive)
    added: list[str] = []
    surface_gate = surface_gate or _disclosing_gate(target, added)
    output = _pull_plugin_update(
        target,
        lambda rec: (
            f"Plugin '{name}' is pinned to {rec.get('revision')}. To move it, run "
            f"`hermes plugins install {escape(reusable_source(str(rec.get('source', '<source>'))))} --force "
            "--ref <40-character commit SHA>`."),
        lambda: f"Plugin '{name}' was not installed from git (no .git directory). Cannot update.",
        before_pull=lambda: console.print(f"[dim]Updating {name}...[/dim]"),
        interactive=interactive,
        force=force,
        scan_decision_cb=interactive_scan_decision(console, "Update") if interactive else None,
        surface_gate=surface_gate)
    _post_pull_housekeeping(target, console)

    # Update-time re-consent (#64228): if the new version declares
    # capabilities the granted set lacks, surface the diff and require
    # re-consent for the additions. The stored consent hash detects a
    # changed declaration; additions stay ungranted until the user says yes
    # (non-interactive updates leave them ungranted — fail closed).
    updated_manifest = _pc()._read_manifest(target)
    plugin_id = updated_manifest.get("name") or target.name
    declared_caps = _pc()._declared_capabilities_from_manifest(updated_manifest, plugin_id)
    if declared_caps:
        from hermes_cli.plugin_capabilities import declared_set_changed, pending_capabilities
        if pending_capabilities(plugin_id, declared_caps) or declared_set_changed(plugin_id, declared_caps):
            if interactive:
                _pc()._run_capability_consent(console, plugin_id, declared_caps, context="update")
            else:
                console.print(f"[yellow]Plugin {plugin_id} has new capabilities; review them with `hermes plugins capabilities {plugin_id}`.[/yellow]")

    out = output.strip()
    if "Already up to date" in out:
        console.print(f"[green]✓[/green] Plugin [bold]{name}[/bold] is already up to date.")
        return False
    console.print(f"[green]✓[/green] Plugin [bold]{name}[/bold] updated.")
    console.print(f"[dim]{out}[/dim]")
    if waiting := updated_node_deps_warning(target):
        added.append(waiting)
    for line in added:
        console.print(f"[yellow]⚠ {escape(line)}[/yellow]")
    return True


@refresh_catalog_once()
def cmd_update(name: str, *, interactive: bool = True, force: bool = False) -> None:
    """``hermes plugins update <name> [--force]``: :func:`update_one`, exit 1 on a refusal."""
    from rich.markup import escape

    from hermes_cli.plugins_cmd_catalog import RepinConsentRequired
    console = _pc()._console()
    target = _pc()._require_installed_plugin(name, _pc()._plugins_dir(), console)
    try:
        if update_one(name, target, console, interactive=interactive, force=force):
            # Like install/enable: load it in the running gateway and say what is live (#153300).
            from hermes_cli.plugins_activation import report_activation
            report_activation(console, target.name)
    except RepinConsentRequired as exc:
        _pc()._fail(console, f"[yellow]Update of {name} not applied:[/yellow] {exc}")
    except _pc().PluginScanBlocked as exc:
        # The report quotes plugin and catalog text (findings, a reviewed reason): never parsed as markup.
        _pc()._fail(console, f"[red]Blocked:[/red] {exc.as_markup()}", emoji=False)
    except _pc().PluginOperationError as exc:
        _pc()._fail(console, f"[red]Error:[/red] {escape(str(exc))}")


def _post_pull_housekeeping(target: Path, console) -> None:
    """After publication: drop stale bytecode and copy any new example files."""
    # Same stale-bytecode class as the main checkout (#6207/#60242): the pull just changed .py files under
    # this plugin dir, so drop any __pycache__ compiled from the previous revision.
    _clear_plugin_bytecode(target)
    _pc()._copy_example_files(target, console)


def cmd_adopt(name: str) -> None:
    """Adopt a self-cloned plugin dir into the provenance sidecar.

    Reads the dir's git origin URL, validates it, writes the sidecar row
    — from then on a normal git install (check-updates + update). The
    ONLY mutation path for self-cloned dirs (settled: explicit verbs).
    """
    from rich.console import Console

    console = Console()
    plugins_dir = _pc()._plugins_dir()
    target = _pc()._require_installed_plugin(name, plugins_dir, console)

    from hermes_cli.plugins_provenance import ProvenanceClass, plugins_provenance

    prov = next((p for p in plugins_provenance(plugins_dir) if p.name == target.name), None)
    if prov is None:
        console.print(f"[red]Error:[/red] Plugin '{name}' not classifiable.")
        sys.exit(1)
    if prov.klass is not ProvenanceClass.SELF_CLONED:
        console.print(
            f"[red]Error:[/red] Plugin '{name}' is {prov.klass.value}, not "
            "self-cloned — there is nothing to adopt."
        )
        sys.exit(1)
    if not prov.origin_url:
        console.print(
            f"[red]Error:[/red] Plugin '{name}' has no readable git origin "
            "remote. Add one (git remote add origin <url>) and retry."
        )
        sys.exit(1)

    try:
        _pc()._resolve_git_url(prov.origin_url)
    except ValueError as e:
        console.print(f"[red]Error:[/red] The dir's origin url is not installable: {e}")
        sys.exit(1)

    metadata = _pc()._read_install_metadata()
    if target.name in metadata:
        console.print(f"[red]Error:[/red] Plugin '{name}' already has a provenance row.")
        sys.exit(1)

    git_exe = _pc()._resolve_git_executable()
    revision = _pc()._git_head_revision(target, git_exe) if git_exe else ""
    metadata[target.name] = {
        "pinned": False,
        "revision": revision,
        "source": _pc()._canonical_source(prov.origin_url, None),
    }
    _pc()._write_install_metadata(metadata)
    console.print(
        f"[green]✓[/green] Adopted [bold]{name}[/bold] "
        f"(source: {mask_url_credentials(prov.origin_url)}, revision: {revision[:12] or 'unknown'}). "
        "It is now a tracked git install."
    )


def cmd_trust_update_url(name: str) -> None:
    """The ONLY path that moves a saved update_url tag.

    A needs-fixing mismatch (manifest update_url vs the saved tag) is
    resolved here: confirms the manifest's url into the sidecar row,
    prints old → new. Refuses when there is nothing to trust.
    """
    from rich.console import Console

    console = Console()
    plugins_dir = _pc()._plugins_dir()
    target = _pc()._require_installed_plugin(name, plugins_dir, console)

    from hermes_cli.plugins_provenance import read_sidecar_rows

    rows = read_sidecar_rows(plugins_dir)
    row = rows.get(target.name)
    if not isinstance(row, dict):
        console.print(
            f"[red]Error:[/red] Plugin '{name}' has no provenance row — "
            "nothing to trust. Reinstall it instead."
        )
        sys.exit(1)

    saved = row.get("update_url") or None
    manifest = _pc()._read_manifest(target)
    claimed = (manifest or {}).get("update_url") or None
    if claimed == saved:
        console.print(
            f"[yellow]Nothing to trust:[/yellow] '{name}' has no "
            "update_url mismatch."
        )
        return
    if claimed is not None:
        from hermes_cli.plugins_updates import https_update_url
        try:
            claimed = https_update_url(claimed)
        except ValueError as exc:
            console.print(f"[red]Error:[/red] Plugin '{name}' {exc}. Not trusted.")
            sys.exit(1)

    row["update_url"] = claimed
    rows[target.name] = row
    _pc()._write_install_metadata(rows)
    console.print(
        f"[green]✓[/green] Trusted [bold]{name}[/bold] update_url:\n"
        f"  old: {saved or '(none)'}\n"
        f"  new: {claimed or '(none)'}"
    )


@refresh_catalog_once()
def cmd_check_updates(args: Any | None = None) -> None:
    """Read-only: is any installed plugin outdated? NEVER mutates."""
    from rich.console import Console
    from rich.markup import escape
    from rich.table import Table

    console = Console()
    plugins_dir = _pc()._plugins_dir()

    from hermes_cli.plugins_updates import held_for_newer_hermes, run_checks

    from hermes_cli.plugins_cadence import record_check_results, snapshot_installs

    checked_installs = snapshot_installs(plugins_dir)
    results = run_checks(plugins_dir)
    record_check_results(results, checked_installs)

    if getattr(args, "json", False):
        print(json.dumps([r.to_json() for r in results], indent=2))
        return

    table = Table(title="Plugin updates", show_lines=False)
    table.add_column("Name", style="bold")
    table.add_column("Class", style="dim")
    table.add_column("Current")
    table.add_column("Latest")
    table.add_column("Status")
    for r in results:
        if r.needs_fixing:
            status = f"[red]needs fixing[/red]\n[dim]{r.needs_fixing}[/dim]"
        elif r.update_available is True and (held := held_for_newer_hermes(r)):
            status = f"[yellow]update available after updating Hermes[/yellow]\n[dim]{held}[/dim]"
        elif r.update_available is True:
            status = "[green]update available[/green]"
        elif r.update_available is False:
            status = "[dim]up to date[/dim]"
        else:
            status = f"[yellow]unknown[/yellow]\n[dim]{escape(r.reason or '')}[/dim]"
        table.add_row(
            r.name, r.klass, (r.current or "-")[:12], r.latest or "-", status
        )
    console.print()
    console.print(table)
    console.print()
    console.print("[dim]Check-only. Apply with: hermes plugins update <name>, or "
                  "hermes plugins update to update them all[/dim]")


@refresh_catalog_once()
def dashboard_update_user_plugin(name: str, *, accept_capabilities: bool = False, force: bool = False,
                                 unattended: bool = False,
                                 update_approval: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The one non-interactive update for the dashboard and Desktop: ``git pull`` inside
    ``~/.hermes/plugins/<name>``; catalog installs re-pin instead. Nothing changes on a refusal:
    an update that widens a catalog plugin, installs new Python packages or turns the plugin on returns
    ``{"ok": False, "consent_required": True, "update_review": {...}, "delta": {...}}``; retry with that
    review as *update_approval*, which applies only while the candidate still equals it (a moved pin or
    branch comes back as a new review). *accept_capabilities* alone, all an older client can send, accepts
    a catalog pin's wider surface and never Python packages or an activation. A git update the security
    scan blocks returns ``{"ok": False, "scan_blocked": True, "scan_verdict", "scan_findings", "sha"}``
    (retry a caution verdict with *force* after the user saw the findings, plus an *update_approval* of
    that ``sha`` to hold it to the commit they saw; a dangerous verdict never updates). *unattended*
    (Update all) applies :func:`~hermes_cli.plugins_auto_update.unattended_gate` inside the lock: a hold
    recorded after the check returns ``{"ok": False, "held": True}``, a widening Git update
    ``consent_required``."""
    from hermes_cli.plugins_auto_update import HeldWithRef, plugin_update_lock, unattended_gate
    target = _pc()._user_installed_plugin_dir(name)
    if target is None:
        return {"ok": False, "error": f"Plugin '{name}' was not found under {_pc()._plugins_dir()}."}
    from hermes_cli.plugins_transaction import UpdateReview
    try:
        approval = None if update_approval is None else UpdateReview.from_wire(update_approval)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    try:
        with plugin_update_lock(target):
            try:
                gate = unattended_gate(name, target) if unattended else None
            except HeldWithRef as exc:
                return {"ok": False, "held": True, "error": str(exc), "name": name}
            return _dashboard_update_locked(name, target, accept_capabilities=accept_capabilities, force=force,
                                            approval=approval, surface_gate=gate)
    except _pc().PluginOperationError as exc:  # the lock is busy: another updater owns this plugin
        return {"ok": False, "error": str(exc)}


def _dashboard_update_locked(name: str, target: Path, *, accept_capabilities: bool, force: bool,
                             approval: UpdateReview | None = None, surface_gate=None) -> dict[str, Any]:
    from hermes_cli import plugins_cmd_catalog as catalog
    from hermes_cli.plugins_activation import activate_plugin_now
    from hermes_cli.plugins_cmd_install import scan_blocked_result, updated_node_deps_warning
    from hermes_cli.plugins_transaction import ReviewGate
    # A bare accept_capabilities is an older client's yes to the surface it was shown: it keeps the
    # terminal-only refusals instead of getting a second review it cannot answer.
    review = None if accept_capabilities and approval is None else ReviewGate(target.name, target.resolve(), approval)
    sidecar = catalog.catalog_install_record(target, linked=True)
    try:
        if sidecar:
            result = catalog.repin_catalog_plugin(
                target, sidecar, consent_cb=(lambda _delta: True) if review is None else None, review=review)
            warnings = list(result.warnings)
            new_target = target.parent / result.installed_name
            deps = _pc()._python_dependency_summary(new_target, warnings) if result.changed else []
            activated = activate_plugin_now(result.installed_name) if result.changed else {}
            return {"ok": True, "name": result.installed_name, "sha": result.sha, "unchanged": not result.changed,
                    "python_dependencies": deps, "warnings": warnings, **activated}
        added: list[str] = []
        surface_gate = surface_gate or _disclosing_gate(target, added)
        msg = _pull_plugin_update(
            target,
            lambda rec: (
                f"Plugin '{name}' is pinned to {rec.get('revision')}; "
                f"run `hermes plugins install {reusable_source(str(rec.get('source', '<source>')))} --force "
                "--ref <40-character commit SHA>` to move it."),
            lambda: f"Plugin '{name}' is not a git checkout; cannot pull updates.",
            force=force, surface_gate=surface_gate, review=review)
    except catalog.RepinConsentRequired as exc:
        return exc.to_result()
    except _pc().PluginScanBlocked as exc:
        return {**scan_blocked_result(exc), "name": name}
    except _pc().PluginOperationError as exc:
        return {"ok": False, "error": str(exc)}
    _post_pull_housekeeping(target, _pc()._console())
    unchanged = "Already up to date" in msg
    if not unchanged and (waiting := updated_node_deps_warning(target)):
        added.append(waiting)
    activated = {} if unchanged else activate_plugin_now(target.name)
    return {"ok": True, "name": name, "output": msg, "unchanged": unchanged, "warnings": added, **activated}


def _clear_plugin_bytecode(target: Path) -> int:
    """Remove ``__pycache__`` dirs under a just-updated plugin checkout. Plugin dirs sit outside
    the repo, so the launch-time bytecode sweep never covers them and stale bytecode after a pull
    can ImportError in the next process. Never raises.

    See #60242, #6207.
    """
    removed = 0
    try:
        for cache_dir in target.rglob("__pycache__"):
            if cache_dir.is_dir():
                shutil.rmtree(cache_dir, ignore_errors=True)
                removed += 0 if cache_dir.exists() else 1
    except OSError:
        pass
    return removed
