"""Read-only presentation: ``hermes plugins list``, ``show`` and ``compat``.

Sibling of :mod:`hermes_cli.plugins_cmd` (the facade re-exports the names other modules use and is
imported late here, never at module level).
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def _pc():
    """The facade, read at call time: tests patch ``plugins_cmd.<name>`` and sibling calls must see it."""
    from hermes_cli import plugins_cmd
    return plugins_cmd


def _filter_plugin_entries(entries: list, args: Any, enabled: set, disabled: set, keys=None) -> list:
    """Apply ``hermes plugins list`` CLI filters."""
    filtered = entries
    if getattr(args, "no_bundled", False) or getattr(args, "user", False):
        filtered = [entry for entry in filtered if entry[3] != "bundled"]
    if getattr(args, "user", False):
        filtered = [entry for entry in filtered if entry[3] != "project"]
    if getattr(args, "enabled", False):
        active = _pc()._category_active_names()
        keys = {entry[5] for entry in entries} if keys is None else keys
        filtered = [entry for entry in filtered if _entry_status(entry, enabled, disabled, active, keys) == "enabled"]
    return filtered


def _entry_status(entry: tuple, enabled: set, disabled: set, active: set, keys=None) -> str:
    """``_plugin_status`` for one ``_discover_all_plugins`` row."""
    name, _version, _description, source, dir_path, key = entry
    return _pc()._plugin_status(name, enabled, disabled, key, source=source, dir_path=dir_path, active=active,
                                keys=keys)


_STATUS_MARKUP = {"disabled": "[red]disabled[/red]", "enabled": "[green]enabled[/green]",
                  "invalid manifest": "[red]invalid manifest[/red]", "missing": "[red]missing[/red]"}


def _literal(value: object, style: str = ""):
    """Manifest metadata is text, even when it contains Rich syntax or emoji codes."""
    from rich.text import Text

    return Text().append("" if value is None else str(value), style=style)


def _json_key(key: Any) -> str:
    if key is None or isinstance(key, bool):
        return json.dumps(key)
    return str(key)


def _json_value(value: Any, active: set[int] | None = None) -> Any:
    """Normalize YAML at the output boundary; only recursive aliases are cycles."""
    if isinstance(value, (Mapping, list, tuple)):
        if active is None:
            active = set()
        if id(value) in active:
            return "<cycle>"
        active.add(id(value))
        try:
            if isinstance(value, Mapping):
                return {_json_key(k): _json_value(v, active) for k, v in value.items()}
            return [_json_value(v, active) for v in value]
        finally:
            active.remove(id(value))
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value if value is None or isinstance(value, (str, int, float)) else str(value)


def live_plugin_names(entries: list) -> set[str]:
    """Every config entry that names a plugin still here: *entries* (``_discover_all_plugins`` rows) and this
    folder's project plugins, by the loader's rule, so older names count."""
    from hermes_cli.plugin_identity import plugin_identity
    return {name for entry in (*entries, *_pc()._project_plugins()) for name in plugin_identity(entry[5], entry[0])}


def missing_installs(entries: list, records: dict) -> dict[str, dict]:
    """The install *records* whose ``plugins/<name>/`` folder is gone. Not one whose name another plugin still
    answers to: a bundled copy its deleted override hid loads."""
    plugins_dir = _pc()._plugins_dir()
    present = live_plugin_names(entries)
    return {name: record for name, record in sorted(records.items())
            if isinstance(record, dict) and record.get("source")
            and name not in present and not (plugins_dir / name).exists()}


def missing_enabled_plugins(entries: list, records: dict) -> dict[str, dict]:
    """The :func:`missing_installs` that config still turns on."""
    from hermes_cli.plugin_identity import plugin_identity, plugin_listed
    # Selecting a memory provider turns it on without adding it to plugins.enabled.
    enabled = _pc()._get_enabled_set() | _pc()._category_active_names()
    disabled = _pc()._get_disabled_set()
    return {name: record for name, record in missing_installs(entries, records).items()
            if plugin_listed(plugin_identity(name), enabled) and not plugin_listed(plugin_identity(name), disabled)}


def _missing_rows(missing: dict[str, dict]) -> list[tuple]:
    """``plugins list`` rows of :func:`missing_enabled_plugins`."""
    return [(name, "missing", "", "enabled, but its installed files are gone", record["source"], "")
            for name, record in missing.items()]


def reinstall_hint(name: str, record: dict) -> str:
    """Catalog installs by catalog name: a reinstall from the bare URL would drop their reviewed-catalog record."""
    from hermes_cli.plugins_cmd_catalog import _stored_catalog_name
    source = _stored_catalog_name(record) or record["source"]
    return f"Reinstall it: hermes plugins install {source}  Or forget it: hermes plugins remove {name}"


def _print_missing(console, missing: dict[str, dict]) -> None:
    for name, record in missing.items():
        console.print(_literal(f"✗ {name}", "red"), "is enabled but its files are gone.",
                      _literal(reinstall_hint(name, record)))


def cmd_list(args: Any | None = None) -> None:
    """List all plugins (bundled + user, and this folder's project plugins) with enabled/disabled state."""
    from hermes_cli.plugins_cmd_catalog import same_source_snapshot
    with same_source_snapshot():  # one catalog read for every pinned repo-link row
        _list(args)


def _list(args: Any | None) -> None:
    console = _pc()._console()
    entries = _pc()._discover_all_plugins()
    project = _pc()._project_plugins()
    if not entries and not project:
        console.print("[dim]No plugins installed.[/dim]")
        console.print("[dim]Install with:[/dim] hermes plugins install owner/repo")
        return

    enabled = _pc()._get_enabled_set()
    disabled = _pc()._get_disabled_set()
    keys = {entry[5] for entry in entries}
    installed = entries
    # An installed row keeps the verdict sessions give it; only a project row is judged beside this folder's others.
    project_keys = keys | {entry[5] for entry in project}
    errors = {**entries.errors, **project.errors}
    # A working project plugin that answers to a broken folder's name takes its row: name the folder instead.
    unlisted = [(directory, error) for directory, error in project.errors.items()
                if all(entry[4] != directory for entry in project)
                and not (getattr(args, "user", False) or getattr(args, "enabled", False))]
    entries = [*_filter_plugin_entries(entries, args, enabled, disabled),
               *_filter_plugin_entries(project, args, enabled, disabled, project_keys)]
    from hermes_cli import plugins_cmd_catalog as catalog
    # Source shows catalog provenance (``catalog:<tier>@<sha8>``) or a ``--ref`` pin
    # (``git pinned@<sha8>``) so a team can eyeball that everyone runs the same commit.
    try:
        pins = _pc()._read_install_metadata()
    except _pc().PluginOperationError as exc:
        # The listing is how a user diagnoses a broken install: show it without pin annotations
        # (warning on stderr so ``--json``/``--plain`` stdout stays parseable).
        print(f"Warning: {exc} (pin info hidden; install/update/remove refuse until the file is fixed)",
              file=sys.stderr)
        pins = {}
    # One kill-list resolution for the whole listing: resolving per row costs a live-catalog
    # fetch per installed plugin when the catalog host is slow or unreachable.
    removed_entries = catalog.resolved_removed_entries()
    active = _pc()._category_active_names()
    rows = []
    manifest_errors = []
    for entry in entries:
        name, version, description, source, directory, _key = entry
        status = _entry_status(entry, enabled, disabled, active, project_keys if source == "project" else keys)
        # Filter by configured activation before replacing the display label with a diagnostic.
        if status == "enabled" and source != "entrypoint" and (error := errors.get(directory)):
            status = "invalid manifest"
            manifest_errors.append((name, error))
        pin = _pc()._pin_annotation(name, pins) if source in {"user", "git"} else None
        rows.append((name, status, str(version), description, catalog.catalog_annotation(directory) or pin or source,
                     catalog.removed_annotation(name, directory, removed_entries)))
    missing = missing_enabled_plugins(installed, pins)
    rows += _missing_rows(missing)

    if getattr(args, "json", False) or getattr(args, "plain", False):
        for name, error in manifest_errors:  # stderr, so stdout stays machine-readable
            print(f"{name} is enabled but does not load: {error}", file=sys.stderr)
        for directory, error in unlisted:
            print(f"{directory} does not load: {error}", file=sys.stderr)

    if getattr(args, "json", False):
        keys = ("name", "status", "version", "description", "source", "removed")
        print(json.dumps(_json_value([dict(zip(keys, row)) for row in rows]), indent=2, allow_nan=False))
        return

    if getattr(args, "plain", False):
        for name, status, version, _description, source, _removed in rows:
            print(f"{status:16} {source:8} {version:8} {name}")
        return

    if not rows:
        console.print("[dim]No plugins matched the selected filters.[/dim]")
        return

    table = _pc()._table(
        (("Name", "bold"), ("Status", None), ("Version", "dim"), ("Description", None), ("Source", "dim")),
        title="Plugins", show_lines=False)
    # provenance class per user-installed dir (bundled entries show '-')
    from hermes_cli.plugins_provenance import plugins_provenance

    prov_classes = {
        p.name: p.klass.value for p in plugins_provenance(_pc()._plugins_dir())
    }

    removed_lines = []
    for name, status_name, version, description, source, removed in rows:
        klass = prov_classes.get(name)
        status = _STATUS_MARKUP.get(status_name, "[yellow]not enabled[/yellow]")
        label = _literal(name)
        if removed:
            label = _literal(f"{name} ✗", "red")
            removed_lines.append(_literal(f"✗ {name}", "red") + f" was removed from the plugin catalog: {removed}")
        table.add_row(label, status, _literal(version), _literal(description), _literal(source))
        # class line rides the Source column for user plugins
        if source in {"user", "git"}:
            if klass and klass != "git":
                table.add_row(
                    "", "", "", f"[dim]provenance: {klass}[/dim]", ""
                )
    console.print()
    console.print(table)
    for line in removed_lines:
        console.print(line)
    if any(entry[3] == "project" for entry in entries):
        console.print("[dim]Source project: from ./.hermes/plugins, loaded only by `hermes` commands run in this "
                      "folder, never by sessions.[/dim]")
    for name, error in manifest_errors:
        console.print(_literal(f"✗ {name}", "red"), "is enabled but does not load:", _literal(error))
    for directory, error in unlisted:
        console.print(_literal(f"✗ {directory}", "red"), "does not load:", _literal(error))
    _print_missing(console, missing)
    console.print()
    console.print("[dim]Compact view:[/dim] hermes plugins list --plain --no-bundled")
    console.print("[dim]Interactive toggle:[/dim] hermes plugins")
    console.print("[dim]Enable/disable:[/dim] hermes plugins enable/disable <name>")
    console.print("[dim]Plugins are opt-in by default — only 'enabled' plugins load.[/dim]")


def cmd_show(name: str) -> None:
    """Show details for a single plugin, including declared emits/listens."""
    console = _pc()._console()
    entries = _pc()._discover_all_plugins()
    project = _pc()._project_plugins()
    match = _pc()._find_plugin_entry(name, entries=entries) or _pc()._find_project_entry(name, entries, project)
    if match is None:
        _pc()._fail(console, _pc()._unknown_plugin_message(name, entries=entries))

    pname, version, description, source, dir_path, key = match
    manifest = _pc()._read_manifest(Path(dir_path)) if dir_path else {}
    emits = manifest.get("emits") or []
    listens = manifest.get("listens") or []
    status = _pc()._plugin_status(pname, _pc()._get_enabled_set(), _pc()._get_disabled_set(), key=key,
                                  keys={row[5] for row in (*entries, *(project if source == "project" else ()))})
    manifest_error = {**entries.errors, **project.errors}.get(dir_path, "") if source != "entrypoint" else ""
    if status == "enabled" and manifest_error:
        status = "invalid manifest"
    console.print()
    title = _literal(pname, "bold")
    if version:
        title.append(f" v{version}", style="dim")
    console.print(title)
    if description is not None and description != "":
        console.print(_literal(description))
    console.print(f"[dim]Status:[/dim] {status}")
    console.print("[dim]Source:[/dim]", _literal(source))
    console.print("[dim]Key:[/dim]", _literal(key))
    for row in project:
        if row is not match and (row[5] == key or name in (row[0], row[5])):
            console.print("[dim]Project plugin in this folder:[/dim]", _literal(f"{row[5]} ({row[4]})"))
    if manifest_error:
        console.print("[dim]Manifest error:[/dim]", _literal(manifest_error))
    if dir_path and source != "bundled":
        from hermes_cli.plugin_isolation import ISOLATION_HOST, isolation_mode
        from hermes_cli.plugin_isolation_audit import audit_plugin_dir
        audit = audit_plugin_dir(Path(dir_path), manifest)
        runs_in = ("plugin host" if isolation_mode() == ISOLATION_HOST and audit.host_ready
                   else "refused (plugins.isolation: host)" if isolation_mode() == ISOLATION_HOST
                   else "Hermes process")
        console.print(f"[dim]Runs in:[/dim] {runs_in}", _literal(f"— {audit.summary()}", "dim"))
    from hermes_cli.plugin_provider_requests import requires_auth_notice
    if notice := requires_auth_notice(manifest):
        console.print("[dim]Sign-in:[/dim]", _literal(notice))
    for label, events in (("Emits", emits), ("Listens", listens)):
        values = ", ".join(map(str, events)) if isinstance(events, list) else events
        console.print(f"[dim]{label}:[/dim]", _literal(values) if events else "[dim](none)[/dim]")
    from hermes_cli.plugins_settings.cli import collect_fields
    if source != "project" and dir_path and (fields := collect_fields(key, Path(dir_path), manifest)):
        console.print(f"[dim]Settings:[/dim] {len(fields)} — edit with", _literal(f"hermes plugins config {pname}", "bold"))
    console.print()
