"""``hermes plugins import``: install a portable Agent Plugins v1 package from a ``.zip`` archive.

The archive is unpacked into a private staging directory without running anything, bounded in
member count and bytes (counted while reading, never trusted from the header), refusing escaping
paths, links, special files and encrypted members. The staged package is translated exactly as the
loader would translate it; every skill and MCP server is reported as included or skipped. Skipped
components are removed from the staged tree, so what installs is only what the report showed, and
a partial install needs its own consent. The security scan and the dependency consent of a Git
install then run on that final tree, whose digest is re-checked right before publication.
"""

from __future__ import annotations

import json
import shutil
import stat
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from hermes_cli.archive_safe import normalize_archive_parts

MAX_ARCHIVE_BYTES = 50 * 1024 * 1024
MAX_MEMBERS = 2000
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_TOTAL_BYTES = 100 * 1024 * 1024
_FOREIGN_MANIFESTS = (".claude-plugin/plugin.json", ".codex-plugin/plugin.json")
_IGNORED_TOP = frozenset({"__MACOSX"})
_DECLINED = "Import declined. Nothing was installed."


@dataclass(frozen=True)
class ArchiveComponent:
    kind: str  # "skill" | "mcp server"
    name: str
    included: bool
    reason: str = ""


@dataclass(frozen=True)
class ArchiveReport:
    name: str
    version: str
    components: tuple[ArchiveComponent, ...]
    notes: tuple[str, ...]
    digest: str

    @property
    def skipped(self) -> tuple[ArchiveComponent, ...]:
        return tuple(c for c in self.components if not c.included)


def _refuse(message: str, failure_class: str = "invalid_source"):
    from hermes_cli.plugins_cmd import PluginOperationError
    return PluginOperationError(message, failure_class=failure_class)


def _member_is_link_or_special(info: zipfile.ZipInfo) -> bool:
    kind = stat.S_IFMT(info.external_attr >> 16)  # 0 = no type recorded (DOS-made archives): a file
    return kind not in (0, stat.S_IFREG, stat.S_IFDIR)


def stage_archive(archive: Path, staging: Path) -> None:
    """Unpack *archive* into the empty directory *staging*; raises PluginOperationError on any refusal."""
    try:
        if archive.stat().st_size > MAX_ARCHIVE_BYTES:
            raise _refuse(f"Archive is larger than {MAX_ARCHIVE_BYTES // (1024 * 1024)} MiB.")
        bundle = zipfile.ZipFile(archive)
    except (OSError, zipfile.BadZipFile) as exc:
        raise _refuse(f"Not a readable .zip archive: {exc}") from exc
    total, seen = 0, set()
    with bundle:
        members = bundle.infolist()
        if len(members) > MAX_MEMBERS:
            raise _refuse(f"Archive has {len(members)} entries; the limit is {MAX_MEMBERS}.")
        for info in members:
            try:
                parts = normalize_archive_parts(info.filename)
            except ValueError as exc:
                raise _refuse(f"Archive entry escapes the package: {info.filename!r}") from exc
            if parts[0] in _IGNORED_TOP:
                continue
            if info.flag_bits & 0x1:
                raise _refuse(f"Archive entry is encrypted: {info.filename!r}")
            if _member_is_link_or_special(info):
                raise _refuse(f"Archive entry is a link or special file: {info.filename!r}")
            key = "/".join(parts).casefold()
            if key in seen:
                raise _refuse(f"Archive has a duplicate entry: {info.filename!r}")
            seen.add(key)
            target = staging.joinpath(*parts)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            written = 0
            with bundle.open(info) as src, open(target, "xb") as dst:
                while chunk := src.read(64 * 1024):
                    written += len(chunk)
                    total += len(chunk)
                    if written > MAX_FILE_BYTES:
                        raise _refuse(f"Archive entry {info.filename!r} unpacks to more than "
                                      f"{MAX_FILE_BYTES // (1024 * 1024)} MiB.")
                    if total > MAX_TOTAL_BYTES:
                        raise _refuse(f"Archive unpacks to more than {MAX_TOTAL_BYTES // (1024 * 1024)} MiB.")
                    dst.write(chunk)
            target.chmod(0o755 if (info.external_attr >> 16) & 0o100 else 0o644)


def locate_package_root(staging: Path) -> Path:
    """The one directory holding ``plugin.json``: the archive root or its single wrapper directory."""
    from hermes_cli.plugins_cmd import _native_manifest_file
    top = [p for p in staging.iterdir() if p.name not in _IGNORED_TOP and not p.name.startswith(".")]
    candidates = [staging] if (staging / "plugin.json").is_file() else []
    candidates += [p for p in top if p.is_dir() and (p / "plugin.json").is_file()]
    if len(candidates) > 1:
        names = ", ".join(sorted(str(c.relative_to(staging) / "plugin.json") for c in candidates))
        raise _refuse(f"Archive is ambiguous: it holds more than one plugin manifest ({names}).",
                      "manifest_invalid")
    if not candidates:
        for base in [staging, *(p for p in top if p.is_dir())]:
            for foreign in _FOREIGN_MANIFESTS:
                if (base / foreign).is_file():
                    raise _refuse(f"Archive uses the {foreign.split('/')[0]} layout, which Hermes does not import. "
                                  "Repackage it as an Agent Plugins v1 package (plugin.json at the root).",
                                  "manifest_invalid")
        raise _refuse("Archive has no plugin.json at its root or in a single top-level folder.", "manifest_invalid")
    root = candidates[0]
    if _native_manifest_file(root) is not None or (root / "__init__.py").exists():
        raise _refuse("Archive holds a native Hermes plugin (plugin.yaml or __init__.py). Only portable "
                      "packages import from archives; install native plugins from their Git repository.",
                      "manifest_invalid")
    return root


def _preview(root: Path):
    from hermes_cli.agent_plugins import AgentPluginError, load_agent_plugin
    try:
        return load_agent_plugin(root, root.parent / ".preview-data", create_data=False)
    except (AgentPluginError, OSError) as exc:
        raise _refuse(f"plugin.json is not a valid Agent Plugins v1 manifest: {exc}", "manifest_invalid") from exc


def _declared_servers(root: Path) -> list[str]:
    try:
        servers = json.loads((root / "mcp.json").read_text(encoding="utf-8-sig")).get("mcpServers")
    except (OSError, ValueError, AttributeError):
        return []
    return [str(name) for name in servers] if isinstance(servers, dict) else []


def _components(root: Path, package) -> list[ArchiveComponent]:
    reasons = {d.scope: d.message for d in package.diagnostics}
    included = {s.name for s in package.skills}
    skills_dir = root / "skills"
    skill_dirs = sorted(p.name for p in skills_dir.iterdir() if (p / "SKILL.md").exists()) if skills_dir.is_dir() else []
    found = [ArchiveComponent("skill", name, name in included, reasons.get(f"skill:{name}", ""))
             for name in skill_dirs]
    file_reason = reasons.get("mcp", "")
    declared = _declared_servers(root)
    found += [ArchiveComponent("mcp server", name, name in package.mcp_servers,
                               reasons.get(f"mcp:{name}", file_reason))
              for name in declared]
    if file_reason and not declared:
        found.append(ArchiveComponent("mcp server", "mcp.json", False, file_reason))
    return found


def _prune(root: Path, components: list[ArchiveComponent]) -> None:
    """Drop every skipped component so the installed tree holds only what the report includes."""
    for c in components:
        if c.kind == "skill" and not c.included:
            shutil.rmtree(root / "skills" / c.name)
    mcp_path = root / "mcp.json"
    servers = [c for c in components if c.kind == "mcp server"]
    if not mcp_path.exists() or (servers and all(c.included for c in servers)):
        return
    keep = {c.name for c in servers if c.included}
    if not keep:
        mcp_path.unlink(missing_ok=True)
        return
    config = json.loads(mcp_path.read_text(encoding="utf-8-sig"))
    config["mcpServers"] = {k: v for k, v in config["mcpServers"].items() if k in keep}
    mcp_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def prepare_archive(archive: Path, staging: Path) -> tuple[Path, ArchiveReport]:
    """Stage, translate, report and prune; returns the package root and its report (with digest)."""
    from pm.store import tree_digest
    stage_archive(archive, staging)
    root = locate_package_root(staging)
    package = _preview(root)
    components = _components(root, package)
    _prune(root, components)
    final = _preview(root)  # the pruned tree must translate with nothing left to skip
    if len(final.skills) + len(final.mcp_servers) != sum(c.included for c in components):
        raise _refuse("Archive components changed while pruning; nothing was installed.", "manifest_invalid")
    notes = tuple(f"{d.scope}: {d.message}" for d in package.diagnostics
                  if not d.scope.startswith(("skill:", "mcp")))
    return root, ArchiveReport(final.name, final.version, tuple(components), notes, tree_digest(root))


def import_archive(archive: Path, *, confirm: Callable[[ArchiveReport], bool], force: bool = False,
                   scan_decision_cb=None, expected_digest: Optional[str] = None,
                   assume_deps_consent: bool = False) -> tuple[Path, ArchiveReport]:
    """Install *archive* disabled. *confirm(report)* is asked after the report and before the scan;
    False aborts with nothing installed. *expected_digest* binds a previewed report to these bytes."""
    from hermes_cli import plugins_cmd as pc
    from hermes_cli.plugins_cmd_catalog import raise_if_removed
    from hermes_cli.plugins_transaction import publish_plugin
    from pm.store import tree_digest

    plugins_dir = pc._plugins_dir()
    with tempfile.TemporaryDirectory(prefix=".install-", dir=plugins_dir) as tmp:
        staging = Path(tmp) / "archive"
        staging.mkdir()
        root, report = prepare_archive(Path(archive), staging)
        if expected_digest is not None and expected_digest != report.digest:
            raise _refuse(f"Archive digest {report.digest[:16]} does not match the reviewed {expected_digest[:16]}.")
        if not confirm(report):
            from hermes_cli.plugins_cmd import PluginOperationError
            raise PluginOperationError(_DECLINED)
        raise_if_removed(report.name)
        try:
            target = pc._sanitize_plugin_name(report.name, plugins_dir)
        except ValueError as exc:
            raise _refuse(str(exc), "manifest_invalid") from exc
        if target.exists() or target.is_symlink():
            raise _refuse(f"Plugin '{report.name}' already exists. Remove it first "
                          f"(`hermes plugins remove {report.name}`).", "already_installed")
        pc._scan_plugin_tree(root, f"archive:{Path(archive).name}", force=force, scan_decision_cb=scan_decision_cb)
        if tree_digest(root) != report.digest:
            raise _refuse("The staged package changed after review. Nothing was installed.")
        old = pc._read_install_metadata()
        record = {"pinned": False, "revision": "", "source": "",
                  "archive": {"file": Path(archive).name, "digest": report.digest}}
        publish_plugin(root, target, old, {**old, report.name: record}, require_consent=True,
                       assume_consent=assume_deps_consent)
    return target, report


def print_report(console, report: ArchiveReport) -> None:
    """The compatibility report: one line per component, then manifest notes and the digest."""
    from rich.markup import escape
    console.print(f"[bold]{escape(report.name)}[/bold] {escape(report.version)}")
    if not report.components:
        console.print("  [dim](no skills or MCP servers)[/dim]")
    for c in report.components:
        mark = "[green]include[/green]" if c.included else "[yellow]skip[/yellow]   "
        why = f"  [dim]{escape(c.reason)}[/dim]" if c.reason and not c.included else ""
        console.print(f"  {mark}  {c.kind:<10} {escape(c.name)}{why}")
    for note in report.notes:
        console.print(f"  [dim]note: {escape(note)}[/dim]")
    console.print(f"  [dim]digest {report.digest}[/dim]")


def cmd_import(archive: str, *, dry_run: bool = False, accept_partial: bool = False,
               digest: Optional[str] = None, yes_deps: bool = False) -> None:
    """``hermes plugins import <archive.zip>``: report, ask, scan, install disabled."""
    from rich.markup import escape

    from hermes_cli import plugins_cmd as pc
    console = pc._console()
    console.print("[yellow]Warning:[/yellow] custom (unreviewed) source — not from the Hermes catalog.")

    def confirm(report: ArchiveReport) -> bool:
        print_report(console, report)
        if dry_run:
            return False
        included = len(report.components) - len(report.skipped)
        if not report.skipped:
            return True
        if accept_partial:
            console.print(f"[dim]--accept-partial: installing {included} of {len(report.components)} components.[/dim]")
            return True
        if not pc._is_tty():
            console.print("[red]Some components are not supported.[/red] Re-run with --accept-partial "
                          "to install only the included ones.")
            return False
        return pc._ask_yes(f"  Install only the {included} included component(s) of {len(report.components)}? [y/N]: ")

    from hermes_cli.plugins_cmd_install import interactive_scan_decision
    try:
        target, report = import_archive(Path(archive).expanduser(), confirm=confirm, expected_digest=digest,
                                         scan_decision_cb=interactive_scan_decision(console, "Install"),
                                         assume_deps_consent=yes_deps)
    except pc.PluginOperationError as exc:
        if str(exc) == _DECLINED and dry_run:
            console.print("[dim]Dry run: nothing was installed.[/dim]")
            return
        pc._fail(console, f"[red]{'Blocked' if isinstance(exc, pc.PluginScanBlocked) else 'Error'}:[/red] "
                          f"{escape(str(exc))}")
    console.print(f"[green]✓[/green] Installed [bold]{escape(report.name)}[/bold] to {escape(str(target))}.")
    console.print(f"[dim]Plugin installed but not enabled. Run `hermes plugins enable {escape(report.name)}` "
                  "to activate.[/dim]")
