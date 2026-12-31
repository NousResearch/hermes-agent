"""``hermes plugins`` catalog surface: resolution, provenance sidecar, search/browse/info/validate,
catalog-aware update, plus the dashboard/TUI-facing catalog payload helpers.

Sibling of :mod:`hermes_cli.plugins_cmd` (the installer core, enable/disable state and console helpers
live there and are imported late — this module is imported BY ``plugins_cmd``).
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import shutil
import stat
import sys
import urllib.parse
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional

from hermes_cli.plugin_catalog import (
    CATALOG_TIERS, PluginCatalogEntry, RemovedEntry, cached_removed_entries, entry_capability_summary, entry_from_mapping,
    filter_entries,
    find_catalog_entry_for_user, find_removed, get_live_catalog_entry, load_catalog_live, match_removed,
    resolved_removed_entries, shipped_name_note,
    _NAME_RE, _normalize_repo,
)
from pm.filesystem import is_junction

if TYPE_CHECKING:
    from hermes_cli.plugins_transaction import PendingConsent, ReviewGate

logger = logging.getLogger(__name__)

CATALOG_SIDECAR = ".hermes-catalog.json"

# ── Resolution / provenance ──────────────────────────────────────────────────

def looks_like_catalog_name(identifier: str) -> bool:
    """Bare ``[a-z0-9_-]`` token — not a URL, ``owner/repo`` or path."""
    from hermes_cli.plugins_cmd import _URL_SCHEMES
    return bool(identifier) and "/" not in identifier and "\\" not in identifier \
        and not identifier.startswith(_URL_SCHEMES) and bool(_NAME_RE.match(identifier))


def raise_if_removed(*candidates: str) -> None:
    """``PluginOperationError`` when any candidate (name or repo URL) is on the kill list."""
    from hermes_cli.plugins_cmd import PluginOperationError
    for candidate in candidates:
        removed = find_removed(candidate)
        if removed is not None:
            detail = removed.reason or "no reason recorded"
            if removed.date:
                detail += f" (removed {removed.date})"
            raise PluginOperationError(
                f"Plugin '{removed.name}' was removed from the Hermes plugin catalog and is blocked from "
                f"installation: {detail}", failure_class="removed_from_catalog")


def resolve_catalog_name(identifier: str, console) -> PluginCatalogEntry:
    """Bare name → live catalog entry, or exit 1 with a pointer to ``search``."""
    from hermes_cli.plugins_cmd import _fail
    entry = find_catalog_entry_for_user(identifier)
    if entry is None:
        _fail(console, (
            f"[red]Error:[/red] '{identifier}' is not in the Hermes plugin catalog and is not a Git URL or "
            "owner/repo shorthand. Browse entries with `hermes plugins search`."))
        raise SystemExit(1)  # _fail exits; keeps type-checkers honest
    return entry


def write_catalog_sidecar_record(target: Path, catalog: dict, sha: str) -> None:
    """Human/Desktop-readable ``.hermes-catalog.json`` inside the install dir. It is a CONVENIENCE COPY:
    the authoritative provenance is the ``catalog`` block on the ``.install-metadata.json`` record (see
    :func:`read_catalog_sidecar`), because anything inside the tree is under the repo's control."""
    sidecar = {
        "catalog_name": catalog["name"], "repo": catalog["repo"], "sha": sha,
        "tier": catalog.get("tier") or "community",
        "installed_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
    }
    path = target / CATALOG_SIDECAR
    try:
        # The repo may ship this name (even as a symlink): drop the entry and create a fresh file.
        path.unlink(missing_ok=True)
        with path.open("x", encoding="utf-8") as f:
            f.write(json.dumps(sidecar, indent=2) + "\n")
    except OSError as exc:
        logger.warning("Failed to write catalog sidecar in %s: %s", target, exc)


def write_catalog_sidecar(target: Path, entry: PluginCatalogEntry, sha: Optional[str] = None) -> None:
    write_catalog_sidecar_record(
        target,
        {"name": entry.name, "repo": entry.repo, "tier": entry.tier},
        sha or entry.sha,
    )


def _install_record(plugin_dir: Path) -> Optional[dict]:
    """The installer-owned ``.install-metadata.json`` record for a dir under the plugins dir, else ``None``.
    The parent is compared as a directory: discovery records a linked profile's plugins under its resolved
    directory, while the plugins dir is spelled through the name the profile was opened by."""
    from hermes_cli.plugins_cmd import PluginOperationError, _plugins_dir, _read_install_metadata
    plugins_dir = _plugins_dir()
    # Canonical paths, not samefile: a filesystem that reports file id 0 (FAT) gives every directory one id.
    if plugin_dir.parent != plugins_dir and (os.path.normcase(os.path.realpath(plugin_dir.parent))
                                             != os.path.normcase(os.path.realpath(plugins_dir))):
        return None
    try:
        record = _read_install_metadata().get(plugin_dir.name)
    except PluginOperationError:
        return None
    return record if isinstance(record, dict) else None


def _write_catalog_block(plugin_dir: Path, record: dict, block: dict) -> dict:
    """Migrate one trusted installer record to the nested catalog contract."""
    from hermes_cli.plugins_cmd import _update_install_record

    def migrate(current: Optional[dict]) -> Optional[dict]:
        if current is None:
            return None
        migrated = dict(current)
        migrated["catalog"] = block
        migrated.pop("catalog_name", None)
        migrated.pop("catalog_tier", None)
        return migrated

    _update_install_record(plugin_dir.name, migrate)
    return block


def _adopt_legacy_sidecar(plugin_dir: Path, record: dict) -> Optional[dict]:
    """Installs made before provenance moved out of the tree carry only the in-tree file. Trust it once —
    only when the installer record agrees (pinned at that sha, cloned from that catalog entry's repo) —
    and copy it onto the record so later reads never consult the tree again."""
    path = plugin_dir / CATALOG_SIDECAR
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else None
    except Exception:
        return None
    if not isinstance(data, dict) or not data.get("catalog_name"):
        return None
    sha = str(data.get("sha") or "").lower()
    entry = get_live_catalog_entry(str(data["catalog_name"]))
    if entry is None or record.get("pinned") is not True or record.get("revision") != sha:
        return None
    source = str(record.get("source") or "").split("#", 1)[0]
    if _normalize_repo(source) != _normalize_repo(entry.repo):
        return None
    block = {"name": entry.name, "repo": entry.repo, "tier": str(data.get("tier") or entry.tier), "pin": sha, "sha": sha}
    return _write_catalog_block(plugin_dir, record, block)


# Archived Nous handoff repos of providers that left core -> the catalog entry that superseded them: a URL
# install of one is adopted as that entry, so `update` re-pins it instead of pulling the archive forever.
_HANDOFF_REPOS = {"github.com/nousresearch/hermes-plugin-holographic": "holographic"}


_same_source_scope: ContextVar[Optional[dict]] = ContextVar("same_source_scope", default=None)


@contextmanager
def same_source_snapshot():
    """One catalog read for every same-source lookup inside the block (a plugin listing asks once per
    pinned URL install, and parsing the catalog each time is ~0.15 s). Scoped, never process-wide: a
    later listing always sees the catalog as it is then. Inside an outer snapshot, that one is reused."""
    if _same_source_scope.get() is not None:
        yield
        return
    token = _same_source_scope.set({})
    try:
        yield
    finally:
        _same_source_scope.reset(token)


def _same_source_index() -> dict:
    """``{(repo, subdir): entry}`` over the live catalog, first entry winning."""
    scope = _same_source_scope.get()
    if scope is not None and "index" in scope:
        return scope["index"]
    entries = scope.get("entries") if scope is not None else None
    index = {(_normalize_repo(e.repo), e.subdir.strip("/")): e for e in reversed(entries or load_catalog_live())}
    if scope is not None:
        scope["index"] = index
    return index


def same_source_catalog(source: str) -> Optional[dict]:
    """The catalog block for the entry whose repo + subdirectory ARE this installer-recorded ``url#subdir``
    source, else ``None``: ``install <repo>#<subdir> --ref X`` clones what ``install <name>`` clones."""
    repo, _, subdir = source.partition("#")
    entry = _same_source_index().get((_normalize_repo(repo), subdir.strip("/")))
    return {"name": entry.name, "repo": entry.repo, "tier": entry.tier, "pin": entry.sha} if entry else None


def _entry_owned_elsewhere(name: str, owner: str) -> bool:
    """Another installed plugin links catalog entry *name*, or would by the same rule. A catalog-name
    install therefore always owns its entry, and two repo-link copies both stay separate installs (as on
    main) instead of racing for one card."""
    from hermes_cli.plugins_cmd import _plugins_dir, _read_install_metadata
    plugins = _plugins_dir()
    for key, row in _read_install_metadata().items():
        if key == owner or not isinstance(row, dict) or not (plugins / key).is_dir():
            continue  # a record whose folder was deleted claims nothing
        block = row.get("catalog")
        linked = block.get("name") if isinstance(block, dict) else row.get("catalog_name")
        if linked is None and row.get("pinned") is True:
            linked = (same_source_catalog(str(row.get("source") or "")) or {}).get("name")
        if linked == name:
            return True
    return False


def same_source_link(owner: Optional[str], row: dict) -> Optional[dict]:
    """The catalog block a pinned clone of a catalog entry's own repo + subdirectory carries, exactly as
    ``install <name> --ref <sha>`` records it (``pin`` = the reviewed sha when installed at it, or the
    ``reviewed_pin`` the install recorded when it was at an earlier pin; else empty),
    or ``None``: unpinned (keeps its git-pull updates), no match, or *owner* is not the sole installed
    claimant of that entry. Computed against the current catalog on every read (provenance, check-updates,
    holds) and never stored, so it follows catalog refreshes and record changes."""
    source, sha = str(row.get("source") or ""), str(row.get("revision") or "").lower()
    with same_source_snapshot():  # the claimant scan below reuses this one catalog read
        same = same_source_catalog(source) if source and sha and row.get("pinned") is True else None
        if same is None or (owner is not None and _entry_owned_elsewhere(same["name"], owner)):
            return None
    reviewed = str(row.get("reviewed_pin") or "")  # installed at the then-reviewed pin (install records it)
    pin = same["pin"] if at_catalog_pin({"sha": sha, "pin": reviewed}, same["pin"]) else reviewed
    return {"name": same["name"], "repo": source.split("#", 1)[0], "tier": same["tier"], "pin": pin, "sha": sha}


def _stored_catalog_name(row: dict) -> Optional[str]:
    """The name in the record's catalog block, else (no block) the PM-era field, as :func:`read_catalog_sidecar`
    reads it. A hand-edited value that is not text names nothing."""
    block = row.get("catalog")
    name = block.get("name") if isinstance(block, dict) else row.get("catalog_name")
    return name if isinstance(name, str) and name.strip() else None


def installed_catalog_name(plugin_dir: Path) -> Optional[str]:
    """Catalog entry name the installer recorded for *plugin_dir*, without migrating an older record."""
    return _stored_catalog_name(_install_record(plugin_dir) or {})


def recorded_catalog_name(owner: str, row: dict) -> Optional[str]:
    """Catalog entry name of one raw install record, without writing it: its catalog block, the PM-era
    top-level field, or the same-source link a pinned clone recorded before installs linked it."""
    return _stored_catalog_name(row) or row.get("catalog_name") or (same_source_link(owner, row) or {}).get("name")


def _adopt_handoff_install(plugin_dir: Path, record: dict) -> Optional[dict]:
    source = str(record.get("source") or "").split("#", 1)[0]
    name = _HANDOFF_REPOS.get(_normalize_repo(source))
    if not name:
        return None
    entry = get_live_catalog_entry(name)
    if entry is None:
        return None
    sha = str(record.get("revision") or "").lower()
    return _write_catalog_block(plugin_dir, record, {"name": entry.name, "repo": source, "tier": entry.tier,
                                                     "pin": sha, "sha": sha})


def read_catalog_sidecar(plugin_dir, *, linked: bool = False) -> Optional[dict]:
    """Catalog provenance of an installed plugin (``catalog_name``/``repo``/``sha``/``tier``/``pin``), or
    ``None`` for a non-catalog install. Read from the installer-owned metadata record, never from the
    tree: a URL-installed repo that ships its own ``.hermes-catalog.json`` must not render as a reviewed
    catalog install nor mark the real entry installed. *linked* also answers for a pinned repo-link clone
    of an entry (:func:`same_source_link`): for what the user sees and explicitly updates (the Market
    card, listings, ``update <name>``), never for unattended reuse (default installs, alias lookups)."""
    if not plugin_dir:
        return None
    plugin_dir = Path(plugin_dir)
    record = _install_record(plugin_dir)
    if record is None:
        return None
    block = record.get("catalog")
    if not isinstance(block, dict):
        # PM-era installs already kept catalog identity in this installer-owned
        # record, but used top-level fields. Migrate those without consulting
        # the plugin tree, then retain the older sidecar migration for releases
        # that predate the shared record.
        legacy_name = record.get("catalog_name")
        if legacy_name:
            sha = str(record.get("revision") or "").lower()
            block = {
                "name": str(legacy_name),
                "repo": str(record.get("source") or "").split("#", 1)[0],
                "tier": str(record.get("catalog_tier") or "community"),
                "pin": sha,
                "sha": sha,
            }
            block = _write_catalog_block(plugin_dir, record, block)
        else:
            block = (_adopt_legacy_sidecar(plugin_dir, record) or _adopt_handoff_install(plugin_dir, record)
                     or (same_source_link(plugin_dir.name, record) if linked else None))
    if not block or not block.get("name"):
        return None
    return {"catalog_name": block["name"], "repo": block.get("repo", ""), "sha": block.get("sha", ""),
            "tier": block.get("tier") or "community", "pin": block.get("pin", "")}


def at_catalog_pin(sidecar: dict, entry_sha: str) -> bool:
    """The install satisfies the catalog pin *entry_sha*: HEAD is that commit, or the pin is an
    annotated tag whose commit was checked out (``sha`` records the peeled commit, ``pin`` the tag
    object the installer verified). Neither matches after a re-pin or for an off-pin ``--ref`` install."""
    return bool(entry_sha) and entry_sha in (
        str(sidecar.get("sha") or "").lower(), str(sidecar.get("pin") or "").lower())


def stale_catalog_pin(plugin_dir: Path, entry: PluginCatalogEntry) -> Optional[str]:
    """Why moving the catalog install at *plugin_dir* to *entry*'s pin may be a downgrade, else ``None``.

    When the live catalog cannot be read only this checkout's catalog answers (``shipped_fallback``), and
    a release's copy is frozen at release time: an install made later from the live catalog is then NEWER
    than the pin it offers (#153636). Such a pin is trusted only when this checkout's catalog changed
    after the install (the ``hermes update`` that bumped it, dated by its catalog commit); a release or
    pip copy has no such date and its file mtimes say only when it was unpacked, so it is never trusted
    here. The install time is when its catalog sidecar was written, else the plugin folder's mtime."""
    if not entry.shipped_fallback:
        return None
    from hermes_cli import plugin_catalog
    try:  # no sidecar: an install that predates it, or a URL install adopted as its catalog entry
        installed_at: Optional[float] = next(p.stat().st_mtime for p in (
            Path(plugin_dir) / CATALOG_SIDECAR, Path(plugin_dir)) if p.exists())
    except (OSError, StopIteration):
        installed_at = None
    tree_time = plugin_catalog.in_tree_catalog_time()
    if tree_time is not None and installed_at is not None and tree_time > installed_at:
        return None
    return (f"the live plugin catalog could not be read, and the catalog shipped with this Hermes is not newer "
            f"than this install, so its pin {entry.sha[:8]} may be older than the installed version. Nothing "
            "was changed; the update is checked again once the live catalog is reachable.")


def catalog_install_record(plugin_dir, *, linked: bool = False) -> Optional[dict]:
    """Catalog fields from the authoritative installer-owned record (*linked*: see :func:`read_catalog_sidecar`)."""
    return read_catalog_sidecar(plugin_dir, linked=linked)


LOGIN_BACKEND_TIERS = frozenset({"official", "verified"})
LOGIN_BACKEND_RULE = ("password-manager login backends are accepted only from plugins bundled with Hermes or "
                      "installed from the Hermes plugin catalog at tier verified or official (published by the "
                      "password-manager vendor itself or by Nous)")
_NON_CATALOG_SOURCES = {"project": "a project .hermes/plugins directory", "entrypoint": "a pip entry point"}


BROWSER_PAGE_BACKEND_RULE = ("browser page backends (which carry browser_vault fill scripts) are accepted only from "
                             "plugins bundled with Hermes or installed from the Hermes plugin catalog at tier "
                             "verified or official")


def browser_page_backend_provenance_error(manifest) -> str:
    """Why *manifest*'s plugin may not register a browser page backend, or "" when it may (same record and
    tiers as :func:`login_backend_provenance_error`: the backend receives secret-bearing fill scripts)."""
    return login_backend_provenance_error(manifest, rule=BROWSER_PAGE_BACKEND_RULE)


def login_backend_provenance_error(manifest, rule: str = LOGIN_BACKEND_RULE) -> str:
    """Why *manifest*'s plugin may not register a login backend, or "" when it may.

    Read from the installer-owned ``.install-metadata.json`` record of the CURRENT home's plugins dir, never
    from the tree (a repo can commit a ``.hermes-catalog.json``). No config key relaxes it. This decides
    which plugins Hermes offers the seam to; code already running in-process is not sandboxed by it."""
    if manifest.source == "bundled":
        return ""
    if manifest.source in _NON_CATALOG_SOURCES:
        return f"{rule}; this plugin was loaded from {_NON_CATALOG_SOURCES[manifest.source]}"
    record = _install_record(Path(manifest.path)) if manifest.source == "user" and manifest.path else None
    block = (record or {}).get("catalog")
    if not isinstance(block, dict) or not block.get("name"):
        return (f"{rule}; this plugin was not installed from the Hermes plugin catalog "
                "(a local directory or Git URL install)")
    if record.get("allow_removed"):
        return f"{rule}; this plugin was installed with --allow-removed"
    tier = str(block.get("tier") or "community")
    if tier not in LOGIN_BACKEND_TIERS:
        return f"{rule}; catalog entry '{block['name']}' is tier {tier}"
    if not block.get("pin"):
        return f"{rule}; this install is not at the catalog's reviewed pin (installed with --ref)"
    return ""


def catalog_annotation(dir_path) -> Optional[str]:
    """``catalog:<tier>@<sha8>`` for a catalog install (``list`` Source column), else ``None``."""
    sidecar = catalog_install_record(dir_path, linked=True)
    if not sidecar:
        return None
    return f"catalog:{sidecar.get('tier') or 'community'}@{str(sidecar.get('sha') or '')[:8]}"


def removed_annotation(name: str, dir_path, removed_entries: list[RemovedEntry]) -> Optional[str]:
    """Kill-list reason when an INSTALLED plugin matches by name, catalog name or repo, else ``None``.

    ``removed_entries`` is required: callers annotating many rows (``plugins list``, the dashboard hub)
    resolve the kill list once with :func:`plugin_catalog.resolved_removed_entries` and pass it in.
    Resolving per row cost one live-catalog fetch — one network timeout, offline — per plugin.
    """
    sidecar = catalog_install_record(dir_path) or {}  # what the load guard enforces: stored identity only
    for candidate in (name, sidecar.get("catalog_name"), sidecar.get("repo")):
        removed = match_removed(str(candidate), removed_entries) if candidate else None
        if removed is not None:
            return removed.reason or "no reason recorded"
    return None


# ── Catalog-aware install / update ───────────────────────────────────────────

_PLATFORM_ALIASES = {"windows": "win32", "macos": "darwin"}


def normalized_platforms(platforms: list[str]) -> set[str]:
    """Return catalog platform names in host OS-family vocabulary."""
    return {_PLATFORM_ALIASES.get(value.lower(), value.lower()) for value in platforms}


def _refuse_unsupported_catalog_platform(entry: PluginCatalogEntry) -> None:
    if not entry.platforms:
        return
    from hermes_cli.plugins_cmd import PluginOperationError
    from hermes_platform.host.facts import os_family

    current = os_family()
    if current not in normalized_platforms(entry.platforms):
        raise PluginOperationError(
            f"Plugin '{entry.name}' is unavailable on {current}; supported platforms: "
            f"{', '.join(entry.platforms)}.", failure_class="incompatible",
        )


def catalog_hermes_error(entry: PluginCatalogEntry) -> Optional[str]:
    """``<name> needs Hermes <spec>; this is <version>.`` when the entry's ``requires_hermes`` rejects the
    running Hermes, else ``None``. The verdict IS the plugin.yaml gate's
    (:func:`~hermes_cli.plugins_manifest.requires_hermes_error`): same version source, same comparison, so
    a dev checkout or canary build is judged the same by both, and an unknown version never blocks."""
    from hermes_cli.plugins_manifest import requires_hermes_error, running_hermes_version
    if not requires_hermes_error({"requires_hermes": entry.requires_hermes}):
        return None
    return f"{entry.name} needs Hermes {entry.requires_hermes}; this is {running_hermes_version()}."


def refuse_incompatible_catalog_entry(entry: PluginCatalogEntry) -> None:
    """``PluginOperationError`` when the catalog says *entry* cannot run here: a platform it does not list,
    or a ``requires_hermes`` the running version fails. Every install by catalog name passes through here."""
    from hermes_cli.config import recommended_update_command
    from hermes_cli.plugins_cmd import PluginOperationError
    _refuse_unsupported_catalog_platform(entry)
    reason = catalog_hermes_error(entry)
    if reason:
        raise PluginOperationError(f"{reason} Update Hermes (`{recommended_update_command()}`) and install again.",
                                   failure_class="incompatible")


def install_catalog_entry(entry: PluginCatalogEntry, *, force: bool, ref: Optional[str] = None,
                          allow_removed: bool = False, scan_decision_cb=None, python_deps: bool = True,
                          assume_deps_consent: bool = False, before_swap=None,
                          inspected_sha: Optional[str] = None, scan_notes: Optional[list] = None,
                          capability_consent: Optional[dict] = None) -> tuple:
    """``_install_plugin_core`` at the catalog pin (an explicit *ref* wins) + provenance recorded on the
    install-metadata record at the sha ACTUALLY checked out (a ``--ref`` install is not at the reviewed
    pin, so ``update_available`` must say so). *inspected_sha*: the commit an install dialog showed; the
    checkout must be that commit. *scan_notes* collects the maintainer-reviewed findings the scan let through.
    Returns the core's ``(target, manifest, installed_name)``."""
    from hermes_cli.plugins_cmd import _install_plugin_core
    if not allow_removed:
        raise_if_removed(entry.name, entry.repo)
    refuse_incompatible_catalog_entry(entry)
    target, manifest, installed_name = _install_plugin_core(
        entry.install_identifier, force=force, ref=ref or entry.sha, scan_decision_cb=scan_decision_cb,
        reviewed_pin=entry.sha, reviewed_scan_findings=entry.reviewed_scan_findings, scan_notes=scan_notes,
        python_deps=python_deps, assume_deps_consent=assume_deps_consent,
        allow_removed=allow_removed, before_swap=before_swap, app_title=entry.title or None,
        catalog={"name": entry.name, "repo": entry.repo, "tier": entry.tier, "pin": entry.sha},
        inspected_sha=inspected_sha, capability_consent=capability_consent)
    return target, manifest, installed_name


def installed_plugin_removal(name: str, plugin_dir) -> Optional[RemovedEntry]:
    """Kill-list verdict for an INSTALLED plugin (manifest name, dir name, catalog name or recorded
    source), or ``None``. A record carrying ``allow_removed`` (the user bypassed the list at install) is
    honoured; the check is offline (in-tree list + cached live copy) so load time never blocks on the
    catalog host."""
    plugin_dir = Path(plugin_dir) if plugin_dir else None
    record = (_install_record(plugin_dir) if plugin_dir else None) or {}
    if record.get("allow_removed") is True:
        return None
    block = record.get("catalog") if isinstance(record.get("catalog"), dict) else {}
    source = str(record.get("source") or "").split("#", 1)[0]
    candidates = [name, source, block.get("name"), block.get("repo"), plugin_dir.name if plugin_dir else None]
    entries = cached_removed_entries()
    for candidate in candidates:
        removed = match_removed(str(candidate), entries) if candidate else None
        if removed is not None:
            return removed
    return None


def refuse_if_installed_removed(name: str, plugin_dir, *, remedy: str = "") -> None:
    """``PluginOperationError`` form of :func:`installed_plugin_removal` for ``update``/``enable``, which
    otherwise keep pulling and activating code the catalog recalled. *remedy* replaces the advice for an install."""
    from hermes_cli.plugins_cmd import PluginOperationError
    removed = installed_plugin_removal(name, plugin_dir)
    if removed is not None:
        raise PluginOperationError(
            f"Plugin '{name}' was removed from the Hermes plugin catalog: "
            f"{removed.reason or 'no reason recorded'}. " + (remedy or (
                f"Remove it with `hermes plugins remove {name}`, or reinstall with "
                "`hermes plugins install <source> --force --allow-removed` if you trust it.")))


_PRESERVE_SKIP = ("__pycache__", ".git", CATALOG_SIDECAR)
_NO_GIT_REVISION_FILES = frozenset({
    "plugin.yaml", "plugin.yml", "plugin.json", "mcp.json",
    "pyproject.toml", "package.json", "package-lock.json", "uv.lock",
})
_NO_GIT_REVISION_DIRS = frozenset({"dashboard", "desktop", "skills", "sidecar", "node_modules"})
# JS module/JSX variants the guard does not classify as code. Kept local: adding them to
# hermes_cli.plugins_install_scan.CODE_FILE_EXTENSIONS would exempt them from env-secret scan patterns.
_NO_GIT_REVISION_EXTENSIONS = frozenset({".mjs", ".cjs", ".jsx", ".tsx"})


def _skip_preserve(name: str) -> bool:
    """Installer/cache names that are never user state (checked per path component)."""
    return name in _PRESERVE_SKIP or name.endswith(".pyc")


def _revision_owned_without_git(rel: Path) -> bool:
    """True for plugin code/control surfaces an update must never resurrect from the old tree."""
    from hermes_cli.plugins_install_scan import CODE_FILE_EXTENSIONS
    suffix = rel.suffix.lower()
    return (
        suffix in CODE_FILE_EXTENSIONS
        or suffix in _NO_GIT_REVISION_EXTENSIONS
        or rel.as_posix() in _NO_GIT_REVISION_FILES
        or bool(rel.parts and rel.parts[0] in _NO_GIT_REVISION_DIRS)
    )


def _local_changes(target: Path) -> tuple[Optional[list[str]], list[str]]:
    """``(untracked_or_ignored, modified_tracked)`` in a git checkout. The first item is ``None``
    when git cannot classify the installed tree (notably subdirectory installs, which carry no ``.git``)."""
    from hermes_cli.plugins_cmd import PluginOperationError, _resolve_git_executable, _run_plugin_git
    git_exe = _resolve_git_executable()
    if not (target / ".git").exists():
        return None, []
    if not git_exe:
        raise PluginOperationError(
            f"Could not inspect local changes for '{target.name}': git executable is unavailable."
        )
    status = _run_plugin_git(git_exe, target, "status", "--porcelain", "--ignored", "-z", "--no-renames", "--untracked-files=all",
                             "--ignored=matching", timeout=30)
    if status.returncode != 0:
        detail = (status.stderr or status.stdout or "git status failed").strip()
        raise PluginOperationError(
            f"Could not inspect local changes for '{target.name}': {detail}"
        )
    local, modified = [], []
    for item in status.stdout.split("\0"):
        if len(item) < 4:
            continue
        code, rel = item[:2], item[3:]
        if any(_skip_preserve(part) for part in Path(rel).parts):
            continue
        (local if code in ("??", "!!") else modified).append(rel)
    return local, modified


def _stash_local_files(target: Path, rels: list[str], stash: Path) -> None:
    for rel in rels:
        src = target / rel
        if src.is_file():
            dst = stash / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def _carry_user_files(old: Path, new: Path, local: Optional[list[str]]) -> list[str]:
    """Carry user-owned files into a staged replacement without reviving old plugin code.

    For a git checkout, *local* is the ``??``/``!!`` set and may contain a directory entry
    such as ``data/``; descendants of those entries are copied and win over same-path files in
    the new tree. ``None`` means there is no git checkout, so user-state files absent from the new
    tree are carried while executable/declarative plugin surfaces remain revision-owned. If a
    user-owned path cannot be represented safely in the new tree (a layout clash, or a symlink in a
    git checkout's untracked/ignored set), fail before publication rather than silently dropping it.
    Dirs in ``hermes_cli.plugins_install_scan.EXCLUDED_DIRS`` (``.venv/``, ``node_modules/``, tool caches) are
    install artefacts: they are neither carried nor inspected, so links inside them never stop an update.
    Returns the carried paths (POSIX, relative to the tree) so a later scan block can name them.
    """
    from hermes_cli.plugins_cmd import PluginOperationError
    from hermes_cli.plugins_install_scan import EXCLUDED_DIRS

    keep = {Path(rel) for rel in local or ()}
    linked: list[str] = []
    carried: list[str] = []

    def _user_link(rel: Path) -> None:
        # Git-owned user state that is a symlink is refused, never followed: a link injected after the
        # installer's scan could point outside the plugin root past the guard (which skips links).
        if local is not None and not keep.isdisjoint((rel, *rel.parents)):
            linked.append(rel.as_posix())

    def _walk_error(exc: OSError) -> None:
        raise PluginOperationError(f"Could not preserve user files from '{old}': {exc}") from exc

    def _conflict(rel: Path, reason: str = "its destination conflicts with the updated plugin") -> PluginOperationError:
        return PluginOperationError(
            f"Cannot preserve user file '{rel}': {reason}. The installed plugin was left unchanged."
        )

    for dirpath, dirnames, filenames in os.walk(old, onerror=_walk_error):
        here = Path(dirpath)
        walk = []
        for name in dirnames:
            # The guard's excluded dirs (.venv, node_modules, tool caches) are reproducible install
            # artefacts, not user state: never walk or carry them, so the fresh tree rebuilds them whole
            # (a partial copy has no bin/python or .bin shims and suppresses `npm ci`). Without git,
            # top-level revision-owned dirs are never carried either.
            if (_skip_preserve(name) or name in EXCLUDED_DIRS
                    or (local is None and here == old and name in _NO_GIT_REVISION_DIRS)):
                continue
            if (here / name).is_symlink() or is_junction(here / name):
                _user_link((here / name).relative_to(old))
                continue
            walk.append(name)
        dirnames[:] = walk
        for name in filenames:
            # Skipped directories are pruned above, so only the file name itself needs checking.
            if _skip_preserve(name):
                continue
            src = here / name
            rel = src.relative_to(old)
            if local is None:
                # A no-git subdir install cannot distinguish removed upstream code from user files.
                # Never resurrect known executable/control surfaces.
                if _revision_owned_without_git(rel):
                    continue
            elif keep.isdisjoint((rel, *rel.parents)):
                continue
            try:
                src_mode = src.lstat().st_mode
            except OSError as exc:
                raise PluginOperationError(f"Could not preserve user file '{rel}': {exc}") from exc
            # Only regular files are durable state. FIFOs, sockets and devices are runtime objects.
            # Symlinks are never carried; in a git checkout a user-owned one fails the update below.
            if stat.S_ISLNK(src_mode):
                _user_link(rel)
                continue
            if not stat.S_ISREG(src_mode):
                continue

            dst = new / rel
            if os.path.lexists(dst):
                if is_junction(dst):
                    raise _conflict(rel)
                # A file -> directory clash cannot be skipped: that would delete a user-state file,
                # so keep the live install intact and make the user resolve it.
                if dst.is_dir() and not dst.is_symlink():
                    raise _conflict(rel, "the updated plugin now has a directory at that path")
                if local is None:
                    # A same-shape path belongs to the new revision when git cannot prove otherwise.
                    continue

            parent = new
            source_parent = old
            for part in rel.parent.parts:
                parent /= part
                source_parent /= part
                if os.path.lexists(parent):
                    if is_junction(parent) or parent.is_symlink() or not parent.is_dir():
                        raise _conflict(rel)
                    continue
                try:
                    source_info = source_parent.lstat()
                    if is_junction(source_parent) or not stat.S_ISDIR(source_info.st_mode):
                        raise _conflict(rel, "its source path changed during the update")
                    mode = stat.S_IMODE(source_info.st_mode)
                    parent.mkdir(mode=mode)
                    parent.chmod(mode)
                except PluginOperationError:
                    raise
                except OSError as exc:
                    raise _conflict(rel, "its destination could not be prepared") from exc
            if dst.is_symlink() or dst.is_file():
                dst.unlink()
            shutil.copy2(src, dst, follow_symlinks=False)
            carried.append(rel.as_posix())
    if linked:
        raise PluginOperationError(
            f"Cannot preserve symlinked user file(s) {', '.join(sorted(linked))}: links are not followed "
            "into an update. Replace each with a regular file (or remove it) and retry. "
            "The installed plugin was left unchanged."
        )
    return carried


class RepinResult(NamedTuple):
    sha: str
    changed: bool
    installed_name: str
    warnings: list[str]


# Surfaces a re-pin can widen without the user seeing a diff: each is a list of identifiers the
# new manifest adds (``desktop`` = a Desktop half appeared). Compared as sets — removals are not consent events.
_SURFACE_LABELS = {"capabilities": "host capabilities", "tools": "tools", "hooks": "hooks",
                   "middleware": "middleware", "model_providers": "model provider packages",
                   "python_dependencies": "Python dependencies", "desktop": "Desktop UI half",
                   "requires_auth": "your sign-in for", "oauth": "your OAuth sign-in for",
                   "requires_env": "required environment variables", "mcp_servers": "MCP servers it starts or calls"}


def plugin_surface(manifest: dict, tree: Path) -> dict[str, set]:
    """What an installed tree exposes: declared host capabilities, tools, hooks, Python deps, Desktop half,
    required env var names and the MCP servers a portable package launches (names only, never values)."""
    from hermes_cli.agent_plugins import mcp_launch_surface
    from hermes_cli.plugin_oauth import oauth_surface
    from hermes_cli.plugins_cmd import _declared_capabilities_from_manifest
    manifest = manifest or {}

    def _list(key: str, *alts: str) -> set:
        for k in (key, *alts):
            raw = manifest.get(k)
            if isinstance(raw, list):
                return {str(x) for x in raw if isinstance(x, (str, int, float))}
        return set()

    env = manifest.get("requires_env")
    return {
        "capabilities": set(_declared_capabilities_from_manifest(manifest, str(manifest.get("name") or "?"))),
        "tools": _list("provides_tools"), "hooks": _list("provides_hooks", "hooks"),
        "middleware": _list("provides_middleware"),
        "model_providers": _list("provides_model_providers"),
        "python_dependencies": _list("python_dependencies"), "requires_auth": _list("requires_auth"),
        "oauth": oauth_surface(manifest),
        "desktop": _desktop_surface(tree),
        "requires_env": {str(e.get("name") if isinstance(e, dict) else e) for e in (env if isinstance(env, list) else ())},
        "mcp_servers": mcp_launch_surface(tree),
    }


def _desktop_surface(tree: Path) -> set:
    """The desktop entry the tree ships, by the installers' own layout rule (root or ``desktop/``)."""
    from hermes_cli.desktop_plugin_halves import desktop_source
    source = desktop_source(tree)
    return {(source / "plugin.js").relative_to(tree).as_posix()} if source else set()


# Surfaces that are one thing however they are spelled: the Desktop half is present or not, and moving
# it between ``plugin.js`` and ``desktop/plugin.js`` grants nothing new.
_PRESENCE_SURFACES = frozenset({"desktop"})


def _added(surface: str, old: set, new: set) -> set:
    if surface in _PRESENCE_SURFACES:
        return set() if old else new
    return new - old


def surface_delta(old: dict[str, set], new: dict[str, set]) -> dict[str, list[str]]:
    """``{surface: [added...]}`` for every surface the new tree widens; empty when nothing widened."""
    delta = {k: sorted(map(str, _added(k, old.get(k, set()), new.get(k, set())))) for k in _SURFACE_LABELS}
    return {k: v for k, v in delta.items() if v}


def surface_delta_lines(delta: dict[str, list[str]]) -> list[str]:
    return [f"{_SURFACE_LABELS[k]}: {', '.join(v)}" for k, v in delta.items()]


def _packages_line(pending: PendingConsent) -> str:
    return (f"Python packages it installs: {', '.join(pending.python_dependencies)}" if pending.python_dependencies
            else "Python packages it installs: declared in its pyproject.toml")


class RepinConsentRequired(Exception):
    """The update needs a consent nobody gave; nothing was changed on disk. ``delta`` is
    :func:`surface_delta`'s mapping — surfaces hand it to the user and retry with consent. *pending*
    is set for a client that reviews without a terminal (:class:`~hermes_cli.plugins_transaction.ReviewGate`):
    ``sha`` is then the full revision and :meth:`to_result` carries the whole review."""

    def __init__(self, name: str, sha: str, delta: dict[str, list[str]], pending: Optional[PendingConsent] = None):
        self.name, self.sha, self.delta, self.pending = name, sha, delta, pending
        what = f"adds {'; '.join(self.lines())}" if self.lines() else "is no longer the update you reviewed"
        super().__init__(f"Updating '{name}'{f' to {sha[:8]}' if sha else ''} {what}. Confirm to continue.")

    def surface_lines(self) -> list[str]:
        """The widened surface, without the manifest's raw package list when the packages PM will really
        install are named separately."""
        named = self.pending is not None and self.pending.installs_python
        return surface_delta_lines({k: v for k, v in self.delta.items() if not (named and k == "python_dependencies")})

    def lines(self) -> list[str]:
        """Everything this update asks for, one line each."""
        lines = self.surface_lines()
        if self.pending is not None and self.pending.installs_python:
            lines.append(_packages_line(self.pending))
        if self.pending is not None and self.pending.activation_required:
            lines.append("activation: it is not enabled now, and this version turns it on (kind: model-provider)")
        return lines

    def to_result(self) -> dict[str, Any]:
        """The non-interactive surfaces' ``consent_required`` answer. A client that knows ``update_review``
        sends it back as the approval; an older one shows ``delta_lines``."""
        result = {"ok": False, "consent_required": True, "error": str(self), "name": self.name, "sha": self.sha,
                  "delta": self.delta, "delta_lines": self.lines()}
        if self.pending is not None:
            result["update_review"] = {
                "revision": self.sha, "delta": self.delta, "delta_lines": self.surface_lines(),
                "python_dependencies": list(self.pending.python_dependencies),
                "packaging_only": self.pending.packaging_only,
                "activation_required": self.pending.activation_required}
        return result


def repin_catalog_plugin(
    target: Path,
    sidecar: dict,
    *,
    interactive: bool = False,
    consent_cb=None,
    review: Optional[ReviewGate] = None,
) -> RepinResult:
    """Re-pin a catalog install to the current catalog SHA (never ``git pull``).

    Publication stays PM-owned and recoverable. Untracked/ignored user files are copied into the
    staged replacement before publication; tracked edits are backed up under
    ``<HERMES_HOME>/plugins-backup/<name>-<sha8>/``. A manifest rename moves the selection and removes
    the stale directory.

    A pin that widens the plugin (new tools, hooks, Python deps, host capabilities or a Desktop half)
    is a new grant unless the install is an already-active ``tier: official`` entry (disabled or
    inactive official installs, like non-official tiers, still require consent).
    ``consent_cb(delta) -> bool`` decides before publication; absent or declined raises
    :class:`RepinConsentRequired` with the installed tree untouched. Only active ``tier: official``
    catalog installs (tier checked against the resolved catalog entry, never a repo file or cached
    install tier; active state via :func:`pm.workspace.staged_plugin_active`) skip that widening
    prompt and new Python-dependency consent, while keeping ``dangerous`` scan blocking, the kill
    list, ``requires_hermes``, :func:`stale_catalog_pin`, inactive-to-``model-provider`` activation
    checks, and the separate host-capability grant store. The gate runs on the update transaction's
    own staged clone, so the pin is cloned once (sparse for a monorepo subdirectory).

    *review* (dashboard, Desktop, Webapp) replaces ``consent_cb``: the widening, the new Python packages and
    an activation are one question, settled right before publication against the full catalog SHA.
    """
    from hermes_cli.plugins_cmd import (
        PluginOperationError,
        _plugins_dir,
        _read_install_metadata,
        _read_manifest,
    )
    from pm.workspace import staged_plugin_active

    catalog_name = str(sidecar["catalog_name"])
    entry = get_live_catalog_entry(catalog_name)
    if entry is None:
        raise PluginOperationError(
            f"Plugin '{catalog_name}' is no longer in the catalog — it may have been removed. "
            "See `hermes plugins info` and the removed blocklist.")
    refuse_if_installed_removed(catalog_name, target)
    if at_catalog_pin(sidecar, entry.sha):
        return RepinResult(entry.sha, False, target.name, [])
    stale = stale_catalog_pin(target, entry)
    if stale:
        raise PluginOperationError(f"Update of {catalog_name} not applied: {stale}")
    held = catalog_hermes_error(entry)
    if held:
        # The pin moved past what this Hermes can run: keep the installed tree, name the way forward.
        from hermes_cli.config import recommended_update_command
        raise PluginOperationError(
            f"Update of {catalog_name} to {entry.sha[:8]} not applied: {held} {catalog_name} stays at "
            f"{str(sidecar.get('sha') or '')[:8] or 'its installed version'}; the update is available after "
            f"you update Hermes (`{recommended_update_command()}`).", failure_class="incompatible")

    def _is_installed_active() -> bool:
        try:
            resolved = target.resolve()
            return staged_plugin_active(resolved, resolved)
        except PluginOperationError:
            raise
        except Exception as exc:  # health: allow BLE001 -- mirrors update_plugin's boundary before staging
            raise PluginOperationError(f"Plugin '{target.name}' update was not published: {exc}") from exc

    official_active = entry.tier == "official" and _is_installed_active()
    local, modified = _local_changes(target)
    old_sha8 = str(sidecar.get("sha") or "old")[:8]
    installed_surface = plugin_surface(_read_manifest(target), target)

    # Outside the plugins dir: the discovery scanners recurse into every subdirectory there.
    backup = _plugins_dir().parent / "plugins-backup" / f"{target.name}-{old_sha8}"

    def _widening(manifest: dict, tree: Path) -> dict[str, list[str]]:
        # Active official catalog pins are Nous-maintained and reviewed in hermes-agent, so widening
        # skips the prompt while tracked local-file backup still runs; recheck installed activity so
        # a concurrent disable during clone (like disabled or inactive installs) still requires consent.
        if official_active and _is_installed_active():
            return {}
        return surface_delta(installed_surface, plugin_surface(manifest, tree))

    def _consent_gate(manifest: dict, tree: Path) -> None:
        # Runs on update_plugin's one staged clone, before scan and publication: a declined widening
        # leaves the live tree untouched and writes no backup, without cloning the pin a second time.
        delta = _widening(manifest, tree)
        if delta and not (consent_cb is not None and consent_cb(delta)):
            raise RepinConsentRequired(catalog_name, entry.sha, delta)
        _stash_local_files(target, modified, backup)

    from hermes_cli.plugins_transaction import update_plugin

    if review is not None:
        review = replace(review, name=catalog_name, delta=_widening, assume_deps_consent=official_active,
                         on_approved=lambda: _stash_local_files(target, modified, backup))

    scan_notes: list[str] = []
    update_plugin(
        target,
        catalog_entry=entry,
        interactive=interactive,
        carry_user_files=lambda staged: _carry_user_files(target, staged, local),
        scan_notes=scan_notes,
        assume_deps_consent=official_active,
        surface_gate=_consent_gate if review is None else lambda _manifest, _staged: None,
        review=review,
    )
    matches = []
    for installed_name, row in _read_install_metadata().items():
        if not isinstance(row, dict):
            continue
        block = row.get("catalog")
        if (
            isinstance(block, dict)
            and block.get("name") == entry.name
            and at_catalog_pin(block, entry.sha)
        ):
            matches.append(installed_name)
    if len(matches) != 1:
        raise PluginOperationError(
            f"Catalog update published but its install record is ambiguous: {matches or 'missing'}."
        )
    installed_name = matches[0]
    new_target = target.parent / installed_name
    warnings = scan_notes
    if modified:
        warnings.append(f"Local edits to {len(modified)} tracked file(s) were not carried over; copies are under "
                        f"{backup} (the previous version's files, re-apply by hand).")
    if new_target != target and target.exists():
        from hermes_cli.plugins_cmd import (
            _admit_and_save_plugin_sets, _get_disabled_set, _get_enabled_set, _remove_plugin_core)
        enabled, disabled = _get_enabled_set(), _get_disabled_set()
        selection_changed = False
        for selected in (enabled, disabled):
            if target.name in selected:
                selected.remove(target.name)
                selected.add(installed_name)
                selection_changed = True
        if selection_changed:
            _admit_and_save_plugin_sets(
                enabled, disabled, action=f"Rename plugin '{target.name}' to '{installed_name}'",
                plugin=installed_name)
        _remove_plugin_core(target)
        warnings.append(f"Plugin renamed itself from '{target.name}' to '{installed_name}'; the old directory was removed.")
    from hermes_cli.plugins_cmd_install import updated_node_deps_warning
    if waiting := updated_node_deps_warning(new_target):
        warnings.append(waiting)
    return RepinResult(entry.sha, True, installed_name, warnings)


def cmd_update_catalog(name: str, target: Path, sidecar: dict, console, *, interactive: bool = True) -> bool:
    """Re-pin a catalog install, printing progress; True when the pin moved. Refusals raise
    :class:`RepinConsentRequired` / ``PluginOperationError`` with nothing changed (the caller reports them)."""
    from hermes_cli.plugins_cmd import (
        _ask_yes, _declared_capabilities_from_manifest, _is_tty, _read_manifest, _run_capability_consent)
    console.print(f"[dim]Checking catalog pin for {name}...[/dim]")

    def _confirm_widening(delta: dict[str, list[str]]) -> bool:
        console.print(f"\n  [yellow]The new pin of [bold]{name}[/bold] adds:[/yellow]")
        for line in surface_delta_lines(delta):
            console.print(f"    {line}")
        if not interactive or not _is_tty():
            console.print("  [yellow]Non-interactive session: update NOT applied (fail closed). "
                          "Re-run `hermes plugins update` in a terminal to review and confirm.[/yellow]")
            return False
        return _ask_yes("  Apply this update? [y/N]: ")

    result = repin_catalog_plugin(target, sidecar, interactive=interactive, consent_cb=_confirm_widening)
    verb = "updated to" if result.changed else "is already at catalog pin"
    console.print(f"[green]✓[/green] Plugin [bold]{result.installed_name}[/bold] {verb} {result.sha[:8]}.")
    for warning in result.warnings:
        # A warning may quote catalog text (a reviewed finding's reason): never parsed as Rich markup.
        line = console.render_str(f"⚠ {warning}", markup=False, emoji=False)
        # Apply yellow after highlighting so numbers keep their emphasis but not their color.
        line.stylize("yellow")
        console.print(line)
    if result.changed:
        # PM admitted Python dependencies before publishing the replacement. Host capabilities use
        # their separate grant store, so additions stay ungranted until the user consents here.
        new_target = target.parent / result.installed_name
        declared = _declared_capabilities_from_manifest(_read_manifest(new_target), result.installed_name)
        if declared:
            from hermes_cli.plugin_capabilities import declared_set_changed, pending_capabilities
            if pending_capabilities(result.installed_name, declared) or declared_set_changed(result.installed_name, declared):
                if interactive:
                    _run_capability_consent(console, result.installed_name, declared, context="update")
                else:
                    console.print(
                        f"[yellow]Plugin {result.installed_name} has new capabilities; review them with "
                        f"`hermes plugins capabilities {result.installed_name}`.[/yellow]")
    return result.changed



# ── search / browse / info / validate ────────────────────────────────────────

def _capability_counts(entry: PluginCatalogEntry) -> str:
    caps = entry.capabilities
    parts = [f"{len(items)} {label}{'s' if len(items) != 1 and label != 'middleware' else ''}"
             for items, label in ((caps.provides_tools, "tool"), (caps.provides_hooks, "hook"),
                                  (caps.provides_middleware, "middleware")) if items]
    if caps.requires_env:
        parts.append(f"{len(caps.requires_env)} env")
    return ", ".join(parts) or "—"


def pin_label(entry: PluginCatalogEntry) -> str:
    """``1.4.0 @ abcd1234`` when the entry carries a version label, else the short sha."""
    return f"{entry.version} @ {entry.sha[:8]}" if entry.version else entry.sha[:8]


def _render_entries(entries: list[PluginCatalogEntry], console) -> None:
    from hermes_cli.plugins_cmd import _table
    table = _table(((("Name", "bold")), ("Category", None), ("Tier", None), ("Description", None),
                    ("Pinned", "dim"), ("Capabilities", "dim")), title="Hermes Plugin Catalog (curated)")
    rank = {name: i for i, name in enumerate(CATALOG_TIERS)}
    style = {"official": "cyan", "verified": "green", "community": "magenta"}
    for e in sorted(entries, key=lambda e: (e.category, rank.get(e.tier, len(rank)), e.name)):
        tier = f"[{style.get(e.tier, 'magenta')}]{e.tier}[/{style.get(e.tier, 'magenta')}]"
        desc = e.description if len(e.description) <= 60 else e.description[:57] + "..."
        name = e.name + (f"\n[yellow]needs Hermes {e.requires_hermes}[/yellow]" if catalog_hermes_error(e) else "")
        table.add_row(name, e.category, tier, desc, pin_label(e), _capability_counts(e))
    console.print()
    console.print(table)
    console.print()
    console.print("[dim]Details:[/dim] hermes plugins info <name>    [dim]Install:[/dim] hermes plugins install <name>")


def cmd_search(term: str = "", *, json_output: bool = False) -> None:
    """Search the curated catalog (name/description/declared tools); empty term = browse everything."""
    from hermes_cli.plugins_cmd import _console
    matches = filter_entries(load_catalog_live(), term)
    if json_output:
        print(json.dumps({"query": term, "results": [
            {**e.to_dict(), "needs_newer_hermes": catalog_hermes_error(e)} for e in matches]}, indent=2))
        return
    console = _console()
    if not matches:
        console.print(f"[yellow]No catalog entries matched '{term}'[/yellow]" if term
                      else "[dim]No catalog entries available.[/dim]")
        return
    _render_entries(matches, console)


def cmd_info(name: str) -> None:
    """Full catalog entry for *name*; falls back to installed-plugin details for non-catalog names."""
    from hermes_cli.plugins_cmd import _console, cmd_show
    entry = find_catalog_entry_for_user(name)
    if entry is None:
        cmd_show(name)
        return
    console = _console()
    caps = entry.capabilities
    console.print()
    console.print(f"[bold]{entry.name}[/bold] [cyan]\\[{entry.tier}][/cyan]")
    if entry.description:
        console.print(entry.description)
    console.print()
    rows = [("Repo", entry.repo), ("Subdir", entry.subdir), ("Version", entry.version), ("Pinned SHA", entry.sha),
            ("Image", entry.image),
            ("Maintainer", entry.maintainer), ("Requires", f"hermes {entry.requires_hermes}" if entry.requires_hermes else ""),
            ("Platforms", ", ".join(entry.platforms)), ("Docs", entry.docs_url)]
    for label, value in rows:
        if value:
            console.print(f"[dim]{label + ':':<12}[/dim] {value}")
    console.print()
    for label, items in (("Tools", caps.provides_tools), ("Hooks", caps.provides_hooks),
                         ("Middleware", caps.provides_middleware), ("Env vars", caps.requires_env)):
        console.print(f"[dim]{label + ':':<12}[/dim] {', '.join(items) or '(none)'}")
    console.print()
    removed = find_removed(entry.name) or find_removed(entry.repo)
    if removed is not None:
        console.print(f"[red bold]✗ REMOVED from catalog: {removed.reason or 'no reason recorded'}"
                      f"{f' ({removed.date})' if removed.date else ''}[/red bold]")
        console.print()
    if note := shipped_name_note(entry):
        console.print(f"[yellow]⚠ {note}.[/yellow]")
        console.print()
    held = catalog_hermes_error(entry)
    if held:
        from hermes_cli.config import recommended_update_command
        console.print(f"[yellow]⚠ {held} Update Hermes (`{recommended_update_command()}`) to install it.[/yellow]")
        console.print()
    console.print(f"[dim]Install:[/dim]     hermes plugins install {entry.name}")
    console.print()


def _entry_from_file(path: str) -> PluginCatalogEntry:
    """The catalog entry YAML at *path*, parsed as installs parse it; exits 2 when it is not one."""
    import hermes_yaml as yaml
    try:
        entry = entry_from_mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8-sig")), path)
    except (OSError, yaml.YAMLError, UnicodeDecodeError) as exc:
        sys.exit(f"--catalog-entry {path}: {exc}")
    if entry is None:
        sys.exit(f"--catalog-entry {path}: not a valid catalog entry")
    return entry


def cmd_validate(path: str, as_json: bool = False, install_deps: bool = False,
                 catalog_entry: Optional[str] = None, *, require_sdk: bool = False) -> None:
    """Catalog-admission validation of a plugin directory (the CI gate); exits 0/1. *install_deps*
    installs the declared Python deps first so the capability probe imports what an install would.
    *catalog_entry* is the entry YAML being admitted (CI passes it): its maintainer-reviewed scanner
    findings apply when *path* is checked out at the entry's sha, as they do for a catalog install."""
    from hermes_cli.plugin_validate import validate_plugin_dir
    from hermes_cli.plugins_cmd import _console
    entry = _entry_from_file(catalog_entry) if catalog_entry else None
    probe = None
    if install_deps:
        import pm
        from pm import paths
        from pm.environments import activation_environment, project_python, selected_venv, venv_command
        from pm.plugin_inputs import Candidates
        try:
            pm.sync_venv(plugins=Candidates([Path(path)]))
            # The sync commits a NEW environment that this running process never switches to,
            # so the probe must import the plugin from that environment's interpreter.
            root = paths.repo_root()
            if project_python(root).is_file():  # a developer venv has no committed environment
                probe = (venv_command(root, selected_venv(root)), activation_environment(root))
        except Exception as exc:  # validation still runs; the probe reports what is missing
            print(f"dependency preparation failed: {exc}", file=sys.stderr)
    report = validate_plugin_dir(Path(path), probe, entry, require_sdk=require_sdk)
    if as_json:
        print(json.dumps(report.to_dict(), indent=2))
        sys.exit(report.exit_code)
    from rich.markup import escape
    console = _console()
    console.print()
    # Details, warnings and notes quote plugin and catalog-entry text (a reviewed finding's reason):
    # printed literally, never parsed as Rich markup.
    for check_name, ok, detail in report.checks:
        console.print(f"{'[green]✓[/green]' if ok else '[red]✗[/red]'} {escape(check_name)}"
                      + (f" [dim]— {escape(detail)}[/dim]" if detail else ""))
    for warning in report.warnings:
        console.print(f"[yellow]⚠ {escape(warning)}[/yellow]")
    if report.isolation:
        from hermes_cli.plugin_isolation_audit import IsolationReport
        iso = IsolationReport(report.isolation["verdict"], report.isolation["reasons"], report.isolation["notes"])
        console.print(f"{'[green]◆[/green]' if iso.host_ready else '[dim]◇[/dim]'} Isolation [dim]— {iso.summary()}[/dim]")
        for note in iso.notes:
            console.print(f"  [dim]· {escape(note)}[/dim]")
    console.print()
    console.print("[green bold]Validation passed.[/green bold]" if report.ok else "[red bold]Validation failed.[/red bold]")
    sys.exit(report.exit_code)


# ── Dashboard / TUI payloads ─────────────────────────────────────────────────

@same_source_snapshot()
def installed_catalog_state(installed: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Catalog entries merged with local state for the dashboard. *installed* maps every alias (name
    and registry key) of a discovered plugin to ``{"dir", "runtime_status"}``. A catalog name rarely
    equals the manifest name (``hermes-plugin-x`` vs ``x``), so installs are matched through the
    sidecar's ``catalog_name`` first and by name only as a fallback."""
    by_catalog_name: dict[str, dict[str, Any]] = {}
    for local in installed.values():
        sidecar = catalog_install_record(local["dir"], linked=True)
        if sidecar:
            by_catalog_name[str(sidecar["catalog_name"])] = {**local, "sidecar": sidecar}
    entries = []
    for entry in load_catalog_live():
        local = by_catalog_name.get(entry.name) or installed.get(entry.name)
        sidecar = local.get("sidecar") if local else None
        installed_sha = str(sidecar["sha"]) if sidecar and sidecar.get("sha") else None
        entries.append({
            **entry.to_dict(), "sha_short": entry.sha[:7],
            "capability_summary": entry_capability_summary(entry),
            "installed": local is not None, "installed_sha": installed_sha,
            "update_available": bool(installed_sha) and not at_catalog_pin(sidecar or {}, entry.sha),
            "runtime_status": local["runtime_status"] if local else None,
        })
    return {
        "entries": entries,
        "removed": [{"name": r.name, "repo": r.repo, "reason": r.reason, "date": r.date} for r in resolved_removed_entries()],
        "generated_at": datetime.datetime.now(datetime.UTC).isoformat().replace("+00:00", "Z"),
    }


def catalog_row_fields(dir_path, pins: dict[str, str], versions: Optional[dict[str, str]] = None) -> dict[str, Any]:
    """Provenance fields for one installed-plugin row (TUI/desktop ``plugins.manage list``): catalog
    name/tier/installed SHA and, when *pins* has the entry, the current pin (+ its version label from
    *versions*) and ``update_available``."""
    versions = versions or {}
    sidecar = catalog_install_record(dir_path, linked=True)
    if not sidecar:
        return {}
    installed_sha = str(sidecar.get("sha") or "").lower()
    row: dict[str, Any] = {
        "catalog_name": sidecar["catalog_name"], "catalog_tier": str(sidecar.get("tier") or "community"),
        "installed_sha": installed_sha}
    pin = pins.get(str(sidecar["catalog_name"]))
    if pin:
        row["catalog_sha"] = pin
        row["catalog_version"] = versions.get(str(sidecar["catalog_name"])) or None
        row["update_available"] = bool(installed_sha) and not at_catalog_pin(sidecar, pin)
    return row


def installed_source_fields(dir_path) -> dict[str, str]:
    """Where an installed plugin came from and the full commit it is at, for one ``plugins.manage list`` row: a
    Desktop on another machine keeps its copy of the plugin's page at that commit. Read from the installer-owned
    record, never the plugin's own tree; ``{}`` when either is unknown."""
    from hermes_cli.plugins_cmd_git import _EXACT_COMMIT_RE, _canonical_source
    record = _install_record(Path(dir_path)) or {}
    base, _, subdir = str(record.get("source") or "").partition("#")
    revision = str(record.get("revision") or "")
    if not base or not _EXACT_COMMIT_RE.fullmatch(revision):
        return {}
    source = _canonical_source(base, subdir.strip("/") or None)
    if urllib.parse.urlsplit(source).password:  # an ssh URL's, which the scrub leaves alone
        return {}
    return {"installed_source": source, "installed_sha": revision.lower()}


def catalog_pins() -> dict[str, str]:
    """``{catalog_name: pinned_sha}`` from the live catalog; empty on failure (best effort)."""
    try:
        return {e.name: e.sha for e in load_catalog_live()}
    except Exception:
        return {}


def catalog_titles() -> dict[str, str]:
    """``{catalog_name: title}`` for entries that carry one — the Plugins hub server-sentence display
    name. One resolution for a whole listing: callers that annotate every installed plugin must not
    pay a live-catalog fetch per candidate (see ``resolved_removed_entries``); empty on failure."""
    try:
        return {e.name: e.title for e in load_catalog_live() if e.title}
    except Exception:
        return {}


def catalog_versions() -> dict[str, str]:
    """``{catalog_name: version_label}`` for entries that carry one; empty on failure (best effort)."""
    try:
        return {e.name: e.version for e in load_catalog_live() if e.version}
    except Exception:
        return {}


def catalog_rows_maps() -> tuple[dict[str, str], dict[str, str], dict[str, str], set[str]]:
    """Resolve pins, versions, titles and this runtime's defaults in one catalog pass.

    Defaults are already tier- and version-checked by the catalog loader. On a lookup
    failure leave discovery unfiltered, just as we omit update badges.
    """
    try:
        entries = load_catalog_live()
    except Exception:
        return {}, {}, {}, set()
    scope = _same_source_scope.get()
    if scope is not None:  # the listing's same-source lookups reuse this read
        scope.setdefault("entries", entries)
    return ({e.name: e.sha for e in entries},
            {e.name: e.version for e in entries if e.version},
            {e.name: e.title for e in entries if e.title},
            {e.name for e in entries if e.default})
