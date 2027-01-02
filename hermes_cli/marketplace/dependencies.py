"""Profile-local agent dependencies: resolve, hand off for review, verify on disk.

This module never installs, enables, grants, updates or removes a plugin. Desktop's
normal catalog dialog and the interactive CLI own those decisions and PM admission.
The caller supplies the agent's declarations, NOT an installer URL or approvals.
Ready here means configured for the next session, not a live service/credential test
or a claim about Desktop's separate, shared UI inventory.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Collection, Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

from agent.runtime_scope import bind_profile_scope, bind_state, scope_for_profile
from agent.secret_scope import get_secret
from hermes_cli import plugin_catalog as catalog
from hermes_cli import (
    plugin_packs,
    plugins_cmd,
    plugins_cmd_catalog,
    plugins_cmd_install,
)
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.config_effective import load_user_config_effective
from hermes_cli.plugin_capabilities import (
    parse_declared_capabilities,
    plugin_capability_granted,
)
from hermes_cli.plugin_identity import installed_trees
from hermes_cli.plugins_cmd_inspect import detect_components
from hermes_cli.plugins_manifest import requires_hermes_error
from hermes_cli.profiles import get_profile_dir, normalize_profile_name
from hermes_cli.profiles_run_elsewhere import profile_exists_here
from hermes_yaml import YAMLError
from pm.filesystem import is_junction
from pm.plugin_declarations import manifest_version_error

Status = Literal[
    "preview",
    "missing",
    "disabled",
    "needs_setup",
    "needs_consent",
    "ready",
    "incompatible",
    "recalled",
    "version_conflict",
    "conflict",
    "not_found",
    "unverified",
]
Attempt = Literal["done", "declined", "failed", "uncertain", "restart_required"]
_ACTIONS = {
    "missing": "review_install",
    "disabled": "review_enable",
    "needs_setup": "configure",
    "needs_consent": "review_capabilities",
}
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ReviewChanged(ValueError):
    """Discard a stale review; inspect again rather than replaying its decision."""


@dataclass(frozen=True)
class Dependency:
    profile: str
    name: str
    ref: str
    required: bool
    status: Status = "unverified"
    title: str = ""
    tier: str = ""
    description: str = ""
    catalog_ref: str = ""
    identifier: str = ""
    requires_hermes: str = ""
    platforms: tuple[str, ...] = ()
    known_issues: tuple[str, ...] = ()
    provides_tools: tuple[str, ...] = ()
    provides_hooks: tuple[str, ...] = ()
    provides_middleware: tuple[str, ...] = ()
    requires_env: tuple[str, ...] = ()
    missing_env: tuple[str, ...] = ()
    installed: bool = False
    installed_ref: str = ""
    plugin_key: str = ""
    enabled: bool = False
    has_desktop: bool | None = None
    pending_capabilities: tuple[str, ...] = ()
    attempt: Attempt | None = None
    removed_reason: str = ""

    @property
    def ready(self) -> bool:
        return self.status == "ready" and self.attempt not in (
            "uncertain",
            "failed",
            "restart_required",
        )

    @property
    def action(self) -> str | None:
        if self.attempt in ("uncertain", "restart_required"):
            return None
        return _ACTIONS.get(self.status)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "ready": self.ready, "action": self.action}


def is_unsupported(row: dict) -> bool:
    """Whether a reported row is one :func:`inspect_dependencies` left unresolved on purpose: it has a
    title but no commit. The catalog gives a row both or neither."""
    unresolved = bool(row.get("title")) and not row.get("ref")
    return unresolved and row.get("status") in ("incompatible", "recalled")


def _declarations(
    plugins: list[dict], profile: str, unsupported: Collection[str] = ()
) -> list[Dependency]:
    if not isinstance(plugins, list):
        raise plugin_packs.PackError("Agent plugins must be a list.")
    rows = []
    seen = set()
    for i, item in enumerate(plugins):
        label = f"agent plugin #{i + 1}"
        if not isinstance(item, dict) or item.keys() - {"name", "ref", "required"}:
            raise plugin_packs.PackError(
                f"Invalid {label}: expected name and optional required."
            )
        # An older manifest's ``ref`` is read and ignored: the plugin catalog decides the commit.
        name, required = item.get("name"), item.get("required", True)
        if (
            not isinstance(name, str)
            or not catalog._NAME_RE.fullmatch(name)
            or name in seen
        ):
            raise plugin_packs.PackError(
                f"Invalid or duplicate catalog name for {label}."
            )
        if not isinstance(required, bool):
            raise plugin_packs.PackError(f"Invalid required flag for {label}.")
        if name in unsupported:
            rows.append(
                Dependency(profile, name, "", required, "incompatible", title=name)
            )
        else:
            rows.append(Dependency(profile, name, "", required))
        seen.add(name)
    return rows


def _with_env(row: Dependency, names: list[str]) -> Dependency:
    if not all(isinstance(n, str) and _ENV_NAME.fullmatch(n) for n in names):
        raise ValueError("Invalid plugin environment declaration")
    required = tuple(dict.fromkeys((*row.requires_env, *names)))
    return replace(row, requires_env=required)


def _admit(
    row: Dependency,
    entries: list[catalog.PluginCatalogEntry],
    removed: list[catalog.RemovedEntry],
) -> Dependency:
    if hit := catalog.match_removed(row.name, removed):
        return replace(row, status="recalled", removed_reason=hit.reason or "")
    hits = [e for e in entries if e.name == row.name]
    if len(hits) != 1:
        return replace(row, status="conflict" if hits else "not_found")
    (entry,) = hits
    if hit := (
        catalog.match_removed(entry.repo, removed)
        or catalog.match_removed(entry.install_identifier, removed)
    ):
        return replace(row, status="recalled", removed_reason=hit.reason or "")
    row = replace(
        row,
        title=entry.title or entry.name,
        tier=entry.tier,
        ref=entry.sha,
        catalog_ref=entry.sha,
        description=entry.description,
        requires_hermes=entry.requires_hermes,
        platforms=tuple(entry.platforms),
        known_issues=tuple(entry.known_issues),
    )
    url, subdir = plugins_cmd._resolve_git_url(entry.install_identifier)
    if (
        not catalog.is_https_url(url)
        or url != entry.repo
        or (subdir or "") != entry.subdir
        or (subdir and ("\\" in subdir or ".." in subdir.split("/")))
        or plugins_cmd._canonical_source(url, subdir) != entry.install_identifier
    ):
        return row
    caps = entry.capabilities
    try:
        plugins_cmd_catalog.refuse_incompatible_catalog_entry(entry)
    except plugins_cmd.PluginOperationError:
        # Only an earlier installed release can still count. It needs the source and the keys.
        return replace(
            _with_env(row, caps.requires_env),
            status="incompatible",
            identifier=entry.install_identifier,
        )
    return replace(
        _with_env(row, caps.requires_env),
        status="preview",
        identifier=entry.install_identifier,
        provides_tools=tuple(caps.provides_tools),
        provides_hooks=tuple(caps.provides_hooks),
        provides_middleware=tuple(caps.provides_middleware),
    )


def _catalog_block(record: dict) -> dict:
    # catalog_install_record migrates old records in place. Inspection must not write
    # or adopt an in-tree sidecar; only read the two installer-owned layouts.
    if isinstance(record.get("catalog"), dict):
        return record["catalog"]
    return {
        "name": record.get("catalog_name"),
        "sha": record.get("revision"),
        "pin": record.get("revision"),
        "repo": str(record.get("source") or "").partition("#")[0],
    }


def _linked_records(records: dict) -> dict:
    """Give a pinned clone of an entry's own source the link the Plugins page shows for it.

    Computed from this catalog read and never stored. Unpinned clones and entries with
    more than one installed claimant stay unlinked.
    """
    linked = {}
    with plugins_cmd_catalog.same_source_snapshot():
        for key, record in records.items():
            if not _catalog_block(record).get("name"):
                block = plugins_cmd_catalog.same_source_link(key, record)
                record = {**record, "catalog": block} if block else record
            linked[key] = record
    return linked


def _observe(row: Dependency, tree: Path, record: dict, cfg: dict) -> Dependency:
    """Report what is installed/selected even when a pin moved or was recalled."""
    key = tree.name
    revision = record.get("revision")
    selection = cfg.get("plugins") or {}
    memory = cfg.get("memory") or {}
    if not isinstance(selection, dict) or not isinstance(memory, dict):
        raise ValueError("Invalid plugin selection")
    enabled = (
        plugins_cmd._plugin_status(
            key,
            selection.get("enabled", []),
            selection.get("disabled", []),
            key,
            source="user",
            dir_path=tree,
            active={memory.get("provider")},
        )
        == "enabled"
    )
    sha = (
        revision
        if isinstance(revision, str) and catalog._SHA_RE.fullmatch(revision)
        else ""
    )
    return replace(
        row, installed=True, installed_ref=sha, plugin_key=key, enabled=enabled
    )


def _installed(row: Dependency, tree: Path, record: dict, cfg: dict) -> Dependency:
    block = _catalog_block(record)
    if (
        record.get("source") != row.identifier
        or block.get("repo") != row.identifier.partition("#")[0]
        or not row.installed_ref
        or block.get("sha") != row.installed_ref
    ):
        return replace(row, status="conflict")
    # The installer records ``pin`` only for a commit the catalog had reviewed, so an earlier release
    # still counts. One picked by hand with ``--ref`` does not, unless the catalog is there now.
    current = plugins_cmd_catalog.at_catalog_pin(block, row.catalog_ref)
    if not current and not catalog._SHA_RE.fullmatch(str(block.get("pin") or "")):
        return replace(row, status="version_conflict")
    if current and row.status == "incompatible":
        return row
    key = tree.name
    actual = plugins_cmd_install._installed_revision_for_consent(tree, key)
    if not catalog._SHA_RE.fullmatch(actual):
        return replace(row, status="unverified")
    if actual != row.installed_ref:
        return replace(row, status="version_conflict", installed_ref=actual)
    components = detect_components(tree, key)
    if not components["agent"] or components["agent_name"] != key:
        return replace(row, status="conflict")
    manifest = plugins_cmd_install._read_manifest_for_install(tree)
    if manifest_version_error(manifest, key) or requires_hermes_error(manifest):
        return replace(row, status="incompatible")
    declared = parse_declared_capabilities(manifest.get("capabilities"), key)
    pending = tuple(c for c in declared if not plugin_capability_granted(key, c, cfg))
    env = manifest.get("requires_env") or []
    if not isinstance(env, list):
        return replace(row, status="unverified")
    if not current and manifest.get("requires_env") is not None:
        # An earlier release answers for its own keys, even none. Some name them only in the catalog.
        row = replace(row, requires_env=())
    row = _with_env(row, [v.get("name") if isinstance(v, dict) else v for v in env])
    status: Status = (
        "disabled" if not row.enabled else "needs_consent" if pending else "ready"
    )
    return replace(
        row,
        has_desktop=components["desktop"],
        pending_capabilities=pending,
        status=status,
    )


def _resolve(
    row: Dependency,
    root: Path,
    records: dict,
    trees: dict,
    cfg: dict,
    removed: list[catalog.RemovedEntry],
) -> Dependency:
    matches = [
        key
        for key, record in records.items()
        if _catalog_block(record).get("name") == row.name
    ]
    if not matches:
        if row.status != "missing":
            return row
        slot = root / row.name
        if (
            slot.exists()
            or slot.is_symlink()
            or any(row.name in ids for ids in trees.values())
            or any(rec.get("source") == row.identifier for rec in records.values())
        ):
            return replace(row, status="conflict")
        return row
    if len(matches) != 1:
        return replace(row, status="conflict")
    (key,) = matches
    tree = root / key
    if (
        tree not in trees
        or key not in trees[tree]
        or tree.is_symlink()
        or is_junction(tree)
    ):
        return replace(row, status="conflict")
    record = records[key]
    row = _observe(row, tree, record, cfg)
    # The installed source can have been recalled after the listing moved to
    # another repository. A prior manual allow_removed never transfers here.
    source = str(record.get("source") or "").partition("#")[0]
    repo = str(_catalog_block(record).get("repo") or "")
    for candidate in (key, source, repo):
        if hit := catalog.match_removed(candidate, removed):
            return replace(row, status="recalled", removed_reason=hit.reason or "")
    if row.status not in ("missing", "incompatible") or not row.ref:
        return row
    return _installed(row, tree, record, cfg)


def _unsupported_state(
    row: Dependency,
    root: Path,
    records: dict,
    trees: dict,
    cfg: dict,
    removed: list[catalog.RemovedEntry],
) -> Dependency:
    """What a profile has of a plugin whose entry is not fully read. Never looked up in the catalog, so
    it gets no commit and no action."""
    if hit := catalog.match_removed(row.name, removed):
        row = replace(row, status="recalled", removed_reason=hit.reason or "")
    try:
        found = _resolve(row, root, records, trees, cfg, removed)
    except _READ_ERRORS:
        return row
    return row if found.status == "conflict" else found


_READ_ERRORS = (
    ConfigBackendUnavailable,
    OSError,
    ValueError,
    TypeError,
    YAMLError,
    plugins_cmd.PluginOperationError,
    subprocess.TimeoutExpired,
)


def _inspect_rows(
    rows: list[Dependency], root: Path, catalog_only: bool
) -> list[Dependency]:
    entries = catalog.load_catalog_live()
    removed = catalog.resolved_removed_entries()
    if not catalog_only:
        cfg = load_user_config_effective(fail_closed=True, backup=False)
        records = plugins_cmd._read_install_metadata()
        if not all(isinstance(r, dict) for r in records.values()):
            return rows
        records = _linked_records(records)
        trees = installed_trees(root)
    result = []
    for original in rows:
        if original.status == "incompatible":
            result.append(
                original
                if catalog_only
                else _unsupported_state(original, root, records, trees, cfg, removed)
            )
            continue
        try:
            row = _admit(original, entries, removed)
            refused = row.status == "incompatible"
            if not catalog_only:
                if row.status == "preview":
                    row = replace(row, status="missing")
                row = _resolve(row, root, records, trees, cfg, removed)
            if refused and row.status not in ("ready", "disabled", "needs_consent"):
                row = replace(row, requires_env=())
            if not catalog_only:
                if row.requires_env:
                    missing = tuple(
                        n for n in row.requires_env if not (get_secret(n) or "").strip()
                    )
                    row = replace(
                        row,
                        missing_env=missing,
                        status="needs_setup"
                        if missing and row.status == "ready"
                        else row.status,
                    )
        except _READ_ERRORS:
            row = original
        result.append(row)
    return result


def inspect_dependencies(
    plugins: list[dict],
    *,
    profile: str,
    catalog_only: bool = False,
    unsupported: Collection[str] = (),
) -> list[Dependency]:
    """Inspect one live local agent, in declaration order. Call off the event loop.

    Before Add, use catalog_only=True with the browsing profile for public catalog
    metadata only. Never present that profile's setup or installs as the new agent's.
    As in Plugins, reads may refresh the public catalog cache. No plugin import,
    secret-source execution or connection test. Names in ``unsupported`` are reported
    as incompatible or recalled and never looked up in the catalog.
    """
    profile = normalize_profile_name(profile)
    rows = _declarations(plugins, profile, unsupported)
    if not rows:
        return []
    home = get_profile_dir(profile)
    if not profile_exists_here(profile) or not home.is_dir():
        raise FileNotFoundError("Agent profile is not available here.")
    root = home / "plugins"
    try:
        if catalog_only:
            with bind_state(scope_for_profile(home), secrets={}, defer_terminal=True):
                return _inspect_rows(rows, root, True)
        if (
            root.is_symlink()
            or is_junction(root)
            or (root / ".install-metadata.json").is_symlink()
        ):
            return rows
        with bind_profile_scope(home, hydrate_secrets=False):
            return _inspect_rows(rows, root, False)
    except _READ_ERRORS:
        return rows  # Corrupt or unavailable state is never an invitation to install.


def inspect_declared(plugins: Iterable[Any], *, profile: str) -> list[Dependency]:
    """:func:`inspect_dependencies` for the plugins a parsed manifest declares."""
    plugins = list(plugins)
    return inspect_dependencies(
        [p.model_dump(include={"name", "ref", "required"}) for p in plugins],
        profile=profile,
        unsupported={p.name for p in plugins if p.unsupported},
    )


def _reread(reviewed: Dependency, profile: str) -> Dependency:
    if (
        normalize_profile_name(profile) != reviewed.profile
        or reviewed.status == "preview"
    ):
        raise ReviewChanged(
            "Inspect the target agent before reviewing its dependencies."
        )
    declaration = {"name": reviewed.name, "required": reviewed.required}
    unsupported = {reviewed.name} if is_unsupported(asdict(reviewed)) else ()
    return inspect_dependencies([declaration], profile=profile, unsupported=unsupported)[0]


def prepare_dependency(reviewed: Dependency, *, profile: str) -> Dependency:
    """Preflight a single review or retry; this result is not capability consent."""
    if not reviewed.action:
        raise ReviewChanged("No dependency action is available.")
    current = _reread(reviewed, profile)
    if current != replace(reviewed, attempt=None):
        raise ReviewChanged("Dependency state changed. Review again.")
    return current


def verify_dependency(
    reviewed: Dependency, *, profile: str, outcome: Attempt = "done"
) -> Dependency:
    """Read back after an ordinary Plugins operation. Never trust the install reply alone."""
    if outcome not in ("done", "declined", "failed", "uncertain", "restart_required"):
        raise ValueError("Unknown plugin operation outcome.")
    current = _reread(reviewed, profile)
    if current.identifier and current.identifier != reviewed.identifier:
        raise ReviewChanged("Plugin catalog source changed.")
    return replace(current, attempt=outcome)
