"""Publish plugin code and its dependency selection through one recoverable handoff."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any
import shutil


def recover_plugin_publication(project: Path, row: dict, journal: Path) -> None:
    """Recover a shipped caller's row through the stdlib boot-journal owner."""
    from hermes_cli.runtime_state import _recover_plugin_publication

    _recover_plugin_publication(project, row, journal)


def publish_plugin(staged: Path, target: Path, old_metadata: dict, new_metadata: dict,
                   *, target_digest: str | None = None, require_consent: bool = False,
                   assume_consent: bool = False) -> None:
    """Publish *staged* into *target*. *assume_consent* is consent the caller
    already holds (``--yes-deps``, or a memory-provider migration under
    ``security.allow_lazy_installs``): the active-replacement consent veto is
    skipped, so an unattended install carries that decision instead of being
    refused non-interactively."""
    from pm.client import sync_venv
    from pm.plugin_inputs import StagedUpdate
    from pm.store import tree_digest

    if require_consent and not assume_consent:
        from hermes_cli import plugins_cmd
        from pm.workspace import staged_plugin_active

        if staged_plugin_active(staged, target):
            consented, reason = plugins_cmd._install_plugin_python_deps(
                plugins_cmd._read_manifest_for_install(staged), staged, plugins_cmd._console())
            if not consented:
                outcome = ("Reinstall declined: {}. The installed plugin and active environment are unchanged."
                           if target.exists() else "Install declined: {}. Nothing was installed.")
                # The refusal carries its closed class (plugins_cmd_install._ConsentRefusal).
                from hermes_cli.observability.shared_metrics_fields import tagged_failure_class

                raise plugins_cmd.PluginOperationError(
                    outcome.format(reason), failure_class=tagged_failure_class(reason) or "other")

    sync_venv(explicit=True, plugins=StagedUpdate({
        "staged": str(staged.resolve()), "target": str(target.absolute()),
        "old_metadata": old_metadata, "new_metadata": new_metadata,
        "target_digest": target_digest if target_digest is not None else (tree_digest(target) if target.exists() else None),
    }))


def consent_turning_on(target: Path, staged: Path, manifest: dict, *, interactive: bool) -> None:
    """An update that turns the inactive installed plugin *target* on (*staged* declares
    ``kind: model-provider``, which loads without a ``plugins.enabled`` entry) asks first in a terminal,
    like ``hermes plugins enable``; with nobody to ask it is refused. A *staged* declaring Python
    requirements gets this answer from the dependency question instead, which covers every requirement
    of a plugin turning on."""
    from hermes_cli import plugins_cmd as pc
    from pm.plugin_declarations import needs_workspace_member, read_python_declaration
    from pm.workspace import staged_plugin_active

    if not staged_plugin_active(staged, target) or staged_plugin_active(target, target):
        return
    try:
        if needs_workspace_member(read_python_declaration(staged)) and interactive:
            return
    except Exception as exc:
        raise pc.PluginOperationError(
            f"Invalid Python dependency declaration: {exc}", failure_class="manifest_invalid"
        ) from exc
    name = str(manifest.get("name") or target.name)
    if not (interactive and pc._is_tty()):
        raise pc.PluginOperationError(
            f"The new version of '{name}' declares kind: model-provider, which turns the plugin on; "
            f"run `hermes plugins update {target.name}` in a terminal to review it.")
    pc._console().print(f"\n[bold]{name}[/bold] is not enabled. Its new version declares kind: model-provider, "
                        "so it would load without an entry in plugins.enabled.")
    if not pc._ask_yes("  Update it and turn it on? [y/N]: "):
        raise pc.PluginOperationError(
            f"Update declined: the new version would turn '{name}' on. The installed plugin is unchanged.")


def _refresh_declared_dependencies(
    target: Path,
    staged: Path,
    manifest: dict,
    *,
    interactive: bool,
    assume_deps_consent: bool = False,
) -> None:
    """Dependency changes carried by an update clear the same gates as an install.

    New Python requirements install packages into the shared environment: install and
    reinstall prompt for that, so an update prompts too, and an unattended one (dashboard,
    ``plugins.auto_apply`` from the gateway) is REFUSED rather than consented on the user's
    behalf. *assume_deps_consent* (used by active ``tier: official`` catalog re-pins) skips that
    refusal/prompt only when the plugin is already active; disabled or inactive installs and an
    inactive plugin turning itself on (for example via ``kind: model-provider``) still require
    consent. Publication replaces
    the whole tree, so a Node sidecar the user accepted earlier is rebuilt in the staged copy
    when its package.json/lock moved (custom pulls copy a stale node_modules; catalog re-pins
    clone without one).
    """
    from hermes_cli import plugins_cmd as pc
    from hermes_cli.runtime_state import _bytes
    from pm.plugin_declarations import needs_workspace_member, read_python_declaration, unsatisfied_requirements
    from pm.workspace import install_node_sidecar, staged_plugin_active

    if (target / "node_modules").is_dir() and (staged / "package.json").is_file() and (
            not (staged / "node_modules").is_dir()
            or any(_bytes(target / name) != _bytes(staged / name) for name in ("package.json", "package-lock.json"))):
        reason = install_node_sidecar(staged, explicit=True)
        if reason:
            raise pc.PluginOperationError(
                f"Node dependencies could not be refreshed: {reason}. "
                "The installed plugin and active environment are unchanged.")
    if not staged_plugin_active(staged, target):
        return  # a disabled plugin's deps are admitted (and consented) by `hermes plugins enable`
    before, after = read_python_declaration(target), read_python_declaration(staged)
    after_needs = needs_workspace_member(after)
    if not after_needs:
        consent_turning_on(target, staged, manifest, interactive=interactive)
        return
    # A plugin this update turns on (e.g. it becomes a default-on model provider) never had its requirements
    # admitted: every one of them is new to the shared environment, however unchanged the manifest is.
    was_active = staged_plugin_active(target, target)
    before_needs = was_active and needs_workspace_member(before)
    admitted = before.install_requirements if was_active else ()
    added = tuple(spec for spec in unsatisfied_requirements(after) if spec not in admitted)
    if not added and before_needs:
        return
    # Defense-in-depth on was_active: callers only pass assume_deps_consent for active installs,
    # and an inactive plugin flipping to kind: model-provider must still get consent.
    if assume_deps_consent and was_active:
        return
    if not interactive:
        raise pc.PluginOperationError(
            f"The update declares new Python dependencies ({', '.join(added) or 'in its pyproject.toml'}); "
            f"run `hermes plugins update {target.name}` in a terminal to review them.",
            failure_class="deps_declined")
    consented, reason = pc._consent_python_deps(manifest.get("name", target.name), added, pc._console())
    if not consented:
        raise pc.PluginOperationError(
            f"Update declined: {reason}. The installed plugin and active environment are unchanged.")


def _unreadable_plugin_tree(target: Path, exc: OSError):
    """The refusal for an installed tree this process cannot read back: names the entry, keeps the plugin."""
    from hermes_cli.plugins_cmd import PluginOperationError
    from hermes_dir_acl import unusable_dir_remedy

    entry = Path(exc.filename) if exc.filename else target
    try:
        where = f"'{entry.relative_to(target).as_posix()}' in it" if entry != target else "its folder"
    except ValueError:  # a junction's own target, outside the tree
        where = f"'{entry}'"
    return PluginOperationError(
        f"Plugin '{target.name}' was not updated (plugin kept, needs attention): {where} cannot be read "
        f"({exc.strerror or exc}). Nothing was changed. To repair, {unusable_dir_remedy(entry)}",
        failure_class="permission" if isinstance(exc, PermissionError) else "filesystem_error",
    )


def _installed_tree_digest(target: Path) -> str:
    """``tree_digest`` of the installed tree, with an unreadable file answered like an unreadable dir."""
    from pm.store import tree_digest

    try:
        return tree_digest(target)
    except OSError as exc:
        raise _unreadable_plugin_tree(target, exc) from exc


def _require_readable_plugin_dir(target: Path, *, no_git: bool = False) -> None:
    """Refuse an update whose installed tree this process cannot read, before anything is staged.

    ``_carry_user_files`` walks that tree to keep the user's config and data and names the root
    whatever entry it tripped on, so a directory an elevated run left Administrators-owned (#168540)
    surfaced only as "Could not preserve user files" — after discovery had already dropped the plugin
    from ``plugins list``. Walk the same pruned tree here, so the refusal names the entry and the
    repair ``hermes_dir_acl`` gives for it. *no_git* prunes as a subdirectory install's carry does.
    """
    from hermes_cli.plugins_cmd_catalog import _user_tree_dirs

    def _refuse(exc: OSError) -> None:
        if isinstance(exc, (FileNotFoundError, NotADirectoryError)) and Path(exc.filename or "") == target:
            return  # nothing is installed there; the caller's own not-found refusal speaks
        raise _unreadable_plugin_tree(target, exc) from exc

    for _here, _files, _links in _user_tree_dirs(target, None if no_git else [], _refuse):
        pass


def update_plugin(
    target: Path,
    *,
    catalog_entry=None,
    interactive: bool = False,
    force: bool = False,
    scan_decision_cb: Callable[[Any], bool] | None = None,
    carry_user_files: Callable[[Path], list[str]] | None = None,
    surface_gate: Callable[[dict, Path], None] = lambda _manifest, _staged: None,
    scan_notes: list[str] | None = None,
    assume_deps_consent: bool = False,
) -> str:
    """Prepare a catalog re-pin or custom Git pull without changing the live tree.

    *interactive*: a terminal user is present to consent to newly declared dependencies;
    the dashboard and the gateway's auto-apply pass False and get a refusal instead unless
    *assume_deps_consent* is True for an already-active plugin (active ``tier: official`` catalog re-pins).
    Every update is scanned: *force* accepts a caution verdict (the user already saw it), and
    *scan_decision_cb(result)* may accept one by asking; a dangerous verdict always blocks.
    *carry_user_files(staged)* may merge user-owned state into the staged tree before
    manifest validation, example-file generation, dependency preparation and publication; it
    returns the carried paths so a scan block can attribute findings to them.
    *surface_gate(manifest, staged)* may raise (``RepinConsentRequired`` for a widened plugin) to
    refuse the candidate before it is scanned or published. *scan_notes* collects the maintainer-reviewed
    findings a catalog re-pin's scan let through, for the caller's ``warnings``."""
    from hermes_cli import plugins_cmd as pc
    from hermes_cli.plugins_cmd_catalog import RepinConsentRequired, refuse_if_installed_removed
    from hermes_cli.plugins_cmd_git import _refuse_foreign_checkout
    from pm.filesystem import staging_dir
    from pm.store import tree_digest

    target = target.resolve()
    _require_readable_plugin_dir(target)
    metadata = pc._read_install_metadata()
    record = dict(metadata.get(target.name, {}))
    if catalog_entry is None and record.get("pinned"):
        raise pc.PluginOperationError(f"Plugin '{target.name}' is pinned; reinstall with an explicit --ref to change it.")
    source = catalog_entry.install_identifier if catalog_entry else str(record.get("source") or "")
    if not source or (catalog_entry is None and not (target / ".git").is_dir()):
        raise pc.PluginOperationError(f"Plugin '{target.name}' has no owned Git checkout; reinstall from its source.")
    feed_revision = None
    if catalog_entry is None:
        from hermes_cli.plugins_provenance import Provenance, ProvenanceClass
        from hermes_cli.plugins_updates import check_local_provenance, default_fetch, parse_feed_yml

        checked = check_local_provenance(Provenance(target.name, ProvenanceClass.GIT, target, record))
        if checked.needs_fixing:
            raise pc.PluginOperationError(checked.needs_fixing)
        if record.get("update_url"):
            feed = parse_feed_yml(default_fetch(record["update_url"]))
            proposed = (feed.get("artifacts") or {}).get("git", "")
            if pc._EXACT_COMMIT_RE.fullmatch(proposed):
                feed_revision = proposed.lower()
            elif proposed not in (source, source.split("#", 1)[0]):
                raise pc.PluginOperationError("Update feed must select a commit or the recorded Git source.")
            if feed.get("min_hermes"):
                pc._check_manifest_version({"requires_hermes": feed["min_hermes"]}, target.name)
    refuse_if_installed_removed(target.name, target)
    before = _installed_tree_digest(target)
    with staging_dir(target.parent, ".update-") as directory:
        staged = directory / "plugin"
        try:
            if catalog_entry:
                git_url, subdir = pc._resolve_git_url(source)
                revision = pc._clone_plugin_repo(staged, git_url, catalog_entry.sha, subdir)
                staged = pc._resolve_subdir_within(staged, subdir) if subdir else staged
                output = f"Updated to catalog pin {revision}"
                catalog_record = {
                    "name": catalog_entry.name,
                    "repo": catalog_entry.repo,
                    "tier": catalog_entry.tier,
                    "pin": catalog_entry.sha,
                    "sha": revision,
                }
                record.update(
                    catalog=catalog_record,
                    pinned=True,
                    source=pc._canonical_source(git_url, subdir),
                )
                record.pop("catalog_name", None)
                record.pop("catalog_tier", None)
                from hermes_cli.plugins_cmd_catalog import write_catalog_sidecar_record
                write_catalog_sidecar_record(staged, catalog_record, revision)
            else:
                # Copy Git metadata and local changes. Autostash only ever touches the copy.
                shutil.copytree(target, staged, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
                if feed_revision:
                    git = pc._resolve_git_executable()
                    _refuse_foreign_checkout(git, target)
                    status = pc._git_or_raise(git, target, "status", "--porcelain", failure_prefix="Could not inspect plugin edits: ")
                    if status.stdout.strip():
                        raise pc.PluginOperationError("Pinned feed update has local changes; save them before updating.")
                    pc._checkout_exact_revision(staged, git, feed_revision)
                    output = f"Updated to feed commit {feed_revision}"
                else:
                    ok, output = pc._git_pull_plugin_dir(staged)
                    if not ok:
                        raise pc.PluginOperationError(output)
                revision = pc._git_head_revision(staged, pc._resolve_git_executable())
            merged = carry_user_files(staged) if carry_user_files is not None else None
            manifest = pc._read_manifest_for_install(staged)
            surface_gate(manifest, staged)
            installed_name = str(manifest.get("name") or target.name)
            if catalog_entry is None and installed_name != target.name:
                raise pc.PluginOperationError("The updated plugin changed its installed name; reinstall it explicitly.")
            try:
                new_target = pc._sanitize_plugin_name(installed_name, target.parent)
            except ValueError as exc:
                raise pc.PluginOperationError(str(exc)) from exc
            if new_target != target and new_target.exists():
                raise pc.PluginOperationError(
                    f"The updated plugin renamed itself to '{installed_name}', but that plugin already exists.")
            pc._check_manifest_version(manifest, installed_name)
            # A catalog re-pin checked out exactly ``catalog_entry.sha``, so its reviewed findings apply
            # (to files still holding the pinned bytes: the scan drops them for carried-over files).
            pc._scan_merged_tree(staged, source, merged, force=force, scan_decision_cb=scan_decision_cb,
                                 reviewed_pin=catalog_entry is not None,
                                 reviewed=catalog_entry.reviewed_scan_findings if catalog_entry else (),
                                 notes=scan_notes)
            pc._copy_example_files(staged, pc._console())
            _refresh_declared_dependencies(
                target, staged, manifest, interactive=interactive, assume_deps_consent=assume_deps_consent,
            )
            if _installed_tree_digest(target) != before:
                raise pc.PluginOperationError("Plugin files changed while preparing the update; retry.")
            record["revision"] = revision
            if new_target == target and tree_digest(staged) == before:
                return output
            publish_plugin(
                staged,
                new_target,
                metadata,
                {**metadata, installed_name: record},
                target_digest=before if new_target == target else None,
            )
            return output
        except (pc.PluginOperationError, RepinConsentRequired):
            raise
        except Exception as exc:
            raise pc.PluginOperationError(f"Plugin '{target.name}' update was not published: {exc}") from exc
