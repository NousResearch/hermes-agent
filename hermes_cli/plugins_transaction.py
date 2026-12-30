"""Publish plugin code and its dependency selection through one recoverable handoff."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
import os
import shutil

# Install-record field: an update left this plugin's Node packages for `hermes plugins enable` to offer.
_NODE_DEPS_PENDING = "node_deps_pending"


@dataclass(frozen=True)
class PendingConsent:
    """What publishing a staged update would do that nobody agreed to yet: *python_dependencies* new to
    the shared environment, *packaging_only* when it installs packages without listing a new requirement
    (a build, extras or dependency groups in its pyproject.toml), *activation_required* when it turns an
    inactive plugin on."""

    python_dependencies: tuple[str, ...] = ()
    packaging_only: bool = False
    activation_required: bool = False

    @property
    def installs_python(self) -> bool:
        return bool(self.python_dependencies) or self.packaging_only


def pending_consent(target: Path, staged: Path, *, assume_deps_consent: bool = False,
                    review_packaging: bool = False) -> PendingConsent:
    """What replacing *target* with *staged* needs consent for, from the effective declaration PM installs.
    *assume_deps_consent* answers the Python question only for a plugin that is already active.
    *review_packaging* also asks when only the inputs that decide what gets installed changed."""
    from pm.plugin_declarations import (
        needs_workspace_member, packaging_inputs, read_python_declaration, unsatisfied_requirements)
    from pm.workspace import staged_plugin_active

    if not staged_plugin_active(staged, target):
        return PendingConsent()  # a disabled plugin's deps are admitted (and consented) by `hermes plugins enable`
    was_active = staged_plugin_active(target, target)
    before, after = read_python_declaration(target), read_python_declaration(staged)
    if not needs_workspace_member(after) or (assume_deps_consent and was_active):
        return PendingConsent(activation_required=not was_active)
    # A plugin this update turns on (e.g. it becomes a default-on model provider) never had its requirements
    # admitted: every one of them is new to the shared environment, however unchanged the manifest is.
    admitted = before.install_requirements if was_active else ()
    added = tuple(spec for spec in unsatisfied_requirements(after) if spec not in admitted)
    if not added and was_active and needs_workspace_member(before):
        installed = packaging_inputs(target, before) if review_packaging else None
        if not review_packaging or (installed is not None and installed == packaging_inputs(staged, after)):
            return PendingConsent()
    return PendingConsent(added, packaging_only=not added, activation_required=not was_active)


_APPROVAL_KEYS = frozenset({"revision", "delta", "python_dependencies", "packaging_only", "activation_required"})


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


@dataclass(frozen=True)
class UpdateReview:
    """Everything one update candidate asks the user, bound to the full *revision* it was read from.

    A client with no terminal gets it back instead of a refusal and returns the same values as its
    approval. Only an equal review is consent: a moved pin or branch, other packages, a wider surface or
    a changed activation compares unequal, so the user is asked again."""

    revision: str
    delta: tuple[tuple[str, tuple[str, ...]], ...] = ()
    pending: PendingConsent = PendingConsent()

    @classmethod
    def from_wire(cls, data: Mapping[str, Any]) -> UpdateReview:
        """The approval a client sent; ``ValueError`` when it is not one."""
        malformed = ValueError("The update approval is malformed; start the update again.")
        if not isinstance(data, Mapping) or set(data) - _APPROVAL_KEYS:
            raise malformed
        # Only an absent key means its default: a falsy value of another type is malformed, not "nothing".
        revision, delta = data.get("revision"), data.get("delta", {})
        specs = data.get("python_dependencies", [])
        flags = [data.get(key, False) for key in ("packaging_only", "activation_required")]
        if not isinstance(revision, str) or not revision or not isinstance(delta, Mapping):
            raise malformed
        if (not all(isinstance(flag, bool) for flag in flags) or not _is_str_list(list(delta))
                or not all(_is_str_list(items) for items in (specs, *delta.values()))):
            raise malformed
        return cls.of(revision, delta, PendingConsent(tuple(specs), *flags))

    @classmethod
    def of(cls, revision: str, delta: Mapping[str, list[str]], pending: PendingConsent) -> UpdateReview:
        return cls(revision, tuple(sorted((key, tuple(values)) for key, values in delta.items())), pending)


@dataclass(frozen=True)
class ReviewGate:
    """Settles a non-interactive update against *approval*, what the user answered to an earlier review
    (None: nothing was asked yet). *delta(manifest, staged)* is the widened surface that needs a yes.
    *review_packaging*: see :func:`pending_consent`."""

    name: str
    target: Path
    approval: UpdateReview | None = None
    delta: Callable[[dict, Path], dict[str, list[str]]] = lambda _manifest, _staged: {}
    assume_deps_consent: bool = False
    review_packaging: bool = False
    on_approved: Callable[[], None] = lambda: None

    def covers(self, revision: str) -> bool:
        """Whether an accepted caution scan still applies: it was given for the approval's revision."""
        return self.approval is None or self.approval.revision == revision

    def settle(self, revision: str, manifest: dict, staged: Path, *, final: bool = True) -> None:
        """Return when nothing needs consent, or when *approval* is exactly this review. An approval that no
        longer matches is void even when the candidate now asks for less: the user answered another one.
        Before npm runs (not *final*) the approval may also name a Desktop entry *staged* does not have yet,
        because npm can generate it; the *final* check then decides."""
        from hermes_cli.plugins_cmd_catalog import RepinConsentRequired, _desktop_surface

        delta = self.delta(manifest, staged)
        pending = pending_consent(self.target, staged, assume_deps_consent=self.assume_deps_consent,
                                  review_packaging=self.review_packaging)
        review, approved = UpdateReview.of(revision, delta, pending), self.approval or UpdateReview(revision)
        if not final and not _desktop_surface(staged):
            if review == replace(approved, delta=tuple(item for item in approved.delta if item[0] != "desktop")):
                return
        if review != approved:
            raise RepinConsentRequired(self.name, revision, delta, pending)
        self.on_approved()


def recover_plugin_publication(project: Path, row: dict, journal: Path) -> None:
    """Recover a shipped caller's row through the stdlib boot-journal owner."""
    from hermes_cli.runtime_state import _recover_plugin_publication

    _recover_plugin_publication(project, row, journal)


def node_deps_pending(target: Path) -> bool:
    """Whether an update left the Node packages of the plugin at *target* for enable to offer."""
    from hermes_cli.plugins_cmd_catalog import _install_record

    return (_install_record(target) or {}).get(_NODE_DEPS_PENDING) is True


def record_node_deps(record: dict, *, pending: bool) -> dict:
    """*record* saying whether the plugin's Node packages wait for enable (absent: nothing waits)."""
    kept = {key: value for key, value in record.items() if key != _NODE_DEPS_PENDING}
    return {**kept, _NODE_DEPS_PENDING: True} if pending else kept


def _consent_active_replacement(staged: Path, target: Path, *, node: bool = True) -> bool:
    """Ask for the dependencies of a *staged* tree that will be active; ``PluginOperationError`` on a no,
    False when it will be inactive. *node* False leaves the Node question to the caller."""
    from hermes_cli import plugins_cmd
    from pm.workspace import staged_plugin_active

    if not staged_plugin_active(staged, target):
        return False
    consented, reason = plugins_cmd._install_plugin_python_deps(
        plugins_cmd._read_manifest_for_install(staged), staged, plugins_cmd._console(), node=node)
    if not consented:
        outcome = ("Reinstall declined: {}. The installed plugin and active environment are unchanged."
                   if target.exists() else "Install declined: {}. Nothing was installed.")
        # The refusal carries its closed class (plugins_cmd_install._ConsentRefusal).
        from hermes_cli.observability.shared_metrics_fields import tagged_failure_class

        raise plugins_cmd.PluginOperationError(
            outcome.format(reason), failure_class=tagged_failure_class(reason) or "other")
    return True


def publish_plugin(staged: Path, target: Path, old_metadata: dict, new_metadata: dict,
                   *, target_digest: str | None = None, require_consent: bool = False,
                   assume_consent: bool = False) -> None:
    """Publish *staged* into *target*. *assume_consent* is consent the caller
    already holds (``--yes-deps``, or a memory-provider migration under
    ``security.allow_lazy_installs``): the active-replacement consent veto is
    skipped, so an unattended install carries that decision instead of being
    refused non-interactively. An update asks its own questions before it calls this
    (:func:`_refresh_declared_dependencies`) and passes no *require_consent*."""
    from pm.client import sync_venv
    from pm.plugin_inputs import StagedUpdate
    from pm.store import tree_digest

    if require_consent and not assume_consent:
        _consent_active_replacement(staged, target)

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
    settle: Callable[[bool], None] | None = None,
) -> bool:
    """The one step every update prepares its *staged* tree with, right before publication.

    Dependency changes carried by an update clear the same gates as an install. Every question is
    settled before npm runs. Returns whether the plugin's Node packages were left for enable.

    New Python requirements install packages into the shared environment: install and
    reinstall prompt for that, so an update prompts too, and an unattended one (dashboard,
    ``plugins.auto_apply`` from the gateway) is REFUSED rather than consented on the user's
    behalf. *assume_deps_consent* (used by active ``tier: official`` catalog re-pins) skips that
    refusal/prompt only when the plugin is already active; disabled or inactive installs and an
    inactive plugin turning itself on (for example via ``kind: model-provider``) still require
    consent. *settle(final)* replaces the question for a client that reviews without a terminal: it raises
    unless the user approved this candidate, before npm runs and again (*final*) on what is published.
    """
    if settle is None:
        _ask_about_dependencies(target, staged, manifest, interactive=interactive,
                                assume_deps_consent=assume_deps_consent)
        return _rebuild_node_deps(target, staged)
    settle(False)
    left_for_enable = _rebuild_node_deps(target, staged)
    settle(True)
    return left_for_enable


def _rebuild_node_deps(target: Path, staged: Path) -> bool:
    """Publication replaces the whole tree, so a Node sidecar the user accepted earlier is rebuilt in the
    staged copy when its package.json/lock moved (custom pulls copy a stale node_modules; catalog re-pins
    and subdirectory re-clones come without one). Only a plugin that is active before and after the update
    gets that; for any other True says enable has to offer it. Packages an earlier update left stay left,
    active or not: only a yes at enable installs them. The first package.json of a plugin is left for enable
    too; one that was there without its packages is a no the user gave. Whatever is left, the packages
    already on disk stay with the plugin."""
    from hermes_cli import plugins_cmd as pc
    from hermes_cli.runtime_state import _bytes
    from pm.workspace import install_node_sidecar, staged_plugin_active

    if not (staged / "package.json").is_file():
        return False
    if not node_deps_pending(target):
        if not (target / "node_modules").is_dir():
            return not (target / "package.json").is_file() and not (staged / "node_modules").is_dir()
        if (staged / "node_modules").is_dir() and all(
                _bytes(target / name) == _bytes(staged / name) for name in ("package.json", "package-lock.json")):
            return False
    if node_deps_pending(target) or not (
            staged_plugin_active(target, target) and staged_plugin_active(staged, target)):
        _keep_node_modules(target, staged)
        return True
    reason = install_node_sidecar(staged, explicit=True)
    if reason:
        raise pc.PluginOperationError(
            f"Node dependencies could not be refreshed: {reason}. "
            "The installed plugin and active environment are unchanged.")
    return False


def _keep_node_modules(target: Path, staged: Path) -> None:
    """Copy the installed node_modules into a *staged* tree that comes without one, links as links, the way a
    Git pull's staged copy has it."""
    from hermes_cli import plugins_cmd as pc

    source, kept = target / "node_modules", staged / "node_modules"
    if not source.is_dir() or os.path.lexists(kept):
        return
    try:
        if source.is_symlink():
            kept.symlink_to(os.readlink(source), target_is_directory=True)
        else:
            shutil.copytree(source, kept, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
    except OSError as exc:  # shutil.Error included
        raise pc.PluginOperationError(
            f"The installed Node packages could not be kept: {exc}. "
            "The installed plugin and active environment are unchanged.") from exc


def refresh_recloned_dependencies(target: Path, staged: Path, manifest: dict, *, interactive: bool) -> bool:
    """:func:`_refresh_declared_dependencies` for a subdirectory re-clone without a review. An active plugin
    gets the Python question a reinstall asks, once; a terminal user who never accepted its Node packages is
    then offered them."""
    from hermes_cli import plugins_cmd as pc
    from hermes_cli.plugins_cmd_install import _enable_command, _offer_node_deps
    from pm.workspace import staged_plugin_active

    consented = False

    def _settle(_final: bool) -> None:
        nonlocal consented
        consented = consented or _consent_active_replacement(staged, target, node=False)

    never_accepted = not (target / "node_modules").is_dir() and not node_deps_pending(target)
    left_for_enable = _refresh_declared_dependencies(target, staged, manifest, interactive=interactive, settle=_settle)
    if (interactive and never_accepted and (staged / "package.json").is_file()
            and staged_plugin_active(target, target) and staged_plugin_active(staged, target)):
        retry = _enable_command(target.name) if left_for_enable else f"hermes plugins update {target.name}"
        if _offer_node_deps(str(manifest.get("name") or target.name), staged, pc._console(),
                            retry=f"run `{retry}` again to retry"):
            return False
    return left_for_enable


def _ask_about_dependencies(target: Path, staged: Path, manifest: dict, *, interactive: bool,
                            assume_deps_consent: bool) -> None:
    """The terminal/unattended questions of an update: new Python packages, or turning the plugin on."""
    from hermes_cli import plugins_cmd as pc

    pending = pending_consent(target, staged, assume_deps_consent=assume_deps_consent)
    if not pending.installs_python:
        consent_turning_on(target, staged, manifest, interactive=interactive)
        return
    added = pending.python_dependencies
    if not interactive:
        raise pc.PluginOperationError(
            f"The update declares new Python dependencies ({', '.join(added) or 'in its pyproject.toml'}); "
            f"run `hermes plugins update {target.name}` in a terminal to review them.",
            failure_class="deps_declined")
    consented, reason = pc._consent_python_deps(manifest.get("name", target.name), added, pc._console())
    if not consented:
        raise pc.PluginOperationError(
            f"Update declined: {reason}. The installed plugin and active environment are unchanged.")


@contextmanager
def _scan_block_names(revision: str) -> Iterator[None]:
    """A scan block raised inside carries the full commit it read, for the client's answer."""
    from hermes_cli.plugins_cmd import PluginScanBlocked

    try:
        yield
    except PluginScanBlocked as exc:
        exc.revision = revision
        raise


def _covered(review: ReviewGate | None, revision: str) -> bool:
    return review is None or review.covers(revision)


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
    review: ReviewGate | None = None,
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
    findings a catalog re-pin's scan let through, for the caller's ``warnings``. *review* settles every
    consent question for a client with no terminal, and holds *force* to the revision the user saw."""
    import tempfile

    from hermes_cli import plugins_cmd as pc
    from hermes_cli.plugins_cmd_catalog import RepinConsentRequired, refuse_if_installed_removed
    from hermes_cli.plugins_cmd_git import _refuse_foreign_checkout
    from pm.store import tree_digest

    target = target.resolve()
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
    before = tree_digest(target)
    with tempfile.TemporaryDirectory(prefix=".update-", dir=target.parent) as directory:
        staged = Path(directory) / "plugin"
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
            candidate = catalog_entry.sha if catalog_entry else revision
            with _scan_block_names(candidate):
                pc._scan_merged_tree(staged, source, merged, force=force and _covered(review, candidate),
                                     scan_decision_cb=scan_decision_cb,
                                     reviewed_pin=catalog_entry is not None,
                                     reviewed=catalog_entry.reviewed_scan_findings if catalog_entry else (),
                                     notes=scan_notes)
            pc._copy_example_files(staged, pc._console())
            was_pending = node_deps_pending(target)
            left_for_enable = _refresh_declared_dependencies(
                target, staged, manifest, interactive=interactive, assume_deps_consent=assume_deps_consent,
                settle=None if review is None else lambda final: review.settle(candidate, manifest, staged, final=final),
            )
            if tree_digest(target) != before:
                raise pc.PluginOperationError("Plugin files changed while preparing the update; retry.")
            record["revision"] = revision
            record = record_node_deps(record, pending=left_for_enable)
            if new_target == target and tree_digest(staged) == before and left_for_enable == was_pending:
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
