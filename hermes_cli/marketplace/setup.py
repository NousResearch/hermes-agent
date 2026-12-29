"""Explicit, per-plugin CLI review for an already published Marketplace profile."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from agent.runtime_scope import bind_profile_scope
from hermes_cli import (
    agent_catalog,
    plugin_catalog,
    plugins_cmd,
    plugins_cmd_catalog,
    plugins_cmd_install,
)
from hermes_cli import profile_distribution as distribution
from hermes_cli import profiles
from hermes_cli.marketplace import ownership
from hermes_cli.marketplace.dependencies import (
    Attempt,
    Dependency,
    ReviewChanged,
    inspect_dependencies,
    prepare_dependency,
    verify_dependency,
)
from hermes_cli.plugin_packs import PackError
from hermes_cli.plugins_admission import AdmissionRefused
from hermes_cli.profiles_run_elsewhere import profile_exists_here
from pm.filesystem import is_junction


class SetupError(Exception):
    """A user-facing refusal, never a dump of profile data or installer errors."""


_MISMATCH = "Cannot verify this installed agent against Agents Marketplace. Review the installation before retrying."


def _check_home(profile: str, home: Path) -> None:
    # Reject aliases before binding the target's secrets or refreshing its catalog.
    paths = (
        home.parent,
        home,
        home / "profile.yaml",
        home / distribution.MANIFEST_FILENAME,
        home / "config.yaml",
        home / ".env",
        home / "plugins",
        home / "cache",
    )
    if (
        profile == "default"
        or not home.is_dir()
        or any(p.is_symlink() or is_junction(p) for p in paths)
        or not profile_exists_here(profile)
    ):
        raise SetupError(
            "Choose an existing local profile installed through Agents Marketplace."
        )


def _reviewed_manifest(profile: str, home: Path) -> distribution.DistributionManifest:
    # read_baseline checks profile.yaml's catalog_id. Its release, not legacy
    # display metadata, is authoritative after an update with preserved edits.
    baseline = ownership.read_baseline(home)
    descriptor = distribution.MANIFEST_FILENAME
    raw = ownership.read_bytes(home, descriptor)
    if (
        not baseline
        or not raw
        or baseline.files.get(descriptor)
        != ownership.file_print(descriptor, raw)
    ):
        raise SetupError(_MISMATCH)
    mf = distribution.read_manifest(home, catalog=True)
    if (
        not mf
        or not mf.installed_at
        or baseline.catalog_id != mf.catalog_id
        or baseline.version != mf.version
        or baseline.plugins != tuple(sorted(item.name for item in mf.plugins))
    ):
        raise SetupError(_MISMATCH)
    # A rename moves the directory, not the original distribution manifest.
    if (
        mf.name != profile
        and mf.name not in profiles.read_profile_meta(home)["previous_names"]
    ):
        raise SetupError(_MISMATCH)
    if agent_catalog.is_removed(mf.catalog_id, mf.source):
        raise SetupError("This agent was removed from Agents Marketplace.")
    entry = agent_catalog.lookup_entry(mf.catalog_id)
    if (
        not entry
        or entry.name != mf.catalog_id
        or not entry.version
        or entry.version != mf.version
        or agent_catalog.is_removed(entry.name, entry.repo)
    ):
        raise SetupError(_MISMATCH)
    origin = (
        (f"bundled:{entry.name}", entry.version, "")
        if entry.bundled
        else (entry.repo, entry.sha, entry.subdir)
    )
    # The old preview format did not include exact refs. It cannot authorize setup.
    reviewed = [
        item.model_dump(include={"name", "ref", "required"}) for item in entry.plugins
    ]
    if origin != (mf.source, mf.revision, mf.subdir) or reviewed != [
        p.model_dump() for p in mf.plugins
    ]:
        raise SetupError(_MISMATCH)
    return mf


@dataclass(frozen=True)
class _Target:
    profile: str
    home: Path
    identity: tuple[int, int]
    manifest: distribution.DistributionManifest

    @classmethod
    def load(cls, profile: str, home: Path) -> _Target:
        _check_home(profile, home)
        stat = home.stat()
        return cls(
            profile, home, (stat.st_dev, stat.st_ino), _reviewed_manifest(profile, home)
        )

    def check(self, row: Dependency) -> None:
        if self != self.load(self.profile, self.home):
            raise SetupError(_MISMATCH)
        prepare_dependency(row, profile=self.profile)


def _install(row: Dependency) -> Attempt:
    # Use the CLI's catalog transaction, not cmd_install's process-global env/settings
    # wizard. Do not collect credentials or couple installation to enablement.
    entry = plugin_catalog.get_live_catalog_entry(row.name)
    if (
        not entry
        or entry.sha != row.catalog_ref
        or entry.install_identifier != row.identifier
    ):
        raise ReviewChanged("Catalog pin changed")
    plugins_cmd_install.recorded_install(
        lambda: plugins_cmd_catalog.install_catalog_entry(
            entry, force=False, ref=row.ref, inspected_sha=row.ref
        ),
        catalog_name=row.name,
        identifier=row.identifier,
    )
    return "done"


def _enable(target: _Target, row: Dependency) -> Attempt:
    # Never let a bare-name alias resolve to another plugin (including a built-in).
    tree = target.home / "plugins" / row.plugin_key
    if plugins_cmd._resolved_user_plugin_dir(row.plugin_key) != tree:
        raise ReviewChanged("Plugin selection changed")
    if row.action == "review_capabilities":
        declared = plugins_cmd._declared_capabilities_for_key(row.plugin_key)
        granted = plugins_cmd._run_capability_consent(
            plugins_cmd._console(), row.plugin_key, declared, context="enable"
        )
        return "done" if granted else "declined"
    # Standalone enable admits the shared PM union. Ask the install path's
    # dependency question first, even on retry of a previously disabled plugin.
    manifest = plugins_cmd_install._read_manifest_for_install(tree)
    consented, reason = plugins_cmd._install_plugin_python_deps(
        manifest, tree, plugins_cmd._console()
    )
    if not consented:
        return (
            "declined"
            if getattr(reason, "failure_class", None) == "deps_declined"
            else "failed"
        )
    target.check(row)
    plugins_cmd.cmd_enable(row.plugin_key)
    return "done"


def _attempt(target: _Target, row: Dependency, verb: str) -> Dependency:
    try:
        answer = (
            input(f"{verb} {row.name} for {target.profile}? [y/N/skip] ")
            .strip()
            .lower()
        )
    except (EOFError, KeyboardInterrupt):
        answer = "skip"
    outcome: Attempt
    if answer not in ("y", "yes"):
        decision = "declined" if answer in ("n", "no") else "skipped"
        current = verify_dependency(row, profile=target.profile, outcome="declined")
        print(f"{row.name}: {decision}; profile status: {current.status}")
        return current
    try:
        # Refresh AFTER the prompt. Use that snapshot for preflight and
        # publication only; neither answers nor pins transfer to a retry.
        with (
            plugin_catalog.refresh_catalog_once(),
            plugins_cmd_install.shared_dependency_answers(),
        ):
            target.check(row)
            outcome = (
                _install(row)
                if row.action == "review_install"
                else _enable(target, row)
            )
    except ReviewChanged:
        print("Dependency changed. Review again before retrying.")
        outcome = "failed"
    except (plugins_cmd.PluginOperationError, AdmissionRefused, SystemExit, OSError):
        print("Plugin action failed. Check the plugin in this profile before retrying.")
        outcome = "failed"
    except (KeyboardInterrupt, EOFError):
        outcome = "uncertain"
    current = verify_dependency(row, profile=target.profile, outcome=outcome)
    if outcome == "done" and current.status == row.status:
        current = replace(current, attempt="uncertain")
    print(f"{row.name}: {current.attempt}; profile status: {current.status}")
    return current


def _review(target: _Target, row: Dependency) -> Dependency:
    requirement = "required" if row.required else "optional"
    print(f"\n{row.title or row.name} ({row.name}, {requirement}) — {row.status}")
    print(f"  {row.identifier or 'Requested pin'} @ {row.ref} {row.tier}")
    if row.installed:
        print(
            f"  Installed: {row.plugin_key} @ {row.installed_ref}; enabled: {'yes' if row.enabled else 'no'}"
        )
    if row.description:
        print(f"  {row.description}")
    for label, items in (
        ("Tools", row.provides_tools),
        ("Hooks", row.provides_hooks),
        ("Middleware", row.provides_middleware),
        ("Known issues", row.known_issues),
    ):
        if items:
            print(f"  {label}: {', '.join(items)}")
    if row.requires_env:
        print(f"  Requires: {', '.join(row.requires_env)}")
    if row.action == "review_install" and plugins_cmd._is_tty():
        row = _attempt(target, row, "Install")
    if row.pending_capabilities:
        print(f"  Pending permissions: {', '.join(row.pending_capabilities)}")
    # cmd_enable asks about capabilities itself. Do not follow a refusal
    # with another offer or resume a failed/uncertain install automatically.
    if (
        row.attempt in (None, "done")
        and row.action in ("review_enable", "review_capabilities")
        and plugins_cmd._is_tty()
    ):
        verb = "Enable" if row.action == "review_enable" else "Review permissions for"
        row = _attempt(target, row, verb)
    if row.missing_env:
        print(
            f"  Set in {target.profile}'s Keys settings: {', '.join(row.missing_env)}"
        )
    if row.has_desktop:
        print("  Review the shared Desktop component separately in Plugins.")
    return row


def setup_agent_plugins(profile: str) -> list[Dependency]:
    """Post-install or retry from a CLI. No source, manifest, pin or approval inputs.

    Returns profile configuration status, not service availability. Non-TTY
    callers only inspect. A missing or stale agent review raises SetupError.
    """
    try:
        profile, home = profiles._existing_profile_dir(profile)
    except (ValueError, OSError):
        raise SetupError(
            "Choose an existing local profile installed through Agents Marketplace."
        ) from None
    _check_home(profile, home)
    try:
        with bind_profile_scope(home, hydrate_secrets=False):
            target = _Target.load(profile, home)
            rows = inspect_dependencies(
                [p.model_dump() for p in target.manifest.plugins], profile=profile
            )
            print(
                f"Marketplace plugins for {profile} (agent only; readiness is not a live connection test)."
            )
            if not rows:
                print("No plugin dependencies.")
            results = [_review(target, row) for row in rows]
    except (distribution.DistributionError, PackError, ValueError, OSError):
        raise SetupError(_MISMATCH) from None
    if any(not row.ready for row in results):
        print(f"Review again in a terminal: hermes profile setup {profile}")
    return results
