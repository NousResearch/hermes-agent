"""Review and apply a catalog upgrade to one local agent. Run off the event loop.

Only Add's resolver and staging path supply update inputs. A review authorizes
neither plugin setup nor a different package, profile, or recovery attempt.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from packaging.version import InvalidVersion, Version

from agent.runtime_scope import bind_profile_scope
from hermes_cli import agent_catalog, config_backend, profiles
from hermes_cli import profile_distribution as dist
from hermes_cli.agent_catalog import AgentCatalogEntry
from hermes_cli.config_effective import load_user_config_effective
from hermes_cli.distribution_manifest import reviewed_plugin
from hermes_cli.isolated_scope import scope_to_launch_profile
from hermes_cli.marketplace import install, lifecycle, ownership
from hermes_cli.marketplace.dependencies import Dependency, inspect_declared
from hermes_cli.marketplace.lifecycle import LifecycleError, StalePreview
from hermes_cli.plugins_cmd import PluginOperationError
from hermes_cli.profiles_run_elsewhere import profile_exists_here
from hermes_constants import PROFILE_ID_RE, get_managed_system


@dataclass(frozen=True)
class _Candidate:
    home: Path
    plan: dist.InstallPlan
    preview: lifecycle.UpdatePreview
    tier: str
    plugins: list[Dependency]
    needs_env: tuple[str, ...]  # keys this release newly requires that the copy does not have

    @property
    def can_apply(self) -> bool:
        return all(row.ready for row in self.plugins if row.required)


def _target(key: str, name: str) -> Path:
    if (
        not all(isinstance(v, str) and PROFILE_ID_RE.fullmatch(v) for v in (key, name))
        or name == "default"
    ):
        raise ValueError("Expected an agent ID and a named profile.")
    profiles.validate_profile_name(name)
    if not scope_to_launch_profile([name]) or not profile_exists_here(name):
        raise LifecycleError("This agent is not available here.")
    home = profiles.get_profile_dir(name)
    if ownership.identity(home)[0] != key:
        raise LifecycleError("This copy does not belong to that agent.")
    if get_managed_system(home) or get_managed_system(
        profiles.get_profile_dir("default")
    ):
        raise LifecycleError("Agent updates are disabled on this managed installation.")
    return home


def _stage(entry: AgentCatalogEntry, name: str, stage: Path) -> dist.InstallPlan:
    # Package validation needs this copy's catalog cache. The paused cron import
    # also asks the clock for this profile's timezone. Warm its effective config
    # without a last-good backup so a cold preview doesn't write user state.
    if entry.routines:
        load_user_config_effective(allow_backup=False)
    try:
        plan = install.stage_market_entry(entry, name=name, target_dir=stage)
    except dist.NewerHermesRequired:
        raise
    except (ValueError, PluginOperationError):
        raise LifecycleError("Cannot stage the reviewed agent release.") from None
    # Check what lifecycle will actually consume, not just the returned plan.
    manifest = dist.read_manifest(stage, catalog=True)
    source = f"bundled:{entry.name}" if entry.bundled else entry.repo
    revision = entry.version if entry.bundled else entry.sha
    subdir = "" if entry.bundled else entry.subdir
    if (
        plan.target_dir != stage
        or plan.provenance != source
        or manifest is None
        or manifest != plan.manifest
        or (manifest.name, manifest.catalog_id, manifest.version)
        != (name, entry.name, entry.version)
        or (manifest.source, manifest.revision, manifest.subdir)
        != (source, revision, subdir)
        or [reviewed_plugin(p) for p in manifest.plugins]
        != [reviewed_plugin(p) for p in entry.plugins]
    ):
        raise StalePreview("The staged agent does not match its catalog review.")
    return plan


@contextmanager
def _profile_scope(key: str, name: str) -> Generator[Path, None, None]:
    try:
        home = _target(key, name)
        with bind_profile_scope(home, hydrate_secrets=False):
            config_backend.require_file_tooling("Agent update")
            yield home
    except config_backend.ConfigBackendUnavailable:
        raise LifecycleError(
            "Agent updates require a local configuration backend."
        ) from None
    except InvalidVersion:
        raise LifecycleError(
            "Cannot verify the installed or available agent version."
        ) from None
    except dist.NewerHermesRequired:
        raise
    except (OSError, dist.DistributionError):
        raise LifecycleError(
            "Could not complete the agent update. Refresh before retrying."
        ) from None


def _newer_release(key: str, installed: str) -> AgentCatalogEntry | None:
    entry = install.resolve_market_entry(key)
    if entry.name != key:
        raise StalePreview("The catalog agent changed. Review it again.")
    if (
        not installed
        or not entry.version
        or Version(entry.version) <= Version(installed)
    ):
        return None
    entry.require_supported()
    return entry


@contextmanager
def _candidate(
    key: str, name: str, *, applying: bool = False
) -> Generator[_Candidate | None, None, None]:
    with _profile_scope(key, name) as home:
        baseline = ownership.read_baseline(home)
        installed = baseline.version if baseline else ownership.identity(home)[1]
        entry = _newer_release(key, installed)
        if applying and entry is not None:
            # The saved feed can be hours old and miss a recall. Only a write pays for a download:
            # reviews and setup reads repeat, and must not wait on an unreachable feed each time.
            # When the download fails, the saved and shipped removals still apply.
            agent_catalog.fetch_live_catalog(force=True)
            entry = _newer_release(key, installed)
        if entry is None:
            yield None
            return
        # TMPDIR can be *inside* this profile. Like fresh provisioning, use a
        # hidden unpublished sibling, unique even for concurrent sheet previews.
        with TemporaryDirectory(
            dir=home.parent, prefix=f".{name}.staging-update-"
        ) as tmp:
            stage = Path(tmp)
            plan = _stage(entry, name, stage)
            preview = lifecycle.preview_update(home, stage, tier=entry.tier)
            if (
                preview.installed_version != installed
                or preview.version != entry.version
            ):
                raise StalePreview(
                    "The installed agent or release changed. Review it again."
                )
            if (
                preview.legacy
                and not preview.recovering
                and ownership.read_bytes(home, dist.MANIFEST_FILENAME) is not None
            ):
                raise LifecycleError(
                    "Cannot verify the installed distribution without its receipt."
                )
            plugins = inspect_declared(plan.manifest.plugins, profile=name)
            needs_env = _new_env(home, plan.manifest)
            yield _Candidate(home, plan, preview, entry.tier, plugins, needs_env)


def _new_env(home: Path, manifest: dist.DistributionManifest) -> tuple[str, ...]:
    try:
        current = dist.read_manifest(home, catalog=True, installed=True)
    except dist.DistributionError:  # edited locally: every required key is worth naming
        current = None
    known = {var.name for var in current.env_requires if var.required} if current else set()
    missing = install.missing_env(home, manifest.env_requires)
    return tuple(name for name in missing if name not in known)


def preview_market_update(key: str, name: str) -> dict[str, Any] | None:
    """Review the next release and inspect its plugins without changing this copy."""
    with _candidate(key, name) as candidate:
        if candidate is None:
            return None
        return {
            **asdict(candidate.preview),
            # Both reviews already list these, so an older Desktop shows the key too.
            "changes": (
                *candidate.preview.changes,
                *(f"required key: {name}" for name in candidate.needs_env),
            ),
            "required_env": list(candidate.needs_env),
            "can_apply": candidate.can_apply,
            "plugins": [row.to_dict() for row in candidate.plugins],
        }


def _apply(
    key: str,
    name: str,
    expected_token: str,
    keep_running: Collection[str] = (),
    accept_source: bool = False,
) -> tuple[dist.InstallPlan, lifecycle.UpdatePreview]:
    if not isinstance(expected_token, str) or not expected_token.strip():
        raise ValueError("An update review token is required.")
    with _candidate(key, name, applying=True) as candidate:
        if candidate is None or candidate.preview.token != expected_token:
            raise StalePreview("The update changed. Review it again.")
        if not candidate.can_apply:
            raise LifecycleError(
                "Finish required plugin setup for this agent before updating."
            )
        if _target(key, name) != candidate.home:
            raise StalePreview("The selected agent changed. Review it again.")
        result = lifecycle.apply_update(
            candidate.home,
            candidate.plan.target_dir,
            expected_token=expected_token,
            tier=candidate.tier,
            keep_running=keep_running,
            accept_source=accept_source,
        )
        return replace(
            candidate.plan,
            target_dir=candidate.home,
            existing=True,
            preserves_config=True,
        ), result


def apply_market_update(
    key: str,
    name: str,
    *,
    expected_token: str,
    keep_running: Collection[str] = (),
    accept_source: bool = False,
) -> dict[str, Any]:
    """Resolve, stage and inspect again. Lifecycle rechecks the review under lock."""
    plan, result = _apply(key, name, expected_token, keep_running, accept_source)
    warnings = [
        install.env_warning(var)
        for var in install.missing_env(plan.target_dir, plan.manifest.env_requires)
    ]
    paused = [r.name for r in result.routines if r.pauses and r.id not in keep_running]
    if paused:
        warnings.append(
            f"Paused: {', '.join(paused)}. Read what changed, then turn it back on in Routines."
        )
    if result.conflicts:
        warnings.append("Kept local changes that conflict with this release.")
    if dist.MANIFEST_FILENAME in result.preserved:
        warnings.append(
            "The local distribution manifest was preserved and may not describe this release's setup."
        )
    if result.removed_dependencies:
        warnings.append(
            "This update does not uninstall plugins the agent no longer lists."
        )
    return {"name": name, "version": result.version, "warnings": warnings}


def marketplace_update_callback(
    key: str,
    *,
    expected_token: str,
) -> Callable[[str, dist.DistributionManifest], dist.InstallPlan]:
    """Pass to update_distribution only after the CLI confirms a specific review."""

    def apply(name: str, current: dist.DistributionManifest) -> dist.InstallPlan:
        if current.catalog_id != key:
            raise StalePreview("The installed agent changed. Review it again.")
        plan, _ = _apply(key, name, expected_token)
        return plan

    return apply
