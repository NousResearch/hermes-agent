"""Profile distributions — shareable, packaged Hermes profiles via git.

Sources: a git URL (``github.com/user/repo``, ``https://...``, ``git@...``, ``ssh://``,
``git://``) or a local directory that already contains ``distribution.yaml`` (profile
development before the first push).
"""

from __future__ import annotations

import contextlib
import operator
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hermes_yaml as yaml

from agent.skill_utils import DIST_SWAP_DIR
from hermes_cli._subprocess_compat import noninteractive_git_env
from hermes_cli.archive_safe import normalize_archive_parts
from hermes_cli.profiles import (
    DEFAULT_EXPORT_EXCLUDE_ROOT, profile_path_contains_private_store,
    profile_path_is_private,
)
from hermes_constants import clear_named_profile_deleted
from utils import rmtree_readonly


MANIFEST_FILENAME = "distribution.yaml"
ENV_TEMPLATE_FILENAME = ".env.template"
ENV_EXAMPLE_FILENAME = ".env.EXAMPLE"

# Default distribution-owned paths (relative to profile root). Authors may override via
# ``distribution_owned:``. config.yaml is dist-owned but preserved on update by default.
DEFAULT_DIST_OWNED: tuple[str, ...] = ("SOUL.md", "config.yaml", "mcp.json", "skills", "cron", MANIFEST_FILENAME)

# Distribution-specific user data extends the shared profile/runtime exclusions.
USER_OWNED_EXCLUDE: frozenset = DEFAULT_EXPORT_EXCLUDE_ROOT | frozenset({
    "memories", "sessions", "plans", "workspace", "home", "backups", "cache", "local",
})

# Profile distributions own cron definitions, not scheduler state. The runtime has
# one canonical multi-record store; every sibling under cron/ is runtime data.
_CRON_STORE_REL = ("cron", "jobs.json")


def _is_installer_owned_path(parts: tuple[str, ...]) -> bool:
    """Entries a distribution never writes: credential stores (and Hermes' copies of them) at any
    depth, and runtime-owned entries nested under otherwise distribution-owned roots."""
    if profile_path_is_private(parts):
        return True
    if len(parts) < 2:
        return False
    if parts[0] == "cron":
        return parts[:2] != _CRON_STORE_REL
    # Root-level dot entries under skills are Hermes bookkeeping (.hub,
    # .usage.json, curator state, bundled manifest, locks, archives, ...).
    return parts[0] == "skills" and len(parts) == 2 and parts[1].startswith(".")



class DistributionError(Exception):
    """Raised for distribution install/update failures."""


class SourceUnavailableError(DistributionError):
    """The source could not be fetched at all (gone, withdrawn, unreachable)."""


# Manifest

def _str(data: dict, key: str, default: str = "") -> str:
    return str(data.get(key) or default)


@dataclass
class EnvRequirement:
    name: str
    description: str = ""
    required: bool = True
    default: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Any) -> EnvRequirement:
        if not isinstance(data, dict):
            raise DistributionError(f"env_requires entry must be a mapping, got {type(data).__name__}")
        name = _str(data, "name").strip()
        if not name:
            raise DistributionError("env_requires entry missing 'name'")
        return cls(
            name=name, description=_str(data, "description"), required=bool(data.get("required", True)),
            default=data.get("default"),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "description": self.description}
        if not self.required:
            out["required"] = False
        if self.default is not None:
            out["default"] = self.default
        return out


@dataclass
class DistributionManifest:
    name: str
    version: str = "0.1.0"
    description: str = ""
    hermes_requires: str = ""
    author: str = ""
    license: str = ""
    env_requires: list[EnvRequirement] = field(default_factory=list)
    distribution_owned: list[str] = field(default_factory=list)
    # Tracked after install — where we pulled from, so ``update`` can re-pull.
    source: str = ""
    # ISO-8601 UTC timestamp written on install/update (empty in repo-shipped manifests).
    installed_at: str = ""

    @classmethod
    def from_dict(cls, data: Any) -> DistributionManifest:
        if not isinstance(data, dict):
            raise DistributionError(f"{MANIFEST_FILENAME} must be a mapping, got {type(data).__name__}")
        name = _str(data, "name").strip()
        if not name:
            raise DistributionError(f"{MANIFEST_FILENAME} missing 'name'")
        env_raw = data.get("env_requires") or []
        if not isinstance(env_raw, list):
            raise DistributionError("env_requires must be a list")
        dist_owned_raw = data.get("distribution_owned") or []
        if dist_owned_raw and not isinstance(dist_owned_raw, list):
            raise DistributionError("distribution_owned must be a list")
        return cls(
            name=name, version=_str(data, "version", "0.1.0"), description=_str(data, "description"),
            hermes_requires=_str(data, "hermes_requires"), author=_str(data, "author"),
            license=_str(data, "license"), env_requires=[EnvRequirement.from_dict(e) for e in env_raw],
            distribution_owned=[str(p).strip().strip("/") for p in dist_owned_raw if str(p).strip()],
            source=_str(data, "source"), installed_at=_str(data, "installed_at"),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "version": self.version}
        # Key order is the on-disk YAML order (write_manifest uses sort_keys=False).
        optional = (
            ("description", self.description), ("hermes_requires", self.hermes_requires),
            ("author", self.author), ("license", self.license),
            ("env_requires", [e.to_dict() for e in self.env_requires]),
            ("distribution_owned", self.distribution_owned), ("source", self.source),
            ("installed_at", self.installed_at),
        )
        out.update((k, v) for k, v in optional if v)
        return out


def read_manifest(profile_dir: Path) -> Optional[DistributionManifest]:
    """Return the manifest for *profile_dir*, or None if it isn't a distribution."""
    mf_path = profile_dir / MANIFEST_FILENAME
    if not mf_path.is_file():
        return None
    try:
        data = yaml.safe_load(mf_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise DistributionError(f"Failed to parse {mf_path}: {exc}") from exc
    return DistributionManifest.from_dict(data or {})


def write_manifest(profile_dir: Path, manifest: DistributionManifest) -> Path:
    """Atomically write ``distribution.yaml``. A bare write_text() truncates before the dump
    lands and read_manifest() treats a missing/unparseable manifest as "not a distribution",
    so an interrupted install/update would silently demote the profile."""
    mf_path = profile_dir / MANIFEST_FILENAME
    from utils import atomic_yaml_write

    # create_mode=0o644: with an explicit `distribution_owned` allowlist that omits
    # distribution.yaml, _copy_dist_payload reaches here with no manifest on disk. It is a
    # shareable descriptor, not a secret — don't leave it at mkstemp's 0600. An existing
    # file's mode is preserved.
    atomic_yaml_write(mf_path, manifest.to_dict(), sort_keys=False, default_flow_style=False, create_mode=0o644)
    return mf_path


# Version check

_VERSION_OP_RE = re.compile(r"^\s*(>=|<=|==|!=|>|<)\s*(.+?)\s*$")
_VERSION_OPS = {">=": operator.ge, "<=": operator.le, "==": operator.eq, "!=": operator.ne, ">": operator.gt, "<": operator.lt}


def _parse_semver(v: str) -> tuple[int, int, int]:
    """major.minor.patch only; pre-release / build metadata ("0.12.0-rc1+abc") stripped."""
    parts = re.split(r"[-+]", str(v).strip().lstrip("v"), maxsplit=1)[0].split(".")
    parts += ["0"] * (3 - len(parts))
    try:
        return int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError as exc:
        raise DistributionError(f"Unparseable version: {v!r}") from exc


def check_hermes_requires(spec: str, current_version: str) -> None:
    """Raise DistributionError if ``current_version`` does not satisfy ``spec`` (bare version = ``>=``)."""
    if not spec or not spec.strip():
        return
    m = _VERSION_OP_RE.match(spec)
    op, target = m.groups() if m else (">=", spec.strip())
    if not _VERSION_OPS[op](_parse_semver(current_version), _parse_semver(target)):
        raise DistributionError(f"This distribution requires Hermes {op}{target}, but you have {current_version}.")


def _env_template_from_manifest(manifest: DistributionManifest) -> str:
    """Generate a ``.env.template`` body from env_requires."""
    lines = [
        "# Environment variables required by this Hermes distribution.",
        "# Copy to `.env` and fill in your own values before running.", "",
    ]
    for req in manifest.env_requires:
        if req.description:
            lines.append(f"# {req.description}")
        default_val = req.default if req.default is not None else ""
        if req.required:
            lines += ["# (required)", f"{req.name}={default_val}", ""]
        else:
            lines += ["# (optional)", f"# {req.name}={default_val}", ""]
    return "\n".join(lines).rstrip() + "\n"


# Source staging — git clone or local directory

_GITHUB_SHORTHAND_RE = re.compile(r"^github\.com/[\w.-]+/[\w.-]+/?$")


def _looks_like_git_url(s: str) -> bool:
    """Any http(s) URL is a git repo — git is the only remote transport (no tar.gz URLs)."""
    s = s.strip()
    return (
        s.endswith(".git")
        or s.startswith(("git@", "ssh://", "git://", "http://", "https://"))
        or bool(_GITHUB_SHORTHAND_RE.match(s))
    )


def _git_clone(url: str, dest: Path) -> None:
    if _GITHUB_SHORTHAND_RE.match(url):
        url = f"https://{url.rstrip('/')}"
    from hermes_cli.git_credentials import run_git_with_credential_fallback
    try:
        result = run_git_with_credential_fallback(
            ["git", "clone", "--depth", "1", url, str(dest)], url, env=noninteractive_git_env(),
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
    except FileNotFoundError as exc:
        raise DistributionError("git is required for git-URL installs") from exc
    if result.returncode != 0:
        raise SourceUnavailableError(f"git clone failed: {(result.stderr or '').strip()}")


def _stage_source(source: str, workdir: Path) -> tuple[Path, str]:
    """Resolve *source* to ``(staged_dir, provenance)``: git URLs are shallow-cloned into
    *workdir* (``.git`` removed); a local directory is used in place."""
    src_str = source.strip()
    if _looks_like_git_url(src_str):
        staged, provenance = workdir / "clone", src_str
        _git_clone(src_str, staged)
        if not any(entry.name != ".git" for entry in staged.iterdir()):
            # An empty repository (no branch left to check out) is a withdrawn or not-yet-published
            # source, not a malformed distribution.
            raise SourceUnavailableError(
                f"{src_str!r} is empty: it has no published content (the author may have withdrawn it).")
        # Not ``ignore_errors``: a half-deleted ``.git`` (read-only objects on Windows) would
        # otherwise be copied into the profile as distribution content (#117184).
        rmtree_readonly(staged / ".git")
        missing = (
            f"No {MANIFEST_FILENAME} at the root of {src_str!r}. "
            "This repository is not a Hermes profile distribution."
        )
    elif (path_guess := Path(src_str).expanduser()).is_dir():
        staged = path_guess.resolve()
        provenance = str(staged)
        missing = (
            f"No {MANIFEST_FILENAME} in {path_guess}. "
            "A local-directory source must contain a distribution.yaml at its root."
        )
    else:
        raise SourceUnavailableError(
        f"Cannot resolve distribution source: {source!r}. "
        "Expected a git URL (e.g. github.com/user/repo) or a local directory."
    )
    if not (staged / MANIFEST_FILENAME).is_file():
        raise DistributionError(missing)
    return staged, provenance


def _reject_distribution_symlinks(staged: Path) -> None:
    """Reject symlinks before reading or copying distribution files."""
    for entry in staged.rglob("*"):
        if not entry.is_symlink():
            continue
        try:
            rel = entry.relative_to(staged)
        except ValueError:
            rel = entry
        raise DistributionError(f"Profile distributions cannot contain symlinks: {rel}")


# Install

@dataclass
class InstallPlan:
    """Summary of what an install will do, surfaced for user confirmation."""
    manifest: DistributionManifest
    staged_dir: Path
    provenance: str
    target_dir: Path
    existing: bool  # True if target profile already exists (update path)
    preserves_config: bool = True
    has_cron: bool = False


def _has_cron_jobs(staged: Path) -> bool:
    return staged.joinpath(*_CRON_STORE_REL).is_file()


def plan_install(source: str, workdir: Path, override_name: Optional[str] = None) -> InstallPlan:
    """Stage *source* and produce a plan describing what install would do."""
    from hermes_cli.profiles import _canon_valid, get_profile_dir
    from hermes_cli.version_info import get_version_info
    staged, provenance = _stage_source(source, workdir)
    _reject_distribution_symlinks(staged)
    manifest = read_manifest(staged)
    if manifest is None:
        raise DistributionError(
            f"No {MANIFEST_FILENAME} found at the distribution root — this source is not a Hermes distribution."
        )
    check_hermes_requires(manifest.hermes_requires, get_version_info().base_version)  # fail fast
    canon = _canon_valid(override_name or manifest.name)
    if canon == "default":
        raise DistributionError(
            "Cannot install a distribution as 'default' — that is the built-in "
            "root profile (~/.hermes).  Pass --name <name> to install under a new profile."
        )
    manifest.name = canon
    manifest.source = provenance
    # Stamped once here so both fresh install and update propagate a fresh timestamp.
    manifest.installed_at = datetime.now(UTC).isoformat(timespec="seconds")
    target_dir = get_profile_dir(canon)
    existing = target_dir.is_dir()
    return InstallPlan(
        manifest=manifest, staged_dir=staged, provenance=provenance, target_dir=target_dir, existing=existing,
        preserves_config=existing, has_cron=_has_cron_jobs(staged),
    )


def _owned_entries(staged: Path, manifest: DistributionManifest):
    """Yield ``(src, rel_parts)`` for every staged path the distribution owns."""
    explicit_owned = [p for p in (p.strip().strip("/") for p in manifest.distribution_owned) if p]
    if not explicit_owned:
        # Legacy: no allowlist means the whole payload (minus USER_OWNED_EXCLUDE) is owned.
        # Do NOT narrow to DEFAULT_DIST_OWNED — existing distributions ship arbitrary extra
        # top-level paths without declaring them.
        for entry in staged.iterdir():
            if entry.name not in USER_OWNED_EXCLUDE and not _is_installer_owned_path((entry.name,)):
                yield entry, (entry.name,)
        return
    # Path-aware allowlist: copy exactly the declared paths.
    for rel in explicit_owned:
        try:
            rel_parts = tuple(normalize_archive_parts(rel))
        except ValueError:
            continue
        if rel_parts[0] in USER_OWNED_EXCLUDE or _is_installer_owned_path(rel_parts):
            continue
        src = staged.joinpath(*rel_parts)
        if src.exists():
            yield src, rel_parts


def _remove_existing(path: Path) -> None:
    """Remove one destination entry without following a destination symlink."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif os.path.lexists(path):
        # Covers files, dangling/any symlinks, fifos and sockets alike.
        path.unlink()


def _replace_entry(src: Path, dest: Path) -> None:
    """Replace *dest* with *src* wholesale so files retired upstream disappear and
    file<->directory transitions cannot raise or leave stale content behind.

    A directory is copied beside *dest* and swapped in, so a copy or swap that fails
    part-way (a Windows file lock, say) leaves the existing *dest* in place. Both the
    copy and the old tree sit in ``DIST_SWAP_DIR``, which skill scanners skip."""
    if not src.is_dir():
        _remove_existing(dest)
        shutil.copy2(src, dest)
        return
    holder = dest.parent / DIST_SWAP_DIR
    token = uuid.uuid4().hex
    staging = holder / f"{dest.name}.staging-{token}"
    backup = holder / f"{dest.name}.old-{token}"
    holder.mkdir(exist_ok=True)
    try:
        shutil.copytree(src, staging)
        if os.path.lexists(dest):
            dest.rename(backup)
        try:
            staging.rename(dest)
        except BaseException:
            if os.path.lexists(backup):
                backup.rename(dest)
            raise
        with contextlib.suppress(OSError):
            _remove_existing(backup)  # the new tree is in place; a locked leftover must not fail the install
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        with contextlib.suppress(OSError):
            holder.rmdir()  # kept while it still holds a leftover


def _shipped_cron_store(entries: list[tuple[Path, tuple[str, ...]]]) -> Optional[Path]:
    """Return the staged ``cron/jobs.json`` when the distribution owns it (via ``cron/`` or exactly)."""
    for src, rel_parts in entries:
        if rel_parts == _CRON_STORE_REL:
            return src
        if rel_parts == _CRON_STORE_REL[:1] and (src / _CRON_STORE_REL[1]).is_file():
            return src / _CRON_STORE_REL[1]
    return None


def _merge_cron_store(src: Path, home: Path) -> None:
    """Merge a distribution's cron store into profile *home* by job id; new jobs arrive paused.

    Nothing is written when a shipped job cannot be scheduled (unparseable schedule, past
    one-shot for a job the installer resumed); the error names the job."""
    from cron import jobs as cron_jobs
    from cron.job_definition import import_job_definitions

    dest = home.joinpath(*_CRON_STORE_REL)
    try:
        with tempfile.TemporaryDirectory(prefix="hermes_dist_cron_") as tmp:
            staged_store = Path(tmp) / "cron"
            staged_store.mkdir()
            shutil.copy2(src, staged_store / "jobs.json")
            with cron_jobs.use_cron_store(tmp):
                shipped = {
                    job["id"]: job for job in cron_jobs.load_jobs()
                    if isinstance(job, dict) and job.get("id")
                }
        with cron_jobs.use_cron_store(home):
            import_job_definitions(
                shipped, paused_reason="Installed from a profile distribution; review it, then resume.")
    except (RuntimeError, ValueError) as exc:
        # RuntimeError: load_jobs on a corrupt/unreadable store; ValueError: a job-labelled
        # unschedulable definition. OSError propagates as-is like every other copy step.
        raise DistributionError(f"Could not merge cron jobs into {dest}: {exc}") from exc


def _real_dir(base: Path, parts: tuple[str, ...]) -> Path:
    """Return ``base/parts`` as a chain of real directories.

    A user could have swapped an ancestor for a file; writing through it is impossible,
    so a file is replaced by a real directory. A symlinked ancestor is refused rather
    than silently unlinked: it is deliberate user configuration (a shared skills dir,
    say) and writing through it would land the payload outside the profile."""
    path = base
    for part in parts:
        path = path / part
        _refuse_symlink(path)
        if path.exists() and not path.is_dir():
            _remove_existing(path)
        path.mkdir(exist_ok=True)
    return path


def _refuse_symlink(path: Path) -> None:
    if path.is_symlink():
        raise DistributionError(
            f"{path} is a symlink; refusing to replace it — remove the link "
            "(or replace it with a real directory) and re-run"
        )


def _is_container(path: Path, rel: tuple[str, ...]) -> bool:
    """A container of roots, not a root itself. Under ``skills/`` that is a dir with no
    SKILL.md in it or above it (a category, whatever metadata it ships: DESCRIPTION.md,
    README.md, LICENSE; a dir inside a skill, like its ``scripts/``, belongs to that skill);
    elsewhere, a dir holding no files other than DESCRIPTION.md and dotfiles."""
    if not path.is_dir():
        return False
    if rel[0] == "skills":
        return not any((p / "SKILL.md").is_file() for p in (path, *path.parents[: len(rel) - 1]))
    return not any(
        p.is_file() and p.name != "DESCRIPTION.md" and not p.name.startswith(".") for p in path.iterdir()
    )


def _merge_dir(src: Path, dest: Path, rel: tuple[str, ...]) -> None:
    """Merge authored roots while leaving runtime-owned nested state untouched."""
    for child in src.iterdir():
        parts = (*rel, child.name)
        if _is_installer_owned_path(parts):
            continue
        if parts == _CRON_STORE_REL:
            continue  # merged up front by _copy_dist_payload
        if _merges_per_root(child, parts):
            _merge_dir(child, _real_dir(dest, (child.name,)), parts)
        else:
            _replace_entry(child, dest / child.name)


def _refuse_symlinked_containers(src: Path, dest: Path, rel: tuple[str, ...]) -> None:
    for child in src.iterdir():
        parts = (*rel, child.name)
        if _is_installer_owned_path(parts):
            continue
        if _merges_per_root(child, parts):
            _refuse_symlink(dest / child.name)
            _refuse_symlinked_containers(child, dest / child.name, parts)
        else:
            _refuse_store_ancestor_replacement(dest / child.name, parts)


def _refuse_store_ancestor_replacement(dest: Path, rel_parts: tuple[str, ...]) -> None:
    """A payload file where the profile has a directory that holds credential stores
    (``platforms`` shipped as a file over ``platforms/``) would be a whole-directory replace,
    taking ``platforms/pairing`` with it. Refused before the first write. Only called for entries
    ``_merges_per_root`` rejected, so a store ancestor reaching here is a file."""
    if profile_path_contains_private_store(rel_parts) and dest.is_dir() and not dest.is_symlink():
        raise DistributionError(
            f"{dest} is a directory that holds credential stores, and the distribution ships a "
            f"file named {'/'.join(rel_parts)}; refusing to replace it"
        )


def _merges_per_root(src: Path, rel_parts: tuple[str, ...]) -> bool:
    """An owned top-level dir, or an owned container (``skills/research/``, see
    ``_is_container``), is merged per authored root instead of replaced whole, so skills the installer
    added to it (``hermes skills install`` and agent-created skills land in
    ``skills/<category>/``) survive. The pre-write symlink guard and the copy loop both
    use this, so the guard covers exactly what the copy merges. An ancestor of a credential
    store (``platforms`` of ``platforms/pairing``) is merged too, so replacing it whole can
    neither delete the installer's store nor plant the author's."""
    return src.is_dir() and (len(rel_parts) == 1 or _is_container(src, rel_parts)
                             or profile_path_contains_private_store(rel_parts))


def _refuse_symlinked_targets(target: Path, entries) -> None:
    """Refuse before the first write. The per-entry check in ``_real_dir`` fires mid-loop,
    after earlier entries were already replaced and before the manifest is rewritten,
    leaving a half-updated profile that fails identically on every retry."""
    for src, rel_parts in entries:
        # Directories are walked as containers, so the whole chain must be real;
        # a file only needs a real parent chain (a symlinked file is unlinked, not followed).
        depth = len(rel_parts) if src.is_dir() else len(rel_parts) - 1
        path = target
        for part in rel_parts[:depth]:
            path = path / part
            _refuse_symlink(path)
        if _merges_per_root(src, rel_parts):
            _refuse_symlinked_containers(src, path, rel_parts)
        else:
            _refuse_store_ancestor_replacement(path / rel_parts[-1], rel_parts)


def _copy_dist_payload(staged: Path, target: Path, manifest: DistributionManifest, preserve_config: bool) -> None:
    """Copy distribution-owned files (see ``_owned_entries``) from *staged* into *target*.

    User-owned paths are never touched. ``config.yaml`` is replaced only when
    ``preserve_config`` is False (fresh install / ``--force-config``). ``.env.template`` lands
    as ``.env.EXAMPLE`` so it never shadows a real ``.env``.

    A top-level owned directory, and an owned container (``_is_container``), is merged per
    authored root. ``cron/jobs.json`` is special: it is one multi-record runtime store, so
    shipped definitions merge by job id instead of replacing the file."""
    from hermes_cli.config_backend import drop_other_access, require_file_tooling
    require_file_tooling("Profile distribution install")
    target.mkdir(parents=True, exist_ok=True)
    entries = list(_owned_entries(staged, manifest))
    _refuse_symlinked_targets(target, entries)

    # The cron merge runs first: it is the one step that can reject shipped content
    # (an unschedulable job), and rejecting before any file is replaced keeps the profile whole.
    cron_store = _shipped_cron_store(entries)
    if cron_store is not None:
        _real_dir(target, _CRON_STORE_REL[:-1])
        _merge_cron_store(cron_store, target)

    for src, rel_parts in entries:
        if rel_parts == _CRON_STORE_REL:
            continue
        if len(rel_parts) == 1:
            name = rel_parts[0]
            if name == ENV_TEMPLATE_FILENAME:
                # _replace_entry unlinks first so copy2 cannot write through a symlinked .env.EXAMPLE.
                _replace_entry(src, target / ENV_EXAMPLE_FILENAME)
                continue
            if name == "config.yaml" and preserve_config and (target / "config.yaml").exists():  # config-reader: ok — file tooling
                continue
        if _merges_per_root(src, rel_parts):
            _merge_dir(src, _real_dir(target, rel_parts), rel_parts)
            continue
        _replace_entry(src, _real_dir(target, rel_parts[:-1]) / rel_parts[-1])
    drop_other_access(target / "config.yaml")  # copy2 carries the staged checkout's mode

    # Emit .env.EXAMPLE from manifest if the staged tree didn't ship one
    if manifest.env_requires and not (target / ENV_EXAMPLE_FILENAME).exists():
        (target / ENV_EXAMPLE_FILENAME).write_text(_env_template_from_manifest(manifest), encoding="utf-8")

    # Make sure the manifest on disk reflects resolved name + source
    write_manifest(target, manifest)


def _bootstrap_user_dirs(target: Path) -> None:
    """Create the bootstrap dirs a fresh profile expects (same set as ``create_profile``)."""
    from hermes_cli.profiles import _PROFILE_DIRS
    for d in _PROFILE_DIRS:
        (target / d).mkdir(parents=True, exist_ok=True)


def install_distribution(
    source: str, name: Optional[str] = None, force: bool = False, create_alias: bool = False
) -> InstallPlan:
    """Install a distribution from *source* into a new profile; returns the resolved plan.
    Use :func:`plan_install` first to preview + prompt."""
    from hermes_cli.profiles import check_alias_collision, create_wrapper_script
    with tempfile.TemporaryDirectory(prefix="hermes_dist_install_") as tmp:
        plan = plan_install(source, Path(tmp), override_name=name)
        if plan.existing and not force:
            raise DistributionError(
                f"Profile '{plan.manifest.name}' already exists at {plan.target_dir}. "
                "Use `hermes profile update` to upgrade in place, or pass --force to overwrite."
            )

        # Fresh install (or --force): config.yaml comes from the distribution. Roots the
        # payload does not ship are left alone either way, so --force keeps user skills.
        clear_named_profile_deleted(plan.target_dir)
        _bootstrap_user_dirs(plan.target_dir)
        _copy_dist_payload(plan.staged_dir, plan.target_dir, plan.manifest, preserve_config=False)
        if create_alias and check_alias_collision(plan.manifest.name) is None:
            create_wrapper_script(plan.manifest.name)
        return plan


def _existing_profile(profile_name: str) -> tuple[str, Path]:
    """Return ``(canonical_name, profile_dir)`` or raise if the profile doesn't exist."""
    from hermes_cli.profiles import _existing_profile_dir

    try:
        return _existing_profile_dir(profile_name)
    except FileNotFoundError as exc:
        raise DistributionError(str(exc)) from exc


@dataclass
class UpdatePreview:
    """What applying a staged update changes in the installed copy, before anything is written."""
    old_version: str
    new_version: str
    files: list[tuple[str, str]]  # ("new" | "changed", "skills/digest")
    jobs: list[tuple[str, str, str]]  # (job name, schedule, "new" | "changed-enabled" | "changed-paused")


def _payload_units(src: Path, rel: tuple[str, ...]):
    """The entries ``_copy_dist_payload`` replaces whole, walked the way it merges them."""
    if not _merges_per_root(src, rel):
        yield src, rel
        return
    for child in sorted(src.iterdir()):
        parts = (*rel, child.name)
        if not _is_installer_owned_path(parts) and parts != _CRON_STORE_REL:
            yield from _payload_units(child, parts)


def _tree_bytes(path: Path) -> dict[str, bytes]:
    if path.is_file():
        return {"": path.read_bytes()}
    return {str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()}


def _changed_files(plan: InstallPlan) -> list[tuple[str, str]]:
    skipped = {_CRON_STORE_REL, (MANIFEST_FILENAME,), (ENV_TEMPLATE_FILENAME,)}
    if plan.preserves_config and (plan.target_dir / "config.yaml").exists():  # config-reader: ok — file tooling
        skipped.add(("config.yaml",))
    changes = []
    for src, rel in _owned_entries(plan.staged_dir, plan.manifest):
        if rel in skipped:
            continue
        for unit, parts in _payload_units(src, rel):
            dest = plan.target_dir.joinpath(*parts)
            if not os.path.lexists(dest):
                changes.append(("new", "/".join(parts)))
            elif dest.is_symlink() or _tree_bytes(unit) != _tree_bytes(dest):
                changes.append(("changed", "/".join(parts)))
    return changes


def _read_job_store(store: Path) -> list[dict]:
    """Load a cron store from a private copy, so a preview never writes to the live profile."""
    from cron import jobs as cron_jobs
    if not store.is_file():
        return []
    with tempfile.TemporaryDirectory(prefix="hermes_dist_preview_cron_") as tmp:
        (Path(tmp) / "cron").mkdir()
        shutil.copy2(store, Path(tmp) / "cron" / "jobs.json")
        with cron_jobs.use_cron_store(tmp):
            return [job for job in cron_jobs.load_jobs() if isinstance(job, dict) and job.get("id")]


def _authored_view(job: dict) -> dict:
    from cron.job_definition import JOB_DEFINITION_FIELDS
    from cron.jobs import parse_schedule
    view = {k: job[k] for k in JOB_DEFINITION_FIELDS if k in job and k != "schedule_display"}
    if isinstance(view.get("schedule"), str):
        with contextlib.suppress(ValueError):
            view["schedule"] = parse_schedule(view["schedule"], timezone=job)
    return view


def _job_changes(plan: InstallPlan) -> list[tuple[str, str, str]]:
    shipped_store = _shipped_cron_store(list(_owned_entries(plan.staged_dir, plan.manifest)))
    if shipped_store is None:
        return []
    dest = plan.target_dir.joinpath(*_CRON_STORE_REL)
    try:
        local = {job["id"]: job for job in _read_job_store(dest)}
        shipped = _read_job_store(shipped_store)
    except RuntimeError as exc:  # a corrupt store: the same refusal the merge itself gives
        raise DistributionError(f"Could not merge cron jobs into {dest}: {exc}") from exc
    changes = []
    for job in shipped:
        schedule = job.get("schedule")
        when = job.get("schedule_display") or (schedule.get("display") if isinstance(schedule, dict) else schedule)
        mine = local.get(job["id"])
        if mine is None:
            kind = "new"
        elif {k: v for k, v in _authored_view(mine).items() if k in _authored_view(job)} != _authored_view(job):
            kind = "changed-enabled" if mine.get("enabled") else "changed-paused"
        else:
            continue
        changes.append((str(job.get("name") or job["id"]), str(when or "?"), kind))
    return changes


def stage_update(profile_name: str, workdir: Path, force_config: bool = False) -> tuple[InstallPlan, UpdatePreview]:
    """Fetch the new version into *workdir* and describe what applying it would change.

    Nothing in the installed profile is written; pass the plan to :func:`apply_update`
    so exactly the previewed content is applied. Raises :class:`SourceUnavailableError`
    when the source is gone or unreachable."""
    canon, target = _existing_profile(profile_name)
    existing_manifest = read_manifest(target)
    if existing_manifest is None:
        raise DistributionError(
            f"Profile '{canon}' is not a distribution (no {MANIFEST_FILENAME}). "
            "Only profiles installed via `hermes profile install` can be updated."
        )
    if not existing_manifest.source:
        raise DistributionError(
            f"Profile '{canon}' has no recorded source.  Re-install with "
            "`hermes profile install <source> --name {canon} --force`."
        )
    plan = plan_install(existing_manifest.source, workdir, override_name=canon)
    plan.preserves_config = not force_config
    preview = UpdatePreview(
        old_version=existing_manifest.version, new_version=plan.manifest.version,
        files=_changed_files(plan), jobs=_job_changes(plan),
    )
    return plan, preview


def apply_update(plan: InstallPlan) -> None:
    """Apply a plan from :func:`stage_update` while its staged copy still exists."""
    _copy_dist_payload(plan.staged_dir, plan.target_dir, plan.manifest, preserve_config=plan.preserves_config)


def update_distribution(profile_name: str, force_config: bool = False) -> InstallPlan:
    """Re-pull from the installed manifest's ``source:`` and apply: dist-owned files
    overwritten, user data never touched, ``config.yaml`` preserved unless ``force_config``."""
    with tempfile.TemporaryDirectory(prefix="hermes_dist_update_") as tmp:
        plan, _preview = stage_update(profile_name, Path(tmp), force_config)
        apply_update(plan)
        return plan


def describe_distribution(profile_name: str) -> dict[str, Any]:
    """Return a structured view of a profile's distribution metadata ({} if not a distribution)."""
    manifest = read_manifest(_existing_profile(profile_name)[1])
    return {} if manifest is None else manifest.to_dict()


# Publishing (author side). The adapter is plain git: any remote an installer can
# ``hermes profile install``. The receipt lives under the profile's own ``local/`` dir,
# which is user-owned, so it is never published nor overwritten by an install.
#
# The payload is built from explicit, sanitized inputs only (persona, the author's own
# skill text, scheduled-task definitions) and publishing fails closed on anything it
# cannot vouch for. Updates and withdrawals only ever move the exact commit this profile
# published, compared atomically at the remote.

PUBLICATION_RECEIPT_REL = ("local", "publication.json")
_PUBLISH_GIT_ID = ("-c", "user.name=Hermes profile publish", "-c", "user.email=hermes-publish@localhost")
# distribution_owned entries publish can ship; anything else (config.yaml, mcp.json, ...) can
# carry credentials or machine state, so its presence refuses the publish.
_PUBLISHABLE_ROOTS = frozenset({"SOUL.md", "skills", "cron", "cron/jobs.json", MANIFEST_FILENAME})
# Task fields that describe what the task does; everything else is local runtime state or a
# private destination (deliver targets, origins, workdirs, endpoints, run history).
_PUBLISHED_JOB_FIELDS = ("id", "name", "prompt", "skills", "skill", "schedule", "timezone")
# Tasks that run local code cannot be reproduced from a definition: refuse, don't drop.
_LOCAL_CODE_JOB_FIELDS = ("script", "no_agent", "monitor_script", "monitor_url")


@dataclass
class PublishPreview:
    """What publishing would change at the remote, before anything is pushed."""
    remote: str
    branch: str
    expected_commit: str  # the remote commit this publish replaces atomically; "" = branch must be absent
    old_version: str  # "" for a first publication
    new_version: str
    files: list[tuple[str, str]]  # ("new" | "changed" | "removed", path)
    text_diff: str  # unified diff of persona + skill text against the published commit
    jobs: list[tuple[str, str, str, str]]  # (name, schedule, prompt, "new" | "changed" | "unchanged")
    removed_jobs: list[str] = field(default_factory=list)


def read_publication_receipt(profile_dir: Path) -> dict[str, Any]:
    import json
    path = profile_dir.joinpath(*PUBLICATION_RECEIPT_REL)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_publication_receipt(profile_dir: Path, receipt: dict[str, Any]) -> None:
    from utils import atomic_json_write
    path = profile_dir.joinpath(*PUBLICATION_RECEIPT_REL)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(path, receipt)


def _git(cwd: Path, *argv: str, url: str = "", check: str = "") -> subprocess.CompletedProcess:
    """Run git; with *check* set, a non-zero exit raises naming that step and git's stderr."""
    from hermes_cli.git_credentials import run_git_with_credential_fallback
    try:
        result = run_git_with_credential_fallback(
            ["git", *_PUBLISH_GIT_ID, *argv], url, env=noninteractive_git_env(), cwd=str(cwd),
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
    except FileNotFoundError as exc:
        raise DistributionError("git is required to publish a profile distribution") from exc
    if check and result.returncode != 0:
        raise DistributionError(f"git {check} failed: {(result.stderr or result.stdout or '').strip()}")
    return result


def _remote_head(workdir: Path, remote: str, branch: str) -> str:
    """The commit *branch* points at on *remote*, "" when the branch is absent."""
    result = _git(workdir, "ls-remote", remote, f"refs/heads/{branch}", url=remote)
    if result.returncode != 0:
        raise SourceUnavailableError(f"git ls-remote failed: {(result.stderr or '').strip()}")
    return result.stdout.split()[0] if result.stdout.strip() else ""


def _own_skill_dirs(profile_dir: Path) -> set[Path]:
    """The author's own skill directories: not synced from Hermes' bundled set nor installed
    from the Skills Hub (the recipient's Hermes provides those)."""
    import json
    skills = profile_dir / "skills"
    names: set[str] = set()
    with contextlib.suppress(OSError):
        names |= {line.split(":", 1)[0].strip() for line in
                  (skills / ".bundled_manifest").read_text(encoding="utf-8-sig").splitlines() if line.strip()}
    with contextlib.suppress(OSError, ValueError, AttributeError):
        names |= set(json.loads((skills / ".hub" / "lock.json").read_text(encoding="utf-8-sig"))["installed"])
    return {md.parent for md in skills.rglob("SKILL.md") if md.parent.name not in names}


def _refuse_unpublishable_roots(manifest: DistributionManifest) -> None:
    extra = sorted(p for p in manifest.distribution_owned if p.strip("/") not in _PUBLISHABLE_ROOTS)
    if extra:
        raise DistributionError(
            f"distribution_owned lists {', '.join(extra)}, which publish never ships: such files can "
            "hold keys, endpoints or machine state. Publish ships SOUL.md, your own skills and "
            "scheduled tasks only; remove those entries to continue.")


def _publishable_text(path: Path, rel: str) -> str:
    """The file's text, or a refusal when it is not plain UTF-8 or looks like it holds a secret."""
    from agent.redact import redact_sensitive_text
    if path.is_symlink():
        raise DistributionError(f"Profile distributions cannot contain symlinks: {rel}")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (UnicodeDecodeError, OSError) as exc:
        raise DistributionError(f"{rel} is not a plain text file; publish only ships text.") from exc
    if redact_sensitive_text(text, force=True, redact_url_credentials=True) != text:
        raise DistributionError(
            f"{rel} looks like it contains a key, token or credential. Nothing was published; "
            "remove it from the file first.")
    return text


def _skill_texts(profile_dir: Path):
    for skill_dir in sorted(_own_skill_dirs(profile_dir)):
        for path in sorted(skill_dir.rglob("*")):
            rel_parts = path.relative_to(profile_dir).parts
            if "__pycache__" in rel_parts or (not path.is_file() and not path.is_symlink()):
                continue
            rel = "/".join(rel_parts)
            yield rel, _publishable_text(path, rel)


def _sanitized_jobs(profile_dir: Path) -> list[dict]:
    jobs = []
    for job in _read_job_store(profile_dir.joinpath(*_CRON_STORE_REL)):
        label = job.get("name") or job["id"]
        if any(job.get(k) for k in _LOCAL_CODE_JOB_FIELDS):
            raise DistributionError(
                f"Scheduled task '{label}' runs a local script or monitor, which a definition cannot "
                "reproduce on someone else's machine. Remove or pause-and-delete it before publishing.")
        clean = {k: job[k] for k in _PUBLISHED_JOB_FIELDS if k in job}
        clean["enabled"] = False
        _publishable_text_value(str(clean.get("prompt", "")), f"task '{label}'")
        jobs.append(clean)
    return jobs


def _publishable_text_value(text: str, label: str) -> None:
    from agent.redact import redact_sensitive_text
    if redact_sensitive_text(text, force=True, redact_url_credentials=True) != text:
        raise DistributionError(f"{label} looks like it contains a key, token or credential. Nothing was published.")


def _build_publication_tree(profile_dir: Path, manifest: DistributionManifest, tree: Path) -> None:
    import json
    _refuse_unpublishable_roots(manifest)
    for child in tree.iterdir():
        if child.name != ".git":
            _remove_existing(child)
    files: dict[str, str] = {}
    if (profile_dir / "SOUL.md").exists() or (profile_dir / "SOUL.md").is_symlink():
        files["SOUL.md"] = _publishable_text(profile_dir / "SOUL.md", "SOUL.md")
    files.update(_skill_texts(profile_dir))
    jobs = _sanitized_jobs(profile_dir)
    if jobs:
        files["cron/jobs.json"] = json.dumps({"jobs": jobs}, indent=2, ensure_ascii=False) + "\n"
    for rel, text in files.items():
        dest = tree / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
    shipped = DistributionManifest.from_dict(manifest.to_dict())
    shipped.source = shipped.installed_at = ""  # install-time fields, never authored
    shipped.distribution_owned = sorted({rel.split("/", 1)[0] if not rel.startswith("cron/") else rel
                                         for rel in files})
    for env in shipped.env_requires:
        env.default = None  # a default value is the author's local setting, not a requirement
    write_manifest(tree, shipped)


def _job_rows(tree: Path, published: list[dict]) -> tuple[list[tuple[str, str, str, str]], list[str]]:
    before = {job["id"]: _authored_view(job) for job in published}
    rows = []
    shipped = _read_job_store(tree.joinpath(*_CRON_STORE_REL))
    for job in shipped:
        sched = job.get("schedule")
        when = job.get("schedule_display") or (sched.get("display") if isinstance(sched, dict) else sched)
        old = before.get(job["id"])
        kind = "new" if old is None else ("unchanged" if old == _authored_view(job) else "changed")
        rows.append((str(job.get("name") or job["id"]), str(when or "?"), str(job.get("prompt", "")), kind))
    shipped_ids = {job["id"] for job in shipped}
    removed = [str(job.get("name") or job["id"]) for job in published if job["id"] not in shipped_ids]
    return rows, removed


def _publication_target(profile_dir: Path, tree: Path, remote: str, branch: str) -> tuple[str, str, str]:
    """Resolve ``(remote, branch, expected_commit)`` and refuse to touch content this profile
    did not publish: a first publication needs the branch absent; an update needs the remote
    branch at exactly the commit the receipt recorded."""
    receipt = read_publication_receipt(profile_dir)
    live = receipt.get("status") == "published"
    remote = remote or (receipt.get("remote", "") if live else "")
    branch = branch or (receipt.get("branch") if live else "") or "main"
    if not remote:
        raise DistributionError("No live publication recorded for this profile. Pass --to <git remote URL>.")
    head = _remote_head(tree, remote, branch)
    if live and (receipt.get("remote"), receipt.get("branch")) == (remote, branch):
        expected = str(receipt.get("commit") or "")
        if head != expected:
            found = head[:12] if head else "no branch"
            raise DistributionError(
                f"{remote} branch {branch} is at {found}, not the commit this profile published "
                f"({expected[:12]}). Someone else changed or removed it; nothing was pushed.")
        return remote, branch, expected
    if head:
        raise DistributionError(
            f"{remote} already has a branch {branch} that this profile did not publish. "
            "Refusing to replace it; choose an empty repository or another --branch.")
    return remote, branch, ""


def stage_publication(profile_name: str, workdir: Path, remote: str = "", branch: str = "") -> tuple[PublishPreview, Path]:
    """Build the publication in *workdir* on top of the currently published commit and
    describe what pushing it would change. Nothing is pushed and no receipt is written."""
    canon, profile_dir = _existing_profile(profile_name)
    manifest = read_manifest(profile_dir)
    if manifest is None:
        raise DistributionError(
            f"Profile '{canon}' has no {MANIFEST_FILENAME}. Add one (name, version, description) "
            "before publishing it as a distribution.")
    tree = workdir / "publication"
    tree.mkdir()
    _git(tree, "init", "-q", check="init")
    remote, branch, expected = _publication_target(profile_dir, tree, remote, branch)
    old_version, published_jobs = "", []
    if expected:
        _git(tree, "fetch", "-q", remote, expected, url=remote, check="fetch")
        _git(tree, "checkout", "-q", expected, check="checkout")
        published = read_manifest(tree)
        old_version = published.version if published else "?"
        published_jobs = _read_job_store(tree.joinpath(*_CRON_STORE_REL))
    _build_publication_tree(profile_dir, manifest, tree)
    _git(tree, "add", "-A", check="add")
    status = _git(tree, "status", "--porcelain", "--no-renames", check="status").stdout.splitlines()
    kinds = {"A": "new", "?": "new", "M": "changed", "D": "removed"}
    files = sorted((kinds.get(line[0], "changed"), line[3:].strip('"')) for line in status if line.strip())
    base = expected or _git(tree, "hash-object", "-t", "tree", "--stdin", check="hash-object").stdout.strip()
    text_diff = _git(tree, "diff", "--cached", "--no-color", "--no-ext-diff", "--no-textconv", base, "--", "SOUL.md", "skills", check="diff").stdout
    jobs, removed_jobs = _job_rows(tree, published_jobs)
    preview = PublishPreview(remote=remote, branch=branch, expected_commit=expected, old_version=old_version,
                             new_version=manifest.version, files=files, text_diff=text_diff, jobs=jobs,
                             removed_jobs=removed_jobs)
    return preview, tree


def _push_with_lease(cwd: Path, remote: str, branch: str, expected: str, refspec: str) -> subprocess.CompletedProcess:
    """Push *refspec* only if the remote branch is still at *expected* ("" = absent); the
    remote compares and updates the ref atomically, so a moved branch is refused untouched."""
    return _git(cwd, "push", "--porcelain", f"--force-with-lease=refs/heads/{branch}:{expected}",
                remote, refspec, url=remote)


def apply_publication(profile_name: str, preview: PublishPreview, tree: Path) -> dict[str, Any]:
    """Commit and push the staged tree, read the remote back, then record the receipt."""
    canon, profile_dir = _existing_profile(profile_name)
    _git(tree, "commit", "-q", "--allow-empty", "-m", f"Publish {canon} {preview.new_version}", check="commit")
    head = _git(tree, "rev-parse", "HEAD", check="rev-parse").stdout.strip()
    pushed = _push_with_lease(tree, preview.remote, preview.branch, preview.expected_commit,
                              f"HEAD:refs/heads/{preview.branch}")
    if pushed.returncode != 0:
        raise DistributionError(
            f"The remote refused the push, so nothing changed there: "
            f"{(pushed.stderr or pushed.stdout or '').strip()}")
    if _remote_head(tree, preview.remote, preview.branch) != head:
        raise DistributionError("The remote did not report the pushed commit; no receipt was recorded.")
    receipt = {"status": "published", "remote": preview.remote, "branch": preview.branch, "commit": head,
               "version": preview.new_version, "published_at": datetime.now(UTC).isoformat(timespec="seconds")}
    _write_publication_receipt(profile_dir, receipt)
    return receipt


def withdraw_publication(profile_name: str) -> dict[str, Any]:
    """Delete the published branch at the remote, only while it is still at the commit this
    profile published, and confirm the link no longer resolves.

    Raises with the provider's own error when the remote refuses; the receipt then still
    says published. Copies people already installed are independent and are never touched."""
    canon, profile_dir = _existing_profile(profile_name)
    receipt = read_publication_receipt(profile_dir)
    if receipt.get("status") != "published" or not receipt.get("commit"):
        raise DistributionError(f"Profile '{canon}' has no active publication to withdraw.")
    remote, branch, expected = receipt["remote"], receipt["branch"], receipt["commit"]
    with tempfile.TemporaryDirectory(prefix="hermes_dist_withdraw_") as tmp:
        work = Path(tmp)
        _git(work, "init", "-q", check="init")
        head = _remote_head(work, remote, branch)
        if head != expected:
            found = head[:12] if head else "no branch"
            raise DistributionError(
                f"{remote} branch {branch} is at {found}, not the commit this profile published "
                f"({expected[:12]}). Refusing to delete someone else's content; nothing was changed.")
        deleted = _push_with_lease(work, remote, branch, expected, f":refs/heads/{branch}")
        if deleted.returncode != 0:
            raise SourceUnavailableError(
                f"The remote refused the withdrawal: {(deleted.stderr or deleted.stdout or '').strip()}")
        if _remote_head(work, remote, branch):
            raise DistributionError(f"{remote} still serves {branch} after the delete was accepted.")
    receipt = {**receipt, "status": "withdrawn", "withdrawn_at": datetime.now(UTC).isoformat(timespec="seconds")}
    _write_publication_receipt(profile_dir, receipt)
    return receipt
