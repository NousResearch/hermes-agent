"""Canonical runtime identity for Hermes.

Resolution order:
1. Install stamp (``install-stamp.json``) — written at build time by
   ``scripts/write_install_stamp.py`` for every packager (Docker, Nix, and
   the desktop app). The stamp is authoritative
   for packaged builds.
2. Live git — for unstamped source/dev installs with a ``.git`` directory.
3. Unknown — no stamp and no git. The provenance is unknown.
"""

from __future__ import annotations

import json
import logging
import subprocess
import threading
import tomllib
from dataclasses import dataclass
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Literal, cast

from hermes_cli.steward import UPDATE_MECHANISMS
from hermes_cli.update_channel import STABLE_TAG_RE
from hermes_cli._startup_fast import project_root_str


@dataclass(frozen=True)
class VersionInfo:
    base_version: str
    derived_version: str
    distance: int | None
    commit: str | None
    branch: str | None
    source: Literal["build", "commit-build", "ci", "docker", "fallback", "git", "local", "nix", "unknown"]
    dirty: bool = False
    commit_date: int | None = None
    distribution: Literal["docker", "nix", "desktop-app"] | None = None

    @property
    def display_version(self) -> str:
        """``<base>+<distance>`` when a release is known, else the derived identity.
        Keep a tagless checkout's ``git.<sha>`` rather than reducing it to unknown.
        """
        if self.base_version == "unknown":
            return self.derived_version
        return _derived_version(self.base_version, self.distance)


def _derived_version(
    base_version: str,
    distance: int | None,
    dirty: bool = False,
    short_commit: str | None = None,
) -> str:
    if distance and distance > 0:
        suffix = f"{distance}.g{short_commit}" if short_commit else str(distance)
        return f"{base_version}+{suffix}{'.dirty' if dirty and short_commit else ''}"
    if dirty and distance is None:
        return f"{base_version}+?"
    return base_version


def _git_unusable(cwd: Path | None = None) -> bool:
    """Missing git, or macOS's uninstalled CLT stub (any launch opens Apple's install dialog)."""
    from hermes_cli._subprocess_compat import _git_argv0_unusable

    return _git_argv0_unusable(["git"], cwd=cwd)


# Budget for the first attempt of a git probe: enough for a warm checkout.
_GIT_PROBE_TIMEOUT_S = 3
# Retry budget for a probe that timed out. On a cold or slow filesystem — first
# read after boot, an OS cache flush, a large pack not yet cached — even a
# trivial probe can take many times the short budget (measured 19.6 s for
# `git describe --tags --long` and 34 s for `git status --porcelain -uno` on a
# large checkout), which made version_info report "unknown" on an install
# sitting exactly on a release tag. One retry with this larger budget keeps a
# hung git bounded (3 s + 20 s) while letting a cold read finish.
_GIT_SLOW_PROBE_TIMEOUT_S = 20


def _git(repo_dir: Path, *args: str) -> subprocess.CompletedProcess[str] | None:
    """``git *args`` in ``repo_dir``, or None when git is unusable, failed to start or timed out."""
    if _git_unusable(repo_dir):
        return None
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
            timeout=_GIT_PROBE_TIMEOUT_S, cwd=str(repo_dir), check=False,
        )
    except subprocess.TimeoutExpired:
        # A cold filesystem (first read after boot, an OS cache flush, a huge pack
        # not yet cached) can overrun the short budget without git being broken —
        # retry once with the slow budget before reporting no identity.
        try:
            return subprocess.run(
                ["git", *args], capture_output=True, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                timeout=_GIT_SLOW_PROBE_TIMEOUT_S, cwd=str(repo_dir), check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
    except (OSError, subprocess.SubprocessError):
        return None


def _run_git(repo_dir: Path, *args: str) -> str | None:
    result = _git(repo_dir, *args)
    if result is None:
        return None
    value = (result.stdout or "").strip()
    return value if result.returncode == 0 and value else None


def _resolve_repo_dir() -> Path | None:
    """Use the executing checkout before a profile's optional clone."""
    repo_dir = Path(project_root_str())
    if (repo_dir / ".git").exists():
        return repo_dir
    # The PROCESS home: this is the running code's identity and is cached
    # process-wide, so a profile's context-local override must not pick it.
    from hermes_constants import get_process_hermes_home

    candidate = get_process_hermes_home() / "hermes-agent"
    if (candidate / ".git").exists():
        return candidate
    return None


def _parse_nonnegative(value: str | None) -> int | None:
    try:
        parsed = int(value or "")
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def _parse_describe(described: str | None) -> tuple[str, int] | None:
    """``git describe --long`` output as (tag, commits since it), or None."""
    if not described:
        return None
    tag, count, _ = described.rsplit("-", 2)
    distance = _parse_nonnegative(count)
    return None if distance is None else (tag, distance)


def _calver_release_version(repo_dir: Path) -> tuple[str, int] | None:
    """The version the nearest CalVer release shipped, and the commits since it.

    Releases before semver tags existed are tagged ``vYYYY.M.D`` only; the
    version users actually run is in that tag's pyproject. Without this, a
    checkout past such a release would compare as "unknown" against plugins'
    ``requires_hermes``.
    """
    described = _parse_describe(
        _run_git(repo_dir, "describe", "--tags", "--long", "--match", "v2[0-9][0-9][0-9].*", "HEAD"))
    if described is None:
        return None
    tag, distance = described
    try:
        project = tomllib.loads(_run_git(repo_dir, "show", f"{tag}:pyproject.toml") or "").get("project", {})
    except tomllib.TOMLDecodeError:
        return None
    version = project.get("version")
    if not isinstance(version, str) or not STABLE_TAG_RE.fullmatch(f"v{version}"):
        return None
    return version, distance


# The nearest stable-shaped tag behind HEAD. ``describe`` searches back from HEAD for candidates,
# which on a release line usually ends near the last release, where ``tag --merged HEAD`` walks the
# whole history: without a commit-graph (a fresh install has none until its first ``hermes update``)
# that walk took ~1.5 s on hermes-agent and overran the 3 s probe timeout on a slow host, which
# labelled the install "unknown". The globs only spare a needless fallback; STABLE_TAG_RE decides.
_NEAREST_RELEASE_DESCRIBE = (
    "describe", "--tags", "--long", "--match", "v[0-9]*.[0-9]*.[0-9]*",
    "--exclude", "v*[!0-9.]*", "--exclude", "v[0-9][0-9][0-9][0-9]*", "HEAD",
)
# Releases newer than the described one that get an ancestry check (with it) before the full walk.
# A pending update leaves one or two (the branch fetch auto-follows the new release tag). Without a
# commit-graph a check costs ~0.01 s when it hits and ~0.4 s when HEAD is a few releases back; they
# run at once, and the cap keeps a stale checkout to a few single-core gits for that long.
_MAX_NEWER_RELEASE_CHECKS = 3


def _release_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _stable_releases(tags: str | None) -> list[str]:
    """The versions of the stable release tags in ``git tag --list`` output, newest first."""
    releases = [tag[1:] for tag in (tags or "").splitlines() if STABLE_TAG_RE.fullmatch(tag)]
    return sorted(releases, key=_release_key, reverse=True)


def _release_with_distance(repo_dir: Path, version: str) -> tuple[str, int | None]:
    return version, _parse_nonnegative(_run_git(repo_dir, "rev-list", "--count", f"v{version}..HEAD"))


def _merged_release(repo_dir: Path, tags: str | None, nearest: str | None) -> tuple[str, int | None] | None:
    """The newest stable release merged into HEAD and the commits since it, or None without one.

    Use describe only to bound the search. An annotated tag's embedded name may refer to a
    different commit, and date skew across a merge can inflate describe's count.
    """
    from concurrent.futures import ThreadPoolExecutor

    releases = _stable_releases(tags)
    described = _parse_describe(nearest)
    if described is not None and described[0][1:] in releases:
        index = releases.index(described[0][1:])
        if index <= _MAX_NEWER_RELEASE_CHECKS:
            candidates = releases[:index + 1]
            with ThreadPoolExecutor(max_workers=len(candidates)) as pool:
                checks = list(pool.map(
                    lambda version: _git(repo_dir, "merge-base", "--is-ancestor", f"refs/tags/v{version}", "HEAD"),
                    candidates))
            for version, check in zip(candidates, checks):
                if check is None or check.returncode not in (0, 1):
                    break
                if check.returncode == 0:
                    return _release_with_distance(repo_dir, version)
    merged = _stable_releases(_run_git(repo_dir, "tag", "--merged", "HEAD", "--list", "v[0-9]*"))
    return _release_with_distance(repo_dir, merged[0]) if merged else None


# --- Install stamp reader ---------------------------------------------------

def _resolve_stamp_file() -> Path | None:
    """The executing tree's stamp (pm.paths.install_stamp_path owns the location)."""
    from pm.paths import install_stamp_path, repo_root

    p = install_stamp_path(repo_root())
    return p if p.is_file() else None


def _stamp_version_info() -> VersionInfo | None:
    """Read provenance from a build-time install stamp."""
    stamp_file = _resolve_stamp_file()
    if stamp_file is None:
        return None
    try:
        raw = stamp_file.read_text(encoding="utf-8-sig")
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(data, dict) or "commit" not in data:
        return None

    # updateMechanism is required in every stamp. A stamp without it means
    # the writing build lane must be fixed, not tolerated.
    if data.get("updateMechanism") not in UPDATE_MECHANISMS:
        raise RuntimeError(
            f"install-stamp.json at {stamp_file} is missing a valid "
            f"'updateMechanism' (one of {', '.join(UPDATE_MECHANISMS)}). The "
            "build lane that wrote this stamp must pass --update-mechanism to "
            "scripts/write_install_stamp.py (or bake the field directly)."
        )
    # A light artifact ships no Python runtime. Reading a light stamp from
    # a Python process means the artifact was mispackaged.
    if data.get("payload") == "light":
        raise RuntimeError(
            f"install-stamp.json at {stamp_file} marks this artifact as 'light' "
            "(no agent runtime). No Python process can legitimately run from a "
            "light artifact — this build is mispackaged."
        )

    commit = data.get("commit") or None
    if not commit or set(commit) == {"0"}:
        # All-zero placeholder = fallback stamp, not real provenance.
        return None
    stamp_source = str(data.get("source") or "")
    if stamp_source == "git" and (stamp_file.parent / ".git").exists():
        live_commit = _run_git(stamp_file.parent, "rev-parse", "HEAD")
        if live_commit and live_commit != commit:
            return None

    base_version = data.get("baseVersion") or "unknown"
    display_version = data.get("displayVersion") or base_version
    distance = data.get("distance")
    if isinstance(distance, str):
        distance = _parse_nonnegative(distance)

    # ``source`` describes build provenance, while ``distribution`` identifies
    # the package form users installed. Keep both facts intact for support.
    source = (
        cast(Literal["build", "commit-build", "ci", "docker", "fallback", "git", "local", "nix", "unknown"], stamp_source)
        if stamp_source in {"commit-build", "ci", "docker", "fallback", "git", "local", "nix"}
        else "build"
    )
    distribution = data.get("distribution")
    if distribution not in {"docker", "nix", "desktop-app"}:
        distribution = None

    commit_date = data.get("commitDate")
    if not isinstance(commit_date, int):
        commit_date = None

    return VersionInfo(
        base_version,
        display_version,
        distance if isinstance(distance, int) else None,
        commit,
        data.get("branch") or None,
        source,
        bool(data.get("dirty")),
        commit_date,
        distribution,
    )


# --- Git provenance (source/dev installs) -----------------------------------


def _git_version_info(repo_dir: Path, *, include_untracked: bool = False) -> VersionInfo:
    from concurrent.futures import ThreadPoolExecutor

    if _git_unusable(repo_dir):
        return VersionInfo("unknown", "unknown", None, None, None, "git", False, None)

    def _dirty_probe() -> bool:
        try:
            # -uno: skip the untracked-file scan. Read-only probe takes no optional lock (#132089).
            status_command = ["git", "--no-optional-locks", "status", "--porcelain"]
            if not include_untracked:
                status_command.append("-uno")
            dirty_result = subprocess.run(
                status_command, capture_output=True, stdin=subprocess.DEVNULL, text=True,
                encoding="utf-8", errors="replace", timeout=3, cwd=str(repo_dir), check=False,
            )
            return dirty_result.returncode == 0 and bool((dirty_result.stdout or "").strip())
        except (OSError, subprocess.SubprocessError):
            return False

    # Run independent git probes concurrently, and one log call supplies commit + short commit +
    # commit timestamp instead of three spawns. The release lookup needs only the tag probes, so
    # its ancestry checks or walk overlap a slow status (a cold index) instead of following it.
    with ThreadPoolExecutor(max_workers=5) as pool:
        f_head = pool.submit(_run_git, repo_dir, "log", "--no-show-signature", "-1", "--abbrev=7", "--format=%H%n%h%n%ct", "HEAD")
        f_branch = pool.submit(_run_git, repo_dir, "branch", "--show-current")
        f_dirty = pool.submit(_dirty_probe)
        f_tags = pool.submit(_run_git, repo_dir, "tag", "--list", "v[0-9]*")
        f_nearest = pool.submit(_run_git, repo_dir, *_NEAREST_RELEASE_DESCRIBE)
        release = _merged_release(repo_dir, f_tags.result(), f_nearest.result())
        head_lines = (f_head.result() or "").splitlines()
        branch = f_branch.result()
        dirty = f_dirty.result()

    commit = head_lines[0] if len(head_lines) >= 1 and head_lines[0] else None
    short_commit = head_lines[1] if len(head_lines) >= 2 and head_lines[1] else None
    commit_date_raw = head_lines[2] if len(head_lines) >= 3 else None
    commit_date: int | None = int(commit_date_raw) if commit_date_raw and commit_date_raw.isdigit() else None

    base_version, distance = release or _calver_release_version(repo_dir) or ("unknown", None)
    if base_version == "unknown" and short_commit:
        display_version = f"git.{short_commit}{'.dirty' if dirty else ''}"
    else:
        display_version = _derived_version(base_version, distance, dirty, short_commit)

    return VersionInfo(
        base_version, display_version, distance, commit, branch, "git", dirty, commit_date
    )


# --- Cache + public API -----------------------------------------------------

logger = logging.getLogger(__name__)
_cached_version_info: VersionInfo | None = None
_RESOLVE_LOCK = threading.Lock()


def _reset_version_info_cache() -> None:
    """Drop the cached provenance (``get_code_identity(refresh=True)``, tests). Under ``_RESOLVE_LOCK``,
    so a resolver already running finishes first and cannot repopulate the cache afterwards."""
    global _cached_version_info
    with _RESOLVE_LOCK:
        _cached_version_info = None


def _stamp_or_none() -> VersionInfo | None:
    """The install stamp's provenance, or None without a valid stamp.

    A malformed stamp (missing/illegal updateMechanism, mispackaged "light"
    payload) raises RuntimeError — the build lane that wrote it must be
    fixed, but a crashing CLI is the wrong failure mode for every uncached
    caller. Degrade to live git / "unknown" and let the authoring lane's own
    tests surface the malformed stamp.
    """
    try:
        return _stamp_version_info()
    except RuntimeError:
        return None


def get_version_info() -> VersionInfo:
    """Return cached provenance from install stamp, git, or unknown. Resolved once per process under
    ``_RESOLVE_LOCK``: a caller arriving while another thread resolves it (:func:`prefetch_version_info`)
    waits for that answer instead of running git again."""
    global _cached_version_info
    if (info := _cached_version_info) is not None:
        return info
    with _RESOLVE_LOCK:
        if (info := _cached_version_info) is not None:
            return info

        # 1. Install stamp (packaged builds: Docker, Nix)
        info = _stamp_or_none()

        # 2. Live git (source/dev installs)
        if info is None:
            repo_dir = _resolve_repo_dir()
            if repo_dir is not None:
                info = _git_version_info(repo_dir)

        # 3. Unknown — no stamp, no git
        if info is None:
            info = VersionInfo("unknown", "unknown", None, None, None, "unknown")

        _cached_version_info = info
        return info


def prefetch_version_info() -> None:
    """Resolve :func:`get_version_info` on a daemon thread now, so its git calls overlap the caller's
    imports instead of blocking its first reader: a gateway's runtime-status write, which every
    client start waits behind. Never raises."""
    if _cached_version_info is not None:
        return
    def _resolve() -> None:
        try:
            get_version_info()
        except Exception:  # health: allow BLE001 -- best effort; the first reader resolves it again
            logger.debug("version info prefetch failed", exc_info=True)

    threading.Thread(target=_resolve, name="version-info-prefetch", daemon=True).start()  # health: allow HX012 -- process-wide identity, no profile scope to carry


def release_date_text() -> str:
    """The release date printed beside the version: ``YYYY.M.D`` for the running commit.

    ``commit_date`` is authoritative provenance — the install stamp's ``commitDate``
    for packaged builds, ``git log -1 --format=%ct`` for source checkouts — and
    :func:`get_version_info` has already resolved and cached it, so formatting it
    adds no git call. The epoch is rendered in UTC (same date on every machine, as
    ``dump.py`` renders stamps) and
    without zero padding, keeping the shipped ``2026.9.24`` shape.

    ``__release_date__`` is only the fallback when there is no provenance at all
    (no stamp, no git), or a malformed epoch that cannot be formatted.
    """
    commit_date = getattr(get_version_info(), "commit_date", None)
    if commit_date:
        try:
            stamped = datetime.fromtimestamp(commit_date, tz=UTC)
        except (OverflowError, OSError, ValueError):
            pass
        else:
            return f"{stamped.year}.{stamped.month}.{stamped.day}"

    # Read the package attribute at call time: it is the fallback contract, and
    # callers (and tests) may override it on the package.
    from hermes_cli import __release_date__

    return __release_date__


def hermes_user_agent(product: str = "hermes-cli") -> str:
    """``<product>/<base version>`` for an outbound request.

    Call it where the request is built, never at module level: a source checkout resolves the
    release from git, so a module-level read made every Hermes start pay that walk whether or not
    it ever sent the request.
    """
    return f"{product}/{get_version_info().base_version}"


def get_code_identity(refresh: bool = False) -> dict:
    """Return the running install's code identity as a flat dict.

    Shape: ``{"sha": full sha | None, "short_sha": str | None, "version":
    base package version | None, "source": str, "commit_date": epoch s | None}`` — what the update
    receipt, runtime inventory, and gateway status stamping consume.
    Backed by :func:`get_version_info` (install stamp first, live git
    second, unknown third), so every consumer shares one resolution
    policy. Returned dicts are fresh copies, never the shared cache.

    ``refresh=True`` drops the per-process cache first — the updater uses
    it to re-read identity after swapping the checkout out from under the
    running process.
    """
    if refresh:
        # Taking the lock waits out a resolver already running, so nothing it read before the
        # checkout moved can land after this clear.
        _reset_version_info_cache()
    info = get_version_info()
    return {
        "sha": info.commit,
        "short_sha": info.commit[:8] if info.commit else None,
        "version": info.base_version,
        "source": info.source,
        "commit_date": info.commit_date,
    }


def code_sha() -> str | None:
    """``get_code_identity()["sha"]`` alone, for one git call: the resolved identity's commit, else
    :func:`installed_commit_sha`. Caches nothing, so a later full read still resolves every field."""
    info = _cached_version_info
    return info.commit if info is not None else installed_commit_sha()


def read_checkout_sha() -> str | None:
    """The running install's commit, re-read now: the stamp's, else ``git rev-parse HEAD``.

    Same answer as ``get_code_identity(refresh=True)["sha"]`` for one git call instead of the
    whole provenance walk (its release lookup runs several git calls), which the
    pending-restart check on every CLI start was paying just to compare SHAs. Drops the cached
    identity like that refresh does: the checkout may have moved under this process.
    """
    _reset_version_info_cache()
    return installed_commit_sha()


def installed_commit_sha() -> str | None:
    """The commit installed on disk now (:func:`read_checkout_sha`'s answer), keeping the cache.

    For a long-lived process that must report both: :func:`get_code_identity` stays the code it
    booted from, this names what an update has since put on disk.
    """
    stamp = _stamp_or_none()
    if stamp is not None:
        return stamp.commit
    repo_dir = _resolve_repo_dir()
    return _run_git(repo_dir, "rev-parse", "HEAD") if repo_dir is not None else None
