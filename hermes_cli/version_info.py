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

import hashlib
import json
import logging
import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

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


def _run_git(repo_dir: Path, *args: str) -> str | None:
    if _git_unusable(repo_dir):
        return None
    try:
        result = subprocess.run(
            ["git", *args], capture_output=True, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
            timeout=3, cwd=str(repo_dir), check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = (result.stdout or "").strip()
    return value if result.returncode == 0 and value else None


_ORIG_RUN_GIT = _run_git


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


def _calver_release_version(repo_dir: Path) -> tuple[str, int] | None:
    """The version the nearest CalVer release shipped, and the commits since it.

    Releases before semver tags existed are tagged ``vYYYY.M.D`` only; the
    version users actually run is in that tag's pyproject. Without this, a
    checkout past such a release would compare as "unknown" against plugins'
    ``requires_hermes``.
    """
    import tomllib  # health: allow PLC0415 -- only needed on legacy CalVer-only checkouts
    from hermes_cli.update_channel import STABLE_TAG_RE  # health: allow PLC0415 -- keep version_info import fast so git probes start immediately

    described = _run_git(repo_dir, "describe", "--tags", "--long", "--match", "v2[0-9][0-9][0-9].*", "HEAD")
    if not described:
        return None
    tag, count, _ = described.rsplit("-", 2)
    distance = _parse_nonnegative(count)
    try:
        project = tomllib.loads(_run_git(repo_dir, "show", f"{tag}:pyproject.toml") or "").get("project", {})
    except tomllib.TOMLDecodeError:
        return None
    version = project.get("version")
    if distance is None or not isinstance(version, str) or not STABLE_TAG_RE.fullmatch(f"v{version}"):
        return None
    return version, distance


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
    from hermes_cli.steward import UPDATE_MECHANISMS  # health: allow PLC0415 -- only needed when an install stamp is present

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


def _semver_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _probe_candidate_distance(repo_dir: Path, candidate: str, *, parallel: bool) -> tuple[bool, int | None]:
    """Return ``(ok, distance)`` for ``v<candidate>`` -> ``HEAD``; ``ok=False`` signals a git error.

    Running ``HEAD..tag`` (bounded by ``--max-count=1``) and ``tag..HEAD`` separately avoids
    ``tag...HEAD`` symmetric-difference overhead (~12 ms faster on the common reachable case) and
    short-circuits unreachable tags in ~6 ms.
    """
    tag = f"v{candidate}"
    if parallel:
        left_box: list[str | None] = [None]

        def _probe_left() -> None:
            left_box[0] = _run_git(repo_dir, "rev-list", "--count", "--max-count=1", f"HEAD..{tag}")

        t_left = threading.Thread(target=_probe_left, name="version-ancestry-probe", daemon=True)  # health: allow HX012 -- process-wide git ancestry probe, no profile scope
        t_left.start()
        right_raw = _run_git(repo_dir, "rev-list", "--count", f"{tag}..HEAD")
        t_left.join()
        left = _parse_nonnegative(left_box[0])
        if left is None:
            return False, None
        if left != 0:
            return True, None
        right = _parse_nonnegative(right_raw)
        return (True, right) if right is not None else (False, None)
    left = _parse_nonnegative(_run_git(repo_dir, "rev-list", "--count", "--max-count=1", f"HEAD..{tag}"))
    if left is None:
        return False, None
    if left != 0:
        return True, None
    right = _parse_nonnegative(_run_git(repo_dir, "rev-list", "--count", f"{tag}..HEAD"))
    return (True, right) if right is not None else (False, None)


def _git_shallow_marker(repo_dir: Path) -> list[int] | None:
    """Return ``[mtime_ns, size]`` of the repo's ``shallow`` file if shallow, else None."""
    try:
        dot_git = repo_dir / ".git"
        git_dir = dot_git
        if dot_git.is_file():
            for line in dot_git.read_text(encoding="utf-8-sig", errors="replace").splitlines():
                key, _, val = line.partition(":")
                if key.strip() == "gitdir" and val.strip():
                    git_dir = (repo_dir / val.strip()).resolve()
                    break
        common_dir = git_dir
        commondir_file = git_dir / "commondir"
        if commondir_file.is_file():
            rel = commondir_file.read_text(encoding="utf-8-sig", errors="replace").strip()
            if rel:
                common_dir = (git_dir / rel).resolve()
        shallow = common_dir / "shallow"
        if not shallow.is_file():
            return None
        st = shallow.stat()
        return [st.st_mtime_ns, st.st_size]
    except OSError:
        return None


def _release_cache_path(repo_dir: Path) -> Path | None:
    try:
        from hermes_constants import get_process_hermes_home  # health: allow PLC0415 -- process-scoped home avoids profile-override leak
        from pm.environments import install_key  # health: allow PLC0415 -- lightweight install key helper

        home = get_process_hermes_home()
        if not home.is_dir():
            return None
        # Stored under source-checks/ with a non-.json suffix so source-checks/*.json
        # globs never pick it up while read-only/profile-clone exclusions already cover it.
        return home / "source-checks" / f"version-release-{install_key(repo_dir)}.cache"
    except Exception:  # health: allow BLE001 -- cache is strictly optional
        return None


def _read_release_cache(
    repo_dir: Path, head_sha: str, tags_digest: str, shallow: list[int] | None,
) -> tuple[str, int] | None:
    """Return cached ``(base_version, distance)`` when HEAD, all ``v*`` tag OIDs, and shallow state match."""
    cache_path = _release_cache_path(repo_dir)
    if cache_path is None:
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("schemaVersion") != 1:
        return None
    if (
        data.get("repo") != str(repo_dir.resolve())
        or data.get("head") != head_sha
        or data.get("tagsSha256") != tags_digest
        or data.get("shallow") != shallow
    ):
        return None
    base_version = data.get("baseVersion")
    distance = data.get("distance")
    if isinstance(base_version, str) and base_version and isinstance(distance, int) and not isinstance(distance, bool) and distance >= 0:
        return base_version, distance
    return None


def _write_release_cache(
    repo_dir: Path, head_sha: str, tags_digest: str, shallow: list[int] | None, base_version: str, distance: int,
) -> None:
    """Atomically persist a verified Merkle-DAG ``(base_version, distance)`` entry (best-effort)."""
    cache_path = _release_cache_path(repo_dir)
    if cache_path is None:
        return
    payload = json.dumps({
        "schemaVersion": 1,
        "repo": str(repo_dir.resolve()),
        "head": head_sha,
        "tagsSha256": tags_digest,
        "shallow": shallow,
        "baseVersion": base_version,
        "distance": distance,
    })
    tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, cache_path)
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


_UNSET: object = object()


def _resolve_stable_release(
    repo_dir: Path,
    *,
    tag_refs_raw: str | None | object = _UNSET,
    head_sha: str | None = None,
) -> tuple[str, int | None] | None:
    """Highest reachable stable ``vX.Y.Z`` tag and commit distance to ``HEAD``, or None.

    Lists tag refs without a graph walk, consults the content-addressed ``(HEAD, v-tag OIDs)``
    cache when unpatched, then probes the highest candidates with separate ``HEAD..vX.Y.Z``
    (``--max-count=1``) ancestry and ``vX.Y.Z..HEAD`` distance counts. Falls back to
    ``git tag --merged HEAD`` when an old branch sits behind more than three newer unmerged releases.
    """
    use_cache = _run_git is _ORIG_RUN_GIT and bool(head_sha) and len(head_sha or "") == 40
    if tag_refs_raw is _UNSET:
        tag_refs_raw = _run_git(
            repo_dir, "for-each-ref", "--format=%(refname:short) %(objectname)", "refs/tags/v[0-9]*",
        )
    if not isinstance(tag_refs_raw, str) or not tag_refs_raw:
        return None
    tags_digest = hashlib.sha256(tag_refs_raw.encode("utf-8")).hexdigest() if use_cache else ""
    shallow = _git_shallow_marker(repo_dir) if use_cache else None
    if use_cache and head_sha is not None:
        cached = _read_release_cache(repo_dir, head_sha, tags_digest, shallow)
        if cached is not None:
            return cached

    from hermes_cli.update_channel import STABLE_TAG_RE  # health: allow PLC0415 -- keep version_info import fast so git probes start immediately

    tag_names = [line.split(" ", 1)[0] for line in tag_refs_raw.splitlines() if line]
    candidates = sorted(
        (tag[1:] for tag in tag_names if STABLE_TAG_RE.fullmatch(tag)),
        key=_semver_key,
        reverse=True,
    )
    if not candidates:
        return None
    resolved: tuple[str, int | None] | None = None
    probe_limit = 3
    for idx, candidate in enumerate(candidates[:probe_limit]):
        ok, right = _probe_candidate_distance(repo_dir, candidate, parallel=(idx == 0))
        if not ok:
            break
        if right is not None:
            resolved = (candidate, right)
            break
    else:
        if len(candidates) <= probe_limit:
            return None
    if resolved is None:
        merged_tags = _run_git(repo_dir, "tag", "--merged", "HEAD", "--list", "v[0-9]*")
        releases = [tag[1:] for tag in (merged_tags or "").splitlines() if STABLE_TAG_RE.fullmatch(tag)]
        if not releases:
            return None
        base_version = max(releases, key=_semver_key)
        distance = _parse_nonnegative(_run_git(repo_dir, "rev-list", "--count", f"v{base_version}..HEAD"))
        resolved = (base_version, distance)
    if use_cache and head_sha is not None and resolved[1] is not None:
        _write_release_cache(repo_dir, head_sha, tags_digest, shallow, resolved[0], resolved[1])
    return resolved


def _git_version_info(repo_dir: Path, *, include_untracked: bool = False) -> VersionInfo:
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

    # Run independent fast git probes concurrently (head ~2ms, branch ~2ms, tags ~2.5ms, dirty ~10ms),
    # then resolve the release distance immediately once head + tags land so dirty overlaps any rev-list.
    head_box: list[str | None] = [None]
    branch_box: list[str | None] = [None]
    dirty_box: list[bool] = [False]
    tags_box: list[str | None] = [None]

    def _probe_head() -> None:
        head_box[0] = _run_git(repo_dir, "log", "--no-show-signature", "-1", "--abbrev=7", "--format=%H%n%h%n%ct", "HEAD")

    def _probe_branch() -> None:
        branch_box[0] = _run_git(repo_dir, "branch", "--show-current")

    def _probe_dirty() -> None:
        dirty_box[0] = _dirty_probe()

    def _probe_tags() -> None:
        tags_box[0] = _run_git(
            repo_dir, "for-each-ref", "--format=%(refname:short) %(objectname)", "refs/tags/v[0-9]*",
        )

    t_head = threading.Thread(target=_probe_head, name="version-head-probe", daemon=True)  # health: allow HX012 -- process-wide git identity probe, no profile scope
    t_tags = threading.Thread(target=_probe_tags, name="version-tags-probe", daemon=True)  # health: allow HX012 -- process-wide git identity probe, no profile scope
    t_branch = threading.Thread(target=_probe_branch, name="version-branch-probe", daemon=True)  # health: allow HX012 -- process-wide git identity probe, no profile scope
    t_dirty = threading.Thread(target=_probe_dirty, name="version-dirty-probe", daemon=True)  # health: allow HX012 -- process-wide git identity probe, no profile scope
    for worker in (t_head, t_tags, t_branch, t_dirty):
        worker.start()
    try:
        t_head.join()
        t_tags.join()
        head_lines = (head_box[0] or "").splitlines()
        commit = head_lines[0] if len(head_lines) >= 1 and head_lines[0] else None
        resolved_release = _resolve_stable_release(repo_dir, tag_refs_raw=tags_box[0], head_sha=commit)
    finally:
        for worker in (t_head, t_tags, t_branch, t_dirty):
            worker.join()

    head_lines = (head_box[0] or "").splitlines()
    branch = branch_box[0]
    dirty = dirty_box[0]

    commit = head_lines[0] if len(head_lines) >= 1 and head_lines[0] else None
    short_commit = head_lines[1] if len(head_lines) >= 2 and head_lines[1] else None
    commit_date_raw = head_lines[2] if len(head_lines) >= 3 else None
    commit_date: int | None = int(commit_date_raw) if commit_date_raw and commit_date_raw.isdigit() else None

    if resolved_release is not None:
        base_version, distance = resolved_release
    else:
        base_version, distance = _calver_release_version(repo_dir) or ("unknown", None)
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
    """Resolve :func:`get_version_info` on a daemon thread now, so its git calls (the tag scan alone takes
    ~0.5-1 s on a source install) overlap the caller's imports instead of blocking its first reader: a
    gateway's runtime-status write, which every client start waits behind. Never raises."""
    if _cached_version_info is not None:
        return
    def _resolve() -> None:
        try:
            get_version_info()
        except Exception:  # health: allow BLE001 -- best effort; the first reader resolves it again
            logger.debug("version info prefetch failed", exc_info=True)

    threading.Thread(target=_resolve, name="version-info-prefetch", daemon=True).start()  # health: allow HX012 -- process-wide identity, no profile scope to carry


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


def read_checkout_sha() -> str | None:
    """The running install's commit, re-read now: the stamp's, else ``git rev-parse HEAD``.

    Same answer as ``get_code_identity(refresh=True)["sha"]`` for one git call instead of the
    whole provenance walk (the tag scan alone costs ~0.35 s in a large clone), which the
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
