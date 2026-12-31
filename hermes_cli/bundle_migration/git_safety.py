"""Git cleanliness, remote identity, SemVer comparison, and downgrade-risk checks."""

from __future__ import annotations

from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sqlite3
import subprocess
import tomllib
from urllib.parse import urlsplit
from zipfile import BadZipFile, ZipFile

from hermes_cli.bundle_migration._paths import _norm_path_key, _profile_homes
from hermes_cli.bundle_migration.models import DowngradeRisk, SourceGitState

_OFFICIAL_ORIGIN_SLUGS = frozenset({"nousresearch/hermes-agent"})
_SEMVER_RE = re.compile(
    r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$"
)
_GIT_TIMEOUT_S = 10.0
# pyproject.toml's version in trees whose release identity lives in git tags, not the package metadata.
_PLACEHOLDER_VERSIONS = frozenset({"0.0.0"})

_DISPOSABLE_IGNORED_NAMES = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "node_modules",
        "dist",
        "build",
        ".hermes-bootstrap-complete",
        ".ds_store",
        "thumbs.db",
        ".cache",
        "coverage",
        "htmlcov",
        ".tsbuildinfo",
    }
)
_DISPOSABLE_IGNORED_SUFFIXES = (".egg-info", ".pyc", ".pyo")


def _unquote_git_path(raw: str) -> str:
    text = raw.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    return text.replace("\\", "/")


def _is_disposable_ignored_path(rel_path: str) -> bool:
    """True only for known disposable build/cache/venv outputs safe to discard with a clean checkout."""
    cleaned = _unquote_git_path(rel_path).strip("/")
    if not cleaned:
        return True
    parts = [part.lower() for part in cleaned.split("/") if part]
    if not parts:
        return True
    for part in parts:
        if part in _DISPOSABLE_IGNORED_NAMES or part.endswith(_DISPOSABLE_IGNORED_SUFFIXES):
            return True
    return False


def _parse_porcelain_status(status_out: str) -> tuple[bool, bool]:
    """Return ``(has_uncommitted_changes, has_non_disposable_ignored_files)``."""
    has_uncommitted = False
    has_local_ignored = False
    for line in status_out.splitlines():
        if not line:
            continue
        if line.startswith("!! "):
            if not _is_disposable_ignored_path(line[3:]):
                has_local_ignored = True
        else:
            has_uncommitted = True
    return has_uncommitted, has_local_ignored


def is_official_origin_url(url: str | None) -> bool:
    """True only when *url* points at ``NousResearch/hermes-agent`` on github.com."""
    if not url or not isinstance(url, str):
        return False
    raw = url.strip()
    if not raw:
        return False
    scp_match = re.match(r"^(?:[^@\s]+@)?github\.com:([^/\s]+/[^/\s]+?)(?:\.git)?/?$", raw, re.IGNORECASE)
    if scp_match:
        return scp_match.group(1).lower() in _OFFICIAL_ORIGIN_SLUGS
    parsed = urlsplit(raw)
    if parsed.scheme.lower() not in {"https", "http", "ssh", "git"}:
        return False
    if (parsed.hostname or "").lower() != "github.com":
        return False
    slug = parsed.path.strip("/")
    if slug.lower().endswith(".git"):
        slug = slug[:-4]
    return slug.lower() in _OFFICIAL_ORIGIN_SLUGS


def parse_semver(raw: str | None) -> tuple[int, int, int, tuple[tuple[int, int | str], ...]] | None:
    """Parse a SemVer string into a comparable tuple, or ``None`` if unorderable."""
    if not raw or not isinstance(raw, str):
        return None
    match = _SEMVER_RE.fullmatch(raw.strip())
    if not match:
        return None
    major, minor, patch = int(match.group(1)), int(match.group(2)), int(match.group(3))
    pre_raw = match.group(4)
    if not pre_raw:
        # Empty prerelease sorts AFTER any prerelease; represent as sentinel (2, 0).
        return (major, minor, patch, ((2, 0),))
    parts: list[tuple[int, int | str]] = []
    for ident in pre_raw.split("."):
        if not ident:
            return None
        if ident.isdigit():
            parts.append((0, int(ident)))
        else:
            parts.append((1, ident))
    return (major, minor, patch, tuple(parts))


def _compare_prerelease(
    left: tuple[tuple[int, int | str], ...],
    right: tuple[tuple[int, int | str], ...],
) -> int:
    for (lk, lv), (rk, rv) in zip(left, right):
        if lk != rk:
            return -1 if lk < rk else 1
        if lv != rv:
            if isinstance(lv, int) and isinstance(rv, int):
                return -1 if lv < rv else 1
            return -1 if str(lv) < str(rv) else 1
    if len(left) == len(right):
        return 0
    return -1 if len(left) < len(right) else 1


def compare_versions(left: str | None, right: str | None) -> int | None:
    """Return -1, 0, or 1 comparing *left* vs *right*, or None if either is unparseable."""
    a, b = parse_semver(left), parse_semver(right)
    if a is None or b is None:
        return None
    if a[:3] != b[:3]:
        return -1 if a[:3] < b[:3] else 1
    return _compare_prerelease(a[3], b[3])


def _resolve_git(git_cmd: str | None = None) -> str | None:
    """*git_cmd* when given, else the pm-managed git then a usable PATH git; None when none is usable.

    Stock Windows has no PATH git, only pm's pinned Git for Windows, so a PATH-only lookup would
    fail every inspection of an official checkout. ``_git_binary`` keeps the PATH fallback's
    refusal of macOS CLT stubs.
    """
    if git_cmd is not None:
        return git_cmd
    from hermes_cli.boot_bootstrap import _git_binary

    return _git_binary()


def _offline_git_env() -> dict[str, str]:
    """The inherited environment with every network path and prompt of git switched off.

    Source installs can be partial (``blob:none``) clones, where git lazily fetches any object it
    lacks from the promisor remote, e.g. a bundle commit the clone has never seen. Inspection is
    read-only and runs at Desktop startup, so it must never reach the network:
    ``GIT_NO_LAZY_FETCH`` (git 2.45+ and some patched older releases) makes a missing object an
    immediate error, and ``GIT_ALLOW_PROTOCOL`` set to no real protocol makes any transport
    (including an older git's lazy fetch) fail at once without connecting.
    """
    from terminal_backends.local import build_subprocess_env

    return build_subprocess_env(
        scrub_secrets=False,
        inherit_profile_home=False,
        extra={
            "GIT_NO_LAZY_FETCH": "1",
            "GIT_ALLOW_PROTOCOL": "none",
            "GIT_TERMINAL_PROMPT": "0",
        },
    )


def _run_git(source_root: Path, *args: str, git_cmd: str | None = None) -> tuple[int, str]:
    """``(returncode, stdout)``; ``(-1, "")`` when git is unusable, cannot start, or times out.

    Git runs offline (see ``_offline_git_env``): an object missing from a partial clone is an
    error, never a fetch.
    """
    exe = _resolve_git(git_cmd)
    if not exe:
        return (-1, "")
    try:
        proc = subprocess.run(
            [exe, "-C", str(source_root), *args],
            env=_offline_git_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_GIT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return (-1, "")
    return (proc.returncode, (proc.stdout or "").strip())


def _concrete_version(value: object) -> str | None:
    """*value* as a version string, or None for blanks and the ``0.0.0`` source placeholder."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or value in _PLACEHOLDER_VERSIONS:
        return None
    return value


def _release_tag_version_at_head(source_root: Path, *, git_cmd: str | None = None) -> str | None:
    """Highest stable release tag pointing exactly at *source_root*'s HEAD, or None.

    Source installs check out a release tag while ``pyproject.toml`` carries the ``0.0.0``
    placeholder. Only a checkout with its own ``.git`` is asked, and ``--git-dir`` pins git to it
    so a broken checkout never falls through to an enclosing repository. Local refs only: no
    fetch, no describe walk. Without a usable git (an explicit *git_cmd*, else the pm-managed or
    PATH git) the version is unknown.
    """
    if not (source_root / ".git").exists():
        return None
    git_cmd = _resolve_git(git_cmd)
    if not git_cmd:
        return None
    from hermes_cli.update_channel import STABLE_TAG_RE

    # _run_git already changes into source_root with -C, even when the path is relative.
    rc, out = _run_git(
        source_root, "--git-dir=.git", "tag", "--points-at", "HEAD", "--list", "v[0-9]*", git_cmd=git_cmd
    )
    if rc != 0:
        return None
    versions = [
        tuple(int(part) for part in tag[1:].split("."))
        for tag in (line.strip() for line in out.splitlines())
        if STABLE_TAG_RE.fullmatch(tag)
    ]
    versions = [v for v in versions if any(v)]  # a v0.0.0 tag is the placeholder too
    return ".".join(map(str, max(versions))) if versions else None


def read_checkout_version(source_root: Path, *, git_cmd: str | None = None) -> str | None:
    """The version of the inspected checkout at *source_root*, or None when it cannot be proven.

    A concrete version declared in ``pyproject.toml`` or ``hermes_cli/__init__.py`` (older trees)
    wins. Current trees declare the ``0.0.0`` placeholder, which is never reported; their version
    is the stable release tag at HEAD of the checkout's own repository.
    """
    pyproject = source_root / "pyproject.toml"
    if pyproject.is_file():
        with suppress(OSError, ValueError):
            with pyproject.open("rb") as fh:
                project = tomllib.load(fh).get("project", {})
            version = _concrete_version(project.get("version") if isinstance(project, dict) else None)
            if version:
                return version
    init_file = source_root / "hermes_cli" / "__init__.py"
    if init_file.is_file():
        with suppress(OSError, UnicodeError):
            match = re.search(r"""__version__\s*=\s*['"]([^'"]+)['"]""", init_file.read_text(encoding="utf-8-sig"))
            version = _concrete_version(match.group(1)) if match else None
            if version:
                return version
    return _release_tag_version_at_head(source_root, git_cmd=git_cmd)


def _has_unpushed_commits(source_root: Path, *, git_cmd: str | None = None) -> tuple[bool, str | None]:
    """Fail-closed check for commits not present on ``origin`` or any branch upstream."""
    rc_refs, out_refs = _run_git(
        source_root, "for-each-ref", "--format=%(refname)", "refs/remotes/origin", git_cmd=git_cmd
    )
    if rc_refs != 0 or not out_refs.strip():
        return True, "unverified_remote_refs"

    rc_up, out_up = _run_git(source_root, "rev-list", "--count", "@{u}..HEAD", git_cmd=git_cmd)
    if rc_up == 0 and out_up.isdigit() and int(out_up) > 0:
        return True, "unpushed_commits"

    rc_rem, out_rem = _run_git(
        source_root, "rev-list", "--count", "HEAD", "--branches", "--tags", "--not", "--remotes=origin", git_cmd=git_cmd
    )
    if rc_rem != 0 or not out_rem.isdigit():
        return True, "git_inspection_failed"
    if int(out_rem) > 0:
        return True, "unpushed_commits"
    return False, None


def _has_linked_worktrees(source_root: Path, *, git_cmd: str | None = None) -> tuple[bool, str | None]:
    rc_wt, out_wt = _run_git(source_root, "worktree", "list", "--porcelain", git_cmd=git_cmd)
    if rc_wt != 0:
        return True, "git_inspection_failed"
    worktree_entries = [line for line in out_wt.splitlines() if line.startswith("worktree ")]
    if len(worktree_entries) > 1:
        return True, "has_linked_worktrees"
    return False, None


def _is_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    if callable(is_junction):
        try:
            if is_junction():
                return True
        except OSError:
            return True
    return False


def _default_path_redirects_outside_home(default_candidate: Path, hermes_home: Path) -> bool:
    """True when ``HERMES_HOME/hermes-agent`` is a symlink, Windows junction, or reparse point."""
    if _is_link_or_junction(default_candidate):
        return True
    if not default_candidate.exists():
        return False
    expected = hermes_home.resolve() / "hermes-agent"
    return _norm_path_key(default_candidate) != os.path.normcase(str(expected))


# Comparison only: v0.23.6 predates the snapshot fix in 283116f8d1e. Never publish this loop.
_V0236_MODULE_EVICTION = """\
    for name in [n for n in sys.modules if n.split('.')[0] in ('hermes_cli', 'hermes_bootstrap', 'hermes_constants', 'pm')]:
        del sys.modules[name]
"""


def _generated_launcher(path: Path, root: Path, python: Path) -> bool:
    from hermes_cli import _launchers

    if _is_link_or_junction(path) or not path.is_file() or path.stem not in _launchers.WINDOWS_BIN_LAUNCHERS:
        return False
    # Vary only the trusted bundled template. Never normalize or run the checkout's script.
    current = _launchers._launcher_script(path.stem, root, None)
    scripts = (current, current.replace(_launchers._MODULE_EVICTION, _V0236_MODULE_EVICTION))
    if path.suffix == ".exe":
        with ZipFile(path) as archive:
            return (
                _launchers._launcher_python(path) == python
                and archive.namelist() == ["__main__.py"]
                and archive.read("__main__.py") in (script.encode() for script in scripts)
            )
    if path.suffix == ".cmd":
        lines = [line for line in path.read_text(encoding="utf-8-sig").splitlines() if line]
        # None: the form with the absolute path, which older versions also wrote for a non-ASCII one.
        return any(lines == _launchers._cmd_launcher_body(python, script, folder).splitlines()
                   for script in scripts for folder in (path.parent, None))
    if path.suffix:
        return False
    body = path.read_bytes()
    commands = (shlex.join([str(python), "-I", "-c", script]) for script in scripts)
    return any(body == f'#!/bin/sh\nexec {command} "$@"\n'.encode() for command in commands)


def are_generated_launchers(root: Path, files: tuple[Path, ...]) -> bool:
    """Verify the publisher's template and interpreter for either copy of the commands."""
    from hermes_cli import _launchers
    from pm.environments import store_root

    try:
        # Read the source store's pin, not an inherited Desktop runtime or the launcher itself.
        python = _launchers._store_python(store_root(root, honor_runtime_override=False))
        return python is not None and bool(files) and all(_generated_launcher(path, root, python) for path in files)
    except (OSError, ValueError, BadZipFile, RuntimeError, TypeError, AttributeError):
        return False


def _regular_output(root: Path, path: Path) -> bool:
    current = root
    for part in path.relative_to(root).parts:
        current = current / part
        if _is_link_or_junction(current):
            return False
    return path.is_file()


def _matches_bootstrap_stamp(root: Path, directory: Path, commit: str) -> bool:
    from hermes_cli.steward import read_install_stamp

    if not _regular_output(root, directory / "install-stamp.json"):
        return False
    stamp = read_install_stamp(directory)
    return (
        stamp.get("commit") == commit and stamp.get("dirty") is False
        and stamp.get("source") == ("git" if directory == root else "local")
        and stamp.get("distribution") == (None if directory == root else "desktop-app")
        and stamp.get("payload") == "bootstrap" and stamp.get("updateMechanism") == "self"
    )


def _installer_desktop_output(root: Path, release: Path, commit: str) -> bool:
    # main_desktop promotes one unpacked tree from staging. Other builds or
    # files alongside it are not explained by the source installer.
    if _is_link_or_junction(release):
        return False
    app, = release.iterdir()
    if app.name in {"mac", "mac-arm64"}:
        contents = app / "Hermes.app" / "Contents"
        binaries = (contents / "MacOS" / "Hermes",)
        resources = contents / "Resources"
    elif app.name in {"win-unpacked", "win-ia32-unpacked", "win-arm64-unpacked"}:
        binaries = (app / "Hermes.exe",)
        resources = app / "resources"
    elif app.name in {"linux-unpacked", "linux-arm64-unpacked"}:
        binaries = (app / "hermes", app / "Hermes")
        resources = app / "resources"
    else:
        return False
    return any(_regular_output(root, path) for path in binaries) and _matches_bootstrap_stamp(root, resources, commit)


def _intact_frontend(root: Path, output: Path, product: str) -> bool:
    """Check the compiler receipt without executing scripts from the source checkout."""
    marker = output / ".hermes-product"
    receipt = output / "hermes-build.json"
    if not all(_regular_output(root, path) for path in (marker, receipt, output / "index.html")):
        return False
    if marker.read_bytes() != b"hermes-frontend-product-v1\n":
        return False
    saved = json.loads(receipt.read_text(encoding="utf-8-sig"))
    if not isinstance(saved, dict) or saved.get("schema") != 1 or saved.get("product") != product:
        return False

    # scripts/build/freshness.mjs outputHash: sorted pre-order, NUL-delimited.
    # Browser outputs have no native binaries; require intact bytes throughout.
    def children(directory: Path) -> list[Path]:
        # Array.sort() on the publisher's side orders UTF-16 code units.
        return sorted(directory.iterdir(), key=lambda p: p.name.encode("utf-16-be"), reverse=True)

    digest = hashlib.sha256()
    pending = children(output)
    while pending:
        path = pending.pop()
        if path in (marker, receipt) or path.name.startswith("._"):
            continue
        if path.name in {".DS_Store", ".localized", "Thumbs.db", "Desktop.ini"}:
            continue
        if _is_link_or_junction(path):
            return False
        digest.update(path.relative_to(output).as_posix().encode() + b"\0")
        if path.is_dir():
            digest.update(b"directory\0")
            pending.extend(children(path))
        elif path.is_file():
            with path.open("rb") as stream:
                hashlib.file_digest(stream, lambda: digest)
            digest.update(b"\0")
        else:
            return False
    return digest.hexdigest() == saved.get("outputHash")


def _idle_web_build_lock(root: Path) -> bool:
    """Both web builders leave an empty lock in place between builds."""
    from pm.filesystem import lock_path

    path = root / ".web_ui_build.lock"
    if not _regular_output(root, path):
        return False
    fd = lock_path(path, timeout=0, read_only=True)
    if fd is None:
        return False
    try:
        return os.fstat(fd).st_size == 0
    finally:
        os.close(fd)


def _matches_bytecode_compiled(root: Path, commit: str, branch: str | None) -> bool:
    """Validate ``.bytecode-compiled`` as ``<cache_tag>:git:<ref>:<commit>``."""
    compiled = root / ".bytecode-compiled"
    ref = f"refs/heads/{branch}" if branch else "HEAD"
    if not _regular_output(root, compiled):
        return False
    tag, sep, rest = compiled.read_text(encoding="utf-8-sig").partition(":")
    return bool(sep) and bool(re.fullmatch(r"[A-Za-z0-9._-]+", tag)) and rest == f"git:{ref}:{commit}"


def _only_installer_outputs(root: Path, status: str, commit: str | None, branch: str | None) -> bool:
    """Allow verified installer artifacts for handoff only, never for deletion."""
    from hermes_cli.source_stamp import BOOTSTRAP_RECEIPT

    ignored = {
        _unquote_git_path(line[3:]).rstrip("/") for line in status.splitlines()
        if line.startswith("!! ") and not _is_disposable_ignored_path(line[3:])
    }
    release = "apps/desktop/release"
    frontends = {"hermes_cli/web_dist": "web", "apps/desktop/dist-webapp": "webapp"}
    known = {".hermes", release, "install-stamp.json", ".bytecode-fingerprint", ".bytecode-compiled",
             ".web_ui_build.lock", *frontends}
    if ".hermes" not in ignored or ignored - known:
        return False
    local = root / ".hermes"
    commands = local / "bin"
    try:
        if _is_link_or_junction(local) or _is_link_or_junction(commands) or set(local.iterdir()) != {commands}:
            return False
        if not are_generated_launchers(root, tuple(commands.iterdir())):
            return False
        if ignored == {".hermes"}:
            return True
        receipt = root / BOOTSTRAP_RECEIPT
        if not commit or not _regular_output(root, receipt):
            return False
        marker = json.loads(receipt.read_text(encoding="utf-8-sig"))
        if not isinstance(marker, dict) or marker.get("schemaVersion") != 1 or marker.get("pinnedCommit") != commit:
            return False
        if "install-stamp.json" in ignored and not _matches_bootstrap_stamp(root, root, commit):
            return False
        if ".bytecode-fingerprint" in ignored:
            fingerprint = root / ".bytecode-fingerprint"
            ref = f"refs/heads/{branch}" if branch else "HEAD"
            if not _regular_output(root, fingerprint):
                return False
            if fingerprint.read_text(encoding="utf-8-sig") != f"git:{ref}:{commit}":
                return False
        if ".bytecode-compiled" in ignored and not _matches_bytecode_compiled(root, commit, branch):
            return False
        if release in ignored and not _installer_desktop_output(root, root / release, commit):
            return False
        if ".web_ui_build.lock" in ignored and not _idle_web_build_lock(root):
            return False
        return all(_intact_frontend(root, root / path, frontends[path]) for path in ignored.intersection(frontends))
    except (OSError, ValueError):
        return False


def inspect_git_state(
    source_root: Path,
    *,
    hermes_home: Path,
    git_cmd: str | None = None,
) -> SourceGitState:
    """Inspect git cleanliness, unpushed commits, and origin URL for *source_root* (fail-closed)."""
    git_entry = source_root / ".git"
    is_git_repo = git_entry.exists()
    is_worktree = git_entry.is_file()
    default_candidate = hermes_home / "hermes-agent"
    matches_default_target = _norm_path_key(source_root) == _norm_path_key(default_candidate)
    default_redirected = _default_path_redirects_outside_home(default_candidate, hermes_home)
    is_symlinked = _is_link_or_junction(source_root) or (default_redirected and matches_default_target)
    default_managed = not is_symlinked and matches_default_target
    if is_git_repo:
        # Resolve once for every call below; "" means none is usable, so each call fails closed.
        git_cmd = _resolve_git(git_cmd) or ""
    version = read_checkout_version(source_root, git_cmd=git_cmd)

    if not is_git_repo:
        return SourceGitState(
            is_git_repo=False,
            is_worktree=False,
            is_clean=False,
            has_unpushed_commits=True,
            origin_url=None,
            is_official_origin=False,
            branch=None,
            commit=None,
            commit_date=None,
            version=version,
            is_default_managed_path=default_managed,
            safe_to_delete=False,
            keep_reasons=("not_a_git_repo",),
        )

    keep_reasons: list[str] = []
    if is_symlinked:
        keep_reasons.append("symlinked_checkout")
    elif not default_managed:
        keep_reasons.append("custom_checkout_path")
    if is_worktree:
        keep_reasons.append("worktree_checkout")
    else:
        _, wt_reason = _has_linked_worktrees(source_root, git_cmd=git_cmd)
        if wt_reason:
            keep_reasons.append(wt_reason)

    rc_status, status_out = _run_git(
        source_root, "status", "--porcelain", "--ignored=matching", "--untracked-files=normal", git_cmd=git_cmd
    )
    if rc_status != 0:
        is_clean = False
        keep_reasons.append("git_inspection_failed")
    else:
        has_uncommitted, has_local_ignored = _parse_porcelain_status(status_out)
        is_clean = not has_uncommitted and not has_local_ignored
        if has_uncommitted:
            keep_reasons.append("uncommitted_changes")
        if has_local_ignored:
            keep_reasons.append("ignored_local_files")

    rc_stash, stash_out = _run_git(source_root, "stash", "list", git_cmd=git_cmd)
    if rc_stash == 0 and stash_out:
        is_clean = False
        keep_reasons.append("stashed_changes")

    rc_origin, origin_out = _run_git(source_root, "remote", "get-url", "origin", git_cmd=git_cmd)
    origin_url = origin_out if rc_origin == 0 and origin_out else None
    official_origin = is_official_origin_url(origin_url)
    if rc_origin == -1:
        # git itself did not run: the remote is unknown, not a fork.
        keep_reasons.append("git_inspection_failed")
    elif not official_origin:
        keep_reasons.append("non_official_remote")

    has_unpushed, unpushed_reason = _has_unpushed_commits(source_root, git_cmd=git_cmd)
    if unpushed_reason:
        keep_reasons.append(unpushed_reason)

    rc_branch, branch_out = _run_git(source_root, "rev-parse", "--abbrev-ref", "HEAD", git_cmd=git_cmd)
    branch = branch_out if rc_branch == 0 and branch_out and branch_out != "HEAD" else None

    rc_head, head_out = _run_git(source_root, "rev-parse", "HEAD", git_cmd=git_cmd)
    commit = head_out if rc_head == 0 and re.fullmatch(r"[0-9a-f]{40}", head_out) else None

    rc_ct, ct_out = _run_git(source_root, "log", "-1", "--format=%ct", "HEAD", git_cmd=git_cmd)
    commit_date = int(ct_out) if rc_ct == 0 and ct_out.isdigit() else None

    deduped_reasons = tuple(dict.fromkeys(keep_reasons))
    safe_to_delete = (
        is_git_repo
        and not is_worktree
        and is_clean
        and not has_unpushed
        and official_origin
        and default_managed
        and not deduped_reasons
    )
    return SourceGitState(
        is_git_repo=is_git_repo,
        is_worktree=is_worktree,
        is_clean=is_clean,
        has_unpushed_commits=has_unpushed,
        origin_url=origin_url,
        is_official_origin=official_origin,
        branch=branch,
        commit=commit,
        commit_date=commit_date,
        version=version,
        is_default_managed_path=default_managed,
        safe_to_delete=safe_to_delete,
        safe_to_switch=safe_to_delete or (
            deduped_reasons == ("ignored_local_files",)
            and _only_installer_outputs(source_root, status_out, commit, branch)
        ),
        keep_reasons=deduped_reasons,
    )


def _read_state_db_schema_version(db_path: Path) -> int | None:
    # Only a missing file is safe to skip. A locked, broken or unreadable database
    # may belong to a newer release, including in a non-default profile.
    try:
        db_path.lstat()
    except FileNotFoundError:
        return None
    from persistence import PersistenceError
    from persistence.core.admin import AdminUnsupported
    from persistence_assembly import open_store_admin

    try:
        # A file check: naming the provider keeps the door from loading (and seeding) the current home.
        admin = open_store_admin(db_path, provider="sqlite")
        if isinstance(admin, AdminUnsupported):
            raise ValueError(f"Cannot read the schema version: the {admin.backend_kind} store has no {admin.capability}")
        version = admin.schema_version_of(db_path, timeout_s=1)
    # RuntimeError: resolving a symlink loop on Python 3.11 and 3.12.
    except (PersistenceError, RuntimeError) as exc:
        raise OSError(f"Cannot read the schema version of {db_path}: {exc}") from exc
    if version is None:
        raise ValueError("Missing or invalid schema version")
    return version


def _bundle_schema_version() -> int | None:
    try:
        from persistence_assembly import store_schema_version

        return store_schema_version()
    except (ImportError, AttributeError, TypeError, ValueError):
        return None


def assess_downgrade_risk(
    source_root: Path | None,
    hermes_home: Path,
    *,
    source_git: SourceGitState | None,
    bundle_version: str | None = None,
    bundle_commit: str | None = None,
    bundle_commit_date: int | None = None,
    git_cmd: str | None = None,
) -> DowngradeRisk:
    """Detect whether the existing source install or its SQLite stores are newer than the bundle."""
    reasons: list[str] = []
    source_version = source_git.version if source_git else None
    newer_than_bundle = False

    ver_cmp = compare_versions(source_version, bundle_version)
    if ver_cmp is not None and ver_cmp > 0:
        newer_than_bundle = True
        reasons.append("source_version_newer")

    if (
        source_root is not None
        and source_git is not None
        and source_git.is_git_repo
        and source_git.commit
        and bundle_commit
        and re.fullmatch(r"[0-9a-f]{40}", bundle_commit, re.IGNORECASE)
        and source_git.commit.lower() != bundle_commit.lower()
    ):
        # A bundle commit absent from the clone fails both checks without a fetch. Every commit
        # reachable from HEAD is local even in a partial clone, so it cannot be an ancestor (not
        # ahead); "is HEAD its ancestor" is unknown, so a newer-dated HEAD is reported (fail-safe).
        rc_ahead, _ = _run_git(source_root, "merge-base", "--is-ancestor", bundle_commit, "HEAD", git_cmd=git_cmd)
        if rc_ahead == 0:
            newer_than_bundle = True
            reasons.append("source_commit_ahead")
        elif (
            source_git.commit_date is not None
            and bundle_commit_date is not None
            and source_git.commit_date > bundle_commit_date
        ):
            rc_behind, _ = _run_git(source_root, "merge-base", "--is-ancestor", "HEAD", bundle_commit, git_cmd=git_cmd)
            if rc_behind != 0:
                newer_than_bundle = True
                reasons.append("source_commit_newer")

    bundle_schema = _bundle_schema_version()
    max_db_schema: int | None = None
    for _, home in _profile_homes(hermes_home):
        try:
            ver = _read_state_db_schema_version(home / "state.db")
        except (sqlite3.Error, OSError, ValueError):
            reasons.append("state_db_schema_unavailable")
            continue
        if ver is not None and (max_db_schema is None or ver > max_db_schema):
            max_db_schema = ver

    if max_db_schema is not None and bundle_schema is None:
        reasons.append("state_db_schema_unavailable")
    schema_newer = bundle_schema is not None and max_db_schema is not None and max_db_schema > bundle_schema
    if schema_newer:
        reasons.append("state_db_schema_newer")

    warning: str | None = None
    if schema_newer:
        warning = (
            f"Your existing Hermes data uses database schema v{max_db_schema}, which is newer than "
            f"this bundled release (schema v{bundle_schema}). Switching may cause data or session incompatibility."
        )
    elif newer_than_bundle:
        src_label = source_version or (source_git.commit[:8] if source_git and source_git.commit else "source")
        bnd_label = bundle_version or (bundle_commit[:8] if bundle_commit else "this bundle")
        warning = (
            f"Your existing source checkout ({src_label}) appears newer than this bundled release "
            f"({bnd_label}). Switching may cause data or schema incompatibility."
        )

    return DowngradeRisk(
        newer_than_bundle=newer_than_bundle,
        schema_newer=schema_newer,
        source_version=source_version,
        bundle_version=bundle_version,
        source_schema_version=max_db_schema,
        bundle_schema_version=bundle_schema,
        reasons=tuple(dict.fromkeys(reasons)),
        warning=warning,
    )
