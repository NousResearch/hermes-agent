"""Read-only inspection of managed source installs for bundled Desktop migration."""

from __future__ import annotations

from contextlib import closing, suppress
import os
from pathlib import Path
import plistlib
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tomllib
from urllib.parse import urlsplit
from xml.parsers.expat import ExpatError

from hermes_cli.source_migration.models import (
    DowngradeRisk,
    SourceGitState,
    SourceInstallInspection,
    SourceServiceRef,
)

_OFFICIAL_ORIGIN_SLUGS = frozenset({"nousresearch/hermes-agent"})
_SEMVER_RE = re.compile(
    r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$"
)
_SYS_PATH_INSERT_RE = re.compile(r"""sys\.path\.insert\(\s*0\s*,\s*(['"])(.*?)\1\s*\)""")
_EXEC_BIN_RE = re.compile(r"""(?:^|\s)(['"]?)([^'"\s]+?)/\.hermes/bin/hermes(?:-acp)?\1(?:\s|$)""")
_VENV_BIN_RE = re.compile(r"""(?:^|\s)(['"]?)([^'"\s]+?)/\.?venv/(?:bin|Scripts)/[^\s'"]+\1""")
_WIN_PATH_RE = re.compile(r"""([A-Za-z]:\\[^"'\r\n]+?)(?:\\\.?venv\\|\\\.hermes\\bin\\|\\hermes_cli\\)""", re.IGNORECASE)
_BUNDLE_PAYLOAD_MARKER = "/agent-payload/"
_WINDOWS_APPS_MARKER = "\\windowsapps\\"
_GIT_TIMEOUT_S = 10.0


def _norm_path_key(path: Path) -> str:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = Path(os.path.abspath(str(path)))
    return os.path.normcase(str(resolved))


def _paths_overlap(a: Path, b: Path) -> bool:
    try:
        ra, rb = a.resolve(), b.resolve()
    except OSError:
        return _norm_path_key(a) == _norm_path_key(b)
    return ra == rb or ra.is_relative_to(rb) or rb.is_relative_to(ra)


def _is_bundle_path_text(text: str) -> bool:
    lowered = text.replace("\\", "/").lower()
    return _BUNDLE_PAYLOAD_MARKER in lowered or "/windowsapps/" in lowered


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
        # Empty prerelease sorts AFTER any prerelease; represent as sentinel (1, ...)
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


def _run_git(source_root: Path, *args: str, git_cmd: str | None = None) -> tuple[int, str]:
    exe = git_cmd or shutil.which("git") or "git"
    try:
        proc = subprocess.run(
            [exe, "-C", str(source_root), *args],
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


def read_checkout_version(source_root: Path) -> str | None:
    """Read the version declared by *source_root* from ``pyproject.toml`` or ``hermes_cli/__init__.py``."""
    pyproject = source_root / "pyproject.toml"
    if pyproject.is_file():
        with suppress(OSError, ValueError):
            with pyproject.open("rb") as fh:
                version = tomllib.load(fh).get("project", {}).get("version")
            if isinstance(version, str) and version.strip():
                return version.strip()
    init_file = source_root / "hermes_cli" / "__init__.py"
    if init_file.is_file():
        try:
            match = re.search(r"""__version__\s*=\s*['"]([^'"]+)['"]""", init_file.read_text(encoding="utf-8-sig"))
            if match:
                return match.group(1).strip()
        except (OSError, UnicodeError):
            return None
    return None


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
        source_root, "rev-list", "--count", "HEAD", "--branches", "--not", "--remotes=origin", git_cmd=git_cmd
    )
    if rc_rem != 0 or not out_rem.isdigit():
        return True, "git_inspection_failed"
    if int(out_rem) > 0:
        return True, "unpushed_commits"
    return False, None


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
    default_managed = _norm_path_key(source_root) == _norm_path_key(hermes_home / "hermes-agent")
    version = read_checkout_version(source_root)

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
    if not default_managed:
        keep_reasons.append("custom_checkout_path")
    if is_worktree:
        keep_reasons.append("worktree_checkout")

    rc_status, status_out = _run_git(source_root, "status", "--porcelain", "--untracked-files=normal", git_cmd=git_cmd)
    if rc_status != 0:
        is_clean = False
        keep_reasons.append("git_inspection_failed")
    else:
        is_clean = status_out == ""
        if not is_clean:
            keep_reasons.append("uncommitted_changes")

    rc_stash, stash_out = _run_git(source_root, "stash", "list", git_cmd=git_cmd)
    if rc_stash == 0 and stash_out:
        is_clean = False
        keep_reasons.append("stashed_changes")

    rc_origin, origin_out = _run_git(source_root, "remote", "get-url", "origin", git_cmd=git_cmd)
    origin_url = origin_out if rc_origin == 0 and origin_out else None
    official_origin = is_official_origin_url(origin_url)
    if not official_origin:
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
        keep_reasons=deduped_reasons,
    )


def _read_state_db_schema_version(db_path: Path) -> int | None:
    if not db_path.is_file():
        return None
    try:
        with closing(sqlite3.connect(f"{db_path.absolute().as_uri()}?mode=ro", uri=True, timeout=1)) as conn:
            row = conn.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
            return int(row[0]) if row and row[0] is not None else None
    except (sqlite3.Error, OSError, TypeError, ValueError):
        return None


def _bundle_schema_version() -> int | None:
    try:
        from persistence_assembly import store_schema_version

        return store_schema_version()
    except (ImportError, AttributeError, TypeError, ValueError):
        return None


def _profile_homes(hermes_home: Path) -> list[tuple[str, Path]]:
    """Return ``(profile_name, home_path)`` for the default root and live named profiles."""
    homes: list[tuple[str, Path]] = [("default", hermes_home)]
    profiles_dir = hermes_home / "profiles"
    if not profiles_dir.is_dir():
        return homes
    from hermes_constants import PROFILE_ID_RE, named_profile_has_identity, named_profile_is_deleted

    try:
        entries = sorted(profiles_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return homes
    for entry in entries:
        if entry.name == "default" or not PROFILE_ID_RE.match(entry.name):
            continue
        if entry.is_dir() and named_profile_has_identity(entry) and not named_profile_is_deleted(entry):
            homes.append((entry.name, entry))
    return homes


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
        ver = _read_state_db_schema_version(home / "state.db")
        if ver is not None and (max_db_schema is None or ver > max_db_schema):
            max_db_schema = ver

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


def _extract_source_root_from_text(text: str, hermes_home: Path) -> Path | None:
    """Infer a source checkout root from a wrapper script, launcher, or service definition."""
    if not text or _is_bundle_path_text(text):
        return None
    for match in _SYS_PATH_INSERT_RE.finditer(text):
        raw = match.group(2).replace("\\\\", "\\")
        if raw and not _is_bundle_path_text(raw):
            return Path(raw)
    for pattern in (_EXEC_BIN_RE, _VENV_BIN_RE):
        match = pattern.search(text)
        if match and not _is_bundle_path_text(match.group(2)):
            return Path(match.group(2))
    win_match = _WIN_PATH_RE.search(text)
    if win_match and not _is_bundle_path_text(win_match.group(1)):
        return Path(win_match.group(1))
    installs_match = re.search(r"installs[/\\]([0-9a-f]{16})[/\\]", text, re.IGNORECASE)
    if installs_match:
        marker = hermes_home / "installs" / installs_match.group(1) / "inputs" / ".project-root"
        if marker.is_file():
            try:
                recorded = marker.read_text(encoding="utf-8-sig").strip()
                if recorded and not _is_bundle_path_text(recorded):
                    return Path(recorded)
            except (OSError, UnicodeError):
                return None
    return None


def _source_root_from_shim(shim: Path, hermes_home: Path) -> tuple[Path | None, bool]:
    """Return ``(referenced_root, is_dangling_source_shim)`` for a CLI shim file or symlink."""
    if not (shim.exists() or shim.is_symlink()):
        return None, False
    if shim.is_symlink():
        try:
            raw_target = os.readlink(shim)
        except OSError:
            return None, False
        target = Path(raw_target)
        if not target.is_absolute():
            target = shim.parent / target
        if _is_bundle_path_text(str(target)):
            return None, False
        resolved_exists = shim.exists()
        for parent in (target, *target.parents):
            if parent.name in {"venv", ".venv", ".hermes"} and parent.parent != parent:
                candidate = parent.parent
                return candidate, not resolved_exists
        if target.name == "hermes" and target.parent.name == "bin":
            return target.parent.parent, not resolved_exists
        return None, False

    if not shim.is_file():
        return None, False
    if shim.suffix.lower() == ".exe":
        from hermes_cli._launchers import _launcher_python

        py = _launcher_python(shim)
        if py is None:
            return None, False
        py_text = str(py)
        if _is_bundle_path_text(py_text):
            return None, False
        # distlib launcher also embeds the script inside its zip archive; extract root from zip or python path.
        root_from_zip = _source_root_from_distlib_exe(shim, hermes_home)
        if root_from_zip is not None:
            return root_from_zip, not root_from_zip.is_dir()
        for parent in py.parents:
            if parent.name in {"venv", ".venv"}:
                return parent.parent, not parent.parent.is_dir()
        return None, False

    try:
        text = shim.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return None, False
    root = _extract_source_root_from_text(text, hermes_home)
    if root is not None:
        return root, not root.is_dir()
    return None, False


def _source_root_from_distlib_exe(exe_path: Path, hermes_home: Path) -> Path | None:
    from zipfile import BadZipFile, ZipFile

    try:
        with ZipFile(exe_path) as archive:
            if "__main__.py" not in archive.namelist():
                return None
            script = archive.read("__main__.py").decode("utf-8", errors="replace")
    except (BadZipFile, OSError, KeyError):
        return None
    return _extract_source_root_from_text(script, hermes_home)


def is_valid_source_checkout(
    candidate: Path,
    *,
    hermes_home: Path,
    running_bundle_root: Path | None = None,
) -> bool:
    """True only when *candidate* is a real Hermes git checkout distinct from the running bundle."""
    try:
        resolved = candidate.resolve()
    except OSError:
        return False
    if not resolved.is_dir():
        return False
    if resolved == Path(resolved.anchor):
        return False
    home_dir = Path.home().resolve()
    if resolved == home_dir or home_dir.is_relative_to(resolved):
        return False
    if resolved == hermes_home.resolve() or hermes_home.resolve().is_relative_to(resolved):
        return False
    if running_bundle_root is not None and _paths_overlap(resolved, running_bundle_root):
        return False
    if _is_bundle_path_text(str(resolved)):
        return False

    from hermes_cli.steward import sealed_steward

    if sealed_steward(resolved) is not None:
        return False
    if not (resolved / ".git").exists():
        return False
    return (resolved / "hermes_cli" / "__init__.py").is_file() or (resolved / "hermes_cli" / "main.py").is_file()


def _candidate_shim_paths(hermes_home: Path, platform: str) -> list[Path]:
    if platform == "win32":
        bin_dir = hermes_home / "bin"
        return [
            bin_dir / f"{cmd}{ext}"
            for cmd in ("hermes", "hermes-acp", "hermes-agent")
            for ext in (".exe", ".cmd", ".ps1")
        ]
    home = Path.home()
    paths = [
        home / ".local" / "bin" / "hermes",
        home / ".local" / "bin" / "hermes-acp",
        home / ".local" / "bin" / "hermes-agent",
    ]
    if platform in {"darwin", "linux"}:
        paths.extend(
            [
                Path("/usr/local/bin/hermes"),
                Path("/usr/local/bin/hermes-acp"),
                Path("/usr/local/bin/hermes-agent"),
            ]
        )
    return paths


def _process_cmdline(pid: int, platform: str) -> str:
    if platform == "linux":
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
            return " ".join(part.decode("utf-8", errors="replace") for part in raw.split(b"\0") if part)
        except OSError:
            return ""
    if platform == "darwin":
        try:
            proc = subprocess.run(
                ["ps", "-p", str(pid), "-o", "command="],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5.0,
                check=False,
            )
            return (proc.stdout or "").strip() if proc.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            return ""
    try:
        from gateway.status import _read_process_cmdline

        return _read_process_cmdline(pid) or ""
    except (ImportError, OSError):
        return ""


def _source_root_from_active_gateways(hermes_home: Path, platform: str) -> tuple[Path | None, list[int]]:
    """Probe active gateway control sockets and PIDs to find a running source-checkout gateway."""
    from hermes_cli.gateway_runtime_discovery import DiscoveryError, query_identify

    found_root: Path | None = None
    pids: list[int] = []
    for _, home in _profile_homes(hermes_home):
        try:
            payload = query_identify(home, timeout=1.5)
        except (OSError, ValueError, TypeError, DiscoveryError):
            continue
        pid = payload.get("pid")
        if type(pid) is not int or pid <= 1:
            continue
        cmd = _process_cmdline(pid, platform)
        if not cmd or _is_bundle_path_text(cmd):
            continue
        root = _extract_source_root_from_text(cmd, hermes_home)
        if root is not None:
            pids.append(pid)
            if found_root is None:
                found_root = root
    return found_root, sorted(set(pids))


def _text_references_source(
    text: str,
    source_root: Path,
    hermes_home: Path,
    *,
    platform: str | None = None,
) -> bool:
    if not text or _is_bundle_path_text(text):
        return False
    norm_text = os.path.normcase(text.replace("\\", "/"))
    markers = [os.path.normcase(str(source_root.resolve()).replace("\\", "/"))]
    markers.append(os.path.normcase(str(source_root).replace("\\", "/")))
    with suppress(ImportError, OSError, ValueError):
        from pm.environments import install_key

        markers.append(os.path.normcase(f"installs/{install_key(source_root)}/"))
    if (platform or sys.platform) == "win32":
        win_bin = os.path.normcase(str((hermes_home / "bin" / "hermes").resolve()).replace("\\", "/"))
        markers.append(win_bin)
    return any(marker and marker in norm_text for marker in markers)


def _profile_from_service_name(name: str, prefixes: tuple[str, ...]) -> str:
    stem = name
    for ext in (".service", ".plist", ".vbs", ".cmd"):
        stem = stem.removesuffix(ext)
    for prefix in prefixes:
        if stem == prefix:
            return "default"
        if stem.startswith(f"{prefix}-") or stem.startswith(f"{prefix}_"):
            return stem[len(prefix) + 1 :] or "default"
    return "default"


def discover_source_services(
    source_root: Path,
    hermes_home: Path,
    *,
    platform: str | None = None,
) -> list[SourceServiceRef]:
    """List installed gateway/dashboard services that execute from *source_root*."""
    plat = platform or sys.platform
    if plat == "linux":
        return _discover_systemd_source_services(source_root, hermes_home)
    if plat == "darwin":
        return _discover_launchd_source_services(source_root, hermes_home)
    if plat == "win32":
        return _discover_windows_source_services(source_root, hermes_home)
    return []


def _discover_systemd_source_services(source_root: Path, hermes_home: Path) -> list[SourceServiceRef]:
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    user_dir = Path(xdg_cfg) / "systemd" / "user" if xdg_cfg else Path.home() / ".config" / "systemd" / "user"
    roots = (("systemd_user", user_dir), ("systemd_system", Path("/etc/systemd/system")))
    found: list[SourceServiceRef] = []
    for kind, unit_dir in roots:
        if not unit_dir.is_dir():
            continue
        try:
            entries = sorted(unit_dir.glob("hermes-gateway*.service"))
        except OSError:
            continue
        for unit_path in entries:
            try:
                text = unit_path.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                continue
            if not _text_references_source(text, source_root, hermes_home):
                continue
            profile = _profile_from_service_name(unit_path.name, ("hermes-gateway",))
            found.append(
                SourceServiceRef(
                    kind=kind,  # type: ignore[arg-type]
                    profile=profile,
                    identifier=unit_path.stem,
                    path=str(unit_path),
                )
            )
    return found


def _discover_launchd_source_services(source_root: Path, hermes_home: Path) -> list[SourceServiceRef]:
    agents_dir = Path.home() / "Library" / "LaunchAgents"
    if not agents_dir.is_dir():
        return []
    found: list[SourceServiceRef] = []
    try:
        plists = sorted(agents_dir.glob("*.plist"))
    except OSError:
        return []
    for plist_path in plists:
        try:
            with plist_path.open("rb") as fh:
                data = plistlib.load(fh)
        except (OSError, ValueError, plistlib.InvalidFileException, ExpatError):
            continue
        if not isinstance(data, dict):
            continue
        label = str(data.get("Label") or plist_path.stem).strip()
        args = data.get("ProgramArguments")
        if not isinstance(args, list) or not args:
            continue
        joined = shlex.join([str(a) for a in args])
        if not _text_references_source(joined, source_root, hermes_home):
            continue
        is_gateway = label.startswith(("ai.hermes.gateway", "io.nousresearch.hermes-agent.gateway"))
        if is_gateway:
            profile = _profile_from_service_name(
                label, ("ai.hermes.gateway", "io.nousresearch.hermes-agent.gateway")
            )
            found.append(
                SourceServiceRef(
                    kind="launchd_gateway",
                    profile=profile,
                    identifier=label,
                    path=str(plist_path),
                )
            )
        elif "hermes" in label.lower() and ("dashboard" in joined or "serve" in joined):
            found.append(
                SourceServiceRef(
                    kind="launchd_dashboard",
                    profile="default",
                    identifier=label,
                    path=str(plist_path),
                )
            )
    return found


def _discover_windows_source_services(source_root: Path, hermes_home: Path) -> list[SourceServiceRef]:
    found: list[SourceServiceRef] = []
    seen_ids: set[tuple[str, str]] = set()
    for profile, home in _profile_homes(hermes_home):
        svc_dir = home / "gateway-service"
        if not svc_dir.is_dir():
            continue
        for script in sorted(svc_dir.glob("Hermes_Gateway*")):
            if script.suffix.lower() not in {".vbs", ".cmd"}:
                continue
            try:
                text = script.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                continue
            if not _text_references_source(text, source_root, hermes_home):
                continue
            task_name = script.stem
            key = ("windows_task", task_name.lower())
            if key not in seen_ids:
                seen_ids.add(key)
                found.append(
                    SourceServiceRef(
                        kind="windows_task",
                        profile=profile,
                        identifier=task_name,
                        path=str(script),
                    )
                )
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        startup_dir = Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
        if startup_dir.is_dir():
            for entry in sorted(startup_dir.glob("Hermes_Gateway*")):
                try:
                    text = entry.read_text(encoding="utf-8-sig", errors="replace")
                except OSError:
                    continue
                if not _text_references_source(text, source_root, hermes_home):
                    continue
                profile = _profile_from_service_name(entry.name, ("Hermes_Gateway",))
                found.append(
                    SourceServiceRef(
                        kind="windows_startup",
                        profile=profile,
                        identifier=entry.stem,
                        path=str(entry),
                    )
                )
    return found


def find_source_cli_shims(
    source_root: Path,
    hermes_home: Path,
    *,
    platform: str | None = None,
) -> list[Path]:
    """Return existing CLI shims owned by *source_root* (never bundle symlinks)."""
    plat = platform or sys.platform
    shims: list[Path] = []
    from hermes_cli._launchers import _owns_launcher

    for candidate in _candidate_shim_paths(hermes_home, plat):
        if not (candidate.exists() or candidate.is_symlink()):
            continue
        if candidate.is_symlink():
            try:
                raw_target = os.readlink(candidate)
            except OSError:
                continue
            if _is_bundle_path_text(raw_target):
                continue
        ref_root, _ = _source_root_from_shim(candidate, hermes_home)
        if ref_root is not None and _norm_path_key(ref_root) == _norm_path_key(source_root):
            shims.append(candidate)
            continue
        if plat != "win32" and _owns_launcher(candidate, source_root):
            shims.append(candidate)
    return shims


def _is_bundled_mac_app(app_bundle: Path) -> bool:
    if (app_bundle / "Contents" / "Resources" / "agent-payload").exists():
        return True
    stamp_path = app_bundle / "Contents" / "Resources" / "install-stamp.json"
    if stamp_path.is_file():
        try:
            import json

            data = json.loads(stamp_path.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict) and data.get("payload") in {"bundled", "light"}:
                return True
        except (OSError, ValueError):
            return True  # fail closed: unreadable stamp on an .app bundle -> do not delete
    return False


def find_source_gui_leftovers(
    source_root: Path,
    hermes_home: Path,
    *,
    running_app_path: Path | None = None,
    platform: str | None = None,
) -> list[Path]:
    """Source-built GUI artifacts safe to remove without touching the running bundle or userData."""
    plat = platform or sys.platform
    running_key = _norm_path_key(running_app_path) if running_app_path is not None else None
    leftovers: list[Path] = []
    for record in (hermes_home / "desktop-build-stamp.json", hermes_home / "desktop-installed-apps.json"):
        if record.is_file():
            leftovers.append(record)
    if plat == "darwin":
        for app_path in (Path("/Applications/Hermes.app"), Path.home() / "Applications" / "Hermes.app"):
            if not app_path.exists():
                continue
            if running_key and _norm_path_key(app_path) == running_key:
                continue
            if _is_bundled_mac_app(app_path):
                continue
            leftovers.append(app_path)
    elif plat == "win32":
        local_app = Path(os.environ.get("LOCALAPPDATA", "") or (Path.home() / "AppData" / "Local"))
        for legacy in (local_app / "Programs" / "Hermes", local_app / "hermes-desktop"):
            if legacy.exists() and (not running_key or _norm_path_key(legacy) != running_key):
                leftovers.append(legacy)
    elif plat == "linux":
        xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
        apps_dir = (Path(xdg_data) if xdg_data else Path.home() / ".local" / "share") / "applications"
        for name in ("com.nousresearch.hermes.desktop", "hermes.desktop", "Hermes.desktop"):
            entry = apps_dir / name
            if not entry.is_file():
                continue
            try:
                text = entry.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                continue
            if _text_references_source(text, source_root, hermes_home):
                leftovers.append(entry)
    return leftovers


def find_stale_install_keys(source_root: Path, hermes_home: Path) -> list[str]:
    """Keys under ``update.installs`` in root ``config.yaml`` pointing at *source_root*."""
    try:
        from hermes_cli.config_backend import get_config_backend
        from pm.environments import install_key

        backend = get_config_backend()
        if not backend.exists(hermes_home):
            return []
        cfg = backend.read_user_doc(hermes_home)
    except (OSError, ValueError, ImportError):
        return []
    installs = (cfg.get("update") or {}).get("installs") if isinstance(cfg, dict) else None
    if not isinstance(installs, dict):
        return []
    target_key = install_key(source_root)
    target_norm = _norm_path_key(source_root)
    matches: list[str] = []
    for sha16, rec in installs.items():
        if sha16 == target_key:
            matches.append(sha16)
            continue
        rec_path = rec.get("path") if isinstance(rec, dict) else None
        if isinstance(rec_path, str) and rec_path and _norm_path_key(Path(rec_path)) == target_norm:
            matches.append(sha16)
    return matches


def find_running_source_gateway_pids(
    source_root: Path,
    hermes_home: Path,
    *,
    platform: str | None = None,
) -> list[int]:
    """PIDs of live gateway processes running from *source_root* (never bundled gateways)."""
    plat = platform or sys.platform
    _, identify_pids = _source_root_from_active_gateways(hermes_home, plat)
    matched: set[int] = set()
    for pid in identify_pids:
        cmd = _process_cmdline(pid, plat)
        if _text_references_source(cmd, source_root, hermes_home):
            matched.add(pid)
    with suppress(ImportError, OSError):
        from hermes_cli.gateway import find_gateway_pids

        for pid in find_gateway_pids(all_profiles=True):
            cmd = _process_cmdline(pid, plat)
            if _text_references_source(cmd, source_root, hermes_home, platform=plat):
                matched.add(pid)
    return sorted(matched)


def collect_live_work_units(hermes_home: Path) -> list[str]:
    """Human-readable descriptions of active turns/work on gateways serving *hermes_home*."""
    from hermes_cli.gateway_lifecycle_guards import live_work
    from hermes_cli.update_cmd_drain_report import describe_active_work_unit

    descriptions: list[str] = []
    for profile, home in _profile_homes(hermes_home):
        work = live_work(home)
        if not work:
            continue
        units = [u for u in work.get("active_work") or [] if isinstance(u, dict)]
        count = max(len(units), int(work.get("active_agents") or 0))
        if not count:
            continue
        prefix = f"[{profile}] " if profile != "default" else ""
        if units:
            descriptions.extend(f"{prefix}{describe_active_work_unit(u, home)}" for u in units)
        else:
            descriptions.append(f"{prefix}{count} active agent run(s)")
    return descriptions


def detect_source_root(
    hermes_home: Path,
    *,
    running_bundle_root: Path | None = None,
    explicit_source_root: Path | None = None,
    platform: str | None = None,
) -> tuple[Path | None, tuple[str, ...], tuple[Path, ...]]:
    """Locate a managed source checkout, how it was found, and any dangling source shims."""
    plat = platform or sys.platform
    candidates: list[tuple[Path, str]] = []
    dangling_shims: list[Path] = []

    if explicit_source_root is not None:
        candidates.append((explicit_source_root, "explicit"))

    default_checkout = hermes_home / "hermes-agent"
    if default_checkout.exists():
        candidates.append((default_checkout, "default-root"))

    for shim in _candidate_shim_paths(hermes_home, plat):
        ref_root, is_dangling = _source_root_from_shim(shim, hermes_home)
        if is_dangling and ref_root is not None:
            dangling_shims.append(shim)
        elif ref_root is not None:
            candidates.append((ref_root, f"cli-shim:{shim}"))

    gw_root, _ = _source_root_from_active_gateways(hermes_home, plat)
    if gw_root is not None:
        candidates.append((gw_root, "active-gateway"))

    chosen: Path | None = None
    via: list[str] = []
    for candidate, reason in candidates:
        if not is_valid_source_checkout(
            candidate, hermes_home=hermes_home, running_bundle_root=running_bundle_root
        ):
            continue
        resolved = candidate.resolve()
        if chosen is None:
            chosen = resolved
            via.append(reason)
        elif _norm_path_key(resolved) == _norm_path_key(chosen):
            via.append(reason)

    return chosen, tuple(dict.fromkeys(via)), tuple(dict.fromkeys(dangling_shims))


def inspect_source_install(
    hermes_home: Path | None = None,
    *,
    explicit_source_root: Path | None = None,
    running_bundle_root: Path | None = None,
    running_app_path: Path | None = None,
    bundle_version: str | None = None,
    bundle_commit: str | None = None,
    bundle_commit_date: int | None = None,
    platform: str | None = None,
    git_cmd: str | None = None,
) -> SourceInstallInspection:
    """Read-only inspection of any managed source install (or dangling source shims) on this machine."""
    from hermes_cli._startup_fast import project_root_str
    from hermes_constants import get_default_hermes_root

    home = Path(hermes_home).expanduser().resolve() if hermes_home is not None else get_default_hermes_root().resolve()
    bundle_root = (
        Path(running_bundle_root).expanduser().resolve()
        if running_bundle_root is not None
        else Path(project_root_str()).resolve()
    )
    plat = platform or sys.platform
    source_root, detected_via, dangling_shims = detect_source_root(
        home,
        running_bundle_root=bundle_root,
        explicit_source_root=explicit_source_root,
        platform=plat,
    )

    if source_root is None:
        risk = assess_downgrade_risk(
            None,
            home,
            source_git=None,
            bundle_version=bundle_version,
            bundle_commit=bundle_commit,
            bundle_commit_date=bundle_commit_date,
            git_cmd=git_cmd,
        )
        return SourceInstallInspection(
            found=False,
            source_root=None,
            detected_via=(),
            hermes_home=str(home),
            git=None,
            downgrade_risk=risk,
            running_gateway_pids=(),
            live_work_units=(),
            services=(),
            cli_shims=(),
            dangling_shims=tuple(str(p) for p in dangling_shims),
            gui_leftovers=(),
            stale_install_keys=(),
            can_delete_checkout=False,
        )

    git_state = inspect_git_state(source_root, hermes_home=home, git_cmd=git_cmd)
    risk = assess_downgrade_risk(
        source_root,
        home,
        source_git=git_state,
        bundle_version=bundle_version,
        bundle_commit=bundle_commit,
        bundle_commit_date=bundle_commit_date,
        git_cmd=git_cmd,
    )
    services = tuple(discover_source_services(source_root, home, platform=plat))
    running_pids = tuple(find_running_source_gateway_pids(source_root, home, platform=plat))
    live_units = tuple(collect_live_work_units(home)) if running_pids else ()
    cli_shims = tuple(str(p) for p in find_source_cli_shims(source_root, home, platform=plat))
    gui_leftovers = tuple(
        str(p)
        for p in find_source_gui_leftovers(
            source_root, home, running_app_path=running_app_path, platform=plat
        )
    )
    stale_keys = tuple(find_stale_install_keys(source_root, home))

    warnings: list[str] = []
    if risk.warning:
        warnings.append(risk.warning)
    if not git_state.safe_to_delete and git_state.keep_reasons:
        warnings.append(
            "Source checkout folder will be kept intact (" + ", ".join(git_state.keep_reasons) + ")."
        )

    return SourceInstallInspection(
        found=True,
        source_root=str(source_root),
        detected_via=detected_via,
        hermes_home=str(home),
        git=git_state,
        downgrade_risk=risk,
        running_gateway_pids=running_pids,
        live_work_units=live_units,
        services=services,
        cli_shims=cli_shims,
        dangling_shims=tuple(str(p) for p in dangling_shims),
        gui_leftovers=gui_leftovers,
        stale_install_keys=stale_keys,
        can_delete_checkout=git_state.safe_to_delete,
        warnings=tuple(warnings),
    )
