"""Launcher/shim, active-gateway, GUI-leftover, and checkout discovery for bundle migration."""

from __future__ import annotations

from contextlib import suppress
import os
from pathlib import Path, PureWindowsPath
import re
import shlex
import subprocess
import sys

from hermes_cli.bundle_migration._paths import (
    _argv_references_source,
    _extract_path_candidates,
    _is_bundle_path_text,
    _norm_path_key,
    _paths_overlap,
    _profile_homes,
    _text_references_source,
)
from hermes_cli.bundle_migration.git_safety import are_generated_launchers
from hermes_cli.bundle_migration.models import GATEWAY_SERVICE_KINDS, SourceServiceRef
import hermes_cli.dashboard_procs as _dashboard_procs

_SYS_PATH_INSERT_RE = re.compile(r"""sys\.path\.insert\(\s*0\s*,\s*(['"])(.*?)\1\s*\)""")
_EXEC_BIN_RE = re.compile(r"""(?:^|\s)(['"]?)([^'"\s]+?)/\.hermes/bin/hermes(?:-acp)?\1(?:\s|$)""")
_VENV_BIN_RE = re.compile(r"""(?:^|\s)(['"]?)([^'"\s]+?)/\.?venv/(?:bin|Scripts)/[^\s'"]+\1""")
_WIN_PATH_RE = re.compile(r"""([A-Za-z]:\\[^"'\r\n]+?)(?:\\\.?venv\\|\\\.hermes\\bin\\|\\hermes_cli\\)""", re.IGNORECASE)


def _extract_source_root_from_text(text: str, hermes_home: Path) -> Path | None:
    """Infer a source checkout root from a wrapper script, launcher, or service definition."""
    if not text or _is_bundle_path_text(text):
        return None
    for match in _SYS_PATH_INSERT_RE.finditer(text):
        raw = match.group(2).replace("\\\\", "\\")
        if raw and not _is_bundle_path_text(raw):
            return Path(raw)
    for token in _extract_path_candidates(text):
        root = _extract_source_root_from_path_token(token, hermes_home)
        if root is not None:
            return root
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
    suffix = shim.suffix.lower()
    if suffix in {".exe", ".cmd"}:
        from hermes_cli._launchers import _launcher_checkout, _launcher_python

        checkout = _launcher_checkout(shim)
        if checkout is not None:
            if _is_bundle_path_text(str(checkout)):
                return None, False
            return checkout, not checkout.is_dir()

        if suffix == ".exe":
            py = _launcher_python(shim)
            if py is None or _is_bundle_path_text(str(py)):
                return None, False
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


def _posix_wrapper_launches(text: str, managed: Path, name: str) -> bool:
    """Match the complete user-bin forwarder, not a path elsewhere in the shell script."""
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    # The venv installer cleared these before exec; _publish_conveniences no longer does.
    if lines[:2] == ["unset PYTHONPATH", "unset PYTHONHOME"]:
        lines = lines[2:]
    if len(lines) != 1:
        return False
    try:
        argv = shlex.split(lines[0])
    except ValueError:
        return False
    local = managed / ".hermes" / "bin"
    if name == "hermes-agent":
        return argv == ["exec", str(local / "hermes"), "--run-module", "run_agent", "$@"]
    if argv == ["exec", str(local / name), "$@"]:
        return True
    venv = managed / "venv" / "bin"
    return name == "hermes" and (
        argv == ["exec", str(venv / "hermes"), "$@"]
        or any(argv == ["exec", str(venv / py), str(managed / "hermes"), "$@"] for py in ("python", "python3"))
    )


def _windows_wrapper_launches(text: str, managed: Path, shim: Path) -> bool:
    """Legacy forwarders must invoke the matching command directly."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if shim.suffix.lower() == ".ps1":
        if lines and lines[-1].lower() == "exit $lastexitcode":
            lines.pop()
        if len(lines) != 1:
            return False
        forward = re.fullmatch(r"""&\s+(["'])(?P<target>.+)\1\s+@args""", lines[0], re.IGNORECASE)
    else:
        if len(lines) != 2 or lines[0].lower() != "@echo off":
            return False
        forward = re.fullmatch(r'"(?P<target>[^"]+)" %\*', lines[1])
    if not forward:
        return False
    root = PureWindowsPath(managed)
    return PureWindowsPath(forward["target"]) in {
        root / ".hermes" / "bin" / f"{shim.stem}.exe",
        root / ".hermes" / "bin" / f"{shim.stem}.cmd",
        root / "venv" / "Scripts" / f"{shim.stem}.exe",
        root / ".venv" / "Scripts" / f"{shim.stem}.exe",
    }


def is_repairable_managed_shim(shim: Path, hermes_home: Path, platform: str) -> bool:
    """True only for a dangling launcher in this user's own CLI folder that targets the missing managed checkout.

    This is the single ownership test for the automatic stale-launcher repair: the launcher must sit
    in the fixed per-user folder (``<home>/bin`` on Windows, ``~/.local/bin`` elsewhere; never a
    system folder), that folder must not resolve into another home, and the checkout it points at
    must be exactly ``<home>/hermes-agent`` and be gone. Custom, foreign, or retained checkouts and
    unrelated links are never authorized.
    """
    managed = hermes_home / "hermes-agent"
    if managed.exists() or managed.is_symlink():
        return False
    return is_managed_source_shim(shim, hermes_home, platform, require_dangling=True)


def _posix_link_launches(shim: Path, managed: Path) -> bool:
    # Discovery identifies a checkout even for a link to another tool in its venv.
    # Only replace a direct link to this command, including when the target is gone.
    try:
        target = shim.parent / shim.readlink()
        expected = {managed / folder / "bin" / shim.name for folder in ("venv", ".venv", ".hermes")}
        return Path(os.path.abspath(target)) in expected and target.resolve() in expected
    except (OSError, RuntimeError):
        return False


def is_managed_source_shim(shim: Path, hermes_home: Path, platform: str, *, require_dangling: bool = False) -> bool:
    """Prove this user's launcher actually invokes the managed checkout, present or not."""
    owner = hermes_home if platform == "win32" else Path.home()
    bin_dir = owner / "bin" if platform == "win32" else owner / ".local" / "bin"
    if _lexical_path_key(shim.parent) != _lexical_path_key(bin_dir):
        return False
    try:
        if not shim.parent.resolve().is_relative_to(owner.resolve()):
            return False
    except OSError:
        return False
    managed = hermes_home / "hermes-agent"
    root, dangling = _source_root_from_shim(shim, hermes_home)
    if (require_dangling and not dangling) or root is None or _norm_path_key(root) != _norm_path_key(managed):
        return False
    if shim.is_symlink():
        return platform != "win32" and _posix_link_launches(shim, managed)
    if platform == "win32" and shim.suffix.lower() in {".exe", ".cmd"}:
        # User-bin launchers are published separately from the checkout's ignored copies.
        generated = are_generated_launchers(managed, (shim,))
        if generated or shim.suffix.lower() == ".exe":
            return generated
    # Discovery also accepts references in comments and arguments. Automatic
    # repair needs the actual launch command, including on the locked recheck.
    try:
        text = shim.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return False
    if platform == "win32":
        return _windows_wrapper_launches(text, managed, shim)
    return _posix_wrapper_launches(text, managed, shim.name)


try:
    import psutil as _psutil

    _PID_LOOKUP_ERRORS: tuple[type[BaseException], ...] = (OSError, _psutil.Error)
except ImportError:
    _psutil = None
    _PID_LOOKUP_ERRORS = (OSError,)


def _process_argv(pid: int, platform: str) -> list[str]:
    """Return exact argv elements when the OS exposes them (Linux `/proc`, psutil on macOS/Windows)."""
    if platform == "linux":
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
            return [part.decode("utf-8", errors="replace") for part in raw.split(b"\0") if part]
        except OSError:
            return []
    if _psutil is not None:
        try:
            return list(_psutil.Process(pid).cmdline())
        except _PID_LOOKUP_ERRORS:
            return []
    return []


def _process_cmdline(pid: int, platform: str) -> str:
    if platform == "linux":
        parts = _process_argv(pid, platform)
        if not parts:
            return ""
        # Quote arguments containing whitespace so callers preserve exact argv boundaries.
        return " ".join(f'"{p}"' if any(ch.isspace() for ch in p) else p for p in parts)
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


def _process_matches_source(pid: int, source_root: Path, hermes_home: Path, platform: str) -> bool:
    argv = _process_argv(pid, platform)
    if argv:
        return _argv_references_source(argv, source_root, hermes_home, platform=platform)
    cmd = _process_cmdline(pid, platform)
    return _text_references_source(cmd, source_root, hermes_home, platform=platform)


def _extract_source_root_from_path_token(token: str, hermes_home: Path) -> Path | None:
    """Extract a source checkout root from an intact path token without splitting on spaces."""
    raw = token.strip().strip('"').strip("'")
    if not raw or _is_bundle_path_text(raw):
        return None
    norm = raw.replace("\\", "/")
    norm_lower = norm.lower()
    for marker in ("/.venv/bin/", "/venv/bin/", "/.venv/scripts/", "/venv/scripts/", "/.venv/", "/venv/"):
        idx = norm_lower.find(marker)
        if idx > 0:
            candidate = raw[:idx]
            if _is_absolute_target_path(candidate, "win32") or _is_absolute_target_path(candidate, "linux"):
                return Path(candidate)
    for marker in ("/.hermes/bin/hermes", "/hermes_cli/"):
        idx = norm_lower.find(marker)
        if idx > 0:
            candidate = raw[:idx]
            if _is_absolute_target_path(candidate, "win32") or _is_absolute_target_path(candidate, "linux"):
                return Path(candidate)
    installs_match = re.search(r"installs[/\\]([0-9a-f]{16})[/\\]", raw, re.IGNORECASE)
    if installs_match:
        marker_file = hermes_home / "installs" / installs_match.group(1) / "inputs" / ".project-root"
        if marker_file.is_file():
            try:
                recorded = marker_file.read_text(encoding="utf-8-sig").strip()
                if recorded and not _is_bundle_path_text(recorded):
                    return Path(recorded)
            except (OSError, UnicodeError):
                return None
    return None


def _extract_source_root_from_argv(argv: list[str], hermes_home: Path) -> Path | None:
    """Extract a source checkout root from exact process/launcher argv tokens preserving spaces."""
    if not argv or any(_is_bundle_path_text(arg) for arg in argv):
        return None
    for arg in argv:
        if not arg:
            continue
        root = _extract_source_root_from_path_token(arg, hermes_home)
        if root is not None:
            return root
        if "=" in arg:
            _, _, rhs = arg.partition("=")
            if rhs:
                root = _extract_source_root_from_path_token(rhs, hermes_home)
                if root is not None:
                    return root
        for match in _SYS_PATH_INSERT_RE.finditer(arg):
            raw = match.group(2).replace("\\\\", "\\")
            if raw and not _is_bundle_path_text(raw):
                return Path(raw)
    return None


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
        argv = _process_argv(pid, platform)
        root: Path | None
        if argv:
            root = _extract_source_root_from_argv(argv, hermes_home)
        else:
            cmd = _process_cmdline(pid, platform)
            if not cmd or _is_bundle_path_text(cmd):
                continue
            root = _extract_source_root_from_text(cmd, hermes_home)
        if root is not None:
            pids.append(pid)
            if found_root is None:
                found_root = root
    return found_root, sorted(set(pids))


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


def _is_source_owned_mac_app(app_bundle: Path) -> bool:
    """Require positive on-disk Hermes source-build ownership before deleting a macOS `.app`."""
    if _is_bundled_mac_app(app_bundle):
        return False
    stamp_path = app_bundle / "Contents" / "Resources" / "install-stamp.json"
    if stamp_path.is_file():
        try:
            import json

            data = json.loads(stamp_path.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict) and (
                data.get("payload") in {"bootstrap", "source"} or data.get("updateMechanism") == "self"
            ):
                return True
        except (OSError, ValueError):
            return False
    plist_path = app_bundle / "Contents" / "Info.plist"
    if plist_path.is_file():
        try:
            import plistlib

            with plist_path.open("rb") as fh:
                info = plistlib.load(fh)
            if isinstance(info, dict):
                bundle_id = str(info.get("CFBundleIdentifier") or "").lower()
                if bundle_id.startswith(("ai.hermes.", "com.nousresearch.hermes", "io.nousresearch.hermes")):
                    return True
        except (OSError, ValueError):
            return False
    return False


def _is_source_owned_windows_gui(legacy_dir: Path) -> bool:
    stamp_path = legacy_dir / "resources" / "install-stamp.json"
    if stamp_path.is_file():
        try:
            import json

            data = json.loads(stamp_path.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict) and (
                data.get("payload") in {"bootstrap", "source"} or data.get("updateMechanism") == "self"
            ):
                return True
        except (OSError, ValueError):
            return False
    return False


def find_source_gui_leftovers(
    source_root: Path,
    hermes_home: Path,
    *,
    running_app_path: Path | None = None,
    platform: str | None = None,
    mac_applications_dirs: tuple[Path, ...] | None = None,
) -> list[Path]:
    """Source-built GUI artifacts safe to remove without touching the running bundle or userData."""
    plat = platform or sys.platform
    running_key = _norm_path_key(running_app_path) if running_app_path is not None else None
    leftovers: list[Path] = []
    for record in (hermes_home / "desktop-build-stamp.json", hermes_home / "desktop-installed-apps.json"):
        if record.is_file():
            leftovers.append(record)
    if plat == "darwin":
        app_dirs = mac_applications_dirs or (Path("/Applications"), Path.home() / "Applications")
        for app_dir in app_dirs:
            app_path = app_dir / "Hermes.app"
            if not app_path.exists():
                continue
            if running_key and _norm_path_key(app_path) == running_key:
                continue
            if not _is_source_owned_mac_app(app_path):
                continue
            leftovers.append(app_path)
    elif plat == "win32":
        local_app = Path(os.environ.get("LOCALAPPDATA", "") or (Path.home() / "AppData" / "Local"))
        for legacy in (local_app / "Programs" / "Hermes", local_app / "hermes-desktop"):
            if (
                legacy.exists()
                and (not running_key or _norm_path_key(legacy) != running_key)
                and _is_source_owned_windows_gui(legacy)
            ):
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


_ARGV_HERMES_HOME_RE = re.compile(r"^HERMES_HOME=(.+)$", re.IGNORECASE)
_WIN_ABS_TARGET_PATH_RE = re.compile(r"^(?:[A-Za-z]:[/\\]|(?:\\\\|//)[^/\\\s]+[/\\])")


def _is_absolute_target_path(raw: str, platform: str) -> bool:
    """True when *raw* is an absolute path for *platform* independent of the inspector's HOME/drive."""
    if platform == "win32":
        return bool(_WIN_ABS_TARGET_PATH_RE.match(raw))
    return raw.startswith("/")


def _linux_pid_hermes_home(pid: int) -> Path | None:
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return None
    home_val: str | None = None
    for entry in raw.split(b"\0"):
        if entry.startswith(b"HERMES_HOME="):
            val = entry[len(b"HERMES_HOME=") :].decode("utf-8", errors="replace").strip()
            if val and _is_absolute_target_path(val, "linux"):
                return Path(val)
            return None
        elif entry.startswith(b"HOME="):
            val = entry[len(b"HOME=") :].decode("utf-8", errors="replace").strip()
            if val and _is_absolute_target_path(val, "linux"):
                home_val = val
    return Path(home_val) / ".hermes" if home_val else None


def _argv_hermes_home(argv: list[str], platform: str) -> Path | None:
    """Extract the last absolute ``HERMES_HOME=...`` from discrete *argv* tokens (never flattened strings)."""
    matches: list[str] = []
    for tok in argv:
        m = _ARGV_HERMES_HOME_RE.match(tok)
        if not m:
            continue
        raw = m.group(1).strip()
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ('"', "'"):
            raw = raw[1:-1]
        matches.append(raw.rstrip("/\\"))
    if not matches:
        return None
    val = matches[-1]
    if not val or not _is_absolute_target_path(val, platform):
        return None
    return Path(val)


def _lexical_path_key(path: Path) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(str(path))))


def _pid_hermes_home(pid: int, argv: list[str], platform: str) -> Path | None:
    """Resolve a live gateway PID's owning HERMES_HOME across platforms, or None if unverifiable."""
    with suppress(*_PID_LOOKUP_ERRORS):
        resolved = _dashboard_procs._hermes_home_for_pid(pid, require_launch_identity=True)
        if resolved and _is_absolute_target_path(resolved, platform):
            return Path(resolved)
    if platform == "linux":
        proc_home = _linux_pid_hermes_home(pid)
        if proc_home is not None:
            return proc_home
    return _argv_hermes_home(argv, platform)


def _dangling_roots_by_home(
    hermes_home: Path,
    dangling_services: tuple[SourceServiceRef, ...] | list[SourceServiceRef],
) -> tuple[list[tuple[str, Path]], dict[str, list[Path]]]:
    """Return affected ``(profile, home)`` pairs and each home's own missing checkout roots."""
    gateways = [s for s in dangling_services if s.kind in GATEWAY_SERVICE_KINDS]
    if not gateways:
        return [], {}
    homes = _profile_homes(hermes_home)
    matched_homes: list[tuple[str, Path]] = []
    roots_by_home: dict[str, list[Path]] = {}
    seen_homes: set[str] = set()
    for svc in gateways:
        svc_home_key = _norm_path_key(Path(svc.hermes_home)) if svc.hermes_home else None
        for profile, home in homes:
            norm_key = _norm_path_key(home)
            lex_key = _lexical_path_key(home)
            if (svc_home_key is not None and norm_key == svc_home_key) or (
                svc_home_key is None and svc.profile == profile
            ):
                if norm_key not in seen_homes:
                    seen_homes.add(norm_key)
                    matched_homes.append((profile, home))
                if svc.source_root:
                    root = Path(svc.source_root)
                    for key in (norm_key, lex_key):
                        bucket = roots_by_home.setdefault(key, [])
                        if root not in bucket:
                            bucket.append(root)
                break
    return matched_homes, roots_by_home


def _verified_pid_for_home_fallback(home: Path) -> int | None:
    """Read a start-time- and identity-verified live gateway PID from *home*'s JSON pid/state files."""
    with suppress(ImportError, OSError, ValueError, TypeError):
        from gateway.status import live_gateway_pid_for_home

        pid = live_gateway_pid_for_home(home)
        return pid if type(pid) is int and pid > 1 else None
    return None


def _pid_is_bundled(pid: int, argv: list[str], cmd: str, running_bundle_root: Path | None, hermes_home: Path, plat: str) -> bool:
    if argv:
        if any(_is_bundle_path_text(arg) for arg in argv):
            return True
        if running_bundle_root is not None and _argv_references_source(
            argv, running_bundle_root, hermes_home, platform=plat
        ):
            return True
        return False
    if not cmd:
        return False
    if _is_bundle_path_text(cmd):
        return True
    return running_bundle_root is not None and _text_references_source(
        cmd, running_bundle_root, hermes_home, platform=plat
    )


def _pid_matches_any_missing_root(
    pid: int,
    missing_roots: list[Path],
    hermes_home: Path,
    plat: str,
) -> bool:
    return any(_process_matches_source(pid, root, hermes_home, plat) for root in missing_roots)


def capture_pid_start_times(pids: tuple[int, ...] | list[int]) -> tuple[tuple[int, float | None], ...]:
    """Snapshot OS process start times at discovery so later termination refuses recycled PIDs."""
    if not pids:
        return ()
    from gateway.status import get_process_start_time

    return tuple((pid, get_process_start_time(pid)) for pid in pids)


def find_surviving_dangling_gateway_targets(
    hermes_home: Path,
    *,
    dangling_services: tuple[SourceServiceRef, ...] | list[SourceServiceRef] = (),
    running_bundle_root: Path | None = None,
    platform: str | None = None,
) -> dict[int, tuple[Path, ...]]:
    """Map surviving dangling-gateway PIDs to the missing checkout roots recorded for their own home."""
    from hermes_cli.gateway_runtime_discovery import DiscoveryError, query_identify

    plat = platform or sys.platform
    target_homes, roots_by_home = _dangling_roots_by_home(hermes_home, dangling_services)
    if not target_homes:
        return {}

    matched: dict[int, list[Path]] = {}

    def _record(pid: int, roots: list[Path]) -> None:
        bucket = matched.setdefault(pid, [])
        for root in roots:
            if root not in bucket:
                bucket.append(root)

    for _, home in target_homes:
        home_keys = {_norm_path_key(home), _lexical_path_key(home)}
        home_roots = roots_by_home.get(_norm_path_key(home), [])
        identified_pid: int | None = None
        try:
            payload = query_identify(home, timeout=1.5)
            raw_pid = payload.get("pid")
            if type(raw_pid) is int and raw_pid > 1:
                identified_pid = raw_pid
        except (OSError, ValueError, TypeError, DiscoveryError):
            # Socket timed out or unavailable: verify gateway.pid / gateway_state.json via gateway.status.
            identified_pid = _verified_pid_for_home_fallback(home)

        if identified_pid is None:
            continue
        argv = _process_argv(identified_pid, plat)
        cmd = "" if argv else _process_cmdline(identified_pid, plat)
        if _pid_is_bundled(identified_pid, argv, cmd, running_bundle_root, hermes_home, plat):
            continue
        proc_home = _pid_hermes_home(identified_pid, argv, plat)
        if proc_home is not None and (
            _lexical_path_key(proc_home) not in home_keys and _norm_path_key(proc_home) not in home_keys
        ):
            continue
        if not argv and not cmd:
            # Unreadable cmdline on a live PID serving this dangling home: retain ONLY this home's roots.
            _record(identified_pid, home_roots)
            continue
        if home_roots and not _pid_matches_any_missing_root(identified_pid, home_roots, hermes_home, plat):
            continue
        _record(identified_pid, home_roots)

    if roots_by_home:
        all_missing_roots = list(dict.fromkeys(r for roots in roots_by_home.values() for r in roots))
        with suppress(ImportError, OSError):
            from hermes_cli.gateway import find_gateway_pids

            for pid in find_gateway_pids(all_profiles=True):
                if not _pid_matches_any_missing_root(pid, all_missing_roots, hermes_home, plat):
                    continue
                proc_home = _pid_hermes_home(pid, _process_argv(pid, plat), plat)
                if proc_home is None:
                    continue
                pid_roots = roots_by_home.get(_lexical_path_key(proc_home)) or roots_by_home.get(
                    _norm_path_key(proc_home)
                )
                if not pid_roots:
                    continue
                if _pid_matches_any_missing_root(pid, pid_roots, hermes_home, plat):
                    _record(pid, pid_roots)
    return {pid: tuple(matched[pid]) for pid in sorted(matched)}


def find_surviving_dangling_gateway_pids(
    hermes_home: Path,
    *,
    dangling_services: tuple[SourceServiceRef, ...] | list[SourceServiceRef] = (),
    running_bundle_root: Path | None = None,
    platform: str | None = None,
) -> list[int]:
    """PIDs of live source gateways attributable to *dangling_services* whose checkout is gone."""
    return list(
        find_surviving_dangling_gateway_targets(
            hermes_home,
            dangling_services=dangling_services,
            running_bundle_root=running_bundle_root,
            platform=platform,
        )
    )


def find_running_source_gateway_pids(
    source_root: Path,
    hermes_home: Path,
    *,
    platform: str | None = None,
) -> list[int]:
    """PIDs of live gateway processes running from *source_root* for *hermes_home* only."""
    plat = platform or sys.platform
    allowed_homes = {
        _norm_path_key(hermes_home),
        _lexical_path_key(hermes_home),
        *(_norm_path_key(h) for _, h in _profile_homes(hermes_home)),
        *(_lexical_path_key(h) for _, h in _profile_homes(hermes_home)),
    }
    _, identify_pids = _source_root_from_active_gateways(hermes_home, plat)
    matched: set[int] = set()
    for pid in identify_pids:
        if _process_matches_source(pid, source_root, hermes_home, plat):
            matched.add(pid)
    with suppress(ImportError, OSError):
        from hermes_cli.gateway import find_gateway_pids

        for pid in find_gateway_pids(all_profiles=True):
            if not _process_matches_source(pid, source_root, hermes_home, plat):
                continue
            proc_home = _pid_hermes_home(pid, _process_argv(pid, plat), plat)
            if proc_home is None:
                continue
            if (
                _lexical_path_key(proc_home) not in allowed_homes
                and _norm_path_key(proc_home) not in allowed_homes
            ):
                continue
            matched.add(pid)
    return sorted(matched)


def collect_live_work_units(
    hermes_home: Path,
    *,
    profiles: set[str] | frozenset[str] | None = None,
) -> list[str]:
    """Human-readable descriptions of active turns/work on gateways serving *hermes_home*."""
    from hermes_cli.gateway_lifecycle_guards import live_work
    from hermes_cli.update_cmd_drain_report import describe_active_work_unit

    descriptions: list[str] = []
    for profile, home in _profile_homes(hermes_home):
        if profiles is not None and profile not in profiles:
            continue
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


_HERMES_ENTRY_NAMES = frozenset({"hermes", "hermes.exe", "hermes-script.py", "hermes.cmd"})


def _hermes_subcommand(argv: list[str]) -> str | None:
    """The ``hermes <subcommand>`` *argv* runs (``hermes``, ``hermes.exe``, ``python -m hermes_cli.main``), else None."""
    for index, word in enumerate(argv):
        name = word.replace("\\", "/").rsplit("/", 1)[-1].lower()
        if name in _HERMES_ENTRY_NAMES:
            rest = argv[index + 1:]
        elif word == "-m" and index + 1 < len(argv) and argv[index + 1] in ("hermes_cli.main", "hermes_cli"):
            rest = argv[index + 2:]
        else:
            continue
        skip = False
        for token in rest:
            if skip:
                skip = False
            elif token in ("-p", "--profile"):
                skip = True
            elif not token.startswith("-"):
                return token
        return None
    return None


def _process_table(platform: str) -> list[tuple[int, list[str]]]:
    """``(pid, argv)`` for every process this user can read; ``[]`` when the table cannot be read."""
    if _psutil is not None:
        rows: list[tuple[int, list[str]]] = []
        for proc in _psutil.process_iter(["pid", "cmdline"]):
            with suppress(*_PID_LOOKUP_ERRORS):
                rows.append((proc.info["pid"], list(proc.info.get("cmdline") or [])))
        return rows
    with suppress(OSError, subprocess.SubprocessError):
        return [(pid, _process_argv(pid, platform)) for pid, _cmd in _dashboard_procs._iter_process_table()]
    return []


def find_running_source_cli_pids(
    source_root: Path,
    hermes_home: Path,
    *,
    platform: str | None = None,
) -> tuple[list[int], list[int]]:
    """``(dashboard_pids, update_pids)``: live ``hermes dashboard`` and ``hermes update`` processes started
    from *source_root*. A first bundled launch over a live source install left both running, so the old
    dashboard kept serving the old layout and the old update could rewrite the checkout under the switch
    (#125437 facet V). Dashboards count for *hermes_home* and its profiles only, like gateways; an update
    of this checkout counts for every home, since it rewrites the tree the switch reads."""
    plat = platform or sys.platform
    allowed_homes = {
        _norm_path_key(hermes_home),
        _lexical_path_key(hermes_home),
        *(_norm_path_key(h) for _, h in _profile_homes(hermes_home)),
        *(_lexical_path_key(h) for _, h in _profile_homes(hermes_home)),
    }
    dashboards: list[int] = []
    updates: list[int] = []
    for pid, argv in _process_table(plat):
        if pid == os.getpid() or not argv:
            continue
        command = _hermes_subcommand(argv)
        if command not in ("dashboard", "update"):
            continue
        if not _argv_references_source(argv, source_root, hermes_home, platform=plat):
            continue
        if command == "update":
            updates.append(pid)
            continue
        proc_home = _pid_hermes_home(pid, argv, plat)
        if proc_home is None:
            # Discovery only (the stop re-verifies command line and start time): a dashboard a launcher
            # started has no pinned launch identity, so its home is its environment's (HERMES_HOME, else
            # the platform default of its own HOME / LOCALAPPDATA), as the dashboard resolved it.
            with suppress(*_PID_LOOKUP_ERRORS):
                resolved = _dashboard_procs._hermes_home_for_pid(pid)
                proc_home = Path(resolved) if resolved and _is_absolute_target_path(resolved, plat) else None
        if proc_home is not None and (
            _lexical_path_key(proc_home) in allowed_homes or _norm_path_key(proc_home) in allowed_homes
        ):
            dashboards.append(pid)
    return sorted(dashboards), sorted(updates)
